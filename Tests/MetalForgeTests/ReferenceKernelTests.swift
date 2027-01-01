import XCTest

@testable import MetalForgeCore

final class ReferenceKernelTests: XCTestCase {
    private var random = SeededGenerator(seed: 7)

    private func assertClose(
        _ actual: [Float], _ expected: [Float], within tolerance: Double,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, file: file, line: line)
        XCTAssertLessThan(
            ParityMetrics(expected: expected, actual: actual).maxAbsoluteError, tolerance,
            file: file, line: line)
    }

    // MARK: Matrix multiplication

    func testQuantizedGEMVMatchesItsDequantizedMatrix() throws {
        let (rows, columns) = (5, 96)
        let weights = random.uniform(rows * columns)
        let x = random.uniform(columns).map { Float16($0) }
        func check<Block>(_ matrix: QuantizedMatrix<Block>) throws {
            let dense = matrix.dequantized()
            let expected = (0..<rows).map { row -> Float in
                var sum = 0.0
                for j in 0..<columns { sum += Double(dense[row * columns + j]) * Double(x[j]) }
                return Float(sum)
            }
            assertClose(try ReferenceKernels.gemv(matrix, x), expected, within: 1e-5)
        }
        try check(QuantizedMatrix<BlockQ4_0>(quantizing: weights, rows: rows, columns: columns))
        try check(QuantizedMatrix<BlockQ8_0>(quantizing: weights, rows: rows, columns: columns))
    }

    func testGEMMIsRowMajor() throws {
        let c = try ReferenceKernels.gemm(
            a: [1, 2, 3, 4, 5, 6], b: [7, 8, 9, 10, 11, 12], m: 2, n: 2, k: 3)
        XCTAssertEqual(c, [58, 64, 139, 154])
    }

    // MARK: RMSNorm

    func testRMSNormProducesUnitRMSAndIgnoresInputScale() throws {
        let x = random.uniform(2 * 300, in: -3...3)
        let ones = [Float](repeating: 1, count: 300)
        let out = try ReferenceKernels.rmsnorm(x, weight: ones, eps: 0)
        for row in 0..<2 {
            let meanSquare = out[row * 300..<(row + 1) * 300].reduce(0) { $0 + $1 * $1 } / 300
            XCTAssertEqual(meanSquare, 1, accuracy: 1e-5)
        }
        assertClose(
            try ReferenceKernels.rmsnorm(x.map { $0 * 1000 }, weight: ones, eps: 0), out,
            within: 1e-5)
    }

    func testRMSNormOfZerosIsTheResidual() throws {
        let residual: [Float] = [1, -2, 3, -4]
        let out = try ReferenceKernels.rmsnorm(
            [0, 0, 0, 0], weight: [1, 1, 1, 1], residual: residual)
        XCTAssertEqual(out, residual)
    }

    // MARK: RoPE

    func testRoPEPreservesPairNorms() throws {
        let frequencies = try RotaryFrequencies(headDim: 32)
        let x = random.uniform(2 * 9 * 32)
        let y = try ReferenceKernels.rope(x, heads: 2, frequencies: frequencies, positionOffset: 100)
        for row in stride(from: 0, to: x.count, by: 32) {
            for i in row..<row + 16 {
                XCTAssertEqual(
                    hypot(y[i], y[i + 16]), hypot(x[i], x[i + 16]), accuracy: 1e-5)
            }
        }
    }

    func testRoPEDotProductDependsOnlyOnRelativePosition() throws {
        let frequencies = try RotaryFrequencies(headDim: 64)
        let q = random.uniform(64)
        let k = random.uniform(64)
        func score(_ queryPosition: Int, _ keyPosition: Int) throws -> Float {
            let a = try ReferenceKernels.rope(
                q, heads: 1, frequencies: frequencies, positionOffset: queryPosition)
            let b = try ReferenceKernels.rope(
                k, heads: 1, frequencies: frequencies, positionOffset: keyPosition)
            return zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
        }
        XCTAssertEqual(try score(12, 5), try score(507, 500), accuracy: 1e-3)
        XCTAssertGreaterThan(abs(try score(12, 5) - score(12, 11)), 1e-2)
    }

    func testRoPEAppliesEachSequencePositionPerHead() throws {
        let frequencies = try RotaryFrequencies(headDim: 2)
        let x = [Float](repeating: 1, count: 2 * 3 * 2)
        let y = try ReferenceKernels.rope(x, heads: 2, frequencies: frequencies)
        XCTAssertEqual(Array(y[0..<2]), [1, 1], "position 0 is unrotated")
        XCTAssertEqual(y[2], cos(1) - sin(1), accuracy: 1e-6)
        XCTAssertEqual(Array(y[0..<6]), Array(y[6..<12]), "positions restart for each head")
    }

    func testYaRNKeepsHighAndDividesLowFrequencies() throws {
        let plain = try RotaryFrequencies(headDim: 128)
        let yarn = try RotaryFrequencies.yarn(headDim: 128, factor: 8, originalContext: 4096)
        XCTAssertEqual(yarn.inverse.first!, plain.inverse.first!)
        XCTAssertEqual(yarn.inverse.last!, plain.inverse.last! / 8, accuracy: 1e-9)
        for (scaled, unscaled) in zip(yarn.inverse, plain.inverse) {
            XCTAssertLessThanOrEqual(scaled, unscaled)
            XCTAssertGreaterThanOrEqual(scaled, unscaled / 8 * 0.999)
        }
        XCTAssertEqual(yarn.magnitude, Float(0.1 * log(8.0) + 1), accuracy: 1e-6)
        XCTAssertEqual(
            try RotaryFrequencies.yarn(headDim: 128, factor: 1, originalContext: 4096), plain)
    }

    // MARK: SwiGLU

    func testSwiGLUValuesAndExtremes() throws {
        let gate: [Float] = [0, 1, -1, 1000, -1000]
        let out = try ReferenceKernels.swiglu(gate: gate, up: [5, 2, 2, 3, 3])
        assertClose(out, [0, 1.4621172, -0.5378828, 3000, 0], within: 1e-5)
    }

    // MARK: KV cache

    func testKVRoundTripKeepsSNRPerHead() throws {
        // A quiet head next to a loud one: a shared scale would destroy the quiet head.
        let quiet = random.uniform(2048, in: -0.01...0.01)
        let loud = random.uniform(2048, in: -10...10)
        let kv = try ReferenceKernels.kvQuantize(quiet + loud, heads: 2)
        let out = try ReferenceKernels.kvDequantize(kv)
        for (original, range) in [(quiet, 0..<2048), (loud, 2048..<4096)] {
            let error = QuantizationError(original: original, reconstructed: Array(out[range]))
            XCTAssertGreaterThan(error.snrDecibels!, 46)
        }
    }

    func testKVHandlesEmptyHeadsAndExtremes() throws {
        let kv = try ReferenceKernels.kvQuantize([0, 0, 0, -2, 1, 2], heads: 2)
        XCTAssertEqual(kv.codes, [0, 0, 0, -127, 64, 127])
        XCTAssertEqual(kv.scales, [0, Float(2) / 127])
    }

    // MARK: Attention

    private func attentionInputs(_ shape: AttentionShape, spread: Float = 2)
        -> (q: [Float], k: [Float], v: [Float])
    {
        (
            random.uniform(shape.queryCount, in: -spread...spread),
            random.uniform(shape.kvCount, in: -spread...spread), random.uniform(shape.kvCount)
        )
    }

    func testFlashAttentionMatchesNaiveAttention() throws {
        for causal in [true, false] {
            for kvHeads in [1, 2, 4] {
                let shape = AttentionShape(
                    heads: 4, kvHeads: kvHeads, queryLength: 21, kvLength: 50, headDim: 32,
                    queryOffset: 29, causal: causal)
                let (q, k, v) = attentionInputs(shape)
                let naive = try ReferenceKernels.naiveAttention(q: q, k: k, v: v, shape: shape)
                for keyTile in [1, 7, 16, 64] {
                    assertClose(
                        try ReferenceKernels.flashAttention(
                            q: q, k: k, v: v, shape: shape, keyTile: keyTile),
                        naive, within: 1e-5)
                }
            }
        }
    }

    func testFlashAttentionSurvivesScoresThatOverflowExp() throws {
        let shape = AttentionShape(
            heads: 1, kvHeads: 1, queryLength: 8, kvLength: 40, headDim: 16, queryOffset: 32)
        let (q, k, v) = attentionInputs(shape, spread: 30)
        let out = try ReferenceKernels.flashAttention(q: q, k: k, v: v, shape: shape)
        // Scores near 1000 carry FP32 rounding of about 1e-4, which the softmax passes on.
        assertClose(
            out, try ReferenceKernels.naiveAttention(q: q, k: k, v: v, shape: shape), within: 1e-3)
    }

    func testCausalMaskHidesFutureKeys() throws {
        let shape = AttentionShape(
            heads: 2, kvHeads: 1, queryLength: 20, kvLength: 20, headDim: 16)
        var (q, k, v) = attentionInputs(shape)
        let before = try ReferenceKernels.flashAttention(q: q, k: k, v: v, shape: shape)
        for i in 12 * 16..<20 * 16 {
            k[i] = 50
            v[i] = -50
        }
        let after = try ReferenceKernels.flashAttention(q: q, k: k, v: v, shape: shape)
        let perHead = 20 * 16
        for head in 0..<2 {
            let past = head * perHead..<head * perHead + 12 * 16
            XCTAssertEqual(Array(after[past]), Array(before[past]))
            XCTAssertNotEqual(after[past.upperBound], before[past.upperBound])
        }
        // The first query sees only the first key.
        assertClose(Array(before[0..<16]), Array(v[0..<16]), within: 1e-6)
    }

    func testGQAEqualsRepeatedKVHeads() throws {
        let grouped = AttentionShape(
            heads: 4, kvHeads: 2, queryLength: 6, kvLength: 18, headDim: 8, causal: false)
        var full = grouped
        full.kvHeads = 4
        let (q, k, v) = attentionInputs(grouped)
        func repeatHeads(_ x: [Float]) -> [Float] {
            let half = x.count / 2
            return Array(x[..<half] + x[..<half] + x[half...] + x[half...])
        }
        XCTAssertEqual(
            try ReferenceKernels.flashAttention(q: q, k: k, v: v, shape: grouped),
            try ReferenceKernels.flashAttention(
                q: q, k: repeatHeads(k), v: repeatHeads(v), shape: full))
    }

    func testAttentionRejectsUnevenHeadGroups() {
        let shape = AttentionShape(heads: 6, kvHeads: 4, queryLength: 1, kvLength: 1, headDim: 8)
        XCTAssertThrowsError(try shape.validate())
    }
}
