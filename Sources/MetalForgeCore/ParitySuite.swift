import Foundation

/// Agreement between a computed result and its expected values.
public struct ParityMetrics: Codable, Equatable, Sendable {
    public let maxAbsoluteError: Double
    /// Total absolute error over total expected magnitude, which stays meaningful near zeros.
    public let meanRelativeError: Double
    public let cosineSimilarity: Double
    /// KL divergence in nats between the softmax distributions of both vectors.
    public let klDivergence: Double

    public init(expected: [Float], actual: [Float]) {
        precondition(expected.count == actual.count && !expected.isEmpty)
        var peak = 0.0
        var error = 0.0
        var magnitude = 0.0
        var dot = 0.0
        var expectedNorm = 0.0
        var actualNorm = 0.0
        for (e, a) in zip(expected, actual) {
            let e = Double(e)
            let a = Double(a)
            // `max` would drop a NaN and hide a broken kernel.
            let difference = abs(e - a)
            peak = difference.isNaN ? .infinity : max(peak, difference)
            error += difference
            magnitude += abs(e)
            dot += e * a
            expectedNorm += e * e
            actualNorm += a * a
        }
        maxAbsoluteError = peak
        meanRelativeError = magnitude > 0 ? error / magnitude : error
        let norms = (expectedNorm * actualNorm).squareRoot()
        cosineSimilarity = norms > 0 ? dot / norms : (expectedNorm == actualNorm ? 1 : 0)

        func logSoftmax(_ values: [Float]) -> [Double] {
            let top = Double(values.max()!)
            let total = log(values.reduce(0.0) { $0 + exp(Double($1) - top) })
            return values.map { Double($0) - top - total }
        }
        klDivergence = zip(logSoftmax(expected), logSoftmax(actual)).reduce(0.0) {
            $0 + exp($1.0) * ($1.0 - $1.1)
        }
    }
}

/// Deterministic test data (SplitMix64).
public struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    public init(seed: UInt64) { state = seed }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    public mutating func uniform(_ count: Int, in range: ClosedRange<Float> = -1...1) -> [Float] {
        (0..<count).map { _ in Float.random(in: range, using: &self) }
    }
}

public struct ParityResult: Codable, Equatable, Sendable, Identifiable {
    public let name: String
    /// Largest accepted absolute error, for both comparisons.
    public let tolerance: Double
    /// The FP32 reference against an independent FP64 computation.
    public let reference: ParityMetrics
    /// The Metal kernel against the FP32 reference; `nil` when it was not run.
    public let gpu: ParityMetrics?
    /// Why the GPU run failed, such as a device without enough threadgroup memory.
    public let gpuFailure: String?

    public var id: String { name }
    public var passed: Bool {
        gpuFailure == nil && reference.maxAbsoluteError <= tolerance
            && (gpu?.maxAbsoluteError ?? 0) <= tolerance
    }
}

#if canImport(Metal)
/// Checks every kernel: FP32 reference against FP64, and Metal against the reference.
public enum ParitySuite {
    struct Case {
        let name: String
        let tolerance: Double
        let exact: () throws -> [Float]
        let reference: () throws -> [Float]
        let gpu: (MetalExecutor) throws -> [Float]
    }

    /// A kernel that the GPU cannot run fails its own case; the others still run.
    /// - Parameter executor: `nil` runs only the reference checks.
    public static func run(
        on executor: MetalExecutor?, onResult: (ParityResult) -> Void = { _ in }
    ) throws -> [ParityResult] {
        try cases().map { test in
            let reference = try test.reference()
            var gpu: ParityMetrics?
            var failure: String?
            if let executor {
                do {
                    gpu = ParityMetrics(expected: reference, actual: try test.gpu(executor))
                } catch {
                    failure = error.localizedDescription
                }
            }
            let result = ParityResult(
                name: test.name, tolerance: test.tolerance,
                reference: ParityMetrics(expected: try test.exact(), actual: reference),
                gpu: gpu, gpuFailure: failure)
            onResult(result)
            return result
        }
    }

    /// Shapes are chosen to hit partial tiles: row counts that are not multiples of 4 or 32, more
    /// blocks than simdgroup lanes, and key counts that end inside a tile.
    static func cases() throws -> [Case] {
        var random = SeededGenerator(seed: 2027)

        let rows = 67
        let columns = 1056
        let weights = random.uniform(rows * columns)
        let x = random.uniform(columns).map { Float16($0) }
        let q4 = try QuantizedMatrix<BlockQ4_0>(quantizing: weights, rows: rows, columns: columns)
        let q8 = try QuantizedMatrix<BlockQ8_0>(quantizing: weights, rows: rows, columns: columns)
        let halfWeights = weights.map { Float16($0) }

        let (m, n, k) = (37, 45, 50)
        let a = random.uniform(m * k).map { Float16($0) }
        let b = random.uniform(k * n).map { Float16($0) }

        let dim = 515
        let hidden = random.uniform(3 * dim, in: -4...4)
        let residual = random.uniform(3 * dim)
        let norm = random.uniform(dim, in: 0.5...1.5)

        let ropeHeads = 3
        let ropeInput = random.uniform(ropeHeads * 21 * 64)
        let plain = try RotaryFrequencies(headDim: 64)
        let yarn = try RotaryFrequencies.yarn(headDim: 64, factor: 4, originalContext: 4096)

        let gate = random.uniform(4099, in: -12...12)
        let up = random.uniform(4099)

        let kvHeads = 3
        var kv = random.uniform(kvHeads * 17 * 64)
        for i in 0..<17 * 64 { kv[i] *= 0.01 }  // heads with very different ranges
        let quantized = try ReferenceKernels.kvQuantize(kv, heads: kvHeads)

        var cases = [
            Case(
                name: "q4_0_gemv_f16", tolerance: 1e-4,
                exact: { exactGEMM(q4.dequantized(), x.map { Float($0) }, rows, 1, columns) },
                reference: { try ReferenceKernels.q4_0_gemv(q4, x) },
                gpu: { try $0.floats($0.gemv(q4, x)) }),
            Case(
                name: "q8_0_gemv_f16", tolerance: 1e-4,
                exact: { exactGEMM(q8.dequantized(), x.map { Float($0) }, rows, 1, columns) },
                reference: { try ReferenceKernels.q8_0_gemv(q8, x) },
                gpu: { try $0.floats($0.gemv(q8, x)) }),
            Case(
                name: "fp16_gemv_f16", tolerance: 1e-4,
                exact: {
                    exactGEMM(halfWeights.map { Float($0) }, x.map { Float($0) }, rows, 1, columns)
                },
                reference: { try ReferenceKernels.gemm(a: halfWeights, b: x, m: rows, n: 1, k: columns) },
                gpu: { try $0.floats($0.gemv(weights: halfWeights, rows: rows, x)) }),
            Case(
                name: "fp16_gemm_simdgroup", tolerance: 1e-5,
                exact: { exactGEMM(a.map { Float($0) }, b.map { Float($0) }, m, n, k) },
                reference: { try ReferenceKernels.gemm(a: a, b: b, m: m, n: n, k: k) },
                gpu: { try $0.floats($0.gemm(a: a, b: b, m: m, n: n, k: k)) }),
            Case(
                name: "rmsnorm_f32", tolerance: 1e-5,
                exact: { exactRMSNorm(hidden, norm, nil) },
                reference: { try ReferenceKernels.rmsnorm(hidden, weight: norm) },
                gpu: { try $0.floats($0.rmsnorm(hidden, weight: norm)) }),
            Case(
                name: "rmsnorm_residual_add", tolerance: 1e-5,
                exact: { exactRMSNorm(hidden, norm, residual) },
                reference: { try ReferenceKernels.rmsnorm(hidden, weight: norm, residual: residual) },
                gpu: { try $0.floats($0.rmsnorm(hidden, weight: norm, residual: residual)) }),
            Case(
                name: "swiglu_fused_f32", tolerance: 1e-5,
                exact: {
                    zip(gate, up).map { g, u in
                        Float(Double(g) / (1 + exp(-Double(g))) * Double(u))
                    }
                },
                reference: { try ReferenceKernels.swiglu(gate: gate, up: up) },
                gpu: { try $0.floats($0.swiglu(gate: gate, up: up)) }),
            Case(
                // Compared as integer codes: a value on a rounding boundary may move by one.
                name: "kv_cache_quant_int8", tolerance: 1,
                exact: { exactKVCodes(kv, heads: kvHeads) },
                reference: { quantized.codes.map { Float($0) } },
                gpu: { try $0.kvQuantize(kv, heads: kvHeads).codes.map { Float($0) } }),
            Case(
                name: "kv_cache_dequant_int8", tolerance: 1e-6,
                exact: {
                    quantized.codes.enumerated().map {
                        Float(Double($1) * Double(quantized.scales[$0 / (17 * 64)]))
                    }
                },
                reference: { try ReferenceKernels.kvDequantize(quantized) },
                gpu: { try $0.floats($0.kvDequantize(quantized)) }),
        ]

        for (label, frequencies) in [("neox", plain), ("yarn", yarn)] {
            cases.append(Case(
                name: "rope_neox_f32 (\(label))", tolerance: 1e-5,
                exact: { exactRoPE(ropeInput, ropeHeads, frequencies, offset: 5) },
                reference: {
                    try ReferenceKernels.rope(
                        ropeInput, heads: ropeHeads, frequencies: frequencies, positionOffset: 5)
                },
                gpu: {
                    try $0.floats($0.rope(
                        ropeInput, heads: ropeHeads, frequencies: frequencies, positionOffset: 5))
                }))
        }

        let shapes = [
            ("causal, GQA 6:2", AttentionShape(
                heads: 6, kvHeads: 2, queryLength: 19, kvLength: 40, headDim: 48, queryOffset: 21)),
            ("causal from empty", AttentionShape(
                heads: 2, kvHeads: 2, queryLength: 35, kvLength: 35, headDim: 64)),
            ("bidirectional, 256-wide heads", AttentionShape(
                heads: 4, kvHeads: 1, queryLength: 9, kvLength: 33, headDim: 256, causal: false)),
        ]
        for (label, shape) in shapes {
            let q = random.uniform(shape.queryCount, in: -2...2)
            let keys = random.uniform(shape.kvCount, in: -2...2)
            let values = random.uniform(shape.kvCount)
            cases.append(Case(
                name: "flash_attn_tiled_f32 (\(label))", tolerance: 1e-5,
                exact: { try ReferenceKernels.naiveAttention(q: q, k: keys, v: values, shape: shape) },
                reference: {
                    try ReferenceKernels.flashAttention(q: q, k: keys, v: values, shape: shape)
                },
                gpu: { try $0.floats($0.flashAttention(q: q, k: keys, v: values, shape: shape)) }))
        }
        return cases
    }

    // MARK: FP64 computations, independent of `ReferenceKernels`

    private static func exactGEMM(_ a: [Float], _ b: [Float], _ m: Int, _ n: Int, _ k: Int)
        -> [Float]
    {
        (0..<m * n).map { slot -> Float in
            let row = slot / n * k
            var sum = 0.0
            for l in 0..<k { sum += Double(a[row + l]) * Double(b[l * n + slot % n]) }
            return Float(sum)
        }
    }

    private static func exactRMSNorm(_ x: [Float], _ weight: [Float], _ residual: [Float]?)
        -> [Float]
    {
        let dim = weight.count
        return stride(from: 0, to: x.count, by: dim).flatMap { start -> [Float] in
            let row = x[start..<start + dim].map { Double($0) }
            let rms = (row.reduce(0) { $0 + $1 * $1 } / Double(dim) + 1e-6).squareRoot()
            return row.enumerated().map { i, value in
                Float(value / rms * Double(weight[i]) + Double(residual?[start + i] ?? 0))
            }
        }
    }

    private static func exactRoPE(
        _ x: [Float], _ heads: Int, _ frequencies: RotaryFrequencies, offset: Int
    ) -> [Float] {
        let dim = frequencies.headDim
        let half = dim / 2
        let sequence = x.count / (heads * dim)
        return x.indices.map { i in
            let pair = i % dim % half
            let row = i / dim * dim
            let angle = Double(offset + i / dim % sequence) * Double(frequencies.inverse[pair])
            let lower = Double(x[row + pair])
            let upper = Double(x[row + half + pair])
            let rotated = i % dim < half
                ? lower * cos(angle) - upper * sin(angle)
                : lower * sin(angle) + upper * cos(angle)
            return Float(rotated * Double(frequencies.magnitude))
        }
    }

    private static func exactKVCodes(_ x: [Float], heads: Int) -> [Float] {
        let perHead = x.count / heads
        return x.indices.map { i in
            let start = i / perHead * perHead
            let peak = x[start..<start + perHead].reduce(0.0) { max($0, abs(Double($1))) }
            return Float((Double(x[i]) / peak * 127).rounded(.toNearestOrEven))
        }
    }
}
#endif
