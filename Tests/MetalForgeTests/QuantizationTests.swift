import XCTest

@testable import MetalForgeCore

final class QuantizationTests: XCTestCase {
    func testBlocksHaveTheGGUFLayout() {
        XCTAssertEqual(MemoryLayout<BlockQ4_0>.stride, 18)
        XCTAssertEqual(MemoryLayout<BlockQ8_0>.stride, 34)
        XCTAssertEqual(MemoryLayout<BlockQ4_0>.offset(of: \.nibbles), 2)
        XCTAssertEqual(MemoryLayout<BlockQ8_0>.offset(of: \.codes), 2)
    }

    /// Weights -8...7 (then repeated) have a scale of exactly 1, so every code is known by hand.
    func testQ4PacksLowAndHighNibbles() throws {
        let values = (0..<32).map { Float($0 % 16 - 8) }
        let block = values.withUnsafeBufferPointer { BlockQ4_0(quantizing: $0) }
        let bytes = withUnsafeBytes(of: block) { Array($0) }
        XCTAssertEqual(Array(bytes[0..<2]), [0x00, 0x3C], "FP16 1.0, little-endian")
        XCTAssertEqual(Array(bytes[2...]), (0..<16).map { UInt8($0 | $0 << 4) })

        var distinct = [Float](repeating: 0, count: 32)
        distinct[0] = -8
        distinct[3] = 5
        distinct[19] = -2
        let packed = distinct.withUnsafeBufferPointer { BlockQ4_0(quantizing: $0) }
        let codes = withUnsafeBytes(of: packed.nibbles) { Array($0) }
        XCTAssertEqual(codes[0], 0x80, "element 0 low, element 16 high")
        XCTAssertEqual(codes[3], 0x6D, "element 3 low, element 19 high")
    }

    func testQ4PositiveExtremeUsesNegativeScale() throws {
        var values = [Float](repeating: 0, count: 32)
        values[7] = 4
        values[8] = -4 + 0.5
        let matrix = try QuantizedMatrix<BlockQ4_0>(quantizing: values, rows: 1, columns: 32)
        XCTAssertEqual(matrix.blocks[0].scale, -0.5)
        XCTAssertEqual(matrix.dequantized(), values)
    }

    func testQ8StoresSignedBytes() throws {
        let values = (0..<32).map { Float($0 * 8 - 127) }
        let block = values.withUnsafeBufferPointer { BlockQ8_0(quantizing: $0) }
        let bytes = withUnsafeBytes(of: block) { Array($0) }
        XCTAssertEqual(Array(bytes[0..<2]), [0x00, 0x3C])
        XCTAssertEqual(bytes[2...].map { Float(Int8(bitPattern: $0)) }, values)
    }

    func testRoundTripErrorStaysWithinTheStep() throws {
        var random = SeededGenerator(seed: 1)
        let values = random.uniform(8 * 256)
        func check<Block: QuantizedBlock>(_: Block.Type, levels: Float, steps: Float) throws {
            let matrix = try QuantizedMatrix<Block>(quantizing: values, rows: 8, columns: 256)
            let output = matrix.dequantized()
            for start in stride(from: 0, to: values.count, by: 32) {
                let peak = values[start..<start + 32].map { abs($0) }.max()!
                for i in start..<start + 32 {
                    // 1e-3 covers the FP16 rounding of the scale.
                    XCTAssertEqual(
                        output[i], values[i], accuracy: peak / levels * steps + peak * 1e-3)
                }
            }
        }
        // Q4_0 has no +8, so a value opposite the extreme can clip by a full step.
        try check(BlockQ4_0.self, levels: 8, steps: 1)
        try check(BlockQ8_0.self, levels: 127, steps: 0.5)
    }

    func testZeroBlockStaysZero() throws {
        let zeros = [Float](repeating: 0, count: 64)
        XCTAssertEqual(
            try QuantizedMatrix<BlockQ4_0>(quantizing: zeros, rows: 2, columns: 32).dequantized(),
            zeros)
        XCTAssertEqual(
            try QuantizedMatrix<BlockQ8_0>(quantizing: zeros, rows: 2, columns: 32).dequantized(),
            zeros)
    }

    func testSubnormalBlockBecomesZeroInsteadOfTrapping() throws {
        var values = [Float](repeating: 0, count: 32)
        values[3] = .leastNonzeroMagnitude
        XCTAssertEqual(
            try QuantizedMatrix<BlockQ4_0>(quantizing: values, rows: 1, columns: 32).dequantized(),
            [Float](repeating: 0, count: 32))
        XCTAssertEqual(
            try QuantizedMatrix<BlockQ8_0>(quantizing: values, rows: 1, columns: 32).dequantized(),
            [Float](repeating: 0, count: 32))
    }

    func testRejectsShapesAndValuesTheFormatCannotHold() {
        XCTAssertThrowsError(
            try QuantizedMatrix<BlockQ4_0>(
                quantizing: [Float](repeating: 1, count: 33), rows: 1, columns: 33))
        var values = [Float](repeating: 1, count: 32)
        XCTAssertThrowsError(
            try QuantizedMatrix<BlockQ4_0>(quantizing: values, rows: 2, columns: 32))
        for bad in [Float.nan, .infinity, 1e6] {
            values[5] = bad
            XCTAssertThrowsError(
                try QuantizedMatrix<BlockQ8_0>(quantizing: values, rows: 1, columns: 32))
        }
    }

    func testErrorAnalyzer() {
        let error = QuantizationError(original: [3, 4], reconstructed: [3, 3.5])
        XCTAssertEqual(error.maxAbsoluteError, 0.5)
        XCTAssertEqual(error.rmse, 0.125.squareRoot(), accuracy: 1e-12)
        XCTAssertEqual(error.snrDecibels!, 20, accuracy: 1e-12)
        XCTAssertNil(QuantizationError(original: [1], reconstructed: [1]).snrDecibels)
    }
}
