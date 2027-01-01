import Foundation

/// A GGUF-compatible block of 32 quantized weights. Conforming types are plain values whose
/// in-memory layout is the on-disk and GPU layout.
public protocol QuantizedBlock: Sendable {
    static var formatName: String { get }

    /// Quantizes exactly 32 finite values.
    init(quantizing values: UnsafeBufferPointer<Float>)

    /// Writes exactly 32 values.
    func dequantize(into output: UnsafeMutableBufferPointer<Float>)
}

public let quantizedBlockLength = 32

public typealias Bytes16 = (
    UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8,
    UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8
)

private let zeroBytes16: Bytes16 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

/// `1 / step`, or 0 when that is not finite: such a block is far below FP16 and encodes as zeros.
private func reciprocal(_ step: Float) -> Float {
    let inverse = 1 / step
    return inverse.isFinite ? inverse : 0
}

/// GGUF `Q4_0`, 18 bytes: an FP16 scale, then 16 bytes where byte `j` packs element `j` in its
/// low nibble and element `16 + j` in its high nibble. A nibble `n` decodes to `(n - 8) * scale`.
public struct BlockQ4_0: QuantizedBlock {
    public static let formatName = "Q4_0"

    /// IEEE half bits. Swift 6.1 miscompiles copies of a struct that mixes `Float16` with byte
    /// tuples on x86-64, so the block stores the pattern.
    public var scaleBits: UInt16
    public var nibbles: Bytes16

    public var scale: Float16 { Float16(bitPattern: scaleBits) }

    public init(scale: Float16, nibbles: Bytes16) {
        scaleBits = scale.bitPattern
        self.nibbles = nibbles
    }

    public init(quantizing values: UnsafeBufferPointer<Float>) {
        precondition(values.count == quantizedBlockLength)
        // The signed extreme maps to -8, the one code with no positive counterpart.
        var extreme: Float = 0
        for value in values where abs(value) > abs(extreme) { extreme = value }
        let step = extreme / -8
        let inverse = reciprocal(step)

        func code(_ value: Float) -> UInt8 {
            UInt8(min(15, max(0, value * inverse + 8.5)))
        }

        self.init(scale: Float16(step), nibbles: zeroBytes16)
        withUnsafeMutableBytes(of: &nibbles) { bytes in
            for j in 0..<16 {
                bytes[j] = code(values[j]) | code(values[16 + j]) << 4
            }
        }
    }

    public func dequantize(into output: UnsafeMutableBufferPointer<Float>) {
        precondition(output.count == quantizedBlockLength)
        let step = Float(scale)
        withUnsafeBytes(of: nibbles) { bytes in
            for j in 0..<16 {
                output[j] = Float(Int(bytes[j] & 15) - 8) * step
                output[16 + j] = Float(Int(bytes[j] >> 4) - 8) * step
            }
        }
    }
}

/// GGUF `Q8_0`, 34 bytes: an FP16 scale, then 32 signed bytes. A byte `b` decodes to `b * scale`.
public struct BlockQ8_0: QuantizedBlock {
    public static let formatName = "Q8_0"

    /// IEEE half bits, as in `BlockQ4_0`.
    public var scaleBits: UInt16
    /// 32 two's-complement `Int8` values.
    public var codes: (Bytes16, Bytes16)

    public var scale: Float16 { Float16(bitPattern: scaleBits) }

    public init(scale: Float16, codes: (Bytes16, Bytes16)) {
        scaleBits = scale.bitPattern
        self.codes = codes
    }

    public init(quantizing values: UnsafeBufferPointer<Float>) {
        precondition(values.count == quantizedBlockLength)
        let peak = values.reduce(0) { max($0, abs($1)) }
        let step = peak / 127
        let inverse = reciprocal(step)

        self.init(scale: Float16(step), codes: (zeroBytes16, zeroBytes16))
        withUnsafeMutableBytes(of: &codes) { bytes in
            for j in 0..<quantizedBlockLength {
                let code = (values[j] * inverse).rounded(.toNearestOrAwayFromZero)
                bytes[j] = UInt8(bitPattern: Int8(min(127, max(-127, code))))
            }
        }
    }

    public func dequantize(into output: UnsafeMutableBufferPointer<Float>) {
        precondition(output.count == quantizedBlockLength)
        let step = Float(scale)
        withUnsafeBytes(of: codes) { bytes in
            for j in 0..<quantizedBlockLength {
                output[j] = Float(Int8(bitPattern: bytes[j])) * step
            }
        }
    }
}

/// A row-major matrix stored as contiguous quantized blocks.
public struct QuantizedMatrix<Block: QuantizedBlock>: Sendable {
    public let rows: Int
    public let columns: Int
    public let blocks: [Block]

    public var blocksPerRow: Int { columns / quantizedBlockLength }
    public var byteCount: Int { blocks.count * MemoryLayout<Block>.stride }

    /// Quantizes `values`. Like GGUF, the format requires rows to be whole blocks, and it cannot
    /// represent non-finite weights or block scales past the FP16 range.
    public init(quantizing values: [Float], rows: Int, columns: Int) throws {
        try requireShape(rows > 0 && columns > 0, "a \(rows)x\(columns) matrix is empty")
        try requireShape(
            columns % quantizedBlockLength == 0,
            "\(Block.formatName) needs columns divisible by 32, got \(columns)")
        try requireShape(
            values.count == rows * columns, "expected \(rows * columns) values, got \(values.count)")
        try requireShape(
            values.allSatisfy { abs($0) <= Float(Float16.greatestFiniteMagnitude) },
            "\(Block.formatName) weights must be finite and within the FP16 range")
        self.rows = rows
        self.columns = columns
        blocks = values.withUnsafeBufferPointer { source in
            stride(from: 0, to: source.count, by: quantizedBlockLength).map { start in
                Block(quantizing: UnsafeBufferPointer(
                    rebasing: source[start..<start + quantizedBlockLength]))
            }
        }
    }

    public func dequantized() -> [Float] {
        [Float](unsafeUninitializedCapacity: rows * columns) { output, count in
            for (index, block) in blocks.enumerated() {
                let start = index * quantizedBlockLength
                let slice = UnsafeMutableBufferPointer(
                    rebasing: output[start..<start + quantizedBlockLength])
                block.dequantize(into: slice)
            }
            count = rows * columns
        }
    }
}

/// Reconstruction error of a lossy encoding.
public struct QuantizationError: Codable, Equatable, Sendable {
    public let rmse: Double
    public let maxAbsoluteError: Double
    /// Signal-to-noise ratio in dB; `nil` when the reconstruction is exact or the signal is zero.
    public let snrDecibels: Double?

    public init(original: [Float], reconstructed: [Float]) {
        precondition(original.count == reconstructed.count && !original.isEmpty)
        var signal = 0.0
        var noise = 0.0
        var peak = 0.0
        for (a, b) in zip(original, reconstructed) {
            let error = Double(a) - Double(b)
            signal += Double(a) * Double(a)
            noise += error * error
            peak = max(peak, abs(error))
        }
        rmse = (noise / Double(original.count)).squareRoot()
        maxAbsoluteError = peak
        snrDecibels = noise > 0 && signal > 0 ? 10 * log10(signal / noise) : nil
    }
}
