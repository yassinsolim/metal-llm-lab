import Foundation

/// Shape of a grouped-query attention call.
///
/// Queries are `[heads][queryLength][headDim]`; keys and values are
/// `[kvHeads][kvLength][headDim]`. Query `i` has absolute position `queryOffset + i`.
public struct AttentionShape: Codable, Equatable, Sendable {
    public var heads: Int
    public var kvHeads: Int
    public var queryLength: Int
    public var kvLength: Int
    public var headDim: Int
    public var queryOffset: Int
    public var causal: Bool

    public init(
        heads: Int, kvHeads: Int, queryLength: Int, kvLength: Int, headDim: Int,
        queryOffset: Int = 0, causal: Bool = true
    ) {
        self.heads = heads
        self.kvHeads = kvHeads
        self.queryLength = queryLength
        self.kvLength = kvLength
        self.headDim = headDim
        self.queryOffset = queryOffset
        self.causal = causal
    }

    public var queryCount: Int { heads * queryLength * headDim }
    public var kvCount: Int { kvHeads * kvLength * headDim }
    public var scale: Float { 1 / Float(headDim).squareRoot() }

    /// Keys visible to query `i`.
    public func visibleKeys(query i: Int) -> Int {
        causal ? min(kvLength, queryOffset + i + 1) : kvLength
    }

    public func validate() throws {
        try requireShape(
            heads > 0 && kvHeads > 0 && queryLength > 0 && kvLength > 0 && headDim > 0
                && queryOffset >= 0,
            "attention dimensions must be positive")
        try requireShape(
            heads % kvHeads == 0, "\(heads) heads cannot share \(kvHeads) key/value heads evenly")
    }

    func validate(q: [Float], k: [Float], v: [Float]) throws {
        try validate()
        try requireShape(
            q.count == queryCount && k.count == kvCount && v.count == kvCount,
            "attention expects \(queryCount) query and \(kvCount) key/value elements, "
                + "got \(q.count), \(k.count) and \(v.count)")
    }
}

/// Inverse frequencies for a rotary embedding, optionally YaRN-scaled.
public struct RotaryFrequencies: Equatable, Sendable {
    /// One per rotated pair, `headDim / 2` in total.
    public let inverse: [Float]
    /// Multiplier on the rotated values (YaRN's attention scaling); 1 without scaling.
    public let magnitude: Float

    public var headDim: Int { inverse.count * 2 }

    public init(headDim: Int, base: Double = 10_000) throws {
        try requireShape(
            headDim > 0 && headDim % 2 == 0 && base > 1, "RoPE needs an even head dimension")
        inverse = Self.unscaled(headDim: headDim, base: base).map { Float($0) }
        magnitude = 1
    }

    /// YaRN: keeps the high frequencies, divides the low ones by `factor`, and blends linearly
    /// between the dimensions that complete `betaFast` and `betaSlow` turns over the original
    /// context.
    public static func yarn(
        headDim: Int, base: Double = 10_000, factor: Double, originalContext: Int,
        betaFast: Double = 32, betaSlow: Double = 1
    ) throws -> RotaryFrequencies {
        try requireShape(
            factor >= 1 && originalContext > 0 && betaFast > betaSlow && betaSlow > 0,
            "YaRN needs factor >= 1, a positive context and betaFast > betaSlow > 0")
        let plain = try RotaryFrequencies(headDim: headDim, base: base)
        if factor == 1 { return plain }

        func dimension(turns: Double) -> Double {
            Double(headDim) * log(Double(originalContext) / (turns * 2 * .pi)) / (2 * log(base))
        }
        let low = max(0, dimension(turns: betaFast).rounded(.down))
        let high = min(Double(headDim - 1), dimension(turns: betaSlow).rounded(.up))
        let width = max(high - low, 0.001)
        let scaled = unscaled(headDim: headDim, base: base).enumerated().map { i, frequency in
            let blend = min(1, max(0, (Double(i) - low) / width))
            return Float(frequency * (1 - blend) + frequency / factor * blend)
        }
        return RotaryFrequencies(inverse: scaled, magnitude: Float(0.1 * log(factor) + 1))
    }

    private init(inverse: [Float], magnitude: Float) {
        self.inverse = inverse
        self.magnitude = magnitude
    }

    private static func unscaled(headDim: Int, base: Double) -> [Double] {
        (0..<headDim / 2).map { pow(base, -Double(2 * $0) / Double(headDim)) }
    }
}

/// An INT8 KV cache with one symmetric scale per head.
public struct QuantizedKV: Equatable, Sendable {
    public var codes: [Int8]
    public var scales: [Float]

    public init(codes: [Int8], scales: [Float]) {
        self.codes = codes
        self.scales = scales
    }
}

/// Deterministic FP32 implementations of every kernel. They define the expected GPU results, so
/// they follow the shaders' arithmetic but not their work distribution.
public enum ReferenceKernels {
    // MARK: Matrix multiplication

    public static func gemv<Block>(_ matrix: QuantizedMatrix<Block>, _ x: [Float16]) throws
        -> [Float]
    {
        try requireShape(
            x.count == matrix.columns, "x has \(x.count) elements, expected \(matrix.columns)")
        let perRow = matrix.blocksPerRow
        let input = x.map { Float($0) }
        var weights = [Float](repeating: 0, count: quantizedBlockLength)
        return (0..<matrix.rows).map { row in
            var sum: Float = 0
            for b in 0..<perRow {
                weights.withUnsafeMutableBufferPointer {
                    matrix.blocks[row * perRow + b].dequantize(into: $0)
                }
                for j in 0..<quantizedBlockLength {
                    sum += weights[j] * input[b * quantizedBlockLength + j]
                }
            }
            return sum
        }
    }

    public static func q4_0_gemv(_ matrix: QuantizedMatrix<BlockQ4_0>, _ x: [Float16]) throws
        -> [Float]
    {
        try gemv(matrix, x)
    }

    public static func q8_0_gemv(_ matrix: QuantizedMatrix<BlockQ8_0>, _ x: [Float16]) throws
        -> [Float]
    {
        try gemv(matrix, x)
    }

    /// `C[m x n] = A[m x k] * B[k x n]`, all row-major.
    public static func gemm(a: [Float16], b: [Float16], m: Int, n: Int, k: Int) throws -> [Float] {
        try requireShape(m > 0 && n > 0 && k > 0, "a GEMM dimension is zero")
        try requireShape(
            a.count == m * k && b.count == k * n,
            "GEMM \(m)x\(k) * \(k)x\(n) got \(a.count) and \(b.count) elements")
        let right = b.map { Float($0) }
        var c = [Float](repeating: 0, count: m * n)
        for i in 0..<m {
            for l in 0..<k {
                let left = Float(a[i * k + l])
                for j in 0..<n {
                    c[i * n + j] += left * right[l * n + j]
                }
            }
        }
        return c
    }

    // MARK: Transformer operations

    /// `x / rms(x) * weight` per row of `weight.count` elements, plus `residual` when given.
    public static func rmsnorm(
        _ x: [Float], weight: [Float], eps: Float = 1e-6, residual: [Float]? = nil
    ) throws -> [Float] {
        let dim = weight.count
        try requireShape(
            dim > 0 && !x.isEmpty && x.count % dim == 0,
            "RMSNorm input of \(x.count) elements is not whole rows of \(dim)")
        try requireShape(
            residual.map { $0.count == x.count } ?? true, "the residual must match the input")
        var out = [Float](repeating: 0, count: x.count)
        for start in stride(from: 0, to: x.count, by: dim) {
            var sum: Float = 0
            for i in start..<start + dim { sum += x[i] * x[i] }
            let scale = 1 / (sum / Float(dim) + eps).squareRoot()
            for i in 0..<dim {
                out[start + i] = x[start + i] * scale * weight[i] + (residual?[start + i] ?? 0)
            }
        }
        return out
    }

    /// Rotates `[heads][sequence][headDim]` in NeoX pairing (`i` with `i + headDim / 2`).
    public static func rope(
        _ x: [Float], heads: Int, frequencies: RotaryFrequencies, positionOffset: Int = 0
    ) throws -> [Float] {
        let dim = frequencies.headDim
        try requireShape(
            heads > 0 && !x.isEmpty && x.count % (heads * dim) == 0 && positionOffset >= 0,
            "RoPE input of \(x.count) elements is not \(heads) heads of whole \(dim)-wide rows")
        let sequence = x.count / (heads * dim)
        let half = dim / 2
        var out = x
        for head in 0..<heads {
            for position in 0..<sequence {
                let row = (head * sequence + position) * dim
                for i in 0..<half {
                    let angle = Float(positionOffset + position) * frequencies.inverse[i]
                    let c = cos(angle) * frequencies.magnitude
                    let s = sin(angle) * frequencies.magnitude
                    out[row + i] = x[row + i] * c - x[row + half + i] * s
                    out[row + half + i] = x[row + i] * s + x[row + half + i] * c
                }
            }
        }
        return out
    }

    /// `silu(gate) * up`, elementwise.
    public static func swiglu(gate: [Float], up: [Float]) throws -> [Float] {
        try requireShape(!gate.isEmpty && gate.count == up.count, "gate and up must match")
        return zip(gate, up).map { g, u in g / (1 + exp(-min(80, max(-80, g)))) * u }
    }

    public static func kvQuantize(_ x: [Float], heads: Int) throws -> QuantizedKV {
        try requireShape(
            heads > 0 && !x.isEmpty && x.count % heads == 0,
            "\(x.count) KV elements do not split into \(heads) heads")
        let perHead = x.count / heads
        var codes = [Int8](repeating: 0, count: x.count)
        var scales = [Float](repeating: 0, count: heads)
        for head in 0..<heads {
            let range = head * perHead..<(head + 1) * perHead
            let peak = x[range].reduce(0) { max($0, abs($1)) }
            // Below this the reciprocal would overflow: the head is stored as zeros.
            if peak < 1e-30 { continue }
            let inverse = 127 / peak
            scales[head] = peak / 127
            for i in range {
                codes[i] = Int8(min(127, max(-127, (x[i] * inverse).rounded(.toNearestOrEven))))
            }
        }
        return QuantizedKV(codes: codes, scales: scales)
    }

    public static func kvDequantize(_ kv: QuantizedKV) throws -> [Float] {
        try requireShape(
            !kv.scales.isEmpty && !kv.codes.isEmpty && kv.codes.count % kv.scales.count == 0,
            "\(kv.codes.count) codes do not split into \(kv.scales.count) heads")
        let perHead = kv.codes.count / kv.scales.count
        return kv.codes.enumerated().map { Float($1) * kv.scales[$0 / perHead] }
    }

    // MARK: Attention

    /// Online-softmax attention, streaming keys in tiles of `keyTile` like the GPU kernel. The
    /// result does not depend on `keyTile` beyond rounding.
    public static func flashAttention(
        q: [Float], k: [Float], v: [Float], shape: AttentionShape, keyTile: Int = 16
    ) throws -> [Float] {
        try shape.validate(q: q, k: k, v: v)
        try requireShape(keyTile > 0, "the key tile must be positive")
        let dim = shape.headDim
        let group = shape.heads / shape.kvHeads
        var out = [Float](repeating: 0, count: shape.queryCount)
        var weights = [Float](repeating: 0, count: keyTile)
        for head in 0..<shape.heads {
            let kvBase = head / group * shape.kvLength * dim
            for query in 0..<shape.queryLength {
                let row = (head * shape.queryLength + query) * dim
                let visible = shape.visibleKeys(query: query)
                var runningMax = -Float.greatestFiniteMagnitude
                var runningSum: Float = 0
                for key0 in stride(from: 0, to: visible, by: keyTile) {
                    let keys = min(keyTile, visible - key0)
                    var tileMax = -Float.greatestFiniteMagnitude
                    for j in 0..<keys {
                        let key = kvBase + (key0 + j) * dim
                        var score: Float = 0
                        for d in 0..<dim { score += q[row + d] * k[key + d] }
                        weights[j] = score * shape.scale
                        tileMax = max(tileMax, weights[j])
                    }
                    let newMax = max(runningMax, tileMax)
                    let rescale = key0 == 0 ? 0 : exp(runningMax - newMax)
                    runningSum *= rescale
                    for d in 0..<dim { out[row + d] *= rescale }
                    for j in 0..<keys {
                        let weight = exp(weights[j] - newMax)
                        runningSum += weight
                        let value = kvBase + (key0 + j) * dim
                        for d in 0..<dim { out[row + d] += weight * v[value + d] }
                    }
                    runningMax = newMax
                }
                for d in 0..<dim { out[row + d] /= runningSum }
            }
        }
        return out
    }

    /// Textbook attention in FP64 that materializes each query's full score row. It shares no
    /// arithmetic with `flashAttention` and serves as its independent check.
    public static func naiveAttention(
        q: [Float], k: [Float], v: [Float], shape: AttentionShape
    ) throws -> [Float] {
        try shape.validate(q: q, k: k, v: v)
        let dim = shape.headDim
        let group = shape.heads / shape.kvHeads
        var out = [Float](repeating: 0, count: shape.queryCount)
        for head in 0..<shape.heads {
            let kvBase = head / group * shape.kvLength * dim
            for query in 0..<shape.queryLength {
                let row = (head * shape.queryLength + query) * dim
                let scores = (0..<shape.visibleKeys(query: query)).map { key -> Double in
                    var score = 0.0
                    for d in 0..<dim {
                        score += Double(q[row + d]) * Double(k[kvBase + key * dim + d])
                    }
                    return score / Double(dim).squareRoot()
                }
                let peak = scores.max()!
                let weights = scores.map { exp($0 - peak) }
                let total = weights.reduce(0, +)
                for d in 0..<dim {
                    var sum = 0.0
                    for (key, weight) in weights.enumerated() {
                        sum += weight * Double(v[kvBase + key * dim + d])
                    }
                    out[row + d] = Float(sum / total)
                }
            }
        }
        return out
    }
}
