import Foundation
import MetalForgeShaders

#if canImport(Metal)
import Metal

// Host-side mirrors of the parameter structs in the shaders; field order and types must match.
struct GemvParams { var rows: UInt32, blocksPerRow: UInt32 }
struct GemmParams { var m: UInt32, n: UInt32, k: UInt32 }
struct NormParams { var rows: UInt32, dim: UInt32, eps: Float }
struct RopeParams {
    var heads: UInt32, sequence: UInt32, headDim: UInt32, positionOffset: UInt32, magnitude: Float
}
struct KVQuantParams { var heads: UInt32, elementsPerHead: UInt32 }
struct AttentionParams {
    var heads: UInt32, kvHeads: UInt32, queryLength: UInt32, kvLength: UInt32, headDim: UInt32
    var queryOffset: UInt32, causal: UInt32, keyTile: UInt32, scale: Float
}

/// One encoded kernel call: pipeline, buffers, parameters, grid and the work it represents.
public struct KernelRun {
    enum Grid {
        case threads(MTLSize)
        case threadgroups(MTLSize)
    }

    public let kernel: String
    public let output: MTLBuffer
    /// Bytes the kernel reads from and writes to unified memory, and its multiplies plus adds.
    public let bytes: Int
    public let flops: Int

    let pipeline: MTLComputePipelineState
    let buffers: [MTLBuffer]
    /// Inline constant data, bound after the buffer at `parameterIndex - 1`.
    let parameters: [UInt8]
    let parameterIndex: Int
    let threadgroupMemory: [Int]
    let grid: Grid
    let threadsPerThreadgroup: MTLSize
}

/// Loads the shaders, owns the command queue and runs kernels on unified-memory buffers.
public final class MetalExecutor {
    public let device: MTLDevice
    public let info: DeviceInfo
    /// Where the kernels came from: a metallib, the app's default library, or the sources.
    public let libraryOrigin: String

    private let queue: MTLCommandQueue
    private let libraries: [MTLLibrary]
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let pipelineLock = NSLock()

    private static let gemvRowsPerGroup = 4
    private static let gemmTile = 32
    private static let gemmThreads = 128
    private static let queryTile = 8
    private static let maxKeyTile = 16

    /// Uses `metallib` when given, else the main bundle's default library when it contains the
    /// kernels (app builds), else compiles the bundled sources.
    /// - Throws: `MetalForgeError.noDevice` where no GPU is exposed, such as some CI machines.
    public init(metallib: URL? = nil) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw MetalForgeError.noDevice }
        guard let queue = device.makeCommandQueue() else {
            throw MetalForgeError.metal("could not create a command queue")
        }
        self.device = device
        self.queue = queue
        info = DeviceInfo(device: device)

        let names = ShaderSource.allCases.flatMap(\.kernelNames)
        if let metallib {
            let library = try device.makeLibrary(URL: metallib)
            let missing = Set(names).subtracting(library.functionNames)
            guard missing.isEmpty else {
                throw MetalForgeError.metal(
                    "\(metallib.lastPathComponent) lacks \(missing.sorted().joined(separator: ", "))")
            }
            libraries = [library]
            libraryOrigin = metallib.lastPathComponent
        } else if let library = device.makeDefaultLibrary(),
            Set(names).isSubset(of: library.functionNames)
        {
            libraries = [library]
            libraryOrigin = "default.metallib"
        } else {
            let options = MTLCompileOptions()
            options.languageVersion = .version3_0
            libraries = try ShaderSource.allCases.map {
                try device.makeLibrary(source: $0.load(), options: options)
            }
            libraryOrigin = "runtime-compiled source"
        }
    }

    // MARK: Running

    /// Runs the kernel once and returns its GPU time in seconds.
    @discardableResult
    public func execute(_ run: KernelRun) throws -> Double {
        guard let commands = queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder()
        else {
            throw MetalForgeError.metal("could not create a command encoder")
        }
        encoder.label = run.kernel
        encoder.setComputePipelineState(run.pipeline)
        for (index, buffer) in run.buffers.enumerated() {
            let slot = !run.parameters.isEmpty && index >= run.parameterIndex ? index + 1 : index
            encoder.setBuffer(buffer, offset: 0, index: slot)
        }
        if !run.parameters.isEmpty {
            encoder.setBytes(
                run.parameters, length: run.parameters.count, index: run.parameterIndex)
        }
        for (index, length) in run.threadgroupMemory.enumerated() {
            encoder.setThreadgroupMemoryLength(length, index: index)
        }
        switch run.grid {
        case .threads(let size):
            encoder.dispatchThreads(size, threadsPerThreadgroup: run.threadsPerThreadgroup)
        case .threadgroups(let size):
            encoder.dispatchThreadgroups(size, threadsPerThreadgroup: run.threadsPerThreadgroup)
        }
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if commands.status != .completed {
            let reason = commands.error?.localizedDescription ?? "status \(commands.status.rawValue)"
            throw MetalForgeError.metal("\(run.kernel) failed: \(reason)")
        }
        return commands.gpuEndTime - commands.gpuStartTime
    }

    /// Runs the kernel and copies out its FP32 result.
    public func floats(_ run: KernelRun) throws -> [Float] {
        try execute(run)
        return read(run.output)
    }

    public func read<T>(_ buffer: MTLBuffer) -> [T] {
        let count = buffer.length / MemoryLayout<T>.stride
        return Array(UnsafeBufferPointer(
            start: buffer.contents().bindMemory(to: T.self, capacity: count), count: count))
    }

    public func buffer<T>(_ values: [T]) throws -> MTLBuffer {
        let buffer = values.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap {
                device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
            }
        }
        guard let buffer else {
            throw MetalForgeError.metal("could not allocate a buffer of \(values.count) elements")
        }
        return buffer
    }

    public func buffer(length: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw MetalForgeError.metal("could not allocate \(length) bytes")
        }
        return buffer
    }

    // MARK: GEMV and GEMM

    public func gemv(_ matrix: QuantizedMatrix<BlockQ4_0>, _ x: [Float16]) throws -> KernelRun {
        try requireShape(x.count == matrix.columns, "x must have \(matrix.columns) elements")
        return try gemv(
            "q4_0_gemv_f16", weights: buffer(matrix.blocks), x: buffer(x), rows: matrix.rows,
            columns: matrix.columns)
    }

    public func gemv(_ matrix: QuantizedMatrix<BlockQ8_0>, _ x: [Float16]) throws -> KernelRun {
        try requireShape(x.count == matrix.columns, "x must have \(matrix.columns) elements")
        return try gemv(
            "q8_0_gemv_f16", weights: buffer(matrix.blocks), x: buffer(x), rows: matrix.rows,
            columns: matrix.columns)
    }

    /// Unquantized GEMV baseline over row-major FP16 weights.
    public func gemv(weights: [Float16], rows: Int, _ x: [Float16]) throws -> KernelRun {
        try requireShape(weights.count == rows * x.count, "weights must be \(rows)x\(x.count)")
        return try gemv(
            "fp16_gemv_f16", weights: buffer(weights), x: buffer(x), rows: rows, columns: x.count)
    }

    func gemv(_ kernel: String, weights: MTLBuffer, x: MTLBuffer, rows: Int, columns: Int) throws
        -> KernelRun
    {
        try requireShape(
            rows > 0 && columns > 0 && columns % quantizedBlockLength == 0,
            "GEMV needs rows and a column count divisible by 32")
        let pipeline = try pipeline(kernel)
        let y = try buffer(length: rows * MemoryLayout<Float>.stride)
        let groups = (rows + Self.gemvRowsPerGroup - 1) / Self.gemvRowsPerGroup
        return KernelRun(
            kernel: kernel, output: y, bytes: weights.length + x.length + y.length,
            flops: 2 * rows * columns, pipeline: pipeline, buffers: [weights, x, y],
            parameters: bytes(GemvParams(
                rows: UInt32(rows), blocksPerRow: UInt32(columns / quantizedBlockLength))),
            parameterIndex: 3, threadgroupMemory: [], grid: .threadgroups(line(groups)),
            threadsPerThreadgroup: line(pipeline.threadExecutionWidth))
    }

    /// `C[m x n] = A[m x k] * B[k x n]`, all row-major.
    public func gemm(a: [Float16], b: [Float16], m: Int, n: Int, k: Int) throws -> KernelRun {
        try requireShape(
            a.count == m * k && b.count == k * n, "GEMM operands must be \(m)x\(k) and \(k)x\(n)")
        return try gemm(a: buffer(a), b: buffer(b), m: m, n: n, k: k)
    }

    func gemm(a: MTLBuffer, b: MTLBuffer, m: Int, n: Int, k: Int) throws -> KernelRun {
        try requireShape(m > 0 && n > 0 && k > 0, "a GEMM dimension is zero")
        let kernel = "fp16_gemm_simdgroup"
        let pipeline = try pipeline(kernel)
        guard pipeline.threadExecutionWidth == 32,
            pipeline.maxTotalThreadsPerThreadgroup >= Self.gemmThreads
        else {
            throw MetalForgeError.unsupportedDevice(
                "\(kernel) needs 32-wide simdgroups and 128 threads per threadgroup")
        }
        let c = try buffer(length: m * n * MemoryLayout<Float>.stride)
        let tile = Self.gemmTile
        return KernelRun(
            kernel: kernel, output: c, bytes: a.length + b.length + c.length, flops: 2 * m * n * k,
            pipeline: pipeline, buffers: [a, b, c],
            parameters: bytes(GemmParams(m: UInt32(m), n: UInt32(n), k: UInt32(k))),
            parameterIndex: 3, threadgroupMemory: [],
            grid: .threadgroups(MTLSize(
                width: (n + tile - 1) / tile, height: (m + tile - 1) / tile, depth: 1)),
            threadsPerThreadgroup: line(Self.gemmThreads))
    }

    // MARK: Transformer operations

    public func rmsnorm(
        _ x: [Float], weight: [Float], eps: Float = 1e-6, residual: [Float]? = nil
    ) throws -> KernelRun {
        let dim = weight.count
        try requireShape(
            dim > 0 && !x.isEmpty && x.count % dim == 0
                && residual.map { $0.count == x.count } ?? true,
            "RMSNorm needs whole rows of \(dim) and a residual like the input")
        let kernel = residual == nil ? "rmsnorm_f32" : "rmsnorm_residual_add"
        let pipeline = try pipeline(kernel)
        let input = try buffer(x)
        let weights = try buffer(weight)
        let out = try buffer(length: input.length)
        var buffers = [input, weights, out]
        if let residual { buffers.append(try buffer(residual)) }
        let rows = x.count / dim
        return KernelRun(
            kernel: kernel, output: out,
            bytes: buffers.reduce(0) { $0 + $1.length },
            flops: x.count * (residual == nil ? 4 : 5), pipeline: pipeline, buffers: buffers,
            parameters: bytes(NormParams(rows: UInt32(rows), dim: UInt32(dim), eps: eps)),
            parameterIndex: 3, threadgroupMemory: [], grid: .threadgroups(line(rows)),
            threadsPerThreadgroup: reductionGroup(pipeline))
    }

    /// Rotates in place: running the same `KernelRun` again rotates its output again.
    public func rope(
        _ x: [Float], heads: Int, frequencies: RotaryFrequencies, positionOffset: Int = 0
    ) throws -> KernelRun {
        let dim = frequencies.headDim
        try requireShape(
            heads > 0 && !x.isEmpty && x.count % (heads * dim) == 0 && positionOffset >= 0,
            "RoPE needs \(heads) heads of whole \(dim)-wide rows")
        let pipeline = try pipeline("rope_neox_f32")
        let values = try buffer(x)
        let inverse = try buffer(frequencies.inverse)
        let sequence = x.count / (heads * dim)
        return KernelRun(
            kernel: "rope_neox_f32", output: values, bytes: 2 * values.length + inverse.length,
            flops: x.count * 3, pipeline: pipeline, buffers: [values, inverse],
            parameters: bytes(RopeParams(
                heads: UInt32(heads), sequence: UInt32(sequence), headDim: UInt32(dim),
                positionOffset: UInt32(positionOffset), magnitude: frequencies.magnitude)),
            parameterIndex: 2, threadgroupMemory: [],
            grid: .threads(MTLSize(width: dim / 2, height: sequence, depth: heads)),
            threadsPerThreadgroup: line(pipeline.threadExecutionWidth))
    }

    public func swiglu(gate: [Float], up: [Float]) throws -> KernelRun {
        try requireShape(!gate.isEmpty && gate.count == up.count, "gate and up must match")
        let pipeline = try pipeline("swiglu_fused_f32")
        let buffers = try [
            buffer(gate), buffer(up), buffer(length: gate.count * MemoryLayout<Float>.stride),
        ]
        return KernelRun(
            kernel: "swiglu_fused_f32", output: buffers[2],
            bytes: buffers.reduce(0) { $0 + $1.length }, flops: gate.count * 4,
            pipeline: pipeline, buffers: buffers, parameters: [], parameterIndex: 3,
            threadgroupMemory: [], grid: .threads(line(gate.count)),
            threadsPerThreadgroup: line(pipeline.maxTotalThreadsPerThreadgroup))
    }

    public func kvQuantize(_ x: [Float], heads: Int) throws -> QuantizedKV {
        try requireShape(
            heads > 0 && !x.isEmpty && x.count % heads == 0, "KV elements must split into heads")
        let pipeline = try pipeline("kv_cache_quant_int8")
        let input = try buffer(x)
        let codes = try buffer(length: x.count)
        let scales = try buffer(length: heads * MemoryLayout<Float>.stride)
        try execute(KernelRun(
            kernel: "kv_cache_quant_int8", output: codes,
            bytes: 2 * input.length + codes.length + scales.length, flops: x.count,
            pipeline: pipeline, buffers: [input, codes, scales],
            parameters: bytes(KVQuantParams(
                heads: UInt32(heads), elementsPerHead: UInt32(x.count / heads))),
            parameterIndex: 3, threadgroupMemory: [], grid: .threadgroups(line(heads)),
            threadsPerThreadgroup: reductionGroup(pipeline)))
        return QuantizedKV(codes: read(codes), scales: read(scales))
    }

    public func kvDequantize(_ kv: QuantizedKV) throws -> KernelRun {
        let heads = kv.scales.count
        try requireShape(
            heads > 0 && !kv.codes.isEmpty && kv.codes.count % heads == 0,
            "KV codes must split into heads")
        let pipeline = try pipeline("kv_cache_dequant_int8")
        let buffers = try [
            buffer(kv.codes), buffer(kv.scales),
            buffer(length: kv.codes.count * MemoryLayout<Float>.stride),
        ]
        let perHead = kv.codes.count / heads
        return KernelRun(
            kernel: "kv_cache_dequant_int8", output: buffers[2],
            bytes: buffers.reduce(0) { $0 + $1.length }, flops: kv.codes.count,
            pipeline: pipeline, buffers: buffers,
            parameters: bytes(KVQuantParams(
                heads: UInt32(heads), elementsPerHead: UInt32(perHead))),
            parameterIndex: 3, threadgroupMemory: [],
            grid: .threads(MTLSize(width: perHead, height: heads, depth: 1)),
            threadsPerThreadgroup: line(pipeline.threadExecutionWidth))
    }

    // MARK: Attention

    public func flashAttention(q: [Float], k: [Float], v: [Float], shape: AttentionShape) throws
        -> KernelRun
    {
        try shape.validate(q: q, k: k, v: v)
        return try flashAttention(q: buffer(q), k: buffer(k), v: buffer(v), shape: shape)
    }

    /// The buffers may be larger than `shape` needs.
    func flashAttention(q: MTLBuffer, k: MTLBuffer, v: MTLBuffer, shape: AttentionShape) throws
        -> KernelRun
    {
        try shape.validate()
        let kernel = "flash_attn_tiled_f32"
        let pipeline = try pipeline(kernel)
        let threads = Self.queryTile * pipeline.threadExecutionWidth
        guard pipeline.maxTotalThreadsPerThreadgroup >= threads else {
            throw MetalForgeError.unsupportedDevice("\(kernel) needs \(threads) threads per group")
        }

        // Query and output tiles are fixed; keys and values take what is left.
        let rowBytes = shape.headDim * MemoryLayout<Float>.stride
        let free = device.maxThreadgroupMemoryLength - pipeline.staticThreadgroupMemoryLength
            - 2 * Self.queryTile * rowBytes
        let keyTile = min(Self.maxKeyTile, free / (2 * rowBytes))
        guard keyTile > 0 else {
            throw MetalForgeError.unsupportedDevice(
                "a head dimension of \(shape.headDim) does not fit threadgroup memory")
        }
        // Metal requires threadgroup memory lengths in multiples of 16 bytes.
        func aligned(_ rows: Int) -> Int { (rows * rowBytes + 15) / 16 * 16 }

        let queryTiles = (shape.queryLength + Self.queryTile - 1) / Self.queryTile
        var tileKeys = 0
        for tile in 0..<queryTiles {
            let last = min(shape.queryLength, (tile + 1) * Self.queryTile) - 1
            tileKeys += shape.visibleKeys(query: last)
        }
        let pairs = (0..<shape.queryLength).reduce(0) { $0 + shape.visibleKeys(query: $1) }
        let out = try buffer(length: shape.queryCount * MemoryLayout<Float>.stride)
        return KernelRun(
            kernel: kernel, output: out,
            bytes: 2 * out.length + 2 * shape.heads * tileKeys * rowBytes,
            flops: 4 * shape.heads * pairs * shape.headDim, pipeline: pipeline,
            buffers: [q, k, v, out],
            parameters: bytes(AttentionParams(
                heads: UInt32(shape.heads), kvHeads: UInt32(shape.kvHeads),
                queryLength: UInt32(shape.queryLength), kvLength: UInt32(shape.kvLength),
                headDim: UInt32(shape.headDim), queryOffset: UInt32(shape.queryOffset),
                causal: shape.causal ? 1 : 0, keyTile: UInt32(keyTile), scale: shape.scale)),
            parameterIndex: 4,
            threadgroupMemory: [
                aligned(Self.queryTile), aligned(Self.queryTile), aligned(keyTile), aligned(keyTile),
            ],
            grid: .threadgroups(MTLSize(width: queryTiles, height: shape.heads, depth: 1)),
            threadsPerThreadgroup: line(threads))
    }

    // MARK: Support

    /// The compute pipeline for a kernel, compiled on first use.
    public func pipeline(_ kernel: String) throws -> MTLComputePipelineState {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        if let cached = pipelines[kernel] { return cached }
        guard let function = libraries.lazy.compactMap({ $0.makeFunction(name: kernel) }).first
        else {
            throw MetalForgeError.metal("no kernel named \(kernel)")
        }
        let pipeline = try device.makeComputePipelineState(function: function)
        pipelines[kernel] = pipeline
        return pipeline
    }

    /// Up to 256 threads, in whole simdgroups.
    private func reductionGroup(_ pipeline: MTLComputePipelineState) -> MTLSize {
        let width = pipeline.threadExecutionWidth
        return line(min(256, pipeline.maxTotalThreadsPerThreadgroup) / width * width)
    }

    private func line(_ width: Int) -> MTLSize { MTLSize(width: width, height: 1, depth: 1) }

    private func bytes<T>(_ value: T) -> [UInt8] { withUnsafeBytes(of: value) { Array($0) } }
}

extension DeviceInfo {
    init(device: MTLDevice) {
        let families: [(MTLGPUFamily, String)] = [
            (.apple9, "Apple9"), (.apple8, "Apple8"), (.apple7, "Apple7"), (.apple6, "Apple6"),
            (.apple5, "Apple5"),
        ]
        self.init(
            name: device.name,
            gpuFamily: families.first { device.supportsFamily($0.0) }?.1 ?? "unknown",
            hasUnifiedMemory: device.hasUnifiedMemory,
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            recommendedWorkingSetBytes: device.recommendedMaxWorkingSetSize,
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString)
    }
}
#endif

public struct DeviceInfo: Codable, Equatable, Sendable {
    public let name: String
    public let gpuFamily: String
    public let hasUnifiedMemory: Bool
    public let physicalMemoryBytes: UInt64
    public let recommendedWorkingSetBytes: UInt64
    public let operatingSystem: String

    public init(
        name: String, gpuFamily: String, hasUnifiedMemory: Bool, physicalMemoryBytes: UInt64,
        recommendedWorkingSetBytes: UInt64, operatingSystem: String
    ) {
        self.name = name
        self.gpuFamily = gpuFamily
        self.hasUnifiedMemory = hasUnifiedMemory
        self.physicalMemoryBytes = physicalMemoryBytes
        self.recommendedWorkingSetBytes = recommendedWorkingSetBytes
        self.operatingSystem = operatingSystem
    }
}
