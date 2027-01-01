import Foundation

#if canImport(Metal)
import Metal
#endif

/// Layer shapes of a model class, used to size the benchmark.
public struct ModelPreset: Codable, Hashable, Sendable, Identifiable {
    public let id: String
    public let title: String
    public let hidden: Int
    /// MLP width; for a mixture of experts, the width of one expert.
    public let feedForward: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int

    /// Mistral 7B class.
    public static let dense7B = ModelPreset(
        id: "7b", title: "7B dense", hidden: 4096, feedForward: 14336, heads: 32, kvHeads: 8,
        headDim: 128)
    /// Qwen3 14B class.
    public static let dense14B = ModelPreset(
        id: "14b", title: "14B dense", hidden: 5120, feedForward: 17408, heads: 40, kvHeads: 8,
        headDim: 128)
    /// Qwen3.5 35B-A3B class: 512-wide experts and 256-wide heads.
    public static let moe35B = ModelPreset(
        id: "35b-moe", title: "35B-A3B MoE expert", hidden: 2048, feedForward: 512, heads: 16,
        kvHeads: 2, headDim: 256)

    public static let all = [dense7B, dense14B, moe35B]
}

public struct BenchmarkOptions: Codable, Equatable, Sendable {
    public var warmups: Int
    public var trials: Int
    /// KV lengths for the attention cases.
    public var contexts: [Int]

    public init(warmups: Int = 3, trials: Int = 20, contexts: [Int] = [4096, 8192, 16384, 32768]) {
        self.warmups = warmups
        self.trials = trials
        self.contexts = contexts
    }
}

/// Timing of one kernel on one shape.
public struct BenchmarkResult: Codable, Equatable, Sendable, Identifiable {
    public let kernel: String
    public let format: String
    public let shape: String
    public let p50Microseconds: Double
    public let p95Microseconds: Double
    /// Bytes read and written over the median GPU time, in 1e9 bytes per second.
    public let gigabytesPerSecond: Double
    /// Multiplies plus adds over the median GPU time, in 1e12 per second.
    public let teraflops: Double

    public var id: String { "\(kernel) \(shape)" }

    /// - Parameter seconds: GPU time of each trial; must not be empty.
    public init(
        kernel: String, format: String, shape: String, bytes: Int, flops: Int, seconds: [Double]
    ) {
        self.kernel = kernel
        self.format = format
        self.shape = shape
        let median = Self.percentile(50, of: seconds)
        p50Microseconds = median * 1e6
        p95Microseconds = Self.percentile(95, of: seconds) * 1e6
        gigabytesPerSecond = median > 0 ? Double(bytes) / median / 1e9 : 0
        teraflops = median > 0 ? Double(flops) / median / 1e12 : 0
    }

    /// Percentile with linear interpolation between the closest ranks.
    public static func percentile(_ percent: Double, of samples: [Double]) -> Double {
        precondition(!samples.isEmpty && (0...100).contains(percent))
        let sorted = samples.sorted()
        let rank = percent / 100 * Double(sorted.count - 1)
        let lower = Int(rank)
        let upper = min(lower + 1, sorted.count - 1)
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (rank - Double(lower))
    }
}

public struct BenchmarkReport: Codable, Equatable, Sendable {
    public let device: DeviceInfo
    public let preset: ModelPreset
    public let options: BenchmarkOptions
    public let results: [BenchmarkResult]

    public init(
        device: DeviceInfo, preset: ModelPreset, options: BenchmarkOptions,
        results: [BenchmarkResult]
    ) {
        self.device = device
        self.preset = preset
        self.options = options
        self.results = results
    }

    public func json() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try encoder.encode(self), as: UTF8.self)
    }

    public func markdown() -> String {
        func number(_ value: Double, _ digits: Int) -> String {
            String(format: "%.\(digits)f", value)
        }
        let memory = number(Double(device.physicalMemoryBytes) / 1_073_741_824, 0)
        var lines = [
            "## MetalForge benchmark: \(preset.title)",
            "",
            "\(device.name) (\(device.gpuFamily)), \(memory) GiB memory, \(device.operatingSystem). "
                + "\(options.trials) interleaved trials after \(options.warmups) warmups, GPU time.",
            "",
            "| Kernel | Format | Shape | p50 µs | p95 µs | GB/s | TFLOP/s |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        lines += results.map {
            "| `\($0.kernel)` | \($0.format) | \($0.shape) | \(number($0.p50Microseconds, 1)) "
                + "| \(number($0.p95Microseconds, 1)) | \(number($0.gigabytesPerSecond, 1)) "
                + "| \(number($0.teraflops, 3)) |"
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

#if canImport(Metal)
public enum BenchmarkSuite {
    private struct Case {
        let run: KernelRun
        let format: String
        let shape: String
    }

    /// Queries per attention call: one prefill chunk at the end of the context.
    private static let attentionQueries = 64
    private static let gemmTokens = 32

    /// - Parameter onRound: receives the results so far after every timed round.
    public static func run(
        _ preset: ModelPreset, on executor: MetalExecutor, options: BenchmarkOptions = .init(),
        onRound: ([BenchmarkResult]) -> Void = { _ in }
    ) throws -> BenchmarkReport {
        try requireShape(
            options.warmups >= 0 && options.trials > 0, "the benchmark needs at least one trial")
        try requireShape(
            options.contexts.allSatisfy { $0 >= attentionQueries },
            "attention contexts must hold at least \(attentionQueries) tokens")
        let cases = try makeCases(preset, executor, options)

        for _ in 0..<options.warmups {
            for test in cases { try executor.execute(test.run) }
        }
        // Interleaved, with the starting case rotated each round, so clock and thermal drift
        // spreads over every case instead of favouring the first.
        var seconds = [[Double]](repeating: [], count: cases.count)
        var results: [BenchmarkResult] = []
        for trial in 0..<options.trials {
            for offset in cases.indices {
                let index = (trial + offset) % cases.count
                seconds[index].append(try executor.execute(cases[index].run))
            }
            results = zip(cases, seconds).map { test, samples in
                BenchmarkResult(
                    kernel: test.run.kernel, format: test.format, shape: test.shape,
                    bytes: test.run.bytes, flops: test.run.flops, seconds: samples)
            }
            onRound(results)
        }
        return BenchmarkReport(
            device: executor.info, preset: preset, options: options, results: results)
    }

    private static func makeCases(
        _ preset: ModelPreset, _ executor: MetalExecutor, _ options: BenchmarkOptions
    ) throws -> [Case] {
        var random = SeededGenerator(seed: 35)
        var cases: [Case] = []

        // The MLP up projection: hidden -> feedForward. Timing does not depend on the values, so
        // a few random rows are repeated instead of quantizing the whole matrix.
        let rows = preset.feedForward
        let columns = preset.hidden
        let uniqueRows = 32
        let sample = random.uniform(uniqueRows * columns)
        let input = try executor.buffer(random.uniform(columns).map { Float16($0) })
        let shape = "\(columns) → \(rows)"

        func repeated<T>(_ values: [T]) throws -> MTLBuffer {
            let perRow = values.count / uniqueRows
            return try executor.buffer(Array((0..<rows).lazy.flatMap { row -> ArraySlice<T> in
                let start = row % uniqueRows * perRow
                return values[start..<start + perRow]
            }))
        }
        func gemv(_ kernel: String, _ weights: MTLBuffer, _ format: String) throws {
            cases.append(Case(
                run: try executor.gemv(
                    kernel, weights: weights, x: input, rows: rows, columns: columns),
                format: format, shape: shape))
        }

        let q4 = try QuantizedMatrix<BlockQ4_0>(
            quantizing: sample, rows: uniqueRows, columns: columns)
        try gemv("q4_0_gemv_f16", repeated(q4.blocks), "Q4_0")
        let q8 = try QuantizedMatrix<BlockQ8_0>(
            quantizing: sample, rows: uniqueRows, columns: columns)
        try gemv("q8_0_gemv_f16", repeated(q8.blocks), "Q8_0")
        let half = try repeated(sample.map { Float16($0) })
        try gemv("fp16_gemv_f16", half, "FP16")

        let tokens = try executor.buffer(random.uniform(gemmTokens * columns).map { Float16($0) })
        cases.append(Case(
            run: try executor.gemm(a: tokens, b: half, m: gemmTokens, n: rows, k: columns),
            format: "FP16", shape: "\(gemmTokens) tokens, \(shape)"))

        if let longest = options.contexts.max() {
            // Every context reads a prefix of the same key and value buffers.
            let kvCount = preset.kvHeads * longest * preset.headDim
            let pattern = random.uniform(4096)
            let values = try executor.buffer((0..<kvCount).map { pattern[$0 % pattern.count] })
            let keys = try executor.buffer((0..<kvCount).map { pattern[$0 % pattern.count] })
            let queries = try executor.buffer(
                random.uniform(preset.heads * attentionQueries * preset.headDim))
            for context in options.contexts {
                let attention = AttentionShape(
                    heads: preset.heads, kvHeads: preset.kvHeads, queryLength: attentionQueries,
                    kvLength: context, headDim: preset.headDim,
                    queryOffset: context - attentionQueries)
                cases.append(Case(
                    run: try executor.flashAttention(
                        q: queries, k: keys, v: values, shape: attention),
                    format: "FP32",
                    shape: "\(attentionQueries) queries × \(context) keys, "
                        + "\(preset.heads):\(preset.kvHeads) heads"))
            }
        }
        return cases
    }
}
#endif
