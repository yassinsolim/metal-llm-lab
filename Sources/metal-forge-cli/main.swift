import Foundation
import MetalForgeCore

// sysexits.h
let usageError: Int32 = 64
let unavailable: Int32 = 69

let usage = """
    Usage: metal-forge-cli <command> [options]

      verify       Check every kernel: FP32 reference against FP64, and Metal against the reference.
          --require-gpu        Fail instead of skipping the Metal half when there is no GPU.
      bench        Time the kernels on real layer shapes.
          --preset 7b|14b|35b-moe   Default: 7b.
          --trials N           Timed rounds (default 20).
          --max-context N      Skip attention contexts above N keys (default 32768).
          --json               Print JSON instead of Markdown.
      quant-check  Measure Q4_0, Q8_0 and INT8 KV round-trip error. Needs no GPU.

      verify and bench accept --metallib PATH to use a precompiled library.

    """

struct UsageError: Error { let message: String }

/// Parses `--name value` and `--flag` arguments, rejecting anything unknown.
func parse(_ arguments: [String], values: Set<String>, flags: Set<String>) throws -> [String: String] {
    var parsed: [String: String] = [:]
    var rest = arguments[...]
    while let name = rest.popFirst() {
        if flags.contains(name) {
            parsed[name] = ""
        } else if values.contains(name) {
            guard let value = rest.popFirst() else { throw UsageError(message: "\(name) needs a value") }
            parsed[name] = value
        } else {
            throw UsageError(message: "unknown option \(name)")
        }
    }
    return parsed
}

func positive(_ text: String?, _ name: String, default fallback: Int) throws -> Int {
    guard let text else { return fallback }
    guard let value = Int(text), value > 0 else {
        throw UsageError(message: "\(name) needs a positive integer")
    }
    return value
}

func scientific(_ value: Double) -> String { String(format: "%.2e", value) }

func printError(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

func verify(_ options: [String: String]) throws -> Int32 {
    var executor: MetalExecutor?
    do {
        executor = try MetalExecutor(
            metallib: options["--metallib"].map { URL(fileURLWithPath: $0) })
    } catch MetalForgeError.noDevice {
        printError(MetalForgeError.noDevice.localizedDescription)
        if options["--require-gpu"] != nil { return unavailable }
    }
    if let executor {
        print("\(executor.info.name) (\(executor.info.gpuFamily)), \(executor.libraryOrigin)")
    }

    let results = try ParitySuite.run(on: executor) { result in
        print("\(result.passed ? "PASS" : "FAIL")  \(result.name)  tolerance \(scientific(result.tolerance))")
        print("      CPU vs FP64   " + describe(result.reference))
        print("      Metal vs CPU  "
            + (result.gpu.map(describe) ?? result.gpuFailure ?? "skipped, no GPU"))
    }
    let failed = results.filter { !$0.passed }.count
    print("\n\(results.count - failed) of \(results.count) checks passed"
        + (executor == nil ? " (CPU only; no Metal kernel was run)" : " on CPU and Metal"))
    return failed == 0 ? 0 : 1
}

func describe(_ metrics: ParityMetrics) -> String {
    "max \(scientific(metrics.maxAbsoluteError))  rel \(scientific(metrics.meanRelativeError))  "
        + String(format: "cos %.9f", metrics.cosineSimilarity)
        + "  kld \(scientific(metrics.klDivergence))"
}

func bench(_ options: [String: String]) throws -> Int32 {
    let id = options["--preset"] ?? ModelPreset.dense7B.id
    guard let preset = ModelPreset.all.first(where: { $0.id == id }) else {
        throw UsageError(message: "unknown preset \(id)")
    }
    var configuration = BenchmarkOptions()
    configuration.trials = try positive(
        options["--trials"], "--trials", default: configuration.trials)
    let maxContext = try positive(options["--max-context"], "--max-context", default: 32768)
    configuration.contexts.removeAll { $0 > maxContext }

    let executor = try MetalExecutor(
        metallib: options["--metallib"].map { URL(fileURLWithPath: $0) })
    let report = try BenchmarkSuite.run(preset, on: executor, options: configuration)
    print(options["--json"] != nil ? try report.json() : report.markdown())
    return 0
}

func quantCheck() throws -> Int32 {
    let rows = 64
    let columns = 4096
    var random = SeededGenerator(seed: 4)
    let weights = random.uniform(rows * columns)
    var ok = true

    func report(
        _ name: String, _ bitsPerWeight: Double, _ error: QuantizationError, minimumSNR: Double
    ) {
        let passed = (error.snrDecibels ?? .infinity) >= minimumSNR
        ok = ok && passed
        print("\(passed ? "PASS" : "FAIL")  \(name)  " + String(
            format: "%.2f bits/weight  RMSE %.2e  max %.2e  SNR %.1f dB (minimum %.0f)",
            bitsPerWeight, error.rmse, error.maxAbsoluteError,
            error.snrDecibels ?? .infinity, minimumSNR))
    }

    func check<Block: QuantizedBlock>(_: Block.Type, minimumSNR: Double) throws {
        let matrix = try QuantizedMatrix<Block>(quantizing: weights, rows: rows, columns: columns)
        report(
            Block.formatName, Double(matrix.byteCount * 8) / Double(weights.count),
            QuantizationError(original: weights, reconstructed: matrix.dequantized()),
            minimumSNR: minimumSNR)
    }

    print("Uniform weights in [-1, 1], \(rows)x\(columns)")
    try check(BlockQ4_0.self, minimumSNR: 22)
    try check(BlockQ8_0.self, minimumSNR: 46)
    let kv = try ReferenceKernels.kvQuantize(weights, heads: 8)
    report(
        "KV INT8", 8,
        QuantizationError(original: weights, reconstructed: try ReferenceKernels.kvDequantize(kv)),
        minimumSNR: 46)
    return ok ? 0 : 1
}

func main() -> Int32 {
    let arguments = CommandLine.arguments.dropFirst()
    let rest = Array(arguments.dropFirst())
    do {
        switch arguments.first {
        case "verify":
            return try verify(parse(rest, values: ["--metallib"], flags: ["--require-gpu"]))
        case "bench":
            return try bench(parse(
                rest, values: ["--preset", "--trials", "--max-context", "--metallib"],
                flags: ["--json"]))
        case "quant-check":
            _ = try parse(rest, values: [], flags: [])
            return try quantCheck()
        case "help", "--help", "-h":
            print(usage)
            return 0
        default:
            printError(usage)
            return usageError
        }
    } catch let error as UsageError {
        printError("\(error.message)\n\n\(usage)")
        return usageError
    } catch MetalForgeError.noDevice {
        printError(MetalForgeError.noDevice.localizedDescription)
        return unavailable
    } catch {
        printError(error.localizedDescription)
        return 1
    }
}

exit(main())
