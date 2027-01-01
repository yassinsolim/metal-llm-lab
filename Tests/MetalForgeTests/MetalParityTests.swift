import Metal
import MetalForgeShaders
import XCTest

@testable import MetalForgeCore

/// Live GPU checks. They skip where no Metal device exists; the CPU half always runs.
final class MetalParityTests: XCTestCase {
    private func executor() throws -> MetalExecutor {
        do {
            return try MetalExecutor()
        } catch MetalForgeError.noDevice {
            throw XCTSkip("no Metal device")
        }
    }

    func testReferencesMatchFP64WithoutAGPU() throws {
        for result in try ParitySuite.run(on: nil) {
            XCTAssertTrue(result.passed, "\(result.name): \(result.reference)")
            XCTAssertNil(result.gpu)
        }
    }

    func testEveryShaderSourceDeclaresItsKernels() throws {
        for source in ShaderSource.allCases {
            let text = try source.load()
            let declared = text.components(separatedBy: "kernel void ").dropFirst()
                .map { String($0.prefix { $0 != "(" }) }
            XCTAssertEqual(declared, source.kernelNames, source.rawValue)
        }
    }

    func testEveryKernelMatchesItsReferenceOnTheGPU() throws {
        let executor = try executor()
        for result in try ParitySuite.run(on: executor) {
            XCTAssertTrue(result.passed, "\(result.name): \(String(describing: result.gpu))")
        }
    }

    func testEveryKernelBuildsAPipeline() throws {
        let executor = try executor()
        for name in ShaderSource.allCases.flatMap(\.kernelNames) {
            XCTAssertNoThrow(try executor.pipeline(name), name)
        }
    }

    func testGEMVRowTailsOnTheGPU() throws {
        let executor = try executor()
        var random = SeededGenerator(seed: 11)
        for rows in 1...5 {
            let matrix = try QuantizedMatrix<BlockQ4_0>(
                quantizing: random.uniform(rows * 32), rows: rows, columns: 32)
            let x = random.uniform(32).map { Float16($0) }
            let metrics = ParityMetrics(
                expected: try ReferenceKernels.gemv(matrix, x),
                actual: try executor.floats(executor.gemv(matrix, x)))
            XCTAssertLessThan(metrics.maxAbsoluteError, 1e-5, "\(rows) rows")
        }
    }

    func testGEMMTileBoundariesOnTheGPU() throws {
        let executor = try executor()
        var random = SeededGenerator(seed: 12)
        for (m, n, k) in [(1, 1, 1), (32, 32, 32), (33, 31, 65), (8, 70, 7)] {
            let a = random.uniform(m * k).map { Float16($0) }
            let b = random.uniform(k * n).map { Float16($0) }
            let metrics = ParityMetrics(
                expected: try ReferenceKernels.gemm(a: a, b: b, m: m, n: n, k: k),
                actual: try executor.floats(executor.gemm(a: a, b: b, m: m, n: n, k: k)))
            XCTAssertLessThan(metrics.maxAbsoluteError, 2e-5, "\(m)x\(n)x\(k)")
        }
    }

    func testKVScalesAndEmptyHeadsOnTheGPU() throws {
        let executor = try executor()
        let x: [Float] = [0, 0, 0, -2, 1, 2]
        let gpu = try executor.kvQuantize(x, heads: 2)
        let cpu = try ReferenceKernels.kvQuantize(x, heads: 2)
        XCTAssertEqual(gpu.codes, cpu.codes)
        XCTAssertEqual(gpu.scales[0], 0)
        XCTAssertEqual(gpu.scales[1], cpu.scales[1], accuracy: 1e-8)
    }

    func testBenchmarkReportsEveryCase() throws {
        let executor = try executor()
        let report = try BenchmarkSuite.run(
            .moe35B, on: executor, options: BenchmarkOptions(warmups: 1, trials: 3, contexts: [256]))
        XCTAssertEqual(
            report.results.map(\.kernel),
            [
                "q4_0_gemv_f16", "q8_0_gemv_f16", "fp16_gemv_f16", "fp16_gemm_simdgroup",
                "flash_attn_tiled_f32",
            ])
        for result in report.results {
            XCTAssertGreaterThan(result.p50Microseconds, 0, result.kernel)
            XCTAssertGreaterThanOrEqual(result.p95Microseconds, result.p50Microseconds)
            XCTAssertGreaterThan(result.gigabytesPerSecond, 0, result.kernel)
        }
    }

    func testExecutorRejectsMismatchedShapes() throws {
        let executor = try executor()
        XCTAssertThrowsError(try executor.gemm(a: [1], b: [1], m: 1, n: 1, k: 2))
        XCTAssertThrowsError(try executor.gemv(weights: [1, 2, 3], rows: 1, [1, 2, 3]))
    }
}
