import XCTest

@testable import MetalForgeCore

final class ReportTests: XCTestCase {
    private let report = BenchmarkReport(
        device: DeviceInfo(
            name: "Test GPU", gpuFamily: "Apple9", hasUnifiedMemory: true,
            physicalMemoryBytes: 16 << 30, recommendedWorkingSetBytes: 12 << 30,
            operatingSystem: "macOS 15"),
        preset: .moe35B, options: BenchmarkOptions(warmups: 1, trials: 4, contexts: [4096]),
        results: [
            BenchmarkResult(
                kernel: "q4_0_gemv_f16", format: "Q4_0", shape: "2048 → 512", bytes: 1_000_000,
                flops: 2_000_000, seconds: [10e-6, 30e-6, 20e-6, 20e-6])
        ])

    func testResultDerivesRatesFromTheMedian() {
        let result = report.results[0]
        XCTAssertEqual(result.p50Microseconds, 20, accuracy: 1e-9)
        XCTAssertEqual(result.p95Microseconds, 28.5, accuracy: 1e-9)
        XCTAssertEqual(result.gigabytesPerSecond, 50, accuracy: 1e-9)
        XCTAssertEqual(result.teraflops, 0.1, accuracy: 1e-9)
    }

    func testPercentileInterpolatesAndHandlesOneSample() {
        XCTAssertEqual(BenchmarkResult.percentile(50, of: [4, 1, 3, 2]), 2.5)
        XCTAssertEqual(BenchmarkResult.percentile(100, of: [4, 1, 3, 2]), 4)
        XCTAssertEqual(BenchmarkResult.percentile(95, of: [7]), 7)
    }

    func testMarkdownTable() {
        let markdown = report.markdown()
        XCTAssertTrue(markdown.contains(
            "| `q4_0_gemv_f16` | Q4_0 | 2048 → 512 | 20.0 | 28.5 | 50.0 | 0.100 |"))
        let columns = markdown.split(separator: "\n").filter { $0.hasPrefix("|") }
            .map { $0.split(separator: "|").count }
        XCTAssertEqual(columns, [7, 7, 7], "header, separator and row must align")
    }

    func testJSONRoundTrips() throws {
        let decoded = try JSONDecoder().decode(
            BenchmarkReport.self, from: Data(report.json().utf8))
        XCTAssertEqual(decoded, report)
    }

    func testMetricsFlagDivergenceAndNaN() {
        let same = ParityMetrics(expected: [1, 2, 3], actual: [1, 2, 3])
        XCTAssertEqual(same.maxAbsoluteError, 0)
        XCTAssertEqual(same.cosineSimilarity, 1, accuracy: 1e-12)
        XCTAssertEqual(same.klDivergence, 0, accuracy: 1e-12)

        let off = ParityMetrics(expected: [1, 2, 3], actual: [1, 2, 4])
        XCTAssertEqual(off.maxAbsoluteError, 1)
        XCTAssertEqual(off.meanRelativeError, 1.0 / 6, accuracy: 1e-12)
        XCTAssertGreaterThan(off.klDivergence, 0)

        let broken = ParityMetrics(expected: [1, 2, 3], actual: [.nan, 2, 3])
        XCTAssertEqual(broken.maxAbsoluteError, .infinity)
    }

    func testAKernelTheGPUCannotRunIsAFailure() {
        let exact = ParityMetrics(expected: [1], actual: [1])
        func result(_ failure: String?) -> ParityResult {
            ParityResult(
                name: "kernel", tolerance: 0, reference: exact, gpu: nil, gpuFailure: failure)
        }
        XCTAssertTrue(result(nil).passed, "no GPU: the CPU half decides")
        XCTAssertFalse(result("unsupported").passed)
    }
}
