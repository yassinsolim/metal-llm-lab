import Foundation
import MetalForgeCore
import Observation

@MainActor
@Observable
final class DashboardModel {
    enum Activity { case idle, verifying, benchmarking }

    private(set) var activity = Activity.idle
    private(set) var info: DeviceInfo?
    private(set) var libraryOrigin = ""
    private(set) var parity: [ParityResult] = []
    private(set) var benchmarks: [BenchmarkResult] = []
    private(set) var errorMessage: String?
    private(set) var thermalState = ProcessInfo.processInfo.thermalState
    var preset = ModelPreset.moe35B

    /// Short enough for a phone: the longer contexts are left to the CLI.
    private let options = BenchmarkOptions(warmups: 2, trials: 12, contexts: [4096, 8192])
    private let executor: MetalExecutor?

    init() {
        do {
            let executor = try MetalExecutor()
            self.executor = executor
            info = executor.info
            libraryOrigin = executor.libraryOrigin
        } catch {
            executor = nil
            errorMessage = error.localizedDescription
        }
    }

    var hasGPU: Bool { executor != nil }

    func watchThermalState() async {
        let changes = NotificationCenter.default.notifications(
            named: ProcessInfo.thermalStateDidChangeNotification)
        for await _ in changes.map({ _ in () }) {
            thermalState = ProcessInfo.processInfo.thermalState
        }
    }

    /// Without a GPU this still runs the CPU reference checks.
    func verify() async {
        await perform(.verifying) { [executor] in
            self.parity = []
            try await Self.inBackground {
                _ = try ParitySuite.run(on: executor) { result in
                    Task { @MainActor in self.parity.append(result) }
                }
            }
        }
    }

    func benchmark() async {
        guard let executor else { return }
        await perform(.benchmarking) { [preset, options] in
            self.benchmarks = []
            let report = try await Self.inBackground {
                try BenchmarkSuite.run(preset, on: executor, options: options) { results in
                    Task { @MainActor in
                        // A late round must not replace the final report.
                        if self.activity == .benchmarking { self.benchmarks = results }
                    }
                }
            }
            self.benchmarks = report.results
        }
    }

    private func perform(_ next: Activity, _ work: () async throws -> Void) async {
        guard activity == .idle else { return }
        activity = next
        errorMessage = nil
        do {
            try await work()
        } catch {
            errorMessage = error.localizedDescription
        }
        activity = .idle
    }

    private nonisolated static func inBackground<T>(_ work: @escaping () throws -> T) async throws -> T {
        try await Task.detached(priority: .userInitiated) { try work() }.value
    }
}
