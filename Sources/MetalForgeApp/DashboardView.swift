import Charts
import MetalForgeCore
import SwiftUI

private enum Theme {
    static let background = Color(red: 0.03, green: 0.05, blue: 0.05)
    static let card = Color(red: 0.07, green: 0.10, blue: 0.10)
    static let emerald = Color(red: 0.20, green: 0.83, blue: 0.60)
    static let mint = Color(red: 0.65, green: 0.95, blue: 0.82)
}

struct DashboardView: View {
    @Bindable var model: DashboardModel

    private var isBusy: Bool { model.activity != .idle }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                header
                if let message = model.errorMessage {
                    Label(message, systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(.orange)
                        .card()
                }
                device
                benchmark
                parity
            }
            .padding()
            .frame(maxWidth: 820)
            .frame(maxWidth: .infinity)
        }
        .background(Theme.background)
        .tint(Theme.emerald)
        .task { await model.watchThermalState() }
        .task {
            // `-autorun YES` runs both suites at launch, for unattended measurements.
            if UserDefaults.standard.bool(forKey: "autorun") {
                await model.verify()
                await model.benchmark()
            }
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("MetalForge").font(.largeTitle.bold())
                Text("LLM kernels on Apple silicon").foregroundStyle(.secondary)
            }
            Spacer()
            ThermalBadge(state: model.thermalState)
        }
    }

    private var device: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(model.info?.name ?? "No Metal device").font(.title2.weight(.semibold))
            if let info = model.info {
                row("GPU family", info.gpuFamily)
                row(
                    info.hasUnifiedMemory ? "Unified memory" : "Memory",
                    Self.bytes(info.physicalMemoryBytes))
                row("GPU working set", Self.bytes(info.recommendedWorkingSetBytes))
                row("Kernels", model.libraryOrigin)
            }
        }
        .card()
    }

    private var parity: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Kernel parity").font(.headline)
                Spacer()
                actionButton("Check", running: model.activity == .verifying) {
                    await model.verify()
                }
            }
            if model.parity.isEmpty {
                Text("Compares every Metal kernel with its CPU reference.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                let passed = model.parity.filter(\.passed).count
                Text("\(passed) of \(model.parity.count) passed")
                    .font(.callout)
                    .foregroundStyle(passed == model.parity.count ? Theme.mint : .red)
            }
            ForEach(model.parity) { result in
                HStack(alignment: .firstTextBaseline) {
                    Image(systemName: result.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                        .foregroundStyle(result.passed ? Theme.emerald : .red)
                        .accessibilityLabel(result.passed ? "Passed" : "Failed")
                    Text(result.name).font(.caption.monospaced())
                    Spacer()
                    Text(
                        result.gpu.map { String(format: "max %.1e", $0.maxAbsoluteError) }
                            ?? result.gpuFailure ?? "CPU only")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
        }
        .card()
    }

    private var benchmark: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Benchmark").font(.headline)
                Spacer()
                actionButton("Run", running: model.activity == .benchmarking) {
                    await model.benchmark()
                }
                .disabled(!model.hasGPU)
            }
            Picker("Model shape", selection: $model.preset) {
                ForEach(ModelPreset.all) { Text($0.id.uppercased()).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .disabled(isBusy)

            if model.benchmarks.isEmpty {
                Text("Times the kernels on \(model.preset.title) layer shapes.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                chart("Effective throughput, GB/s", \.gigabytesPerSecond, format: "%.1f")
                chart("Compute, TFLOP/s", \.teraflops, format: "%.3f")
            }
        }
        .card()
    }

    private func chart(
        _ title: String, _ value: KeyPath<BenchmarkResult, Double>, format: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.subheadline).foregroundStyle(.secondary)
            Chart(model.benchmarks) { result in
                BarMark(
                    x: .value(title, result[keyPath: value]), y: .value("Kernel", Self.label(result))
                )
                .foregroundStyle(
                    LinearGradient(
                        colors: [Theme.emerald.opacity(0.6), Theme.emerald], startPoint: .leading,
                        endPoint: .trailing)
                )
                .cornerRadius(3)
                .annotation(position: .trailing) {
                    Text(String(format: format, result[keyPath: value]))
                        .font(.caption2.monospacedDigit())
                }
            }
            .frame(height: CGFloat(model.benchmarks.count) * 30 + 24)
        }
    }

    private func actionButton(
        _ title: String, running: Bool, action: @escaping () async -> Void
    ) -> some View {
        Button {
            Task { await action() }
        } label: {
            if running {
                ProgressView().controlSize(.small)
            } else {
                Text(title).fontWeight(.semibold)
            }
        }
        .buttonStyle(.borderedProminent)
        .foregroundStyle(.black)
        .disabled(isBusy)
    }

    private func row(_ name: String, _ value: String) -> some View {
        HStack {
            Text(name).foregroundStyle(.secondary)
            Spacer()
            Text(value).monospacedDigit()
        }
        .font(.callout)
    }

    private static func label(_ result: BenchmarkResult) -> String {
        switch result.kernel {
        case "fp16_gemm_simdgroup": return "GEMM FP16"
        case "flash_attn_tiled_f32":
            let keys = result.shape.components(separatedBy: "× ").last?.prefix { $0 != " " } ?? ""
            return "Attention \(keys)"
        default: return "GEMV \(result.format)"
        }
    }

    private static func bytes(_ count: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: count), countStyle: .memory)
    }
}

private struct ThermalBadge: View {
    let state: ProcessInfo.ThermalState

    private var appearance: (String, Color) {
        switch state {
        case .nominal: return ("Nominal", Theme.emerald)
        case .fair: return ("Fair", .yellow)
        case .serious: return ("Serious", .orange)
        case .critical: return ("Critical", .red)
        @unknown default: return ("Unknown", .gray)
        }
    }

    var body: some View {
        let (title, color) = appearance
        Label(title, systemImage: "thermometer.medium")
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(color.opacity(0.18), in: Capsule())
            .foregroundStyle(color)
            .accessibilityLabel("Thermal state: \(title)")
    }
}

private extension View {
    func card() -> some View {
        padding()
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 14))
    }
}
