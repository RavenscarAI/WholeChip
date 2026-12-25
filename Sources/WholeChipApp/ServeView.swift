import Charts
import SwiftUI

struct ServeView: View {
    @ObservedObject var state: AppState

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Whole-Chip Speculative Serving")
                            .font(.system(size: 20, weight: .bold))
                            .foregroundStyle(WholeChipTheme.ink)
                        Text("Pure-Swift ANE Draft + Metal 4.1 NAX Parallel Verifier (100% lossless greedy parity)")
                            .font(.caption)
                            .foregroundStyle(WholeChipTheme.muted)
                    }
                    Spacer()
                    Button(state.serveRunning ? "Running..." : "Run 0.6B Benchmark") {
                        state.runSpeculativeBenchmark()
                    }
                    .buttonStyle(SlateButtonStyle())
                    .fixedSize()
                    .disabled(state.serveRunning)
                    Button(state.serveRunning ? "Running..." : "Run Muse 30B Arch Bench") {
                        state.runMuse30BBenchmark()
                    }
                    .buttonStyle(GoldButtonStyle())
                    .fixedSize()
                    .disabled(state.serveRunning)
                }

                ObsidianCard("Benchmark Settings") {
                    HStack(spacing: 24) {
                        Stepper("Draft depth K = \(state.serveDraftK)", value: $state.serveDraftK, in: 2...8)
                        Stepper("Tokens = \(state.serveTokens)", value: $state.serveTokens, in: 16...128, step: 16)
                        Spacer()
                    }
                }

                HStack(spacing: 10) {
                    Circle()
                        .fill(state.serveRunning ? WholeChipTheme.gold : WholeChipTheme.mint)
                        .frame(width: 8, height: 8)
                    Text(state.serveStatus)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(WholeChipTheme.ink)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(WholeChipTheme.surface, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(WholeChipTheme.line, lineWidth: 1))

                HStack(spacing: 12) {
                    TelemetryCard(
                        title: "Metal GPU Solo",
                        value: state.serveTargetTokSec.map { String(format: "%.1f tok/s", $0) } ?? "—",
                        subtitle: state.serveModelLabel,
                        accent: WholeChipTheme.steel
                    )
                    TelemetryCard(
                        title: "ANE + GPU Speculative",
                        value: state.serveSpecTokSec.map { String(format: "%.1f tok/s", $0) } ?? "—",
                        subtitle: state.serveDraftLabel,
                        accent: WholeChipTheme.mint
                    )
                    TelemetryCard(
                        title: "Speedup",
                        value: (state.serveTargetTokSec != nil && state.serveSpecTokSec != nil)
                            ? String(format: "%.2fx", state.serveSpecTokSec! / max(0.01, state.serveTargetTokSec!))
                            : "—",
                        subtitle: state.serveAcceptance.map { String(format: "Accept %.1f%%", $0 * 100) } ?? "—",
                        accent: WholeChipTheme.gold
                    )
                    TelemetryCard(
                        title: "Greedy Parity",
                        value: state.serveParityOK.map { $0 ? "100% MATCH" : "MISMATCH" } ?? "—",
                        subtitle: "Token-for-token exact",
                        accent: WholeChipTheme.violet
                    )
                }

                if let base = state.serveTargetTokSec, let spec = state.serveSpecTokSec {
                    ObsidianCard("Throughput Comparison (tok/s)") {
                        Chart {
                            BarMark(x: .value("Mode", "Metal GPU Solo"), y: .value("tok/s", base), width: .fixed(120))
                                .foregroundStyle(WholeChipTheme.steel)
                                .cornerRadius(6)
                                .annotation(position: .top) {
                                    Text(String(format: "%.1f tok/s", base))
                                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(WholeChipTheme.steel)
                                }
                            BarMark(x: .value("Mode", "ANE Draft + GPU Verify"), y: .value("tok/s", spec), width: .fixed(120))
                                .foregroundStyle(WholeChipTheme.gold)
                                .cornerRadius(6)
                                .annotation(position: .top) {
                                    Text(String(format: "%.1f tok/s (%.2fx)", spec, spec / max(0.01, base)))
                                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                                        .foregroundStyle(WholeChipTheme.gold)
                                }
                        }
                        .chartYScale(domain: 0...(max(base, spec) * 1.22))
                        .frame(height: 210)
                    }
                }
            }
            .padding(22)
        }
    }
}
