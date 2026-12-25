// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Charts
import SwiftUI

struct ProbeView: View {
    @ObservedObject var state: AppState

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Hardware Probe & Whole-Chip Silicon")
                            .font(.system(size: 20, weight: .bold))
                            .foregroundStyle(WholeChipTheme.ink)
                        Text(state.probeReportSource ?? "Load a saved probe JSON or click \"Run Live Probe\" to measure directly on this Mac.")
                            .font(.caption)
                            .foregroundStyle(WholeChipTheme.muted)
                    }
                    Spacer()
                    Button(state.probeRunning ? "Probing..." : "Run Live Probe") { state.runLiveProbe() }
                        .buttonStyle(GoldButtonStyle())
                        .disabled(state.probeRunning)
                    Button("Reload Reports") { state.loadLocalReports() }
                        .buttonStyle(SlateButtonStyle())
                        .disabled(state.probeRunning)
                }

                if let wc = state.wholeChipReport {
                    ObsidianCard("Whole-Chip Concurrency (Median of 3 Runs, TFLOPS)") {
                        HStack(spacing: 12) {
                            TelemetryCard(
                                title: "FP16 GPU Solo",
                                value: String(format: "%.2f TF", wc.medianGPUSolo),
                                subtitle: wc.gpuDeviceName,
                                accent: WholeChipTheme.steel
                            )
                            TelemetryCard(
                                title: "ANE Solo",
                                value: String(format: "%.2f TF", wc.medianANESolo),
                                subtitle: "Door 1 fp16",
                                accent: WholeChipTheme.mint
                            )
                            TelemetryCard(
                                title: "FP16 Whole Chip",
                                value: String(format: "%.2f TF", wc.medianAllThree),
                                subtitle: String(format: "%.2fx vs FP16 GPU", wc.multiplierAllThree),
                                accent: WholeChipTheme.violet
                            )
                            if let fAll = wc.medianFP8NAXAllThree, let fMult = wc.multiplierFP8NAXAllThreeVsFP16GPU {
                                TelemetryCard(
                                    title: "Metal 4.1 FP8 Chip",
                                    value: String(format: "%.2f TF", fAll),
                                    subtitle: String(format: "%.2fx vs FP16 GPU", fMult),
                                    accent: WholeChipTheme.gold
                                )
                            } else {
                                TelemetryCard(
                                    title: "GPU + ANE",
                                    value: String(format: "%.2f TF", wc.medianGPUPlusANE),
                                    subtitle: String(format: "%.2fx vs GPU", wc.multiplierGPUPlusANE),
                                    accent: WholeChipTheme.gold
                                )
                            }
                        }

                        Chart {
                            BarMark(x: .value("Config", "CPU FP32"), y: .value("TFLOPS", wc.medianCPUSolo))
                                .foregroundStyle(WholeChipTheme.muted)
                                .cornerRadius(5)
                                .annotation(position: .top) {
                                    Text(String(format: "%.1f", wc.medianCPUSolo))
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(WholeChipTheme.muted)
                                }
                            BarMark(x: .value("Config", "ANE FP16"), y: .value("TFLOPS", wc.medianANESolo))
                                .foregroundStyle(WholeChipTheme.mint)
                                .cornerRadius(5)
                                .annotation(position: .top) {
                                    Text(String(format: "%.1f", wc.medianANESolo))
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(WholeChipTheme.mint)
                                }
                            BarMark(x: .value("Config", "GPU FP16"), y: .value("TFLOPS", wc.medianGPUSolo))
                                .foregroundStyle(WholeChipTheme.steel)
                                .cornerRadius(5)
                                .annotation(position: .top) {
                                    Text(String(format: "%.1f", wc.medianGPUSolo))
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(WholeChipTheme.steel)
                                }
                            BarMark(x: .value("Config", "FP16 Chip"), y: .value("TFLOPS", wc.medianAllThree))
                                .foregroundStyle(WholeChipTheme.violet)
                                .cornerRadius(5)
                                .annotation(position: .top) {
                                    Text(String(format: "%.1f", wc.medianAllThree))
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(WholeChipTheme.violet)
                                }
                            if let f16 = wc.medianFP16NAXSolo {
                                BarMark(x: .value("Config", "NAX FP16"), y: .value("TFLOPS", f16))
                                    .foregroundStyle(WholeChipTheme.steel.opacity(0.75))
                                    .cornerRadius(5)
                                    .annotation(position: .top) {
                                        Text(String(format: "%.1f", f16))
                                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                            .foregroundStyle(WholeChipTheme.steel)
                                    }
                            }
                            if let fSolo = wc.medianFP8NAXSolo {
                                BarMark(x: .value("Config", "FP8 NAX"), y: .value("TFLOPS", fSolo))
                                    .foregroundStyle(WholeChipTheme.gold.opacity(0.75))
                                    .cornerRadius(5)
                                    .annotation(position: .top) {
                                        Text(String(format: "%.1f", fSolo))
                                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                            .foregroundStyle(WholeChipTheme.gold.opacity(0.85))
                                    }
                            }
                            if let fAll = wc.medianFP8NAXAllThree {
                                BarMark(x: .value("Config", "FP8 Chip"), y: .value("TFLOPS", fAll))
                                    .foregroundStyle(WholeChipTheme.gold)
                                    .cornerRadius(5)
                                    .annotation(position: .top) {
                                        Text(String(format: "%.2f TF", fAll))
                                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                                            .foregroundStyle(WholeChipTheme.gold)
                                    }
                            }
                        }
                        .chartYScale(domain: 0...max(50.0, (wc.medianFP8NAXAllThree ?? wc.medianAllThree) * 1.22))
                        .frame(height: 195)
                    }
                }

                if let report = state.probeReport {
                    ObsidianCard("Machine & Weight-Update Compatibility") {
                        Text("\(report.machine.chip) · \(report.machine.memoryBytes / (1024*1024*1024)) GB · macOS \(report.machine.macOSVersion) (\(report.machine.macOSBuild))")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(WholeChipTheme.ink)
                        Text(report.machine.sipStatus)
                            .font(.caption.monospaced())
                            .foregroundStyle(WholeChipTheme.mint)
                        Divider().overlay(WholeChipTheme.line)
                        if let attr = try? AttributedString(
                            markdown: report.weightUpdateSummary,
                            options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
                        ) {
                            Text(attr)
                                .font(.callout)
                                .foregroundStyle(WholeChipTheme.ink)
                        } else {
                            Text(report.weightUpdateSummary)
                                .font(.callout)
                                .foregroundStyle(WholeChipTheme.muted)
                        }
                    }

                    ObsidianCard("Neural Engine Silicon Probes (\(report.checks.count))") {
                        VStack(spacing: 10) {
                            ForEach(report.checks) { c in
                                let isKnownOSConstraint = (c.id == "weight_file_rewrite_reload" || c.id == "two_weight_files") && c.status != "passed"
                                let dotColor: Color = c.status == "passed"
                                    ? WholeChipTheme.mint
                                    : (isKnownOSConstraint ? WholeChipTheme.steel : (c.status == "skipped" ? WholeChipTheme.gold : WholeChipTheme.coral))
                                let badgeText: String = isKnownOSConstraint
                                    ? "OS LIMIT · HANDLED"
                                    : (c.id == "compile_loop_200" && c.status == "skipped" ? "OPT-IN" : c.status.uppercased())
                                let workaroundNote: String? = {
                                    if c.id == "weight_file_rewrite_reload" && c.status != "passed" {
                                        return "Expected on macOS 27.2 — WholeChip packs dynamic weights into input IOSurfaces (zero recompile)."
                                    }
                                    if c.id == "two_weight_files" && c.status != "passed" {
                                        return "Expected on macOS 27.2 — WholeChip packs all layer tensors into one 64-byte-aligned BLOBFILE."
                                    }
                                    return nil
                                }()

                                HStack(alignment: .top, spacing: 10) {
                                    Circle()
                                        .fill(dotColor)
                                        .frame(width: 8, height: 8)
                                        .padding(.top, 5)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(c.title)
                                            .font(.callout.weight(.medium))
                                            .foregroundStyle(WholeChipTheme.ink)
                                        Text(c.summary)
                                            .font(.caption)
                                            .foregroundStyle(WholeChipTheme.muted)
                                        if let note = workaroundNote {
                                            Text(note)
                                                .font(.caption)
                                                .foregroundStyle(WholeChipTheme.steel)
                                        }
                                        if let err = c.error {
                                            Text(err)
                                                .font(.caption2.monospaced())
                                                .foregroundStyle(isKnownOSConstraint ? WholeChipTheme.muted : WholeChipTheme.coral)
                                        }
                                    }
                                    Spacer()
                                    Text(badgeText)
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .foregroundStyle(isKnownOSConstraint ? WholeChipTheme.steel : WholeChipTheme.ink)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 3)
                                        .background(WholeChipTheme.raised, in: Capsule())
                                }
                                if c.id != report.checks.last?.id {
                                    Divider().overlay(WholeChipTheme.line)
                                }
                            }
                        }
                    }
                } else {
                    ObsidianCard("Hardware Probe") {
                        Text("No probe report found yet. Run `.build/release/ne-probe --whole-chip` to generate `docs/results/probe-*.json`.")
                            .font(.callout)
                            .foregroundStyle(WholeChipTheme.muted)
                    }
                }
            }
            .padding(22)
        }
    }
}
