// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Charts
import HybridEngine
import SwiftUI
import UniformTypeIdentifiers

struct TrainView: View {
    @ObservedObject var state: AppState
    @State private var showFileImporter = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                // Header & Controls
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Whole-Chip Trainer & Distiller")
                            .font(.system(size: 20, weight: .bold))
                            .foregroundStyle(WholeChipTheme.ink)
                        Text(state.statusBanner)
                            .font(.caption)
                            .foregroundStyle(WholeChipTheme.muted)
                    }
                    Spacer()
                    if state.isRunning {
                        Button(state.isPaused ? "Resume" : "Pause") { state.togglePause() }
                            .buttonStyle(SlateButtonStyle())
                            .fixedSize()
                        Button("Stop") { state.stopTraining() }
                            .buttonStyle(CoralButtonStyle())
                            .fixedSize()
                    } else {
                        Button("Resume Checkpoint") { state.startTraining(resume: true) }
                            .buttonStyle(SlateButtonStyle())
                            .fixedSize()
                            .disabled(state.checkpoints.isEmpty)
                        Button("Start Run") { state.startTraining(resume: false) }
                            .buttonStyle(GoldButtonStyle())
                            .fixedSize()
                    }
                }

                if let err = state.errorMessage {
                    HStack(spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(WholeChipTheme.coral)
                        Text(err)
                            .font(.callout)
                            .foregroundStyle(WholeChipTheme.ink)
                    }
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(WholeChipTheme.coral.opacity(0.14), in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(WholeChipTheme.coral.opacity(0.5), lineWidth: 1))
                }

                // Configuration Card
                ObsidianCard("Run Configuration") {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 12) {
                        GridRow {
                            Text("Mode").font(.caption).foregroundStyle(WholeChipTheme.muted)
                            Picker("", selection: $state.mode) {
                                Text("Whole-Chip Hybrid (GPU + ANE)").tag(TrainingMode.hybrid)
                                Text("Pure Neural Engine (ANE)").tag(TrainingMode.ane)
                                Text("Metal 4.1 FP8 GPU").tag(TrainingMode.gpu)
                                Text("4-bit QLoRA Fine-Tune").tag(TrainingMode.qlora)
                                Text("Online Distillation (ANE Teacher ‖ FP8 GPU)").tag(TrainingMode.distill)
                            }
                            .labelsHidden()

                            Text("Model").font(.caption).foregroundStyle(WholeChipTheme.muted)
                            Picker("", selection: $state.presetName) {
                                Text("TinyByte2L (1.4M, fast demo)").tag("tiny2l")
                                Text("WholeChip-50M (8L, 32K vocab)").tag("small50m")
                                Text("Stories110M (12L, 134M)").tag("stories110m")
                                Text("Qwen3-0.6B-shape (28L, 447M)").tag("qwen06b")
                            }
                            .labelsHidden()
                        }
                        GridRow {
                            Text("Dataset").font(.caption).foregroundStyle(WholeChipTheme.muted)
                            HStack {
                                TextField("Text or .bin token file", text: $state.dataPath)
                                    .textFieldStyle(.roundedBorder)
                                Button("Choose...") { showFileImporter = true }
                                    .buttonStyle(SlateButtonStyle())
                            }
                            Text("Steps").font(.caption).foregroundStyle(WholeChipTheme.muted)
                            Stepper("\(state.totalSteps)", value: $state.totalSteps, in: 5...5000, step: 10)
                        }
                        GridRow {
                            Text("GPU Batch").font(.caption).foregroundStyle(WholeChipTheme.muted)
                            HStack(spacing: 14) {
                                Stepper("\(state.gpuBatchSize) seqs", value: $state.gpuBatchSize, in: 1...16)
                                Text("Micro").font(.caption).foregroundStyle(WholeChipTheme.muted)
                                Stepper("\(state.gpuMicroBatches)×", value: $state.gpuMicroBatches, in: 1...8)
                            }
                            Text("ANE Micro").font(.caption).foregroundStyle(WholeChipTheme.muted)
                            Stepper("\(state.aneMicroBatches) seqs", value: $state.aneMicroBatches, in: 1...8)
                        }
                        if state.supportsFP8 {
                            GridRow {
                                Text("Precision").font(.caption).foregroundStyle(WholeChipTheme.muted)
                                Toggle("Metal 4.1 Hardware FP8 NAX + Direct FlashAttn-2 + BF16 AdamW", isOn: $state.useFP8)
                                    .gridCellColumns(3)
                            }
                        }
                    }
                }
                .disabled(state.isRunning)

                // Live KPI Strip
                HStack(spacing: 12) {
                    TelemetryCard(
                        title: "Loss",
                        value: state.latestEntry.map { String(format: "%.4f", $0.loss) } ?? "—",
                        subtitle: state.valLossAfter.map { String(format: "Val %.4f", $0) } ?? "Live training",
                        accent: WholeChipTheme.steel
                    )
                    TelemetryCard(
                        title: "Throughput",
                        value: state.latestEntry.map { "\(Int($0.tokensPerSec.rounded()).formatted()) tok/s" } ?? "—",
                        subtitle: state.latestEntry.map { String(format: "%.1f ms/step", $0.msPerStep) } ?? "—",
                        accent: WholeChipTheme.mint
                    )
                    TelemetryCard(
                        title: "GPU / ANE Split",
                        value: state.latestEntry.map { String(format: "%.1f / %.1f ms", $0.gpuMs, $0.aneMs) } ?? "—",
                        subtitle: state.latestEntry.map { "G:\($0.gpuMicroBatches) A:\($0.aneMicroBatches)" } ?? "—",
                        accent: WholeChipTheme.gold
                    )
                    TelemetryCard(
                        title: "ETA / Drift",
                        value: state.etaSeconds.map { String(format: "%.1fs left", $0) } ?? (state.isRunning ? "..." : "Idle"),
                        subtitle: state.entries.last(where: { $0.driftCosine != nil })?.driftCosine.map { String(format: "Drift cos %.5f", $0) } ?? "NaN/Inf guard active",
                        accent: WholeChipTheme.violet
                    )
                }

                // Live Loss & Throughput Charts
                HStack(spacing: 12) {
                    ObsidianCard("Live Loss") {
                        if state.entries.isEmpty {
                            Text("Start a run to watch live training loss.")
                                .font(.caption)
                                .foregroundStyle(WholeChipTheme.muted)
                                .frame(maxWidth: .infinity, minHeight: 165)
                        } else {
                            Chart(state.entries, id: \.step) { e in
                                LineMark(x: .value("Step", e.step), y: .value("Loss", e.loss))
                                    .foregroundStyle(WholeChipTheme.gold)
                                    .lineStyle(StrokeStyle(lineWidth: 2))
                            }
                            .frame(height: 170)
                        }
                    }
                    ObsidianCard("Throughput (tok/s)") {
                        if state.entries.isEmpty {
                            Text("Tokens/sec telemetry appears here.")
                                .font(.caption)
                                .foregroundStyle(WholeChipTheme.muted)
                                .frame(maxWidth: .infinity, minHeight: 165)
                        } else {
                            Chart(state.entries, id: \.step) { e in
                                AreaMark(x: .value("Step", e.step), y: .value("tok/s", e.tokensPerSec))
                                    .foregroundStyle(WholeChipTheme.mint.opacity(0.25))
                                LineMark(x: .value("Step", e.step), y: .value("tok/s", e.tokensPerSec))
                                    .foregroundStyle(WholeChipTheme.mint)
                                    .lineStyle(StrokeStyle(lineWidth: 2))
                            }
                            .frame(height: 170)
                        }
                    }
                }

                // Sampling & Checkpoints
                HStack(alignment: .top, spacing: 12) {
                    ObsidianCard("Sample From Current Weights") {
                        HStack {
                            TextField("Prompt", text: $state.samplePrompt)
                                .textFieldStyle(.roundedBorder)
                            Button(state.isSampling ? "Sampling..." : "Sample") { state.runSample() }
                                .buttonStyle(SlateButtonStyle())
                                .disabled(state.isSampling || state.isRunning)
                        }
                        Text(state.sampleOutput.isEmpty ? "Generated sample text will appear here." : state.sampleOutput)
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(WholeChipTheme.ink)
                            .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
                            .padding(10)
                            .background(WholeChipTheme.rail, in: RoundedRectangle(cornerRadius: 8))
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(WholeChipTheme.line, lineWidth: 1))
                    }

                    ObsidianCard("Checkpoints (\(state.checkpoints.count))") {
                        VStack(alignment: .leading, spacing: 8) {
                            if state.checkpoints.isEmpty {
                                Text("No checkpoints yet in \(state.checkpointDir)")
                                    .font(.caption)
                                    .foregroundStyle(WholeChipTheme.muted)
                                    .frame(maxWidth: .infinity, minHeight: 112, alignment: .center)
                            } else {
                                ForEach(state.checkpoints.prefix(5)) { ckpt in
                                    HStack {
                                        Image(systemName: "doc.fill").foregroundStyle(WholeChipTheme.gold)
                                        Text(ckpt.name)
                                            .font(.caption.monospaced())
                                            .foregroundStyle(WholeChipTheme.ink)
                                        Spacer()
                                        Text(ckpt.modified, style: .time)
                                            .font(.caption2)
                                            .foregroundStyle(WholeChipTheme.muted)
                                    }
                                }
                                Spacer(minLength: 0)
                            }
                        }
                        .frame(maxWidth: .infinity, minHeight: 112, alignment: .topLeading)
                    }
                }
            }
            .padding(22)
        }
        .fileImporter(isPresented: $showFileImporter, allowedContentTypes: [.data, .plainText]) { result in
            if case let .success(url) = result {
                let home = NSHomeDirectory()
                state.dataPath = url.path.hasPrefix(home) ? "~" + url.path.dropFirst(home.count) : url.path
                state.dataFormat = (url.pathExtension == "bin") ? .uint16Tokens : .byteLevel
            }
        }
    }
}
