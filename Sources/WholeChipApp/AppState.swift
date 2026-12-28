// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import Engine
import Foundation
import HybridEngine
import Reference
import ServingEngine
import SwiftUI

enum AppTab: String, CaseIterable, Identifiable {
    case chat = "Muse 30B Chat"
    case train = "Train & Fine-Tune"
    case serve = "Speculative Serve"
    case probe = "Hardware Probe"

    var id: String { rawValue }
    var icon: String {
        switch self {
        case .chat: return "bubble.left.and.bubble.right.fill"
        case .train: return "waveform.path.ecg"
        case .serve: return "bolt.fill"
        case .probe: return "cpu"
        }
    }
}

struct ProbeReportViewModel: Codable {
    struct Machine: Codable {
        let chip: String
        let memoryBytes: UInt64
        let macOSVersion: String
        let macOSBuild: String
        let sipStatus: String
    }
    struct Check: Codable, Identifiable {
        let id: String
        let title: String
        let status: String
        let summary: String
        let tolerance: String?
        let error: String?
    }
    let timestampUTC: String
    let machine: Machine
    let checks: [Check]
    let weightUpdateSummary: String
}

struct WholeChipViewModel: Codable {
    let timestampUTC: String
    let gpuDeviceName: String
    let medianGPUSolo: Double
    let medianANESolo: Double
    let medianCPUSolo: Double
    let medianGPUPlusANE: Double
    let medianAllThree: Double
    let multiplierGPUPlusANE: Double
    let multiplierAllThree: Double
    let medianFP16NAXSolo: Double?
    let medianFP8NAXSolo: Double?
    let medianFP8NAXPlusANE: Double?
    let medianFP8NAXAllThree: Double?
    let multiplierFP8NAXAllThreeVsFP16GPU: Double?
}

struct CheckpointInfo: Identifiable {
    let id = UUID()
    let name: String
    let path: String
    let modified: Date
}

@MainActor
final class AppState: ObservableObject {
    @Published var selectedTab: AppTab = .chat

    // Live Muse Glimmer 1.5 (30B) Chat state
    @Published var chatMessages: [ChatMessageItem] = []
    @Published var chatUseDFlash: Bool = true
    @Published var chatReasoningEffort: String = "none"
    @Published var chatServerRunning: Bool = false
    @Published var chatServerHasDrafter: Bool = false
    @Published var chatIsGenerating: Bool = false
    @Published var chatStatus: String = "Server stopped — click \"Start Muse 30B\" or run ./scripts/muse-server.sh"
    private var chatServerProcess: Process?
    private var chatStreamTask: Task<Void, Never>?
    private let chatServerURL = URL(string: "http://127.0.0.1:8089/v1/chat/completions")!
    private let chatHealthURL = URL(string: "http://127.0.0.1:8089/health")!
    private let chatURLSession: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 300
        cfg.timeoutIntervalForResource = 1800
        cfg.waitsForConnectivity = false
        return URLSession(configuration: cfg)
    }()

    // Run configuration
    @Published var mode: TrainingMode = .gpu
    @Published var presetName: String = "tiny2l"
    @Published var dataPath: String = {
        let fm = FileManager.default
        let home = NSHomeDirectory()
        for root in AppState.candidateRepoRoots() {
            let readme = root.appendingPathComponent("README.md").path
            if fm.fileExists(atPath: readme) {
                return readme.hasPrefix(home) ? "~" + readme.dropFirst(home.count) : readme
            }
        }
        return "~/Developer/wholechip/README.md"
    }()
    @Published var dataFormat: TokenDataset.Format = .byteLevel
    @Published var totalSteps: Int = 60
    @Published var gpuBatchSize: Int = 8
    @Published var gpuMicroBatches: Int = 4
    @Published var aneMicroBatches: Int = 1
    @Published var learningRate: Double = 0.001
    @Published var loraRank: Int = 8
    @Published var useFP8: Bool = MetalGPUTransformer.supportsHardwareFP8()
    @Published var supportsFP8: Bool = MetalGPUTransformer.supportsHardwareFP8()
    @Published var checkpointDir: String = NSTemporaryDirectory() + "wholechip-run"

    // Live training telemetry (populated from JSONL step stream)
    @Published var isRunning: Bool = false
    @Published var isPaused: Bool = false
    @Published var entries: [StepLogEntry] = []
    @Published var valLossBefore: Float?
    @Published var valLossAfter: Float?
    @Published var statusBanner: String = "Ready on Apple Silicon"
    @Published var errorMessage: String?
    @Published var checkpoints: [CheckpointInfo] = []

    // Sampling
    @Published var samplePrompt: String = "# WholeChip"
    @Published var sampleOutput: String = ""
    @Published var isSampling: Bool = false

    // Speculative serving
    @Published var serveRunning: Bool = false
    @Published var serveDraftK: Int = 5
    @Published var serveTokens: Int = 48
    @Published var serveTargetTokSec: Double?
    @Published var serveSpecTokSec: Double?
    @Published var serveAcceptance: Double?
    @Published var serveParityOK: Bool?
    @Published var serveModelLabel: String = "28L 0.6B synthetic target"
    @Published var serveDraftLabel: String = "Draft K=5 (synthetic)"
    @Published var serveStatus: String = "Ready to run synthetic-weight ANE + Metal verifier benchmarks (0.6B or 52L 30B-shape)"

    // Hardware probe
    @Published var probeReport: ProbeReportViewModel?
    @Published var wholeChipReport: WholeChipViewModel?
    @Published var probeReportSource: String?
    @Published var wholeChipReportSource: String?
    @Published var probeRunning: Bool = false

    private var activeTrainer: WholeChipTrainer?
    private final class ControlFlags: @unchecked Sendable {
        private let lock = NSLock()
        private var _stopRequested = false
        private var _pauseRequested = false

        var stopRequested: Bool {
            get { lock.withLock { _stopRequested } }
            set { lock.withLock { _stopRequested = newValue } }
        }
        var pauseRequested: Bool {
            get { lock.withLock { _pauseRequested } }
            set { lock.withLock { _pauseRequested = newValue } }
        }
    }
    private let flags = ControlFlags()

    init() {
        loadLocalReports()
        refreshCheckpoints()
        checkExistingChatServer()
    }

    func checkExistingChatServer() {
        Task {
            if let (data, resp) = try? await URLSession.shared.data(from: self.chatHealthURL),
               let http = resp as? HTTPURLResponse, http.statusCode == 200
            {
                let info = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
                let activeMode = (info["mode"] as? String) ?? "dflash"
                let hasDrafter = (info["drafter_loaded"] as? Bool) ?? (activeMode == "dflash")
                let activeGB = info["active_gb"] as? Double
                let cacheGB = info["cache_gb"] as? Double
                let swapMB = info["swap_used_mb"] as? Double
                let swapText = swapMB.map { String(format: ", swap %.0f MB", $0) } ?? ""
                let ramText = activeGB.map { String(format: " · %.2f GB RAM (cache %.2f GB%@)", $0, cacheGB ?? 0.0, swapText) } ?? ""
                await MainActor.run {
                    self.chatServerRunning = true
                    self.chatServerHasDrafter = hasDrafter
                    self.chatStatus = "Muse Glimmer 1.5 (30B) READY (\(activeMode))\(ramText)"
                }
            }
        }
    }

    var latestEntry: StepLogEntry? { entries.last }

    var etaSeconds: Double? {
        guard isRunning, let last = latestEntry, last.step < last.totalSteps else { return nil }
        let remaining = Double(last.totalSteps - last.step)
        return remaining * (last.msPerStep / 1000.0)
    }

    private static func candidateRepoRoots() -> [URL] {
        let fm = FileManager.default
        var roots: [URL] = []
        if let envRoot = ProcessInfo.processInfo.environment["WHOLECHIP_REPO_ROOT"], !envRoot.isEmpty {
            roots.append(URL(fileURLWithPath: envRoot))
        }
        let bundleParent = Bundle.main.bundleURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        roots.append(bundleParent)
        roots.append(URL(fileURLWithPath: fm.currentDirectoryPath))
        roots.append(URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Developer/wholechip"))
        if let resURL = Bundle.main.resourceURL {
            roots.append(resURL)
        }
        return roots
    }

    func loadLocalReports(fromCustomDir customDir: URL? = nil, isLiveRun: Bool = false) {
        let fm = FileManager.default
        let searchRoots = customDir.map { [$0] } ?? Self.candidateRepoRoots().map { $0.appendingPathComponent("docs/results") }
        for dir in searchRoots {
            guard let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else { continue }
            if let probeFile = files.first(where: { $0.lastPathComponent.hasPrefix("probe-") && $0.pathExtension == "json" }),
               let data = try? Data(contentsOf: probeFile),
               let decoded = try? JSONDecoder().decode(ProbeReportViewModel.self, from: data)
            {
                self.probeReport = decoded
                self.probeReportSource = isLiveRun
                    ? "Measured live on this Mac (\(decoded.machine.chip), \(decoded.timestampUTC))"
                    : "Loaded committed file: \(probeFile.lastPathComponent) (recorded on \(decoded.machine.chip), \(decoded.timestampUTC))"
            }
            if let wcFile = files.first(where: { $0.lastPathComponent.hasPrefix("whole-chip-") && $0.pathExtension == "json" }),
               let data = try? Data(contentsOf: wcFile),
               let decoded = try? JSONDecoder().decode(WholeChipViewModel.self, from: data)
            {
                self.wholeChipReport = decoded
                self.wholeChipReportSource = isLiveRun
                    ? "Measured live on this Mac (\(decoded.gpuDeviceName), \(decoded.timestampUTC))"
                    : "Loaded committed file: \(wcFile.lastPathComponent) (recorded on \(decoded.gpuDeviceName), \(decoded.timestampUTC))"
            }
            if probeReport != nil { break }
        }
    }

    func runLiveProbe() {
        guard !probeRunning else { return }
        let fm = FileManager.default
        let bundledProbe = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/ne-probe")
        let probeBin = ([bundledProbe] + Self.candidateRepoRoots()
            .flatMap { [$0.appendingPathComponent(".build/release/ne-probe"), $0.appendingPathComponent(".build/debug/ne-probe")] })
            .first { fm.isExecutableFile(atPath: $0.path) }
        guard let bin = probeBin else {
            self.probeReportSource = "Build ne-probe first (`swift build -c release`) to run a live hardware probe."
            return
        }
        probeRunning = true
        let outDir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("wholechip-live-probe")
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let p1 = Process()
            p1.executableURL = bin
            p1.arguments = ["--skip-compile-loop", "--output-dir", outDir.path]
            p1.standardOutput = Pipe(); p1.standardError = Pipe()
            try? p1.run(); p1.waitUntilExit()

            let p2 = Process()
            p2.executableURL = bin
            p2.arguments = ["--whole-chip", "--trials", "1", "--output-dir", outDir.path]
            p2.standardOutput = Pipe(); p2.standardError = Pipe()
            try? p2.run(); p2.waitUntilExit()

            Task { @MainActor in
                self?.loadLocalReports(fromCustomDir: outDir, isLiveRun: true)
                self?.probeRunning = false
            }
        }
    }

    func refreshCheckpoints() {
        let fm = FileManager.default
        let dir = URL(fileURLWithPath: checkpointDir)
        guard let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey]) else {
            checkpoints = []
            return
        }
        checkpoints = items
            .filter { $0.pathExtension == "safetensors" || $0.lastPathComponent == "state.json" }
            .compactMap { url in
                let date = (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? Date()
                return CheckpointInfo(name: url.lastPathComponent, path: url.path, modified: date)
            }
            .sorted { $0.modified > $1.modified }
    }

    func startTraining(resume: Bool = false) {
        guard !isRunning else { return }
        errorMessage = nil
        flags.stopRequested = false
        flags.pauseRequested = false
        isPaused = false
        isRunning = true
        if !resume {
            entries = []
            valLossBefore = nil
            valLossAfter = nil
        }

        let cfg = LMModelConfig.preset(presetName) ?? .tiny2L
        let chosenMode = mode
        let chosenPath = (dataPath as NSString).expandingTildeInPath
        let chosenFormat = dataFormat
        let chosenSteps = totalSteps
        let chosenGPUBatch = gpuBatchSize
        let chosenGPUMicro = gpuMicroBatches
        let chosenANEMicro = aneMicroBatches
        let chosenLR = Float(learningRate)
        let chosenRank = loraRank
        let chosenFP8 = useFP8 && supportsFP8
        let ckpt = checkpointDir
        let logFile = URL(fileURLWithPath: ckpt).appendingPathComponent("train-log.jsonl").path

        statusBanner = "Compiling kernels and initializing \(chosenMode.rawValue.uppercased()) run..."

        let controlFlags = self.flags
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let ds = try TokenDataset(path: chosenPath, format: chosenFormat)
                let opts = WholeChipTrainOptions(
                    mode: chosenMode,
                    config: cfg,
                    steps: chosenSteps,
                    gpuBatchSize: chosenGPUBatch,
                    gpuMicroBatches: chosenGPUMicro,
                    aneMicroBatches: chosenANEMicro,
                    learningRate: chosenLR,
                    driftCheckEvery: max(10, chosenSteps / 3),
                    checkpointEvery: max(10, chosenSteps / 3),
                    checkpointDir: ckpt,
                    resume: resume,
                    logPath: logFile,
                    loraRank: chosenRank,
                    useFP8: chosenFP8
                )
                let trainer = try WholeChipTrainer(options: opts, dataset: ds)
                Task { @MainActor in
                    self?.activeTrainer = trainer
                    self?.statusBanner = "Running \(chosenMode.rawValue.uppercased()) on \(cfg.name)..."
                }

                let summary = try trainer.run(
                    isPaused: { controlFlags.pauseRequested },
                    shouldStop: { controlFlags.stopRequested },
                    onStep: { entry in
                        Task { @MainActor in
                            self?.entries.append(entry)
                            if entry.checkpointPath != nil { self?.refreshCheckpoints() }
                        }
                    }
                )
                if let vb = summary.valLossBefore, let va = summary.valLossAfter {
                    Task { @MainActor in
                        self?.valLossBefore = vb
                        self?.valLossAfter = va
                    }
                }
                if chosenMode != .qlora {
                    try? trainer.saveCheckpoint(to: URL(fileURLWithPath: ckpt))
                }
                Task { @MainActor in
                    self?.isRunning = false
                    self?.isPaused = false
                    self?.refreshCheckpoints()
                    self?.statusBanner = controlFlags.stopRequested ? "Stopped and saved checkpoint." : "Run completed cleanly."
                }
            } catch {
                Task { @MainActor in
                    self?.isRunning = false
                    self?.isPaused = false
                    self?.errorMessage = "Training halted: \(error)"
                    self?.statusBanner = "Error"
                }
            }
        }
    }

    func togglePause() {
        guard isRunning else { return }
        flags.pauseRequested.toggle()
        isPaused = flags.pauseRequested
        statusBanner = isPaused ? "Paused (click Resume to continue)" : "Resumed training..."
    }

    func stopTraining() {
        flags.stopRequested = true
        flags.pauseRequested = false
        isPaused = false
        statusBanner = "Stopping after current step..."
    }

    func runSample() {
        guard !isSampling, let trainer = activeTrainer else {
            sampleOutput = "Start or resume a training run first to sample from current weights."
            return
        }
        isSampling = true
        let prompt = samplePrompt
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let promptToks = Array(prompt.utf8).map { Int($0) }
                let outToks = try trainer.sampleTokens(prompt: promptToks, maxNewTokens: 64)
                let text = String(decoding: outToks.map { UInt8(clamping: $0) }, as: UTF8.self)
                Task { @MainActor in
                    self?.sampleOutput = text
                    self?.isSampling = false
                }
            } catch {
                Task { @MainActor in
                    self?.sampleOutput = "Sampling error: \(error)"
                    self?.isSampling = false
                }
            }
        }
    }

    func runSpeculativeBenchmark() {
        guard !serveRunning else { return }
        serveRunning = true
        serveStatus = "Compiling fused ANE draft & running Metal GPU 28L target..."
        let k = serveDraftK
        let nToks = serveTokens

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let targetCfg = LMModelConfig(name: "Target-28L-0.6B", numLayers: 28, dim: 1024, heads: 16, hidden: 3072, seq: 256, vocabSize: 32_000)
                var targetW = FullLMWeights.deterministic(numLayers: targetCfg.numLayers, shape: targetCfg.blockShape, vocabSize: targetCfg.vocabSize, seed: 2026)
                for l in 1..<targetCfg.numLayers {
                    targetW.layers[l].wo = targetW.layers[l].wo.map { $0 * 0.002 }
                    targetW.layers[l].w2 = targetW.layers[l].w2.map { $0 * 0.002 }
                }
                let draftCfg = LMModelConfig(name: "ANE-FusedDraft-1L", numLayers: 1, dim: 1024, heads: 16, hidden: 3072, seq: 256, vocabSize: 32_000)
                let draftW = FullLMWeights(embed: targetW.embed, layers: [targetW.layers[0]], finalGamma: targetW.finalGamma, lmHead: targetW.lmHead)

                let target = try MetalKVCacheModel(config: targetCfg, weights: targetW, maxSeq: 256, maxBatchTokens: 16)
                let draft = try ANEDraftModel(config: draftCfg, weights: draftW, maxSeq: 256)
                let decoder = SpeculativeDecoder(target: target, draft: draft)
                let prompt = [1, 365, 2354, 322, 4111, 526, 7875, 29889]

                let (baseToks, baseStats) = try decoder.generateTargetOnly(prompt: prompt, maxNewTokens: nToks)
                let (specToks, specStats) = try decoder.generateSpeculative(prompt: prompt, maxNewTokens: nToks, draftK: k)
                let parity = (baseToks == specToks)

                Task { @MainActor in
                    self?.serveModelLabel = "28L 0.6B-class target"
                    self?.serveDraftLabel = "ANE Draft K=\(k)"
                    self?.serveTargetTokSec = baseStats.tokensPerSec
                    self?.serveSpecTokSec = specStats.tokensPerSec
                    self?.serveAcceptance = specStats.acceptanceRate
                    self?.serveParityOK = parity
                    self?.serveStatus = String(
                        format: "Done: %.1f tok/s speculative vs %.1f tok/s GPU solo (%.2fx, parity=%@)",
                        specStats.tokensPerSec, baseStats.tokensPerSec,
                        specStats.tokensPerSec / max(0.01, baseStats.tokensPerSec),
                        parity ? "100% MATCH" : "MISMATCH"
                    )
                    self?.serveRunning = false
                }
            } catch {
                Task { @MainActor in
                    self?.serveStatus = "Speculative benchmark failed: \(error)"
                    self?.serveRunning = false
                }
            }
        }
    }

    /// Runs the pure-Swift 52-layer 30B-shape synthetic architecture & bandwidth simulator (~8.7 GB RAM).
    func runMuse30BBenchmark() {
        guard !serveRunning else { return }
        if chatServerRunning && ProcessInfo.processInfo.physicalMemory <= 20 * 1024 * 1024 * 1024 {
            serveStatus = "Stop the Muse 30B Chat server first before running the standalone 8.71 GB Swift 30B simulator on a 16 GB Mac."
            return
        }
        serveRunning = true
        serveStatus = "Allocating synthetic 52-layer 30B-shape weights (8.71 GB Q2) + compiling ANE conv stand-in..."
        let nToks = min(max(serveTokens, 32), 56)

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let cfg = MuseGlimmerConfig.museGlimmer15_30B_16GB(ffnBits: .q2, attnBits: .q2, embedBits: .q2, vocabSize: 202_048)
                let model = try MuseGlimmerModel(config: cfg, maxVerifyBatch: 8)
                let drafter = try DFlash2ANEDrafter(
                    targetDim: cfg.dim, draftDim: 1024, draftLayers: 3,
                    blockSize: 7, vocabSize: cfg.vocabSize, selectorRank: 256
                )
                let engine = MuseSpeculativeEngine(target: model, drafter: drafter)
                let prompt = [1, 42, 1337, 2048, 8192, 16384]
                _ = try engine.generateTargetSolo(prompt: prompt, maxNewTokens: 2)

                let (soloToks, soloMs) = try engine.generateTargetSolo(prompt: prompt, maxNewTokens: nToks)
                let soloRate = Double(nToks - 1) / (soloMs / 1000.0)
                let (specToks, specMs, aneMs, _, cycles, avgAcc) = try engine.generateSpeculative(
                    prompt: prompt, maxNewTokens: nToks, referenceSequence: soloToks, simulatedAcceptCount: 6
                )
                let specRate = Double(nToks - 1) / (specMs / 1000.0)
                let parity = (specToks == soloToks)
                let gb = Double(model.totalWeightBytes) / 1e9

                Task { @MainActor in
                    self?.serveModelLabel = String(format: "52L 30B-shape (%.2f GB · synthetic)", gb)
                    self?.serveDraftLabel = "ANE stand-in B=7 (sim acc=6)"
                    self?.serveTargetTokSec = soloRate
                    self?.serveSpecTokSec = specRate
                    self?.serveAcceptance = avgAcc / 7.0
                    self?.serveParityOK = parity
                    self?.serveStatus = String(
                        format: "Synthetic 30B Simulator (%.2f GB, sim acc=6): %.1f tok/s vs %.1f tok/s solo (%.2fx) | ANE stand-in %.2f ms | verifier=%@",
                        gb, specRate, soloRate, specRate / max(0.01, soloRate),
                        aneMs / Double(max(1, cycles)), parity ? "OK" : "MISMATCH"
                    )
                    self?.serveRunning = false
                }
            } catch {
                Task { @MainActor in
                    self?.serveStatus = "Muse Glimmer 30B benchmark failed: \(error)"
                    self?.serveRunning = false
                }
            }
        }
    }

    // MARK: - Live Muse Glimmer 1.5 (30B) Local Chat Server Bridge

    func startMuseChatServer() {
        guard !chatServerRunning else { return }
        chatStatus = "Starting Muse Glimmer 1.5 (30B) server on 127.0.0.1:8089..."
        let mode = chatUseDFlash ? "dflash" : "solo"
        let fm = FileManager.default
        guard let scriptURL = Self.candidateRepoRoots()
            .map({ $0.appendingPathComponent("scripts/muse-server.sh") })
            .first(where: { fm.isExecutableFile(atPath: $0.path) })
        else {
            chatStatus = "Missing scripts/muse-server.sh — run WholeChip from the repo folder or set scripts path."
            return
        }
        let scriptPath = scriptURL.path
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/zsh")
        proc.arguments = [scriptPath, "--mode", mode, "--port", "8089", "--cache-limit-mb", "64"]
        var env = ProcessInfo.processInfo.environment
        let basePath = env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:\(basePath)"
        proc.environment = env
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        final class LogTail: @unchecked Sendable {
            private let lock = NSLock()
            private var _lastLine = ""
            func append(_ s: String) {
                let lines = s.split(whereSeparator: \.isNewline)
                    .map { String($0).trimmingCharacters(in: .whitespaces) }
                    .filter { !$0.isEmpty }
                guard let last = lines.last else { return }
                lock.withLock { _lastLine = last }
            }
            var lastLine: String { lock.withLock { _lastLine } }
        }
        let logTail = LogTail()
        // Drain stdout/stderr so the server never deadlocks, and surface startup progress/errors live in chatStatus.
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            logTail.append(chunk)
            let latest = logTail.lastLine
            if !latest.isEmpty {
                Task { @MainActor in
                    if self?.chatServerRunning == false {
                        self?.chatStatus = latest
                    }
                }
            }
        }
        proc.terminationHandler = { [weak self] p in
            pipe.fileHandleForReading.readabilityHandler = nil
            let errLine = logTail.lastLine
            let code = p.terminationStatus
            Task { @MainActor in
                self?.chatServerRunning = false
                self?.chatServerHasDrafter = false
                if code != 0 && !errLine.isEmpty {
                    self?.chatStatus = "Server failed (exit \(code)): \(errLine)"
                } else {
                    self?.chatStatus = "Muse 30B server stopped."
                }
            }
        }
        do {
            try proc.run()
            self.chatServerProcess = proc
            // Poll /health until weights finish loading (exits early if process stops or fails)
            Task {
                for _ in 0..<240 {
                    if !proc.isRunning { return }
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    if let (data, resp) = try? await URLSession.shared.data(from: self.chatHealthURL),
                       let http = resp as? HTTPURLResponse, http.statusCode == 200
                    {
                        let info = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
                        let activeMode = (info["mode"] as? String) ?? mode
                        let hasDrafter = (info["drafter_loaded"] as? Bool) ?? (activeMode == "dflash")
                        let activeGB = (info["active_gb"] as? Double)
                        let cacheGB = (info["cache_gb"] as? Double)
                        let swapMB = (info["swap_used_mb"] as? Double)
                        let swapText = swapMB.map { String(format: ", swap %.0f MB", $0) } ?? ""
                        let ramText = activeGB.map { String(format: " · %.2f GB RAM (cache %.2f GB%@)", $0, cacheGB ?? 0.0, swapText) } ?? ""
                        await MainActor.run {
                            self.chatServerRunning = true
                            self.chatServerHasDrafter = hasDrafter
                            self.chatStatus = "Muse Glimmer 1.5 (30B) READY (\(activeMode))\(ramText)"
                        }
                        return
                    }
                }
                await MainActor.run {
                    if !self.chatServerRunning {
                        let tail = logTail.lastLine
                        self.chatStatus = tail.isEmpty ? "Still loading Muse Glimmer 30B weights (or check Terminal logs)..." : "Still loading: \(tail)"
                    }
                }
            }
        } catch {
            chatStatus = "Failed to launch server: \(error.localizedDescription)"
        }
    }

    func stopMuseChatGeneration() {
        chatStreamTask?.cancel()
        chatStreamTask = nil
        if chatIsGenerating {
            chatIsGenerating = false
            if let lastIdx = chatMessages.indices.last, chatMessages[lastIdx].role == "assistant" {
                chatMessages[lastIdx].isStreaming = false
                if let existing = chatMessages[lastIdx].statsLine {
                    chatMessages[lastIdx].statsLine = existing + " · stopped"
                }
            }
        }
    }

    func stopMuseChatServer() {
        stopMuseChatGeneration()
        chatServerProcess?.terminate()
        chatServerProcess = nil
        chatServerRunning = false
        chatServerHasDrafter = false
        chatStatus = "Muse 30B server stopped."
    }

    func sendMuseChatMessage(_ text: String) {
        chatMessages.append(ChatMessageItem(role: "user", content: text))
        let historyPayload: [[String: String]] = chatMessages
            .filter { !$0.content.isEmpty }
            .map { ["role": $0.role, "content": $0.content] }
        let effort = chatReasoningEffort
        let useDFlash = chatUseDFlash

        let assistantItem = ChatMessageItem(role: "assistant", content: "", thinking: "", statsLine: "Prefilling prompt...", isStreaming: true)
        let assistantID = assistantItem.id
        chatMessages.append(assistantItem)
        chatIsGenerating = true

        chatStreamTask = Task {
            do {
                var req = URLRequest(url: self.chatServerURL)
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                req.timeoutInterval = 300
                let maxTokens: Int
                switch effort {
                case "high": maxTokens = 24_576
                case "medium": maxTokens = 20_480
                default: maxTokens = 16_384
                }
                let body: [String: Any] = [
                    "model": "muse-glimmer-1.5-30b",
                    "messages": historyPayload,
                    "max_tokens": maxTokens,
                    "reasoning_effort": effort,
                    "use_dflash": useDFlash,
                    "stream": true,
                ]
                req.httpBody = try JSONSerialization.data(withJSONObject: body)

                let (bytes, resp) = try await self.chatURLSession.bytes(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    var errText = ""
                    for try await line in bytes.lines { errText += line }
                    await MainActor.run {
                        if let idx = self.chatMessages.firstIndex(where: { $0.id == assistantID }) {
                            self.chatMessages[idx].content = "Error: \(errText.isEmpty ? "Server error" : errText)"
                            self.chatMessages[idx].isStreaming = false
                            self.chatMessages[idx].statsLine = nil
                        }
                        self.chatIsGenerating = false
                        self.chatStreamTask = nil
                    }
                    return
                }

                await MainActor.run { self.chatServerRunning = true }

                for try await rawLine in bytes.lines {
                    try Task.checkCancellation()
                    let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard line.hasPrefix("data:") else { continue }
                    let payload = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                    if payload == "[DONE]" { break }
                    guard let jsonData = payload.data(using: .utf8),
                          let json = (try? JSONSerialization.jsonObject(with: jsonData)) as? [String: Any]
                    else { continue }

                    if let errMsg = json["error"] as? String {
                        await MainActor.run {
                            if let idx = self.chatMessages.firstIndex(where: { $0.id == assistantID }) {
                                self.chatMessages[idx].content = "Server error: \(errMsg)"
                                self.chatMessages[idx].isStreaming = false
                                self.chatMessages[idx].statsLine = nil
                            }
                        }
                        break
                    }

                    let choices = (json["choices"] as? [[String: Any]]) ?? []
                    let delta = (choices.first?["delta"] as? [String: Any]) ?? [:]
                    let contentDelta = (delta["content"] as? String) ?? ""
                    let thinkDelta = (delta["reasoning_content"] as? String) ?? ""
                    let finishReason = choices.first?["finish_reason"] as? String

                    let metrics = (json["ravenscar_metrics"] as? [String: Any]) ?? [:]
                    let tps = (metrics["tokens_per_sec"] as? Double) ?? 0
                    let genToks = (metrics["tokens_generated"] as? Int) ?? 0
                    let prefillMs = (metrics["prefill_ms"] as? Double) ?? 0
                    let modeUsed = (metrics["mode"] as? String) ?? (useDFlash ? "dflash" : "solo")
                    let phase = (metrics["phase"] as? String) ?? ""
                    let avgAcc = metrics["avg_accepted_per_cycle"] as? Double
                    let activeGB = metrics["active_gb"] as? Double
                    let cacheGB = metrics["cache_gb"] as? Double
                    let swapMB = metrics["swap_used_mb"] as? Double

                    var stats: String
                    if genToks <= 1 && tps == 0 {
                        stats = String(format: "Prefill %.0f ms · streaming (%@)...", prefillMs, modeUsed)
                    } else {
                        let prefix = (phase == "thinking") ? "Thinking · " : ""
                        stats = String(format: "%@%.1f tok/s · %d tokens · mode=%@ · prefill %.0f ms", prefix, tps, genToks, modeUsed, prefillMs)
                        if let a = avgAcc { stats += String(format: " · avg %.2f tok/verify", a) }
                        if finishReason == "length" { stats += " · hit max length" }
                    }

                    await MainActor.run {
                        if let idx = self.chatMessages.firstIndex(where: { $0.id == assistantID }) {
                            if !thinkDelta.isEmpty { self.chatMessages[idx].thinking += thinkDelta }
                            if !contentDelta.isEmpty { self.chatMessages[idx].content += contentDelta }
                            self.chatMessages[idx].statsLine = stats
                            if finishReason != nil {
                                self.chatMessages[idx].isStreaming = false
                            }
                        }
                        if modeUsed == "dflash" {
                            self.chatServerHasDrafter = true
                        }
                        if let agb = activeGB {
                            let swapText = swapMB.map { String(format: ", swap %.0f MB", $0) } ?? ""
                            self.chatStatus = String(
                                format: "Muse Glimmer 1.5 (30B) READY (%@) · %.2f GB RAM (cache %.2f GB%@)",
                                modeUsed, agb, cacheGB ?? 0.0, swapText
                            )
                        }
                    }
                }

                await MainActor.run {
                    if let idx = self.chatMessages.firstIndex(where: { $0.id == assistantID }) {
                        self.chatMessages[idx].isStreaming = false
                        if self.chatMessages[idx].content.isEmpty && !self.chatMessages[idx].thinking.isEmpty {
                            self.chatMessages[idx].content = "(Reached max token limit while thinking — switch Think to Instant or increase length.)"
                        }
                    }
                    self.chatIsGenerating = false
                    self.chatStreamTask = nil
                }
            } catch is CancellationError {
                await MainActor.run {
                    if let idx = self.chatMessages.firstIndex(where: { $0.id == assistantID }) {
                        self.chatMessages[idx].isStreaming = false
                    }
                    self.chatIsGenerating = false
                    self.chatStreamTask = nil
                }
            } catch {
                let urlErr = error as? URLError
                let friendly: String
                switch urlErr?.code {
                case .cannotConnectToHost, .cannotFindHost, .networkConnectionLost:
                    friendly = "Could not reach local Muse 30B server (127.0.0.1:8089). Click \"Start Muse 30B\" first or run ./scripts/muse-server.sh.\n(\(error.localizedDescription))"
                case .timedOut:
                    friendly = "Muse 30B server timed out before replying. Try sending again or restarting the server.\n(\(error.localizedDescription))"
                default:
                    friendly = "Chat request failed: \(error.localizedDescription)"
                }
                await MainActor.run {
                    if let idx = self.chatMessages.firstIndex(where: { $0.id == assistantID }) {
                        self.chatMessages[idx].isStreaming = false
                        if self.chatMessages[idx].content.isEmpty {
                            self.chatMessages[idx].content = friendly
                            self.chatMessages[idx].statsLine = nil
                        }
                    }
                    self.chatIsGenerating = false
                    self.chatStreamTask = nil
                }
            }
        }
    }
}
