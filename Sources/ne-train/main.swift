// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation
import HybridEngine

var modeStr = "hybrid"
var presetStr = "tiny2l"
var dataPath = "README.md"
var dataFormat: TokenDataset.Format = .byteLevel
var steps = 50
var gpuBatchSize = 4
var gpuMicroBatches = 1
var aneMicroBatches = 2
var lr: Float = 1e-3
var checkpointDir: String? = nil
var resume = false
var logPath: String? = nil
var driftEvery = 25
var loraRank = 8
var samplePrompt: String? = nil
var useFP8 = false
var teacherCheckpointDir: String? = nil
var cosineDecay = false
var minLR: Float? = nil
var valEvery = 0
var valSequences = 0

let argv = Array(CommandLine.arguments.dropFirst())
var i = 0
while i < argv.count {
    switch argv[i] {
    case "--mode": if i + 1 < argv.count { modeStr = argv[i + 1]; i += 1 }
    case "--preset": if i + 1 < argv.count { presetStr = argv[i + 1]; i += 1 }
    case "--data": if i + 1 < argv.count { dataPath = argv[i + 1]; i += 1 }
    case "--format":
        if i + 1 < argv.count {
            dataFormat = (argv[i + 1] == "uint16") ? .uint16Tokens : .byteLevel
            i += 1
        }
    case "--steps": if i + 1 < argv.count, let n = Int(argv[i + 1]) { steps = n; i += 1 }
    case "--gpu-batch": if i + 1 < argv.count, let n = Int(argv[i + 1]) { gpuBatchSize = n; i += 1 }
    case "--gpu-micro": if i + 1 < argv.count, let n = Int(argv[i + 1]) { gpuMicroBatches = n; i += 1 }
    case "--ane-micro": if i + 1 < argv.count, let n = Int(argv[i + 1]) { aneMicroBatches = n; i += 1 }
    case "--lr": if i + 1 < argv.count, let v = Float(argv[i + 1]) { lr = v; i += 1 }
    case "--ckpt": if i + 1 < argv.count { checkpointDir = argv[i + 1]; i += 1 }
    case "--resume": resume = true
    case "--log": if i + 1 < argv.count { logPath = argv[i + 1]; i += 1 }
    case "--drift-every": if i + 1 < argv.count, let n = Int(argv[i + 1]) { driftEvery = n; i += 1 }
    case "--lora-rank": if i + 1 < argv.count, let n = Int(argv[i + 1]) { loraRank = n; i += 1 }
    case "--sample": if i + 1 < argv.count { samplePrompt = argv[i + 1]; i += 1 }
    case "--fp8": useFP8 = true
    case "--teacher-checkpoint": if i + 1 < argv.count { teacherCheckpointDir = argv[i + 1]; i += 1 }
    case "--cosine": cosineDecay = true
    case "--min-lr": if i + 1 < argv.count, let v = Float(argv[i + 1]) { minLR = v; i += 1 }
    case "--val-every": if i + 1 < argv.count, let n = Int(argv[i + 1]) { valEvery = n; i += 1 }
    case "--val-seqs": if i + 1 < argv.count, let n = Int(argv[i + 1]) { valSequences = n; i += 1 }
    default: break
    }
    i += 1
}

guard let mode = TrainingMode(rawValue: modeStr.lowercased()) else {
    fputs("Unknown --mode '\(modeStr)'. Use ane|gpu|hybrid|qlora|distill\n", stderr)
    exit(1)
}
guard let config = LMModelConfig.preset(presetStr) else {
    fputs("Unknown --preset '\(presetStr)'. Use tiny2l|small50m|stories110m|qwen06b\n", stderr)
    exit(1)
}

let dataset = try TokenDataset(path: dataPath, format: dataFormat)
let opts = WholeChipTrainOptions(
    mode: mode,
    config: config,
    steps: steps,
    gpuBatchSize: gpuBatchSize,
    gpuMicroBatches: gpuMicroBatches,
    aneMicroBatches: aneMicroBatches,
    learningRate: lr,
    driftCheckEvery: driftEvery,
    checkpointEvery: max(10, steps / 2),
    checkpointDir: checkpointDir,
    resume: resume,
    logPath: logPath,
    loraRank: loraRank,
    useFP8: useFP8,
    teacherCheckpointDir: teacherCheckpointDir,
    cosineDecay: cosineDecay,
    minLearningRate: minLR ?? (lr * 0.1),
    valEvery: valEvery,
    valSequences: valSequences
)

print("WholeChip ne-train")
print("Mode: \(mode.rawValue)\(useFP8 ? " [Metal 4.1 Hardware FP8 E4M3 NAX]" : "") | Model: \(config.name) (\(config.numLayers)L, D=\(config.dim), H=\(config.heads), hidden=\(config.hidden), S=\(config.seq), V=\(config.vocabSize))")
print("Params: \(String(format: "%.2fM", Double(config.parameterCount) / 1e6)) | Dataset: \(dataset.tokens.count) tokens (\(dataset.format.rawValue))")

let trainer = try WholeChipTrainer(options: opts, dataset: dataset)
if mode == .distill {
    if let tDir = teacherCheckpointDir {
        print("Teacher: loaded trained checkpoint from \(tDir)")
    } else {
        print("Teacher: deterministic untrained init (seed=9001; pipeline throughput benchmark only — pass --teacher-checkpoint <dir> for trained-teacher distillation)")
    }
}
let summary = try trainer.run(onStep: { entry in
    if entry.step == 1 || entry.step % max(1, steps / 10) == 0 || entry.step == entry.totalSteps || entry.valLoss != nil {
        let driftStr = entry.driftCosine.map { String(format: " drift=%.5f", $0) } ?? ""
        let valStr = entry.valLoss.map { String(format: " val=%.4f", $0) } ?? ""
        print(String(
            format: "  step %4d/%d  loss=%.4f%@  %.2f ms/step  %.0f tok/s  (gpu=%.1fms[%d] ane=%.1fms[%d])%@",
            entry.step, entry.totalSteps, entry.loss, valStr, entry.msPerStep, entry.tokensPerSec,
            entry.gpuMs, entry.gpuMicroBatches, entry.aneMs, entry.aneMicroBatches, driftStr
        ))
    }
})

print("\n=== Summary ===")
print(String(format: "Mode: %@ | Steps: %d | Loss: %.4f -> %.4f (best %.4f)",
             summary.mode.rawValue, summary.stepsCompleted, summary.initialLoss, summary.finalLoss, summary.bestLoss))
if let vb = summary.valLossBefore, let va = summary.valLossAfter {
    print(String(format: "Held-out val loss: %.4f -> %.4f", vb, va))
}
print(String(format: "Median: %.2f ms/step | %.0f tok/s (GPU %.1f ms | ANE %.1f ms) | Wall %.2f s",
             summary.medianMsPerStep, summary.medianTokensPerSec, summary.medianGPUMs, summary.medianANEMs,
             summary.totalElapsedMs / 1000.0))

if let prompt = samplePrompt, config.vocabSize == 256 {
    let promptBytes = Array(prompt.utf8).map { Int($0) }
    let generated = try trainer.sampleTokens(prompt: promptBytes, maxNewTokens: 48)
    let text = String(decoding: generated.map { UInt8(clamping: $0) }, as: UTF8.self)
    print("\nSample: \(text)")
}
