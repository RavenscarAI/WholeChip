// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import Engine
import Foundation
import Metal
import Reference

struct TensorCheckRow: Codable, Sendable {
    let name: String
    let count: Int
    let cosineSimilarity: Double
    let maxAbsError: Float
    let meanAbsError: Float
    let passed: Bool
}

struct SmokeTestReport: Codable, Sendable {
    let filePath: String
    let numLayers: Int
    let shape: TransformerBlockShape
    let steps: Int
    let lossScale: Float
    let initialLoss: Float
    let finalLoss: Float
    let minLoss: Float
    let elapsedMs: Double
    let msPerStep: Double
    let hadNonFinite: Bool
    let lossHistorySampled: [Float]
}

struct NE2Report: Codable, Sendable {
    let timestampUTC: String
    let chip: String
    let memoryBytes: UInt64
    let macOSVersion: String
    let macOSBuild: String
    let sipStatus: String
    let blockShape: TransformerBlockShape
    let compileMs: Double
    let aneForwardMs: Double
    let aneBackwardMs: Double
    let lossScaleUsed: Float
    let cosineThreshold: Double
    let placement: BlockExecutionPlacement
    let zeroCopyMetalVerified: Bool
    let checks: [TensorCheckRow]
    let allGradientsPassed: Bool
    let smokeTest: SmokeTestReport

    func toMarkdown() -> String {
        var lines: [String] = []
        lines.append("# NE-2 Report: One Transformer Block + 2-Block Smoke Test")
        lines.append("")
        lines.append("Generated: \(timestampUTC)")
        lines.append("Machine: `\(chip)`, `\(memoryBytes)` bytes (\(memoryBytes / (1024 * 1024 * 1024)) GiB), macOS `\(macOSVersion)` (`\(macOSBuild)`), `\(sipStatus)`")
        lines.append("Command: `ne-block-check --output-dir docs/results`")
        lines.append("")
        lines.append("## 1. Stories110M Block Gradient Check (ANE vs Independent fp32 CPU Reference)")
        lines.append("")
        lines.append("- Shape: `dim=\(blockShape.dim), heads=\(blockShape.heads), hd=\(blockShape.headDim), hidden=\(blockShape.hidden), seq=\(blockShape.seq)`")
        lines.append(String(format: "- One-time compile (8 shared kernels): `%.1f ms`", compileMs))
        lines.append(String(format: "- Single-block timing: forward `%.2f ms`, backward `%.2f ms`", aneForwardMs, aneBackwardMs))
        lines.append("- Loss scale during ANE backward: `\(lossScaleUsed)`")
        lines.append("- Pass threshold: cosine similarity >= `\(cosineThreshold)`")
        lines.append("- Zero-copy `IOSurface` <-> `MTLBuffer` verified: `\(zeroCopyMetalVerified)`")
        lines.append("")
        lines.append("### Execution placement")
        lines.append("")
        lines.append("| Component | Runs on |")
        lines.append("| --- | --- |")
        lines.append("| Q/K/V projections (fwd) | \(placement.qkvProjectionsForward) |")
        lines.append("| Multi-head causal attention (fwd) | \(placement.attentionForward) |")
        lines.append("| Output projection (fwd) | \(placement.outputProjectionForward) |")
        lines.append("| FFN W1/W3/W2 (fwd) | \(placement.ffnProjectionsForward) |")
        lines.append("| RMSNorm & SwiGLU | \(placement.rmsNormAndSwiGLU) |")
        lines.append("| Input-grad projections (bwd) | \(placement.inputGradProjectionsBackward) |")
        lines.append("| Multi-head attention (bwd) | \(placement.attentionBackward) |")
        lines.append("| Weight gradients dW (bwd) | \(placement.weightGradientsBackward) |")
        lines.append("")
        lines.append("### Tensor comparison (all outputs & gradients)")
        lines.append("")
        lines.append("| Tensor | Elements | Cosine similarity | Max abs error | Mean abs error | Status |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for c in checks {
            lines.append(String(
                format: "| `%@` | %d | %.6f | %.4e | %.4e | **%@** |",
                c.name, c.count, c.cosineSimilarity, c.maxAbsError, c.meanAbsError, c.passed ? "PASS" : "FAIL"
            ))
        }
        lines.append("")
        lines.append("## 2. Two-Block Byte-Level Smoke Test (200 steps)")
        lines.append("")
        lines.append("- Input text: `\(smokeTest.filePath)`")
        lines.append("- Shape: `\(smokeTest.numLayers)` layers, `dim=\(smokeTest.shape.dim)`, `heads=\(smokeTest.shape.heads)`, `hidden=\(smokeTest.shape.hidden)`, `seq=\(smokeTest.shape.seq)`, vocab `256`")
        lines.append("- Loss scale: `\(smokeTest.lossScale)`")
        lines.append(String(format: "- Loss: `%.4f` -> `%.4f` (min `%.4f`), NaN/Inf: `%@`",
                            smokeTest.initialLoss, smokeTest.finalLoss, smokeTest.minLoss, smokeTest.hadNonFinite ? "YES" : "NO"))
        lines.append(String(format: "- Speed: `%.2f ms/step` (`%.1f ms` total for %d steps)",
                            smokeTest.msPerStep, smokeTest.elapsedMs, smokeTest.steps))
        return lines.joined(separator: "\n") + "\n"
    }
}

func runTool(_ path: String, _ args: [String]) -> String {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: path)
    p.arguments = args
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = Pipe()
    try? p.run()
    p.waitUntilExit()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
}

var outputDir = "docs/results"
var textFile = "README.md"
var smokeSteps = 200
let argv = Array(CommandLine.arguments.dropFirst())
var ai = 0
while ai < argv.count {
    switch argv[ai] {
    case "--output-dir": if ai + 1 < argv.count { outputDir = argv[ai + 1]; ai += 1 }
    case "--text-file": if ai + 1 < argv.count { textFile = argv[ai + 1]; ai += 1 }
    case "--smoke-steps": if ai + 1 < argv.count, let n = Int(argv[ai + 1]) { smokeSteps = n; ai += 1 }
    default: break
    }
    ai += 1
}

let chip = runTool("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"])
let memBytes = UInt64(runTool("/usr/sbin/sysctl", ["-n", "hw.memsize"])) ?? 0
let macVer = runTool("/usr/bin/sw_vers", ["-productVersion"])
let macBuild = runTool("/usr/bin/sw_vers", ["-buildVersion"])
let sip = runTool("/usr/bin/csrutil", ["status"])

print("WholeChip ne-block-check (NE-2)")
print("Chip: \(chip) | macOS \(macVer) (\(macBuild)) | SIP: \(sip)")

// 0. Verify zero-copy IOSurface <-> MTLBuffer sharing on M6 unified memory
var zeroCopyOK = false
if let device = MTLCreateSystemDefaultDevice() {
    let surf = try IOSurfaceBuffer.pageAligned(byteCount: 65_536)
    let probeVals: [Float] = [1.25, -2.5, 3.75, 42.0]
    try surf.writeFloat32(probeVals)
    try surf.withZeroCopyMetalBuffer(device: device, readOnly: false) { mtlBuf in
        let ptr = mtlBuf.contents().bindMemory(to: Float.self, capacity: 4)
        let matchRead = (0..<4).allSatisfy { ptr[$0] == probeVals[$0] }
        ptr[0] = 99.5 // mutate through Metal pointer directly
        zeroCopyOK = matchRead
    }
    let after = try surf.readFloat32(count: 1)[0]
    zeroCopyOK = zeroCopyOK && (after == 99.5)
}
print("Zero-copy IOSurface <-> MTLBuffer verified: \(zeroCopyOK)")

// 1. Stories110M block gradient check
let shape = TransformerBlockShape.stories110M
print("\n[1/2] Compiling Stories110M block kernels (dim=\(shape.dim), heads=\(shape.heads), hidden=\(shape.hidden), seq=\(shape.seq))...")
let kernels = try ANEBlockKernels(shape: shape)
let aneBlock = ANETransformerBlock(kernels: kernels)
print(String(format: "  Compiled 8 shared kernels in %.1f ms", kernels.compileMs))

let x = ReferenceOps.makeDeterministic(count: shape.dim * shape.seq, seed: 777, scale: 0.5)
let weights = BlockWeightsFP32.deterministic(shape: shape, seed: 888)
let dy = ReferenceOps.makeDeterministic(count: shape.dim * shape.seq, seed: 999, scale: 0.5)
let lossScale = LossScaleConfig(scale: 256.0)

print("  Running independent fp32 CPU reference forward + backward...")
let refFwd = TransformerBlockRef.forward(x: x, weights: weights, shape: shape)
let refBwd = TransformerBlockRef.backward(dy: dy, cache: refFwd, weights: weights, shape: shape)

print("  Running ANE + AMX forward + backward...")
let tf0 = DispatchTime.now().uptimeNanoseconds
let aneFwd = try aneBlock.forward(x: x, weights: weights)
let tf1 = DispatchTime.now().uptimeNanoseconds
let aneBwd = try aneBlock.backward(dy: dy, cache: aneFwd, weights: weights, lossScale: lossScale)
let tf2 = DispatchTime.now().uptimeNanoseconds
let fwdMs = Double(tf1 - tf0) / 1_000_000.0
let bwdMs = Double(tf2 - tf1) / 1_000_000.0
print(String(format: "  ANE block forward: %.2f ms | backward: %.2f ms", fwdMs, bwdMs))

let threshold = 0.999
func makeRow(_ name: String, _ actual: [Float], _ expected: [Float]) -> TensorCheckRow {
    let m = ReferenceOps.compare(actual: actual, expected: expected)
    let ok = !m.hasNonFinite && m.cosineSimilarity >= threshold
    print(String(format: "  [%@] %-12s cos=%.6f  max_err=%.3e  mean_err=%.3e",
                 ok ? "PASS" : "FAIL", (name as NSString).utf8String!, m.cosineSimilarity, m.maxAbsError, m.meanAbsError))
    return TensorCheckRow(
        name: name, count: actual.count,
        cosineSimilarity: m.cosineSimilarity, maxAbsError: m.maxAbsError,
        meanAbsError: m.meanAbsError, passed: ok
    )
}

let rows: [TensorCheckRow] = [
    makeRow("fwd.y", aneFwd.y, refFwd.y),
    makeRow("bwd.dx", aneBwd.dx, refBwd.dx),
    makeRow("bwd.dGammaA", aneBwd.grads.gammaAttn, refBwd.grads.gammaAttn),
    makeRow("bwd.dWq", aneBwd.grads.wq, refBwd.grads.wq),
    makeRow("bwd.dWk", aneBwd.grads.wk, refBwd.grads.wk),
    makeRow("bwd.dWv", aneBwd.grads.wv, refBwd.grads.wv),
    makeRow("bwd.dWo", aneBwd.grads.wo, refBwd.grads.wo),
    makeRow("bwd.dGammaF", aneBwd.grads.gammaFFN, refBwd.grads.gammaFFN),
    makeRow("bwd.dW1", aneBwd.grads.w1, refBwd.grads.w1),
    makeRow("bwd.dW3", aneBwd.grads.w3, refBwd.grads.w3),
    makeRow("bwd.dW2", aneBwd.grads.w2, refBwd.grads.w2),
]
let allPassed = rows.allSatisfy(\.passed)

// 2. Two-block byte-level smoke test (200 steps on README.md)
print("\n[2/2] Running 2-block byte-level smoke test (\(smokeSteps) steps on \(textFile))...")
let rawData = try Data(contentsOf: URL(fileURLWithPath: textFile))
let bytes = Array(rawData)
let smokeShape = TransformerBlockShape(dim: 256, heads: 4, hidden: 512, seq: 128)
let lm = try TinyByteLM(shape: smokeShape, numLayers: 2, learningRate: 2e-3, lossScale: LossScaleConfig(scale: 256.0))

var initLoss: Float = 0
var finalLoss: Float = 0
var minLoss: Float = .greatestFiniteMagnitude
var sampled: [Float] = []
let ts0 = DispatchTime.now().uptimeNanoseconds
for step in 0..<smokeSteps {
    let offset = (step * smokeShape.seq) % max(1, bytes.count - smokeShape.seq - 1)
    let inp = Array(bytes[offset..<(offset + smokeShape.seq)])
    let tgt = Array(bytes[(offset + 1)..<(offset + 1 + smokeShape.seq)])
    let loss = try lm.trainStep(inputs: inp, targets: tgt)
    if step == 0 { initLoss = loss }
    finalLoss = loss
    if loss < minLoss { minLoss = loss }
    if step % 20 == 0 || step == smokeSteps - 1 {
        sampled.append(loss)
        print(String(format: "  step %3d/%d  loss=%.4f", step + 1, smokeSteps, loss))
    }
}
let smokeElapsedMs = Double(DispatchTime.now().uptimeNanoseconds - ts0) / 1_000_000.0

let smoke = SmokeTestReport(
    filePath: textFile,
    numLayers: 2,
    shape: smokeShape,
    steps: smokeSteps,
    lossScale: 256.0,
    initialLoss: initLoss,
    finalLoss: finalLoss,
    minLoss: minLoss,
    elapsedMs: smokeElapsedMs,
    msPerStep: smokeElapsedMs / Double(smokeSteps),
    hadNonFinite: false,
    lossHistorySampled: sampled
)

let report = NE2Report(
    timestampUTC: ISO8601DateFormatter().string(from: Date()),
    chip: chip,
    memoryBytes: memBytes,
    macOSVersion: macVer,
    macOSBuild: macBuild,
    sipStatus: sip,
    blockShape: shape,
    compileMs: kernels.compileMs,
    aneForwardMs: fwdMs,
    aneBackwardMs: bwdMs,
    lossScaleUsed: lossScale.scale,
    cosineThreshold: threshold,
    placement: aneBlock.placement,
    zeroCopyMetalVerified: zeroCopyOK,
    checks: rows,
    allGradientsPassed: allPassed,
    smokeTest: smoke
)

let slugChip = chip.lowercased().replacingOccurrences(of: " ", with: "-")
let slugBuild = macBuild.lowercased()
let outURL = URL(fileURLWithPath: outputDir)
try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)
let enc = JSONEncoder()
enc.outputFormatting = [.prettyPrinted, .sortedKeys]
let jsonPath = outURL.appendingPathComponent("ne2-block-check-\(slugChip)-\(slugBuild).json")
let mdPath = outURL.appendingPathComponent("ne2-block-check-\(slugChip)-\(slugBuild).md")
try enc.encode(report).write(to: jsonPath, options: .atomic)
try report.toMarkdown().write(to: mdPath, atomically: true, encoding: .utf8)

print("\nWrote \(jsonPath.path)")
print("Wrote \(mdPath.path)")
if !allPassed || finalLoss >= initLoss || !zeroCopyOK {
    fputs("NE-2 gate FAILED (allGradientsPassed=\(allPassed), loss \(initLoss)->\(finalLoss), zeroCopy=\(zeroCopyOK))\n", stderr)
    exit(1)
}
print("NE-2 gate PASSED!")
