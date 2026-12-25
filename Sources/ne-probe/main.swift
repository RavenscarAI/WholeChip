// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation

var outputDir = "docs/results"
var skipCompileLoop = false
var runWholeChip = false
var runMuseBench = false
var wholeChipTrials = 3

let args = Array(CommandLine.arguments.dropFirst())
var i = 0
while i < args.count {
    switch args[i] {
    case "--output-dir":
        if i + 1 < args.count {
            outputDir = args[i + 1]
            i += 1
        }
    case "--skip-compile-loop":
        skipCompileLoop = true
    case "--whole-chip":
        runWholeChip = true
    case "--muse-bench":
        runMuseBench = true
    case "--trials":
        if i + 1 < args.count, let t = Int(args[i + 1]), t > 0 {
            wholeChipTrials = t
            i += 1
        }
    default:
        break
    }
    i += 1
}

let machine = MachineInfo.collect()
let formatter = ISO8601DateFormatter()
let timestamp = formatter.string(from: Date())
let outURL = URL(fileURLWithPath: outputDir)
try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)

if runMuseBench {
    try MuseSiliconBench.run(machine: machine)
    exit(0)
}

if runWholeChip {
    print("WholeChip ne-probe --whole-chip")
    print("Chip: \(machine.chip) | macOS \(machine.macOSVersion) (\(machine.macOSBuild)) | SIP: \(machine.sipStatus)")
    let report = try WholeChipBench.run(machine: machine, trials: wholeChipTrials)
    let baseName = "whole-chip-\(MachineInfo.slug(machine.chip))-\(MachineInfo.slug(machine.macOSBuild))"
    let jsonEncoder = JSONEncoder()
    jsonEncoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let jsonPath = outURL.appendingPathComponent("\(baseName).json")
    try jsonEncoder.encode(report).write(to: jsonPath, options: .atomic)
    let mdPath = outURL.appendingPathComponent("\(baseName).md")
    try report.toMarkdown().write(to: mdPath, atomically: true, encoding: .utf8)
    print(String(format: "\nMedian: GPU=%.2f | ANE=%.2f | CPU=%.2f | G+A=%.2f (%.2fx) | G+A+C=%.2f (%.2fx)",
                 report.medianGPUSolo, report.medianANESolo, report.medianCPUSolo,
                 report.medianGPUPlusANE, report.multiplierGPUPlusANE,
                 report.medianAllThree, report.multiplierAllThree))
    if let fS = report.medianFP8NAXSolo, let fAll = report.medianFP8NAXAllThree, let mult = report.multiplierFP8NAXAllThreeVsFP16GPU {
        print(String(format: "Metal 4.1 NAX FP8: FP8 Solo=%.2f TF | FP8+ANE+CPU=%.2f TF (%.2fx vs FP16 GPU!)", fS, fAll, mult))
    }
    print("Wrote \(jsonPath.path)")
    print("Wrote \(mdPath.path)")
    exit(0)
}

print("WholeChip ne-probe")
print("Chip: \(machine.chip) | macOS \(machine.macOSVersion) (\(machine.macOSBuild)) | SIP: \(machine.sipStatus)")
print("Running checks...")

let checks = ProbeChecks.runAll(skipCompileLoop: skipCompileLoop)
let weightSummary = ProbeChecks.summarizeWeightUpdates(from: checks)

for c in checks {
    print("  [\(c.status.rawValue.uppercased())] \(c.id): \(c.summary)")
    if let err = c.error {
        print("      error: \(err)")
    }
}

let report = ProbeReport(
    timestampUTC: timestamp,
    machine: machine,
    checks: checks,
    weightUpdateSummary: weightSummary
)

let baseName = "probe-\(MachineInfo.slug(machine.chip))-\(MachineInfo.slug(machine.macOSBuild))"
let jsonEncoder = JSONEncoder()
jsonEncoder.outputFormatting = [.prettyPrinted, .sortedKeys]
let jsonData = try jsonEncoder.encode(report)
let jsonPath = outURL.appendingPathComponent("\(baseName).json")
try jsonData.write(to: jsonPath, options: .atomic)

let mdPath = outURL.appendingPathComponent("\(baseName).md")
try report.toMarkdown().write(to: mdPath, atomically: true, encoding: .utf8)

print("\nWrote \(jsonPath.path)")
print("Wrote \(mdPath.path)")
