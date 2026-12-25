// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation
import Reference

enum CheckStatus: String, Codable, Sendable {
    case passed
    case failed
    case wrongNumbers = "wrong_numbers"
    case skipped
}

struct CheckResult: Codable, Sendable {
    let id: String
    let title: String
    let status: CheckStatus
    let summary: String
    let tolerance: String?
    let metrics: ErrorMetrics?
    let error: String?
    let details: [String: String]?

    init(
        id: String,
        title: String,
        status: CheckStatus,
        summary: String,
        tolerance: String? = nil,
        metrics: ErrorMetrics? = nil,
        error: String? = nil,
        details: [String: String]? = nil
    ) {
        self.id = id
        self.title = title
        self.status = status
        self.summary = summary
        self.tolerance = tolerance
        self.metrics = metrics
        self.error = error
        self.details = details
    }
}

struct MachineRecord: Codable, Sendable {
    let chip: String
    let memoryBytes: UInt64
    let macOSVersion: String
    let macOSBuild: String
    let sipStatus: String
    let swiftTarget: String
}

struct ProbeReport: Codable, Sendable {
    let timestampUTC: String
    let machine: MachineRecord
    let checks: [CheckResult]
    let weightUpdateSummary: String

    func toMarkdown() -> String {
        var lines: [String] = []
        lines.append("# Probe Report: \(machine.chip) — macOS \(machine.macOSVersion) (\(machine.macOSBuild))")
        lines.append("")
        lines.append("Generated: \(timestampUTC)")
        lines.append("")
        lines.append("## Machine")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        lines.append("| Chip | `\(machine.chip)` |")
        lines.append("| Memory | `\(machine.memoryBytes)` bytes (\(machine.memoryBytes / (1024 * 1024 * 1024)) GiB) |")
        lines.append("| macOS | `\(machine.macOSVersion)` (`\(machine.macOSBuild)`) |")
        lines.append("| SIP | `\(machine.sipStatus)` |")
        lines.append("| Target | `\(machine.swiftTarget)` |")
        lines.append("")
        lines.append("## Weight updates on this Mac")
        lines.append("")
        lines.append(weightUpdateSummary)
        lines.append("")
        lines.append("## Checks")
        lines.append("")
        lines.append("| Check | Status | Summary | Tolerance | Max err | Cosine |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for c in checks {
            let tol = c.tolerance ?? "—"
            let maxE = c.metrics.map { $0.hasNonFinite ? "non-finite" : String(format: "%.3e", $0.maxAbsError) } ?? "—"
            let cos = c.metrics.map { String(format: "%.6f", $0.cosineSimilarity) } ?? "—"
            let safeSummary = c.summary.replacingOccurrences(of: "|", with: "\\|")
            lines.append("| `\(c.id)` | **\(c.status.rawValue)** | \(safeSummary) | \(tol) | \(maxE) | \(cos) |")
        }
        let failures = checks.filter { $0.status == .failed || $0.status == .wrongNumbers }
        if !failures.isEmpty {
            lines.append("")
            lines.append("## Failures and mismatches")
            lines.append("")
            for f in failures {
                lines.append("### `\(f.id)` — \(f.title)")
                lines.append("- Status: `\(f.status.rawValue)`")
                lines.append("- Summary: \(f.summary)")
                if let err = f.error {
                    lines.append("- Error: `\(err)`")
                }
                if let det = f.details, !det.isEmpty {
                    for k in det.keys.sorted() {
                        lines.append("- \(k): `\(det[k]!)`")
                    }
                }
                lines.append("")
            }
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

enum MachineInfo {
    static func collect() -> MachineRecord {
        let chip = run("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"])
        let memStr = run("/usr/sbin/sysctl", ["-n", "hw.memsize"])
        let mem = UInt64(memStr) ?? 0
        let macVer = run("/usr/bin/sw_vers", ["-productVersion"])
        let macBuild = run("/usr/bin/sw_vers", ["-buildVersion"])
        let sip = run("/usr/bin/csrutil", ["status"])
        return MachineRecord(
            chip: chip.isEmpty ? "unknown" : chip,
            memoryBytes: mem,
            macOSVersion: macVer.isEmpty ? "unknown" : macVer,
            macOSBuild: macBuild.isEmpty ? "unknown" : macBuild,
            sipStatus: sip.isEmpty ? "unknown" : sip,
            swiftTarget: "arm64-apple-macosx"
        )
    }

    static func slug(_ s: String) -> String {
        s.lowercased()
            .replacingOccurrences(of: " ", with: "-")
            .filter { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }
    }

    private static func run(_ path: String, _ args: [String]) -> String {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.arguments = args
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = Pipe()
        do {
            try proc.run()
            proc.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        } catch {
            return ""
        }
    }
}
