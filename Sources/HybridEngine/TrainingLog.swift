// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation

public enum TrainingMode: String, Codable, Sendable {
    case ane
    case gpu
    case hybrid
    case qlora
    case distill
}

/// One JSON line written per optimizer step — shared between `ne-train` CLI and the SwiftUI Mac app.
public struct StepLogEntry: Codable, Sendable {
    public let timestampUTC: String
    public let step: Int
    public let totalSteps: Int
    public let mode: TrainingMode
    public let loss: Float
    public let valLoss: Float?
    public let msPerStep: Double
    public let tokensPerSec: Double
    public let gpuMs: Double
    public let aneMs: Double
    public let gpuMicroBatches: Int
    public let aneMicroBatches: Int
    public let learningRate: Float
    public let driftCosine: Double?
    public let checkpointPath: String?

    public init(
        timestampUTC: String,
        step: Int,
        totalSteps: Int,
        mode: TrainingMode,
        loss: Float,
        valLoss: Float? = nil,
        msPerStep: Double,
        tokensPerSec: Double,
        gpuMs: Double,
        aneMs: Double,
        gpuMicroBatches: Int,
        aneMicroBatches: Int,
        learningRate: Float,
        driftCosine: Double? = nil,
        checkpointPath: String? = nil
    ) {
        self.timestampUTC = timestampUTC
        self.step = step
        self.totalSteps = totalSteps
        self.mode = mode
        self.loss = loss
        self.valLoss = valLoss
        self.msPerStep = msPerStep
        self.tokensPerSec = tokensPerSec
        self.gpuMs = gpuMs
        self.aneMs = aneMs
        self.gpuMicroBatches = gpuMicroBatches
        self.aneMicroBatches = aneMicroBatches
        self.learningRate = learningRate
        self.driftCosine = driftCosine
        self.checkpointPath = checkpointPath
    }
}

public final class JSONLLogger: @unchecked Sendable {
    private let url: URL
    private let encoder: JSONEncoder

    public init(path: String) throws {
        self.url = URL(fileURLWithPath: path)
        self.encoder = JSONEncoder()
        self.encoder.outputFormatting = [.sortedKeys]
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
    }

    public func append(_ entry: StepLogEntry) throws {
        var line = try encoder.encode(entry)
        line.append(0x0A)
        let fh = try FileHandle(forWritingTo: url)
        defer { try? fh.close() }
        try fh.seekToEnd()
        try fh.write(contentsOf: line)
    }
}

public struct CheckpointState: Codable, Sendable {
    public let step: Int
    public let mode: TrainingMode
    public let config: LMModelConfig
    public let lastLoss: Float
    public let bestLoss: Float
    public let learningRate: Float
}
