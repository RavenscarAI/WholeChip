// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation
import Reference

/// Full language-model configuration (serializable to JSON config files).
public struct LMModelConfig: Codable, Equatable, Sendable {
    public let name: String
    public let numLayers: Int
    public let dim: Int
    public let heads: Int
    public let hidden: Int
    public let seq: Int
    public let vocabSize: Int
    public let rmsEps: Float

    public var blockShape: TransformerBlockShape {
        TransformerBlockShape(dim: dim, heads: heads, hidden: hidden, seq: seq, rmsEps: rmsEps)
    }

    public var parameterCount: Int {
        let perLayer = 2 * dim + 4 * dim * dim + 3 * hidden * dim
        return numLayers * perLayer + dim + 2 * vocabSize * dim
    }

    public init(
        name: String,
        numLayers: Int,
        dim: Int,
        heads: Int,
        hidden: Int,
        seq: Int,
        vocabSize: Int,
        rmsEps: Float = 1e-5
    ) {
        self.name = name
        self.numLayers = numLayers
        self.dim = dim
        self.heads = heads
        self.hidden = hidden
        self.seq = seq
        self.vocabSize = vocabSize
        self.rmsEps = rmsEps
    }

    public static let stories110M = LMModelConfig(
        name: "Stories110M", numLayers: 12, dim: 768, heads: 12, hidden: 2048, seq: 256, vocabSize: 32_000
    )

    public static let small50M = LMModelConfig(
        name: "WholeChip-50M", numLayers: 8, dim: 512, heads: 8, hidden: 1536, seq: 256, vocabSize: 32_000
    )

    public static let tiny2L = LMModelConfig(
        name: "TinyByte2L", numLayers: 2, dim: 256, heads: 4, hidden: 512, seq: 128, vocabSize: 256
    )

    public static let qwen06BShape = LMModelConfig(
        name: "Qwen3-0.6B-MHA", numLayers: 28, dim: 1024, heads: 16, hidden: 3072, seq: 256, vocabSize: 32_000
    )

    public static func preset(_ name: String) -> LMModelConfig? {
        switch name.lowercased() {
        case "stories110m", "110m": return .stories110M
        case "small50m", "50m": return .small50M
        case "tiny2l", "tiny": return .tiny2L
        case "qwen06b", "0.6b": return .qwen06BShape
        default: return nil
        }
    }
}

/// Token dataset supporting pretokenized `uint16` shards (TinyStories) and raw UTF-8 byte files.
/// Automatically reserves the final 5% of tokens as held-out validation data.
public final class TokenDataset: @unchecked Sendable {
    public enum Format: String, Codable, Sendable {
        case uint16Tokens
        case byteLevel
    }

    public let format: Format
    public let tokens: [Int]
    public let trainCount: Int
    public let valStart: Int
    public let vocabSize: Int

    public init(path: String, format: Format) throws {
        self.format = format
        let data = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
        switch format {
        case .uint16Tokens:
            let count = data.count / 2
            var arr = [Int](repeating: 0, count: count)
            var maxTok = 0
            data.withUnsafeBytes { raw in
                let ptr = raw.bindMemory(to: UInt16.self)
                for i in 0..<count {
                    let v = Int(UInt16(littleEndian: ptr[i]))
                    arr[i] = v
                    if v > maxTok { maxTok = v }
                }
            }
            self.tokens = arr
            self.vocabSize = max(32_000, maxTok + 1)
        case .byteLevel:
            self.tokens = data.map { Int($0) }
            self.vocabSize = 256
        }
        let split = max(1, Int(Double(tokens.count) * 0.95))
        self.trainCount = split
        self.valStart = min(split, max(0, tokens.count - 512))
    }

    public func batch(
        step: Int,
        microBatchIndex: Int,
        seq: Int,
        sequencesPerStep: Int = 1,
        validation: Bool = false
    ) -> (inputs: [Int], targets: [Int]) {
        let base = validation ? valStart : 0
        let span = max(1, (validation ? (tokens.count - valStart) : trainCount) - seq - 1)
        let effectiveStepStride = max(1, sequencesPerStep)
        let strideStep = (step * effectiveStepStride + microBatchIndex) * seq
        let offset = base + (strideStep % span)
        let inputs = Array(tokens[offset..<(offset + seq)])
        let targets = Array(tokens[(offset + 1)..<(offset + 1 + seq)])
        return (inputs, targets)
    }

    /// Number of non-overlapping validation sequences available in the held-out 5% split.
    public func validationSequenceCount(seq: Int) -> Int {
        max(1, (tokens.count - valStart - 1) / max(1, seq))
    }
}
