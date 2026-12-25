// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation

public struct DecodeStats: Codable, Sendable {
    public let tokensGenerated: Int
    public let elapsedMs: Double
    public let tokensPerSec: Double
    public let targetForwardCalls: Int
    public let draftTokensProposed: Int
    public let draftTokensAccepted: Int
    public let acceptanceRate: Double
    public let avgTokensPerVerify: Double
}

/// Lossless Whole-Chip Speculative Decoder:
/// - Baseline: standard Metal GPU autoregressive decode (`1` token per target forward call).
/// - Speculative: ANE drafts `K` tokens -> Metal GPU verifies all `K + 1` tokens in ONE parallel pass.
/// Greedy output is mathematically guaranteed 100% token-for-token identical to Target-Only decode.
public final class SpeculativeDecoder {
    public let target: MetalKVCacheModel
    public let draft: DraftTokenProposer

    public init(target: MetalKVCacheModel, draft: DraftTokenProposer) {
        self.target = target
        self.draft = draft
    }

    /// Standard Target-Only greedy decode on Metal GPU (baseline).
    public func generateTargetOnly(prompt: [Int], maxNewTokens: Int) throws -> (tokens: [Int], stats: DecodeStats) {
        precondition(!prompt.isEmpty)
        var out = prompt
        var pos = 0

        // Prefill prompt except last token in batches
        if prompt.count > 1 {
            let prefix = Array(prompt.dropLast())
            var idx = 0
            while idx < prefix.count {
                let end = min(idx + target.maxBatchTokens, prefix.count)
                let chunk = Array(prefix[idx..<end])
                _ = try target.forwardStep(tokens: chunk, startPos: pos)
                pos += chunk.count
                idx = end
            }
        }

        var lastTok = prompt.last!
        var calls = 0
        let t0 = DispatchTime.now().uptimeNanoseconds

        for _ in 0..<maxNewTokens {
            let (argmax, _) = try target.forwardStep(tokens: [lastTok], startPos: pos)
            calls += 1
            pos += 1
            let nextTok = argmax[0]
            out.append(nextTok)
            lastTok = nextTok
        }

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        let stats = DecodeStats(
            tokensGenerated: maxNewTokens,
            elapsedMs: elapsedMs,
            tokensPerSec: Double(maxNewTokens) / (elapsedMs / 1000.0),
            targetForwardCalls: calls,
            draftTokensProposed: 0,
            draftTokensAccepted: 0,
            acceptanceRate: 0,
            avgTokensPerVerify: 1.0
        )
        return (out, stats)
    }

    /// Lossless Whole-Chip Speculative greedy decode (ANE draft + Metal GPU parallel verify).
    public func generateSpeculative(prompt: [Int], maxNewTokens: Int, draftK: Int = 5) throws -> (tokens: [Int], stats: DecodeStats) {
        precondition(!prompt.isEmpty && draftK >= 1)
        var out = prompt
        var pos = 0

        // Prefill prefix on both target (GPU) and draft (ANE)
        if prompt.count > 1 {
            let prefix = Array(prompt.dropLast())
            var idx = 0
            while idx < prefix.count {
                let end = min(idx + target.maxBatchTokens, prefix.count)
                let chunk = Array(prefix[idx..<end])
                _ = try target.forwardStep(tokens: chunk, startPos: pos)
                pos += chunk.count
                idx = end
            }
            try draft.prefill(tokens: prefix)
        } else {
            draft.reset()
        }

        var lastTok = prompt.last!
        var generated = 0
        var verifyCalls = 0
        var proposedTotal = 0
        var acceptedTotal = 0

        let t0 = DispatchTime.now().uptimeNanoseconds

        while generated < maxNewTokens {
            let remaining = maxNewTokens - generated
            let k = min(draftK, remaining - 1, target.maxBatchTokens - 1)
            if k <= 0 {
                // Final single token
                let (argmax, _) = try target.forwardStep(tokens: [lastTok], startPos: pos)
                verifyCalls += 1
                pos += 1
                let nextTok = argmax[0]
                out.append(nextTok)
                lastTok = nextTok
                generated += 1
                break
            }

            // 1. Draft K tokens on the Neural Engine
            let draftToks = try draft.draftNext(from: lastTok, startPos: pos, count: k)
            proposedTotal += draftToks.count

            // 2. Verify [lastTok, draft_0, ..., draft_{k-1}] in ONE parallel Metal GPU pass!
            var verifyBatch = [lastTok]
            verifyBatch.append(contentsOf: draftToks)
            let (targetArgmax, _) = try target.forwardStep(tokens: verifyBatch, startPos: pos)
            verifyCalls += 1

            // 3. Lossless greedy acceptance check
            var accepted = 0
            for i in 0..<draftToks.count {
                if targetArgmax[i] == draftToks[i] {
                    out.append(draftToks[i])
                    accepted += 1
                    generated += 1
                } else {
                    // First mismatch: emit target's exact correction token and stop!
                    let corr = targetArgmax[i]
                    out.append(corr)
                    generated += 1
                    pos += accepted + 1
                    lastTok = corr
                    acceptedTotal += accepted
                    // Note: KV cache positions past `pos` will be overwritten cleanly on the next call!
                    break
                }
            }
            if accepted == draftToks.count {
                // All K draft tokens matched! Also accept the bonus (K+1)-th token from targetArgmax[K]!
                acceptedTotal += accepted
                pos += accepted + 1
                if generated < maxNewTokens {
                    let bonus = targetArgmax[draftToks.count]
                    out.append(bonus)
                    generated += 1
                    lastTok = bonus
                } else {
                    lastTok = draftToks.last!
                }
            }
        }

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        let accRate = proposedTotal > 0 ? Double(acceptedTotal) / Double(proposedTotal) : 0
        let stats = DecodeStats(
            tokensGenerated: generated,
            elapsedMs: elapsedMs,
            tokensPerSec: Double(generated) / (elapsedMs / 1000.0),
            targetForwardCalls: verifyCalls,
            draftTokensProposed: proposedTotal,
            draftTokensAccepted: acceptedTotal,
            acceptanceRate: accRate,
            avgTokensPerVerify: verifyCalls > 0 ? Double(generated) / Double(verifyCalls) : 0
        )
        return (out, stats)
    }
}
