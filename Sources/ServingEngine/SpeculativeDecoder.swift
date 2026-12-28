// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation
import os

public struct DecodeStats: Codable, Sendable {
    public let tokensGenerated: Int
    public let elapsedMs: Double
    public let tokensPerSec: Double
    public let targetForwardCalls: Int
    public let draftTokensProposed: Int
    public let draftTokensAccepted: Int
    public let acceptanceRate: Double
    public let avgTokensPerVerify: Double
    public let draftMs: Double
    public let verifyMs: Double
    public let prefetchHits: Int

    public init(
        tokensGenerated: Int,
        elapsedMs: Double,
        tokensPerSec: Double,
        targetForwardCalls: Int,
        draftTokensProposed: Int,
        draftTokensAccepted: Int,
        acceptanceRate: Double,
        avgTokensPerVerify: Double,
        draftMs: Double = 0,
        verifyMs: Double = 0,
        prefetchHits: Int = 0
    ) {
        self.tokensGenerated = tokensGenerated
        self.elapsedMs = elapsedMs
        self.tokensPerSec = tokensPerSec
        self.targetForwardCalls = targetForwardCalls
        self.draftTokensProposed = draftTokensProposed
        self.draftTokensAccepted = draftTokensAccepted
        self.acceptanceRate = acceptanceRate
        self.avgTokensPerVerify = avgTokensPerVerify
        self.draftMs = draftMs
        self.verifyMs = verifyMs
        self.prefetchHits = prefetchHits
    }
}

/// Lossless Whole-Chip Speculative Decoder:
/// - Baseline: standard Metal GPU autoregressive decode (`1` token per target forward call).
/// - Speculative: ANE drafts `K` tokens -> Metal GPU verifies all `K + 1` tokens in ONE parallel pass,
///   overlapping asynchronous ANE speculative next-block prefetch concurrently with Metal GPU verification!
/// Greedy output is mathematically guaranteed 100% token-for-token identical to Target-Only decode.
public final class SpeculativeDecoder {
    public let target: MetalKVCacheModel
    public let draft: DraftTokenProposer
    private let prefetchQueue = DispatchQueue(label: "wholechip.ane.prefetch", qos: .userInteractive)

    public init(target: MetalKVCacheModel, draft: DraftTokenProposer) {
        self.target = target
        self.draft = draft
    }

    /// Standard Target-Only greedy decode on Metal GPU (baseline).
    public func generateTargetOnly(prompt: [Int], maxNewTokens: Int) throws -> (tokens: [Int], stats: DecodeStats) {
        precondition(!prompt.isEmpty)
        var out = prompt
        out.reserveCapacity(prompt.count + maxNewTokens)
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
            avgTokensPerVerify: 1.0,
            draftMs: 0,
            verifyMs: elapsedMs,
            prefetchHits: 0
        )
        return (out, stats)
    }

    /// Lossless Whole-Chip Speculative greedy decode (ANE draft || Metal GPU parallel verify).
    public func generateSpeculative(prompt: [Int], maxNewTokens: Int, draftK: Int = 5) throws -> (tokens: [Int], stats: DecodeStats) {
        precondition(!prompt.isEmpty && draftK >= 1)
        var out = prompt
        out.reserveCapacity(prompt.count + maxNewTokens)
        var pos = 0

        // Prefill prefix on both target (GPU) and draft (ANE) concurrently when draft is Sendable!
        if prompt.count > 1 {
            let prefix = Array(prompt.dropLast())
            if let asyncDraft = draft as? SpeculativePrefetchDraftProposer {
                let group = DispatchGroup()
                let errBox = OSAllocatedUnfairLock<Error?>(initialState: nil)
                group.enter()
                prefetchQueue.async {
                    do {
                        try asyncDraft.prefill(tokens: prefix)
                    } catch {
                        errBox.withLock { $0 = error }
                    }
                    group.leave()
                }
                var idx = 0
                while idx < prefix.count {
                    let end = min(idx + target.maxBatchTokens, prefix.count)
                    let chunk = Array(prefix[idx..<end])
                    _ = try target.forwardStep(tokens: chunk, startPos: pos)
                    pos += chunk.count
                    idx = end
                }
                group.wait()
                if let e = errBox.withLock({ $0 }) { throw e }
            } else {
                var idx = 0
                while idx < prefix.count {
                    let end = min(idx + target.maxBatchTokens, prefix.count)
                    let chunk = Array(prefix[idx..<end])
                    _ = try target.forwardStep(tokens: chunk, startPos: pos)
                    pos += chunk.count
                    idx = end
                }
                try draft.prefill(tokens: prefix)
            }
        } else {
            draft.reset()
        }

        let asyncDraft = draft as? SpeculativePrefetchDraftProposer
        var lastTok = prompt.last!
        var generated = 0
        var verifyCalls = 0
        var proposedTotal = 0
        var acceptedTotal = 0
        var totalDraftNs: UInt64 = 0
        var totalVerifyNs: UInt64 = 0
        var prefetchHits = 0

        // Cached speculative next-cycle draft produced on ANE concurrently during the previous GPU verify!
        var prefetchedNext: (pos: Int, anchorTok: Int, tokens: [Int])? = nil
        var verifyBatch: [Int] = []
        verifyBatch.reserveCapacity(min(draftK + 1, target.maxBatchTokens))

        final class PrefetchState: @unchecked Sendable {
            let lock = OSAllocatedUnfairLock<(cancel: Bool, expectedBonus: Int?, predictedBonus: Int?)>(initialState: (false, nil, nil))
            var nextDraft: [Int]? = nil
            var error: Error? = nil

            @inline(__always)
            func isCancelled() -> Bool {
                lock.withLock { $0.cancel }
            }

            @inline(__always)
            func cancelNow() {
                lock.withLock { $0.cancel = true }
            }

            @inline(__always)
            func setExpectedBonusAndCancelIfMismatch(_ bonus: Int) {
                lock.withLock { state in
                    state.expectedBonus = bonus
                    if let pb = state.predictedBonus, pb != bonus {
                        state.cancel = true
                    }
                }
            }

            @inline(__always)
            func recordPredictedBonusAndShouldContinue(_ predBonus: Int) -> Bool {
                lock.withLock { state in
                    state.predictedBonus = predBonus
                    if state.cancel { return false }
                    if let exp = state.expectedBonus, exp != predBonus {
                        state.cancel = true
                        return false
                    }
                    return true
                }
            }

            @inline(__always)
            func predictedBonusValue() -> Int? {
                lock.withLock { $0.predictedBonus }
            }
        }

        let t0 = DispatchTime.now().uptimeNanoseconds

        while generated < maxNewTokens {
            let remaining = maxNewTokens - generated
            let k = min(draftK, remaining - 1, target.maxBatchTokens - 1)
            if k <= 0 {
                let v0 = DispatchTime.now().uptimeNanoseconds
                let (argmax, _) = try target.forwardStep(tokens: [lastTok], startPos: pos)
                totalVerifyNs &+= DispatchTime.now().uptimeNanoseconds &- v0
                verifyCalls += 1
                pos += 1
                let nextTok = argmax[0]
                out.append(nextTok)
                lastTok = nextTok
                generated += 1
                break
            }

            // 1. Obtain K draft tokens (0.0 ms on ANE||GPU prefetch hit, otherwise run ANE drafter)
            let draftToks: [Int]
            if let pf = prefetchedNext, pf.pos == pos, pf.anchorTok == lastTok, pf.tokens.count >= k {
                draftToks = pf.tokens.count == k ? pf.tokens : Array(pf.tokens.prefix(k))
                prefetchHits += 1
            } else {
                let d0 = DispatchTime.now().uptimeNanoseconds
                draftToks = try draft.draftNext(from: lastTok, startPos: pos, count: k)
                totalDraftNs &+= DispatchTime.now().uptimeNanoseconds &- d0
            }
            prefetchedNext = nil
            proposedTotal += draftToks.count

            // 2. Verify [lastTok, draft_0, ..., draft_{k-1}] on Metal GPU while concurrently prefetching
            //    the full-accept continuation (d_{k-1} KV update + next K draft tokens) on the Neural Engine!
            verifyBatch.removeAll(keepingCapacity: true)
            verifyBatch.append(lastTok)
            verifyBatch.append(contentsOf: draftToks)

            var pfGroup: DispatchGroup? = nil
            var pfState: PrefetchState? = nil
            let lastDraftPos = pos + draftToks.count
            let nextAnchorPos = lastDraftPos + 1
            let remAfterFullAccept = maxNewTokens - (generated + draftToks.count + 1)
            if let ad = asyncDraft,
               !draftToks.isEmpty,
               lastDraftPos < ad.draftMaxSeq,
               remAfterFullAccept > 0
            {
                let nextK = min(draftK, remAfterFullAccept - 1, target.maxBatchTokens - 1)
                let lastDraftTok = draftToks[draftToks.count - 1]
                let grp = DispatchGroup()
                let st = PrefetchState()
                pfGroup = grp
                pfState = st
                grp.enter()
                prefetchQueue.async {
                    do {
                        // Step 1: Sync draft KV cache at `pos + k` (also fixes full-accept KV gap!) & predict bonus token
                        let predBonus = try ad.stepOneToken(lastDraftTok, pos: lastDraftPos)
                        // Step 2: Atomically record predBonus and speculatively draft next block if not cancelled/mismatched!
                        if st.recordPredictedBonusAndShouldContinue(predBonus),
                           nextK > 0, nextAnchorPos < ad.draftMaxSeq
                        {
                            st.nextDraft = try ad.draftNextCancelable(
                                from: predBonus,
                                startPos: nextAnchorPos,
                                count: nextK,
                                isCancelled: { st.isCancelled() }
                            )
                        }
                    } catch {
                        st.error = error
                    }
                    grp.leave()
                }
            }

            let v0 = DispatchTime.now().uptimeNanoseconds
            let (targetArgmax, _) = try target.forwardStep(tokens: verifyBatch, startPos: pos)
            totalVerifyNs &+= DispatchTime.now().uptimeNanoseconds &- v0
            verifyCalls += 1

            // 3. Lossless greedy acceptance check
            var accepted = 0
            var mismatched = false
            for i in 0..<draftToks.count {
                if targetArgmax[i] == draftToks[i] {
                    out.append(draftToks[i])
                    accepted += 1
                    generated += 1
                } else {
                    // First mismatch: cancel any in-flight ANE prefetch immediately, emit exact correction token!
                    pfState?.cancelNow()
                    let corr = targetArgmax[i]
                    out.append(corr)
                    generated += 1
                    pos += accepted + 1
                    lastTok = corr
                    acceptedTotal += accepted
                    mismatched = true
                    break
                }
            }

            if !mismatched {
                // All K draft tokens matched! Also accept the bonus (K+1)-th token from targetArgmax[K]!
                acceptedTotal += accepted
                pos += accepted + 1
                if generated < maxNewTokens {
                    let bonus = targetArgmax[draftToks.count]
                    out.append(bonus)
                    generated += 1
                    lastTok = bonus

                    if let grp = pfGroup, let st = pfState {
                        // Atomically inform prefetch of actual bonus and cancel immediately if predictedBonus != bonus!
                        st.setExpectedBonusAndCancelIfMismatch(bonus)
                        grp.wait()
                        if let e = st.error { throw e }
                        if st.predictedBonusValue() == bonus, let nextDraft = st.nextDraft, !nextDraft.isEmpty {
                            prefetchedNext = (pos: pos, anchorTok: bonus, tokens: nextDraft)
                        }
                        pfGroup = nil
                    } else if let ad = asyncDraft, generated < maxNewTokens {
                        // Sync draft KV cache at `lastDraftPos` so next block has complete KV history
                        let d0 = DispatchTime.now().uptimeNanoseconds
                        try ad.observeToken(draftToks[draftToks.count - 1], atPos: lastDraftPos)
                        totalDraftNs &+= DispatchTime.now().uptimeNanoseconds &- d0
                    }
                } else {
                    pfState?.cancelNow()
                    lastTok = draftToks.last!
                }
            }

            // Ensure background ANE prefetch has cleanly stopped before next loop accesses `draft`
            if let grp = pfGroup {
                let d0 = DispatchTime.now().uptimeNanoseconds
                grp.wait()
                totalDraftNs &+= DispatchTime.now().uptimeNanoseconds &- d0
                if let e = pfState?.error { throw e }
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
            avgTokensPerVerify: verifyCalls > 0 ? Double(generated) / Double(verifyCalls) : 0,
            draftMs: Double(totalDraftNs) / 1_000_000.0,
            verifyMs: Double(totalVerifyNs) / 1_000_000.0,
            prefetchHits: prefetchHits
        )
        return (out, stats)
    }
}
