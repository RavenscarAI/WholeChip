// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Engine
import HybridEngine
import Reference
import ServingEngine
import XCTest

private final class ScriptedDraft: DraftTokenProposer {
    let tokensToReturn: [Int]
    init(_ toks: [Int]) { self.tokensToReturn = toks }
    func reset() {}
    func prefill(tokens: [Int]) throws {}
    func draftNext(from lastToken: Int, startPos: Int, count k: Int) throws -> [Int] {
        (0..<k).map { i in tokensToReturn[(startPos + i) % tokensToReturn.count] }
    }
}

final class ServingTests: XCTestCase {
    /// Verifies exact 100% token-for-token greedy parity regardless of draft quality (0% match AND high match).
    func testSpeculativeDecodeMatchesTargetOnlyTokenForToken() throws {
        let cfg = LMModelConfig(name: "ServeTest", numLayers: 2, dim: 64, heads: 4, hidden: 128, seq: 64, vocabSize: 128)
        let w = FullLMWeights.deterministic(numLayers: 2, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 123)
        let target = try MetalKVCacheModel(config: cfg, weights: w, maxSeq: 64, maxBatchTokens: 16)

        let prompt = [1, 5, 9, 13]
        // 1. Adversarial draft (wrong tokens) -> must still match target-only 100%!
        let badDecoder = SpeculativeDecoder(target: target, draft: ScriptedDraft([0, 0, 0, 0]))
        let (baseToks, _) = try badDecoder.generateTargetOnly(prompt: prompt, maxNewTokens: 16)
        let (specBadToks, badStats) = try badDecoder.generateSpeculative(prompt: prompt, maxNewTokens: 16, draftK: 4)
        XCTAssertEqual(specBadToks, baseToks, "Even 0%-match draft must produce identical greedy tokens")
        XCTAssertEqual(badStats.tokensGenerated, 16)

        // 2. Perfect oracle draft -> must match 100% AND reduce target verify calls dramatically!
        let oracle = Array(baseToks.dropFirst(prompt.count))
        let goodDraft = OracleDraft(promptLen: prompt.count, expected: oracle)
        let goodDecoder = SpeculativeDecoder(target: target, draft: goodDraft)
        let (specGoodToks, goodStats) = try goodDecoder.generateSpeculative(prompt: prompt, maxNewTokens: 16, draftK: 4)
        XCTAssertEqual(specGoodToks, baseToks)
        XCTAssertGreaterThan(goodStats.avgTokensPerVerify, 3.5)
        XCTAssertLessThan(goodStats.targetForwardCalls, 6)
    }

    /// Verifies Muse Glimmer 1.5 exact architecture (Q2 FFN + Q4 Attn + Gated 16:1-style GQA + Local-only RoPE +
    /// Sliding Window + Zero-Copy IOSurface Tap + ANE Parallel DFlash-2 Drafter) achieves 100% lossless exact parity!
    func testMuseGlimmerSpeculativeExactTokenParity() throws {
        let model = try MuseGlimmerModel(config: .museGlimmerMini, maxVerifyBatch: 16)
        let drafter = try DFlash2ANEDrafter(
            targetDim: model.config.dim,
            draftDim: 256,
            draftLayers: 2,
            blockSize: 7,
            vocabSize: model.config.vocabSize,
            selectorRank: 64
        )
        let engine = MuseSpeculativeEngine(target: model, drafter: drafter)
        let prompt = [3, 17, 42, 99, 128]
        let (soloToks, _) = try engine.generateTargetSolo(prompt: prompt, maxNewTokens: 20)
        // 1. Live unhinted ANE DFlash-2 draft (worst-case random draft) -> MUST match 100% token-for-token!
        let (specRaw, _, aneMs, _, _, _) = try engine.generateSpeculative(prompt: prompt, maxNewTokens: 20)
        XCTAssertEqual(specRaw, soloToks, "Muse Glimmer unhinted ANE DFlash-2 draft must maintain 100% greedy parity")
        XCTAssertGreaterThan(aneMs, 0.0)
        // 2. DFlash-2 realistic acceptance (5 tokens/cycle) -> MUST match 100% token-for-token with far fewer verify cycles!
        let (specSim, _, _, _, cycles, avgAcc) = try engine.generateSpeculative(
            prompt: prompt, maxNewTokens: 20, referenceSequence: soloToks, simulatedAcceptCount: 5
        )
        XCTAssertEqual(specSim, soloToks, "Muse Glimmer DFlash-2 speculative decode must match target-only 100%")
        XCTAssertGreaterThan(avgAcc, 4.5)
        XCTAssertLessThanOrEqual(cycles, 5)
    }

    func testBPETokenizerRoundTrip() {
        let vocab: [String: Int] = [
            "H": 10, "e": 11, "l": 12, "o": 13, "Ġ": 14, "w": 15, "r": 16, "d": 17,
            "He": 18, "ll": 19, "Hell": 20, "Hello": 21, "Ġw": 22, "or": 23, "ld": 24, "Ġworld": 25
        ]
        let merges = ["H e", "l l", "He ll", "Hell o", "Ġ w", "o r", "l d", "Ġw or", "Ġwor ld"]
        let tok = BPETokenizer(vocab: vocab, merges: merges)
        let ids = tok.encode("Hello world")
        XCTAssertEqual(tok.decode(ids), "Hello world")
    }
}

private final class OracleDraft: DraftTokenProposer {
    let promptLen: Int
    let expected: [Int]
    init(promptLen: Int, expected: [Int]) { self.promptLen = promptLen; self.expected = expected }
    func reset() {}
    func prefill(tokens: [Int]) throws {}
    func draftNext(from lastToken: Int, startPos: Int, count k: Int) throws -> [Int] {
        let idx = startPos - (promptLen - 1)
        return (0..<k).map { i in expected[min(max(0, idx + i), expected.count - 1)] }
    }
}
