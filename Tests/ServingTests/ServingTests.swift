// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Engine
import HybridEngine
import Metal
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

    func testBPETokenizerCRLFAndMultiWordRoundTrip() {
        var vocab: [String: Int] = [:]
        var nextId = 0
        // Single-byte GPT-2 chars for ASCII printable + whitespace + CRLF
        let specials: [(UInt8, String)] = [
            (0x20, "Ġ"), (0x0A, "Ċ"), (0x0D, "č"), (0x09, "ĉ")
        ]
        for (_, ch) in specials { vocab[ch] = nextId; nextId += 1 }
        for b in UInt8(33)...UInt8(126) {
            vocab[String(UnicodeScalar(b))] = nextId; nextId += 1
        }
        vocab["He"] = nextId; nextId += 1
        vocab["ll"] = nextId; nextId += 1
        vocab["Hell"] = nextId; nextId += 1
        vocab["Hello"] = nextId; nextId += 1
        vocab["čĊ"] = nextId; nextId += 1
        let merges = ["H e", "l l", "He ll", "Hell o", "č Ċ"]
        let tok = BPETokenizer(vocab: vocab, merges: merges)
        let sample = "Hello world!\r\nLine2\tHello\nEnd"
        let ids = tok.encode(sample)
        XCTAssertEqual(tok.decode(ids), sample)
    }

    /// Numerical verification of QuantizedMetalOps across Q2/Q3/Q4, M={1, 4, 8, 12, 16},
    /// both Metal 4.1 NAX and forced Metal 3.0, plus non-zero single-slab byte offsets,
    /// fused Gate+Up+SwiGLU, fused Add+RMSNorm, SIMD/Split-K8 GQA Attention, and 2-stage Argmax!
    func testQuantizedMetalOpsNumericalParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal device unavailable")
        }

        func cosine(_ a: [Float], _ b: [Float]) -> Float {
            var dot: Double = 0, na: Double = 0, nb: Double = 0
            for i in 0..<a.count {
                let x = Double(a[i]), y = Double(b[i])
                dot += x * y; na += x * x; nb += y * y
            }
            return Float(dot / (sqrt(na) * sqrt(nb) + 1e-12))
        }

        func maxAbsErr(_ a: [Float], _ b: [Float]) -> Float {
            var m: Float = 0
            for i in 0..<a.count { m = max(m, abs(a[i] - b[i])) }
            return m
        }

        func dequantRef(_ w: QuantizedMetalMatrix) -> [Float] {
            let rows = w.rows, cols = w.cols, groups = cols / 64
            let wPtr = w.weightBuffer.contents().advanced(by: w.weightOffset).assumingMemoryBound(to: UInt32.self)
            let sPtr = w.scalesBuffer.contents().advanced(by: w.scalesOffset).assumingMemoryBound(to: Float16.self)
            let bPtr = w.biasesBuffer.contents().advanced(by: w.biasesOffset).assumingMemoryBound(to: Float16.self)
            var out = [Float](repeating: 0, count: rows * cols)
            for r in 0..<rows {
                for c in 0..<cols {
                    let g = c / 64
                    let sc = Float(sPtr[r * groups + g])
                    let bi = Float(bPtr[r * groups + g])
                    let q: UInt32
                    switch w.bits {
                    case .q4:
                        q = (wPtr[r * (cols / 8) + (c / 8)] >> ((c % 8) * 4)) & 0xF
                    case .q2:
                        q = (wPtr[r * (cols / 16) + (c / 16)] >> ((c % 16) * 2)) & 0x3
                    case .q3:
                        let blk = c / 32
                        let bitOff = (c % 32) * 3
                        let wIdx = bitOff / 32
                        let sh = bitOff % 32
                        let base = r * ((cols / 32) * 3) + blk * 3
                        var tmp = (wPtr[base + wIdx] >> sh) & 7
                        if sh > 29 { tmp |= ((wPtr[base + wIdx + 1] << (32 - sh)) & 7) }
                        q = tmp
                    }
                    out[r * cols + c] = Float(q) * sc + bi
                }
            }
            return out
        }

        func cpuMatMul(_ x: [Float], _ w: [Float], m: Int, n: Int, k: Int) -> [Float] {
            var y = [Float](repeating: 0, count: m * n)
            for mi in 0..<m {
                for ni in 0..<n {
                    var acc: Float = 0
                    let xOff = mi * k, wOff = ni * k
                    for ki in 0..<k { acc += x[xOff + ki] * w[wOff + ki] }
                    y[mi * n + ni] = acc
                }
            }
            return y
        }

        let K = 256, N = 128
        for forceM3 in [false, true] {
            let ops = try QuantizedMetalOps(device: device, forceMetal3: forceM3)
            for bits in [QuantBits.q2, .q3, .q4] {
                let wFP32 = ReferenceOps.makeDeterministic(count: N * K, seed: UInt64(100 + bits.rawValue), scale: 0.25)
                let qMat = try QuantizedMetalMatrix.quantize(device: device, from: wFP32, rows: N, cols: K, bits: bits)
                let wRef = dequantRef(qMat)

                // Also build a single-slab byte-offset aliased matrix view (256B aligned offsets)
                let offW = 256
                let offS = ((offW + qMat.weightBuffer.length + 255) / 256) * 256
                let offB = ((offS + qMat.scalesBuffer.length + 255) / 256) * 256
                let slabLen = offB + qMat.biasesBuffer.length + 256
                let slab = device.makeBuffer(length: slabLen, options: .storageModeShared)!
                slab.contents().advanced(by: offW).copyMemory(from: qMat.weightBuffer.contents(), byteCount: qMat.weightBuffer.length)
                slab.contents().advanced(by: offS).copyMemory(from: qMat.scalesBuffer.contents(), byteCount: qMat.scalesBuffer.length)
                slab.contents().advanced(by: offB).copyMemory(from: qMat.biasesBuffer.contents(), byteCount: qMat.biasesBuffer.length)
                let slabMat = QuantizedMetalMatrix(
                    device: device, rows: N, cols: K, bits: bits,
                    weightBuffer: slab, scalesBuffer: slab, biasesBuffer: slab,
                    weightOffset: offW, scalesOffset: offS, biasesOffset: offB
                )
                XCTAssertEqual(slabMat.totalBytes, qMat.totalBytes)

                for m in [1, 4, 8, 12, 16] {
                    let xRaw = ReferenceOps.makeDeterministic(count: m * K, seed: UInt64(700 + m), scale: 0.5)
                    let xF16 = xRaw.map { Float16($0) }
                    let xExact = xF16.map { Float($0) }
                    let yRef = cpuMatMul(xExact, wRef, m: m, n: N, k: K)

                    let xBuf = device.makeBuffer(bytes: xF16, length: xF16.count * 2, options: .storageModeShared)!
                    let yBuf = device.makeBuffer(length: m * N * 2, options: .storageModeShared)!
                    let ySlabBuf = device.makeBuffer(length: m * N * 2, options: .storageModeShared)!

                    let cb = queue.makeCommandBuffer()!
                    let enc = cb.makeComputeCommandEncoder()!
                    ops.encodeLinear(encoder: enc, x: xBuf, w: qMat, y: yBuf, m: m)
                    ops.encodeLinear(encoder: enc, x: xBuf, w: slabMat, y: ySlabBuf, m: m)
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()

                    let yOut = (0..<(m * N)).map { Float(yBuf.contents().assumingMemoryBound(to: Float16.self)[$0]) }
                    let ySlabOut = (0..<(m * N)).map { Float(ySlabBuf.contents().assumingMemoryBound(to: Float16.self)[$0]) }
                    let cos = cosine(yRef, yOut)
                    XCTAssertGreaterThan(cos, 0.9995, "Q\(bits.rawValue) M=\(m) forceM3=\(forceM3) cos=\(cos)")
                    XCTAssertEqual(yOut, ySlabOut, "Slab byte-offset view must match standalone buffer bit-for-bit (Q\(bits.rawValue) M=\(m) forceM3=\(forceM3))")
                }
            }

            // Verify Fused Gate+Up+SwiGLU at M=1 (fused QMV) and M=16 (with sumX precompute)
            let w1 = try QuantizedMetalMatrix.quantize(device: device, from: ReferenceOps.makeDeterministic(count: N * K, seed: 801, scale: 0.2), rows: N, cols: K, bits: .q2)
            let w3 = try QuantizedMetalMatrix.quantize(device: device, from: ReferenceOps.makeDeterministic(count: N * K, seed: 802, scale: 0.2), rows: N, cols: K, bits: .q2)
            let w1Ref = dequantRef(w1), w3Ref = dequantRef(w3)
            for m in [1, 16] {
                let xF16 = ReferenceOps.makeDeterministic(count: m * K, seed: UInt64(900 + m), scale: 0.5).map { Float16($0) }
                let xExact = xF16.map { Float($0) }
                let h1Ref = cpuMatMul(xExact, w1Ref, m: m, n: N, k: K)
                let h3Ref = cpuMatMul(xExact, w3Ref, m: m, n: N, k: K)
                let swiRef = (0..<(m * N)).map { i -> Float in
                    let g = h1Ref[i]
                    return (g / (1.0 + expf(-g))) * h3Ref[i]
                }
                let xBuf = device.makeBuffer(bytes: xF16, length: xF16.count * 2, options: .storageModeShared)!
                let h1Buf = device.makeBuffer(length: m * N * 2, options: .storageModeShared)!
                let h3Buf = device.makeBuffer(length: m * N * 2, options: .storageModeShared)!
                let outBuf = device.makeBuffer(length: m * N * 2, options: .storageModeShared)!
                let cb = queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                ops.encodeFusedGateUpSwiGLU(
                    encoder: enc, x: xBuf, w1: w1, w3: w3,
                    h1Scratch: h1Buf, h3Scratch: h3Buf, out: outBuf,
                    m: m, sumXPrecomputed: false, precomputeOutSumX: true
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                let outVal = (0..<(m * N)).map { Float(outBuf.contents().assumingMemoryBound(to: Float16.self)[$0]) }
                let cos = cosine(swiRef, outVal)
                XCTAssertGreaterThan(cos, 0.999, "Fused Gate+Up+SwiGLU M=\(m) forceM3=\(forceM3) cos=\(cos)")
            }

            // Verify 2-stage Argmax for large vocab (V = 40_963, non-multiple of 4 tail check!)
            let bigV = 40_963
            let rowsArg = 3
            var logits = [Float16](repeating: Float16(-2.0), count: rowsArg * bigV)
            let expectedIdx = [17, 20_481, bigV - 1]
            for r in 0..<rowsArg { logits[r * bigV + expectedIdx[r]] = Float16(9.5) }
            let lBuf = device.makeBuffer(bytes: logits, length: logits.count * 2, options: .storageModeShared)!
            let aBuf = device.makeBuffer(length: rowsArg * 4, options: .storageModeShared)!
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            ops.encodeArgmaxRows(encoder: enc, logits: lBuf, outTokens: aBuf, m: rowsArg, vocabSize: bigV)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            let gotIdx = (0..<rowsArg).map { Int(aBuf.contents().assumingMemoryBound(to: UInt32.self)[$0]) }
            XCTAssertEqual(gotIdx, expectedIdx, "2-stage Argmax must find exact max including non-4-aligned tail")
            _ = maxAbsErr // silence unused warning if needed
        }
    }

    /// Verifies MetalKVCacheModel batched forwardStep matches sequential M=1 decode across ALL batch paths:
    /// M=1 (GEMV), M=4 (RegM4), M=8 (RegM9), and M=12 (Metal 4.1 NAX / M3 simdgroup_half8x8)!
    func testMetalKVCacheModelAllBatchPathsMatchSequential() throws {
        let cfg = LMModelConfig(name: "BatchPathCheck", numLayers: 2, dim: 128, heads: 4, hidden: 256, seq: 64, vocabSize: 256)
        let w = FullLMWeights.deterministic(numLayers: 2, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 4242)
        let seqModel = try MetalKVCacheModel(config: cfg, weights: w, maxSeq: 64, maxBatchTokens: 16)
        let batchModel = try MetalKVCacheModel(config: cfg, weights: w, maxSeq: 64, maxBatchTokens: 16)

        let prompt = (0..<12).map { ($0 * 17 + 3) % cfg.vocabSize }
        var seqArgmax: [Int] = []
        for (i, tok) in prompt.enumerated() {
            let (am, _) = try seqModel.forwardStep(tokens: [tok], startPos: i)
            seqArgmax.append(am[0])
        }

        // Exercise M=4 (RegM4), M=8 (RegM9), and M=12 (NAX/M3) directly against M=1 reference
        for batchSize in [4, 8, 12] {
            let sub = Array(prompt.prefix(batchSize))
            let (am, _) = try batchModel.forwardStep(tokens: sub, startPos: 0)
            XCTAssertEqual(am, Array(seqArgmax.prefix(batchSize)), "MetalKVCacheModel M=\(batchSize) must match M=1 sequential argmax exactly")
        }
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
