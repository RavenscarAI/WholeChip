// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Engine
import Foundation
import Reference

/// Symmetric 4-bit group-wise quantized weight matrix (`int4` packed two nibbles per byte + fp16 per-group scales).
/// Reduces base-model weight memory by ~7.5x compared to fp32 (unlocking 3B-8B QLoRA on 16 GB Macs).
public struct Quantized4BitMatrix: Sendable {
    public let rows: Int
    public let cols: Int
    public let groupSize: Int
    public let packed: [UInt8]   // (rows * cols + 1) / 2 bytes; each nibble in [-8, 7] stored as (q + 8)
    public let scales: [Float16] // (rows * cols + groupSize - 1) / groupSize

    public var byteCount: Int { packed.count + scales.count * 2 }

    public static func quantize(from weights: [Float], rows: Int, cols: Int, groupSize: Int = 64) -> Quantized4BitMatrix {
        precondition(weights.count == rows * cols)
        let n = weights.count
        let numGroups = (n + groupSize - 1) / groupSize
        var scales = [Float16](repeating: 0, count: numGroups)
        var packed = [UInt8](repeating: 0, count: (n + 1) / 2)

        for g in 0..<numGroups {
            let start = g * groupSize
            let end = min(start + groupSize, n)
            var maxAbs: Float = 0
            for i in start..<end {
                let a = abs(weights[i])
                if a > maxAbs { maxAbs = a }
            }
            let sc = maxAbs > 0 ? (maxAbs / 7.0) : 1.0
            let sc16 = Float16(sc)
            scales[g] = sc16
            let inv = 1.0 / Float(sc16)
            for i in start..<end {
                let q = max(-8, min(7, Int(roundf(weights[i] * inv))))
                let nibble = UInt8(q + 8) & 0x0F
                if i % 2 == 0 {
                    packed[i / 2] |= nibble
                } else {
                    packed[i / 2] |= (nibble << 4)
                }
            }
        }
        return Quantized4BitMatrix(rows: rows, cols: cols, groupSize: groupSize, packed: packed, scales: scales)
    }

    public func dequantize() -> [Float] {
        let n = rows * cols
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let byte = packed[i / 2]
            let nibble = (i % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F)
            let q = Int(nibble) - 8
            out[i] = Float(q) * Float(scales[i / groupSize])
        }
        return out
    }
}

/// Low-Rank Adapter (LoRA) pair: `deltaW = (alpha / rank) * (B @ A)` where `A` is `[rank, inDim]` and `B` is `[outDim, rank]`.
public struct LoRAAdapter: Sendable {
    public let name: String
    public let outDim: Int
    public let inDim: Int
    public let rank: Int
    public let alpha: Float
    public var a: [Float] // [rank, inDim]
    public var b: [Float] // [outDim, rank]

    public var scale: Float { alpha / Float(rank) }

    public init(name: String, outDim: Int, inDim: Int, rank: Int, alpha: Float, seed: UInt64 = 1) {
        self.name = name
        self.outDim = outDim
        self.inDim = inDim
        self.rank = rank
        self.alpha = alpha
        self.a = ReferenceOps.makeDeterministic(count: rank * inDim, seed: seed, scale: 1.0 / sqrt(Float(inDim)))
        self.b = [Float](repeating: 0, count: outDim * rank) // standard LoRA zero-init on B
    }

    public init(name: String, outDim: Int, inDim: Int, rank: Int, alpha: Float, a: [Float], b: [Float]) {
        self.name = name; self.outDim = outDim; self.inDim = inDim
        self.rank = rank; self.alpha = alpha; self.a = a; self.b = b
    }

    /// Computes `Y_lora = scale * (B @ (A @ X))` where `X` is `[inDim, S]`, returning `(yLora, mid = A @ X)`.
    public func forward(x: [Float], seq: Int) -> (y: [Float], mid: [Float]) {
        let mid = TransformerBlockRef.sgemmNN(a, x, m: rank, k: inDim, n: seq)
        var y = TransformerBlockRef.sgemmNN(b, mid, m: outDim, k: rank, n: seq)
        var sc = scale
        vDSP_vsmul(y, 1, &sc, &y, 1, vDSP_Length(y.count))
        return (y, mid)
    }

    /// Computes `(dX, dA, dB)` given `dY [outDim, S]`, `x [inDim, S]`, and `mid = A @ x [rank, S]`.
    public func backward(dy: [Float], x: [Float], mid: [Float], seq: Int) -> (dx: [Float], dA: [Float], dB: [Float]) {
        var dyScaled = [Float](repeating: 0, count: dy.count)
        var sc = scale
        vDSP_vsmul(dy, 1, &sc, &dyScaled, 1, vDSP_Length(dy.count))
        let dB = TransformerBlockRef.sgemmNT(dyScaled, mid, m: outDim, k: seq, n: rank)
        let dMid = TransformerBlockRef.sgemmTN(b, dyScaled, m: rank, k: outDim, n: seq)
        let dA = TransformerBlockRef.sgemmNT(dMid, x, m: rank, k: seq, n: inDim)
        let dx = TransformerBlockRef.sgemmTN(a, dMid, m: inDim, k: rank, n: seq)
        return (dx, dA, dB)
    }

    /// Merges the LoRA delta directly into a base weight matrix `[outDim, inDim]`.
    public func merged(into base: [Float]) -> [Float] {
        var delta = TransformerBlockRef.sgemmNN(b, a, m: outDim, k: rank, n: inDim)
        var sc = scale
        vDSP_vsmul(delta, 1, &sc, &delta, 1, vDSP_Length(delta.count))
        return ReferenceOps.add(base, delta)
    }
}

/// Layer-level QLoRA adapters attached to Q, K, V, O, W1, W3, W2 (all 7 linear projections).
public struct LayerLoRAAdapters: Sendable {
    public var q: LoRAAdapter
    public var k: LoRAAdapter
    public var v: LoRAAdapter
    public var o: LoRAAdapter
    public var w1: LoRAAdapter
    public var w3: LoRAAdapter
    public var w2: LoRAAdapter
}

/// Complete QLoRA fine-tuner: frozen 4-bit quantized base weights (dequantized into persistent ANE fp16 surfaces once!)
/// + trainable fp32 LoRA adapters + safetensors adapter & merged export.
public final class QLoRAFineTuner {
    public let config: LMModelConfig
    public let rank: Int
    public let alpha: Float
    public let baseQuantizedBytes: Int
    public let baseFP32Bytes: Int

    public let ane: PersistentANELM
    public let baseWeightsDequant: FullLMWeights
    public var adapters: [LayerLoRAAdapters]

    private var opt: AdamWOptimizer
    private var states: [(
        qa: AdamTensorState, qb: AdamTensorState, ka: AdamTensorState, kb: AdamTensorState,
        va: AdamTensorState, vb: AdamTensorState, oa: AdamTensorState, ob: AdamTensorState,
        w1a: AdamTensorState, w1b: AdamTensorState, w3a: AdamTensorState, w3b: AdamTensorState,
        w2a: AdamTensorState, w2b: AdamTensorState
    )]

    public init(
        config: LMModelConfig,
        baseWeights: FullLMWeights,
        rank: Int = 8,
        alpha: Float = 16.0,
        learningRate: Float = 3e-4,
        groupSize: Int = 64
    ) throws {
        self.config = config
        self.rank = rank
        self.alpha = alpha

        // Quantize-then-dequantize base linear weights to measure 4-bit quantization noise.
        // Note: This prototype keeps dequantized FP32/FP16 weights in memory for ANE evaluation;
        // it does NOT reduce resident RAM footprint like packed 4-bit QLoRA storage.
        var qBytes = 0
        var fBytes = 0
        var dequantLayers: [BlockWeightsFP32] = []
        let d = config.dim, h = config.hidden
        for l in 0..<config.numLayers {
            let bw = baseWeights.layers[l]
            func qd(_ w: [Float], _ r: Int, _ c: Int) -> [Float] {
                let qm = Quantized4BitMatrix.quantize(from: w, rows: r, cols: c, groupSize: groupSize)
                qBytes += qm.byteCount
                fBytes += w.count * 4
                return qm.dequantize()
            }
            dequantLayers.append(BlockWeightsFP32(
                gammaAttn: bw.gammaAttn,
                wq: qd(bw.wq, d, d), wk: qd(bw.wk, d, d), wv: qd(bw.wv, d, d), wo: qd(bw.wo, d, d),
                gammaFFN: bw.gammaFFN,
                w1: qd(bw.w1, h, d), w3: qd(bw.w3, h, d), w2: qd(bw.w2, d, h)
            ))
        }
        self.baseQuantizedBytes = qBytes
        self.baseFP32Bytes = fBytes
        self.baseWeightsDequant = FullLMWeights(
            embed: baseWeights.embed, layers: dequantLayers,
            finalGamma: baseWeights.finalGamma, lmHead: baseWeights.lmHead
        )

        // Compile ANE kernels ONCE and upload frozen quantized base weights ONCE (never updated again!)
        self.ane = try PersistentANELM(numLayers: config.numLayers, shape: config.blockShape, vocabSize: config.vocabSize)
        try self.ane.syncWeights(self.baseWeightsDequant)

        self.adapters = (0..<config.numLayers).map { l in
            let s0 = UInt64((l + 1) * 100)
            return LayerLoRAAdapters(
                q: LoRAAdapter(name: "layers.\(l).self_attn.q_proj", outDim: d, inDim: d, rank: rank, alpha: alpha, seed: s0 + 1),
                k: LoRAAdapter(name: "layers.\(l).self_attn.k_proj", outDim: d, inDim: d, rank: rank, alpha: alpha, seed: s0 + 2),
                v: LoRAAdapter(name: "layers.\(l).self_attn.v_proj", outDim: d, inDim: d, rank: rank, alpha: alpha, seed: s0 + 3),
                o: LoRAAdapter(name: "layers.\(l).self_attn.o_proj", outDim: d, inDim: d, rank: rank, alpha: alpha, seed: s0 + 4),
                w1: LoRAAdapter(name: "layers.\(l).mlp.gate_proj", outDim: h, inDim: d, rank: rank, alpha: alpha, seed: s0 + 5),
                w3: LoRAAdapter(name: "layers.\(l).mlp.up_proj", outDim: h, inDim: d, rank: rank, alpha: alpha, seed: s0 + 6),
                w2: LoRAAdapter(name: "layers.\(l).mlp.down_proj", outDim: d, inDim: h, rank: rank, alpha: alpha, seed: s0 + 7)
            )
        }

        self.opt = AdamWOptimizer(learningRate: learningRate, weightDecay: 0.0)
        self.states = (0..<config.numLayers).map { _ in
            (
                AdamTensorState(count: rank * d), AdamTensorState(count: d * rank),
                AdamTensorState(count: rank * d), AdamTensorState(count: d * rank),
                AdamTensorState(count: rank * d), AdamTensorState(count: d * rank),
                AdamTensorState(count: rank * d), AdamTensorState(count: d * rank),
                AdamTensorState(count: rank * d), AdamTensorState(count: h * rank),
                AdamTensorState(count: rank * d), AdamTensorState(count: h * rank),
                AdamTensorState(count: rank * h), AdamTensorState(count: d * rank)
            )
        }
    }

    public var trainableParameterCount: Int {
        let d = config.dim, h = config.hidden
        let perLayer = 4 * (rank * d + d * rank) + 2 * (rank * d + h * rank) + (rank * h + d * rank)
        return config.numLayers * perLayer
    }

    /// Evaluates loss on a sequence with frozen ANE base + current LoRA adapters (no grad update).
    public func evaluateLoss(inputs: [Int], targets: [Int]) throws -> Float {
        let (logits, _) = try forwardWithCache(inputs: inputs)
        let s = config.seq, v = config.vocabSize
        let probs = ReferenceOps.softmaxChannel(x: logits, channels: v, spatial: s)
        var loss: Float = 0
        for t in 0..<s {
            loss -= logf(max(probs[targets[t] * s + t], 1e-12)) / Float(s)
        }
        return loss
    }

    private struct LoRALayerCache {
        let x: [Float], xn1: [Float], invRms1: [Float]
        let midQ: [Float], midK: [Float], midV: [Float], midO: [Float]
        let q: [Float], k: [Float], v: [Float], probs: [Float], attnOut: [Float]
        let x2: [Float], xn2: [Float], invRms2: [Float]
        let mid1: [Float], mid3: [Float], mid2: [Float]
        let h1: [Float], h3: [Float], siluH1: [Float], gate: [Float]
    }

    private func forwardWithCache(inputs: [Int]) throws -> (logits: [Float], caches: ([LoRALayerCache], [Float], [Float], [Float])) {
        let d = config.dim, h = config.hidden, s = config.seq, v = config.vocabSize
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s {
            let tok = inputs[t]
            for c in 0..<d { x[c * s + t] = baseWeightsDequant.embed[tok * d + c] }
        }
        var caches: [LoRALayerCache] = []
        caches.reserveCapacity(config.numLayers)

        for l in 0..<config.numLayers {
            let bw = baseWeightsDequant.layers[l]
            let ad = adapters[l]
            let (xn1, invRms1) = TransformerBlockRef.rmsNormForward(x: x, gamma: bw.gammaAttn, dim: d, seq: s, eps: config.rmsEps)
            // Frozen base on ANE + LoRA delta
            let baseQ = try ane.kernels.linearDD(weight: bw.wq, input: xn1, transposeWeight: false)
            let baseK = try ane.kernels.linearDD(weight: bw.wk, input: xn1, transposeWeight: false)
            let baseV = try ane.kernels.linearDD(weight: bw.wv, input: xn1, transposeWeight: false)
            let (lQ, mQ) = ad.q.forward(x: xn1, seq: s)
            let (lK, mK) = ad.k.forward(x: xn1, seq: s)
            let (lV, mV) = ad.v.forward(x: xn1, seq: s)
            let q = ReferenceOps.add(baseQ, lQ)
            let k = ReferenceOps.add(baseK, lK)
            let vOut = ReferenceOps.add(baseV, lV)

            let (attnOut, probs) = try ane.kernels.attentionForward(q: q, k: k, v: vOut)
            let baseO = try ane.kernels.linearDD(weight: bw.wo, input: attnOut, transposeWeight: false)
            let (lO, mO) = ad.o.forward(x: attnOut, seq: s)
            let x2 = ReferenceOps.add(x, ReferenceOps.add(baseO, lO))

            let (xn2, invRms2) = TransformerBlockRef.rmsNormForward(x: x2, gamma: bw.gammaFFN, dim: d, seq: s, eps: config.rmsEps)
            let base1 = try ane.kernels.linearHD(weight: bw.w1, input: xn2, transposeWeight: false)
            let base3 = try ane.kernels.linearHD(weight: bw.w3, input: xn2, transposeWeight: false)
            let (l1, m1) = ad.w1.forward(x: xn2, seq: s)
            let (l3, m3) = ad.w3.forward(x: xn2, seq: s)
            let h1 = ReferenceOps.add(base1, l1)
            let h3 = ReferenceOps.add(base3, l3)
            var siluH1 = [Float](repeating: 0, count: h * s)
            var gate = [Float](repeating: 0, count: h * s)
            for idx in 0..<(h * s) {
                let v1 = h1[idx]
                let sv = v1 / (1.0 + expf(-v1))
                siluH1[idx] = sv
                gate[idx] = sv * h3[idx]
            }
            let base2 = try ane.kernels.linearDH(weight: bw.w2, input: gate, transposeWeight: false)
            let (l2, m2) = ad.w2.forward(x: gate, seq: s)
            let y = ReferenceOps.add(x2, ReferenceOps.add(base2, l2))

            caches.append(LoRALayerCache(
                x: x, xn1: xn1, invRms1: invRms1,
                midQ: mQ, midK: mK, midV: mV, midO: mO,
                q: q, k: k, v: vOut, probs: probs, attnOut: attnOut,
                x2: x2, xn2: xn2, invRms2: invRms2,
                mid1: m1, mid3: m3, mid2: m2,
                h1: h1, h3: h3, siluH1: siluH1, gate: gate
            ))
            x = y
        }
        let (xNorm, invRmsF) = TransformerBlockRef.rmsNormForward(x: x, gamma: baseWeightsDequant.finalGamma, dim: d, seq: s, eps: config.rmsEps)
        let logits = TransformerBlockRef.sgemmNN(baseWeightsDequant.lmHead, xNorm, m: v, k: d, n: s)
        return (logits, (caches, x, xNorm, invRmsF))
    }

    /// Performs one QLoRA training step (base weights frozen on ANE; only LoRA A/B adapters updated!).
    public func trainStep(inputs: [Int], targets: [Int]) throws -> Float {
        let d = config.dim, h = config.hidden, s = config.seq, v = config.vocabSize
        let (logits, (caches, xLast, _, invRmsF)) = try forwardWithCache(inputs: inputs)
        try FiniteGuard.ensureFinite(logits, stage: "qlora.logits")

        let probs = ReferenceOps.softmaxChannel(x: logits, channels: v, spatial: s)
        var loss: Float = 0
        var dLogits = probs
        let invS = 1.0 / Float(s)
        for t in 0..<s {
            let tgt = targets[t]
            loss -= logf(max(probs[tgt * s + t], 1e-12)) * invS
            dLogits[tgt * s + t] -= 1.0
        }
        guard loss.isFinite else { throw EngineError.nonFiniteDetected(stage: "qlora.loss") }
        var sc = invS
        vDSP_vsmul(dLogits, 1, &sc, &dLogits, 1, vDSP_Length(dLogits.count))

        let dXNorm = TransformerBlockRef.sgemmTN(baseWeightsDequant.lmHead, dLogits, m: d, k: v, n: s)
        var (dy, _) = TransformerBlockRef.rmsNormBackward(
            dy: dXNorm, x: xLast, gamma: baseWeightsDequant.finalGamma, invRms: invRmsF, dim: d, seq: s
        )

        opt.nextStep()
        for l in stride(from: config.numLayers - 1, through: 0, by: -1) {
            let bw = baseWeightsDequant.layers[l]
            let c = caches[l]
            let ad = adapters[l]

            // W2 backward (frozen base on ANE + LoRA adapter grad)
            let dGateBase = try ane.kernels.linearDH(weight: bw.w2, input: dy, transposeWeight: true)
            let (dGateLoRA, dA2, dB2) = ad.w2.backward(dy: dy, x: c.gate, mid: c.mid2, seq: s)
            let dGate = ReferenceOps.add(dGateBase, dGateLoRA)

            var dH1 = [Float](repeating: 0, count: h * s)
            var dH3 = [Float](repeating: 0, count: h * s)
            for idx in 0..<(h * s) {
                let v1 = c.h1[idx]
                let sig = 1.0 / (1.0 + expf(-v1))
                let dSilu = sig * (1.0 + v1 * (1.0 - sig))
                dH3[idx] = dGate[idx] * c.siluH1[idx]
                dH1[idx] = dGate[idx] * c.h3[idx] * dSilu
            }

            let dXn2Base1 = try ane.kernels.linearHD(weight: bw.w1, input: dH1, transposeWeight: true)
            let dXn2Base3 = try ane.kernels.linearHD(weight: bw.w3, input: dH3, transposeWeight: true)
            let (dXn2L1, dA1, dB1) = ad.w1.backward(dy: dH1, x: c.xn2, mid: c.mid1, seq: s)
            let (dXn2L3, dA3, dB3) = ad.w3.backward(dy: dH3, x: c.xn2, mid: c.mid3, seq: s)
            let dXn2 = ReferenceOps.add(ReferenceOps.add(dXn2Base1, dXn2Base3), ReferenceOps.add(dXn2L1, dXn2L3))

            let (dX2Norm, _) = TransformerBlockRef.rmsNormBackward(dy: dXn2, x: c.x2, gamma: bw.gammaFFN, invRms: c.invRms2, dim: d, seq: s)
            let dX2 = ReferenceOps.add(dy, dX2Norm)

            let dAttnBase = try ane.kernels.linearDD(weight: bw.wo, input: dX2, transposeWeight: true)
            let (dAttnLoRA, dAO, dBO) = ad.o.backward(dy: dX2, x: c.attnOut, mid: c.midO, seq: s)
            let dAttnOut = ReferenceOps.add(dAttnBase, dAttnLoRA)

            let (dQ, dK, dV) = try ane.kernels.attentionBackward(dOut: dAttnOut, q: c.q, k: c.k, v: c.v, probs: c.probs)

            let dXn1Base = ReferenceOps.add(
                ReferenceOps.add(
                    try ane.kernels.linearDD(weight: bw.wq, input: dQ, transposeWeight: true),
                    try ane.kernels.linearDD(weight: bw.wk, input: dK, transposeWeight: true)
                ),
                try ane.kernels.linearDD(weight: bw.wv, input: dV, transposeWeight: true)
            )
            let (dXn1LQ, dAQ, dBQ) = ad.q.backward(dy: dQ, x: c.xn1, mid: c.midQ, seq: s)
            let (dXn1LK, dAK, dBK) = ad.k.backward(dy: dK, x: c.xn1, mid: c.midK, seq: s)
            let (dXn1LV, dAV, dBV) = ad.v.backward(dy: dV, x: c.xn1, mid: c.midV, seq: s)
            let dXn1 = ReferenceOps.add(dXn1Base, ReferenceOps.add(dXn1LQ, ReferenceOps.add(dXn1LK, dXn1LV)))

            let (dXNorm, _) = TransformerBlockRef.rmsNormBackward(dy: dXn1, x: c.x, gamma: bw.gammaAttn, invRms: c.invRms1, dim: d, seq: s)
            dy = ReferenceOps.add(dX2, dXNorm)

            // Update ONLY LoRA A & B weights!
            try opt.update(param: &adapters[l].q.a, scaledGrad: dAQ, state: &states[l].qa, name: "L\(l).q.a")
            try opt.update(param: &adapters[l].q.b, scaledGrad: dBQ, state: &states[l].qb, name: "L\(l).q.b")
            try opt.update(param: &adapters[l].k.a, scaledGrad: dAK, state: &states[l].ka, name: "L\(l).k.a")
            try opt.update(param: &adapters[l].k.b, scaledGrad: dBK, state: &states[l].kb, name: "L\(l).k.b")
            try opt.update(param: &adapters[l].v.a, scaledGrad: dAV, state: &states[l].va, name: "L\(l).v.a")
            try opt.update(param: &adapters[l].v.b, scaledGrad: dBV, state: &states[l].vb, name: "L\(l).v.b")
            try opt.update(param: &adapters[l].o.a, scaledGrad: dAO, state: &states[l].oa, name: "L\(l).o.a")
            try opt.update(param: &adapters[l].o.b, scaledGrad: dBO, state: &states[l].ob, name: "L\(l).o.b")
            try opt.update(param: &adapters[l].w1.a, scaledGrad: dA1, state: &states[l].w1a, name: "L\(l).w1.a")
            try opt.update(param: &adapters[l].w1.b, scaledGrad: dB1, state: &states[l].w1b, name: "L\(l).w1.b")
            try opt.update(param: &adapters[l].w3.a, scaledGrad: dA3, state: &states[l].w3a, name: "L\(l).w3.a")
            try opt.update(param: &adapters[l].w3.b, scaledGrad: dB3, state: &states[l].w3b, name: "L\(l).w3.b")
            try opt.update(param: &adapters[l].w2.a, scaledGrad: dA2, state: &states[l].w2a, name: "L\(l).w2.a")
            try opt.update(param: &adapters[l].w2.b, scaledGrad: dB2, state: &states[l].w2b, name: "L\(l).w2.b")
        }
        return loss
    }

    /// Exports trainable LoRA adapters (`lora_a`, `lora_b`) as standard `.safetensors` (compatible with MLX / PEFT).
    public func exportAdapterSafetensors(to url: URL) throws {
        var tensors: [SafetensorsTensor] = []
        for ad in adapters {
            for item in [ad.q, ad.k, ad.v, ad.o, ad.w1, ad.w3, ad.w2] {
                tensors.append(.fromFloat32(name: "\(item.name).lora_a", shape: [item.rank, item.inDim], values: item.a))
                tensors.append(.fromFloat32(name: "\(item.name).lora_b", shape: [item.outDim, item.rank], values: item.b))
            }
        }
        try SafetensorsIO.write(
            tensors: tensors,
            metadata: ["format": "ravenscar_lora", "rank": "\(rank)", "alpha": "\(alpha)", "model": config.name],
            to: url
        )
    }

    /// Exports merged full weights (`base + scale * B @ A`) as `.safetensors`.
    public func exportMergedSafetensors(to url: URL) throws {
        let d = config.dim, h = config.hidden, v = config.vocabSize
        var tensors: [SafetensorsTensor] = [
            .fromFloat16(name: "embed_tokens.weight", shape: [v, d], values: baseWeightsDequant.embed),
            .fromFloat32(name: "norm.weight", shape: [d], values: baseWeightsDequant.finalGamma),
            .fromFloat16(name: "lm_head.weight", shape: [v, d], values: baseWeightsDequant.lmHead),
        ]
        for l in 0..<config.numLayers {
            let bw = baseWeightsDequant.layers[l]
            let ad = adapters[l]
            tensors.append(.fromFloat32(name: "layers.\(l).input_layernorm.weight", shape: [d], values: bw.gammaAttn))
            tensors.append(.fromFloat16(name: "layers.\(l).self_attn.q_proj.weight", shape: [d, d], values: ad.q.merged(into: bw.wq)))
            tensors.append(.fromFloat16(name: "layers.\(l).self_attn.k_proj.weight", shape: [d, d], values: ad.k.merged(into: bw.wk)))
            tensors.append(.fromFloat16(name: "layers.\(l).self_attn.v_proj.weight", shape: [d, d], values: ad.v.merged(into: bw.wv)))
            tensors.append(.fromFloat16(name: "layers.\(l).self_attn.o_proj.weight", shape: [d, d], values: ad.o.merged(into: bw.wo)))
            tensors.append(.fromFloat32(name: "layers.\(l).post_attention_layernorm.weight", shape: [d], values: bw.gammaFFN))
            tensors.append(.fromFloat16(name: "layers.\(l).mlp.gate_proj.weight", shape: [h, d], values: ad.w1.merged(into: bw.w1)))
            tensors.append(.fromFloat16(name: "layers.\(l).mlp.up_proj.weight", shape: [h, d], values: ad.w3.merged(into: bw.w3)))
            tensors.append(.fromFloat16(name: "layers.\(l).mlp.down_proj.weight", shape: [d, h], values: ad.w2.merged(into: bw.w2)))
        }
        try SafetensorsIO.write(tensors: tensors, metadata: ["format": "ravenscar_merged", "model": config.name], to: url)
    }
}
