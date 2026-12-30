// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Foundation
import os
import Reference

/// Persistent fp16 weight IOSurfaces for one transformer layer.
/// Uploaded ONCE per optimizer step (zero weight copy during forward, backward, or across micro-batches).
public final class LayerWeightSurfaces {
    public let wq: IOSurfaceBuffer
    public let wk: IOSurfaceBuffer
    public let wv: IOSurfaceBuffer
    public let wo: IOSurfaceBuffer
    public let w1: IOSurfaceBuffer
    public let w3: IOSurfaceBuffer
    public let w2: IOSurfaceBuffer

    public init(kernels: ANEBlockKernels) throws {
        wq = try IOSurfaceBuffer(byteCount: kernels.ddSurfaceByteCount)
        wk = try IOSurfaceBuffer(byteCount: kernels.ddSurfaceByteCount)
        wv = try IOSurfaceBuffer(byteCount: kernels.ddSurfaceByteCount)
        wo = try IOSurfaceBuffer(byteCount: kernels.ddSurfaceByteCount)
        w1 = try IOSurfaceBuffer(byteCount: kernels.hdSurfaceByteCount)
        w3 = try IOSurfaceBuffer(byteCount: kernels.hdSurfaceByteCount)
        w2 = try IOSurfaceBuffer(byteCount: kernels.dhSurfaceByteCount)
    }

    public func upload(from w: BlockWeightsFP32) throws {
        try wq.writeFloat16(from: w.wq)
        try wk.writeFloat16(from: w.wk)
        try wv.writeFloat16(from: w.wv)
        try wo.writeFloat16(from: w.wo)
        try w1.writeFloat16(from: w.w1)
        try w3.writeFloat16(from: w.w3)
        try w2.writeFloat16(from: w.w2)
    }

    public func uploadRawFP16(
        wq: UnsafeRawPointer, wk: UnsafeRawPointer, wv: UnsafeRawPointer, wo: UnsafeRawPointer,
        w1: UnsafeRawPointer, w3: UnsafeRawPointer, w2: UnsafeRawPointer,
        ddBytes: Int, hdBytes: Int, dhBytes: Int
    ) throws {
        try self.wq.writeRawBytes(from: wq, count: ddBytes)
        try self.wk.writeRawBytes(from: wk, count: ddBytes)
        try self.wv.writeRawBytes(from: wv, count: ddBytes)
        try self.wo.writeRawBytes(from: wo, count: ddBytes)
        try self.w1.writeRawBytes(from: w1, count: hdBytes)
        try self.w3.writeRawBytes(from: w3, count: hdBytes)
        try self.w2.writeRawBytes(from: w2, count: dhBytes)
    }
}

/// Complete fp32 parameter set for a multi-layer LLaMA-style LM (shared by ANE and Metal GPU engines).
public struct FullLMWeights: Sendable {
    public var embed: [Float]        // [vocab, D]
    public var layers: [BlockWeightsFP32]
    public var finalGamma: [Float]   // [D]
    public var lmHead: [Float]       // [vocab, D]

    public init(embed: [Float], layers: [BlockWeightsFP32], finalGamma: [Float], lmHead: [Float]) {
        self.embed = embed
        self.layers = layers
        self.finalGamma = finalGamma
        self.lmHead = lmHead
    }

    public static func deterministic(
        numLayers: Int, shape: TransformerBlockShape, vocabSize: Int, seed: UInt64 = 42
    ) -> FullLMWeights {
        let d = shape.dim
        let embed = ReferenceOps.makeDeterministic(count: vocabSize * d, seed: seed &+ 1, scale: 0.03)
        let finalGamma = [Float](repeating: 1.0, count: d)
        let lmHead = ReferenceOps.makeDeterministic(count: vocabSize * d, seed: seed &+ 2, scale: 1.0 / sqrt(Float(d)))
        let layers = (0..<numLayers).map { l in
            BlockWeightsFP32.deterministic(shape: shape, seed: seed &+ UInt64((l + 1) * 37))
        }
        return FullLMWeights(embed: embed, layers: layers, finalGamma: finalGamma, lmHead: lmHead)
    }

    public static func zeros(numLayers: Int, shape: TransformerBlockShape, vocabSize: Int) -> FullLMWeights {
        let d = shape.dim
        return FullLMWeights(
            embed: [Float](repeating: 0, count: vocabSize * d),
            layers: (0..<numLayers).map { _ in .zeros(shape: shape) },
            finalGamma: [Float](repeating: 0, count: d),
            lmHead: [Float](repeating: 0, count: vocabSize * d)
        )
    }

    /// Accumulates `other` into `self` in-place: `self += scale * other`.
    public mutating func accumulate(_ other: FullLMWeights, scale: Float = 1.0) {
        func saxpy(_ dst: inout [Float], _ src: [Float]) {
            var sc = scale
            dst.withUnsafeMutableBufferPointer { dPtr in
                src.withUnsafeBufferPointer { sPtr in
                    vDSP_vsma(sPtr.baseAddress!, 1, &sc, dPtr.baseAddress!, 1, dPtr.baseAddress!, 1, vDSP_Length(dPtr.count))
                }
            }
        }
        saxpy(&embed, other.embed)
        saxpy(&finalGamma, other.finalGamma)
        saxpy(&lmHead, other.lmHead)
        for l in 0..<layers.count {
            saxpy(&layers[l].gammaAttn, other.layers[l].gammaAttn)
            saxpy(&layers[l].wq, other.layers[l].wq)
            saxpy(&layers[l].wk, other.layers[l].wk)
            saxpy(&layers[l].wv, other.layers[l].wv)
            saxpy(&layers[l].wo, other.layers[l].wo)
            saxpy(&layers[l].gammaFFN, other.layers[l].gammaFFN)
            saxpy(&layers[l].w1, other.layers[l].w1)
            saxpy(&layers[l].w3, other.layers[l].w3)
            saxpy(&layers[l].w2, other.layers[l].w2)
        }
    }
}

/// Multi-layer ANE + CPU AMX engine using persistent per-layer fp16 weight IOSurfaces and fused dynamic ANE kernels.
public final class PersistentANELM: @unchecked Sendable {
    public let numLayers: Int
    public let shape: TransformerBlockShape
    public let vocabSize: Int
    public let lossScale: LossScaleConfig
    public let kernels: ANEBlockKernels

    private let layerSurfaces: [LayerWeightSurfaces]
    private let dwQueue = DispatchQueue(label: "ravenscar.ane.persistent.dw", qos: .userInteractive)

    public init(
        numLayers: Int,
        shape: TransformerBlockShape,
        vocabSize: Int,
        lossScale: LossScaleConfig = LossScaleConfig(scale: 256.0)
    ) throws {
        self.numLayers = numLayers
        self.shape = shape
        self.vocabSize = vocabSize
        self.lossScale = lossScale
        let compiled = try ANEBlockKernels(shape: shape)
        self.kernels = compiled
        self.layerSurfaces = try (0..<numLayers).map { _ in try LayerWeightSurfaces(kernels: compiled) }
    }

    /// Uploads current fp32 weights into persistent fp16 IOSurfaces (call once per optimizer step).
    public func syncWeights(_ weights: FullLMWeights) throws {
        for l in 0..<numLayers {
            try layerSurfaces[l].upload(from: weights.layers[l])
        }
    }

    /// Zero-conversion raw fp16 copy directly from unified Metal GPU weight buffers into ANE IOSurfaces.
    public func syncLayerRawFP16(
        _ layerIndex: Int,
        wq: UnsafeRawPointer, wk: UnsafeRawPointer, wv: UnsafeRawPointer, wo: UnsafeRawPointer,
        w1: UnsafeRawPointer, w3: UnsafeRawPointer, w2: UnsafeRawPointer
    ) throws {
        let d = shape.dim, h = shape.hidden
        try layerSurfaces[layerIndex].uploadRawFP16(
            wq: wq, wk: wk, wv: wv, wo: wo, w1: w1, w3: w3, w2: w2,
            ddBytes: d * d * 2, hdBytes: h * d * 2, dhBytes: d * h * 2
        )
    }

    /// Runs forward pass of one layer using persistent fp16 weight IOSurfaces + fused dynamic ANE kernels (8 -> 4 dispatches!).
    public func forwardLayer(
        _ layerIndex: Int,
        x: [Float],
        weights w: BlockWeightsFP32
    ) throws -> BlockForwardCache {
        let d = shape.dim, s = shape.seq
        let surf = layerSurfaces[layerIndex]

        let (xn1, invRms1) = TransformerBlockRef.rmsNormForward(x: x, gamma: w.gammaAttn, dim: d, seq: s, eps: shape.rmsEps)
        let (q, k, v, attnOut, probs) = try kernels.qkvAndAttentionForward(
            wqSurface: surf.wq, wkSurface: surf.wk, wvSurface: surf.wv, input: xn1
        )
        let oProj = try kernels.linearDD(weightSurface: surf.wo, input: attnOut, transposeWeight: false)
        let x2 = ReferenceOps.add(x, oProj)

        let (xn2, invRms2) = TransformerBlockRef.rmsNormForward(x: x2, gamma: w.gammaFFN, dim: d, seq: s, eps: shape.rmsEps)
        let (h1, h3, siluH1, gate, ffnOut) = try kernels.ffnForward(
            w1Surface: surf.w1, w3Surface: surf.w3, w2Surface: surf.w2, input: xn2
        )
        let y = ReferenceOps.add(x2, ffnOut)

        return BlockForwardCache(
            x: x, xn1: xn1, invRms1: invRms1,
            q: q, k: k, v: v, probs: probs, attnOut: attnOut,
            x2: x2, xn2: xn2, invRms2: invRms2,
            h1: h1, h3: h3, siluH1: siluH1, gate: gate, y: y
        )
    }

    /// Inference-only forward pass of one layer on ANE: fused QKV->Attn and fused W1+W3+SwiGLU->W2
    /// with ZERO CPU readback of Q/K/V/h1/h3/gate (8 -> 5 dispatches, zero CPU SwiGLU!).
    public func forwardLayerInference(
        _ layerIndex: Int,
        x: [Float],
        weights w: BlockWeightsFP32
    ) throws -> [Float] {
        let d = shape.dim, s = shape.seq
        let surf = layerSurfaces[layerIndex]
        let (xn1, _) = TransformerBlockRef.rmsNormForward(x: x, gamma: w.gammaAttn, dim: d, seq: s, eps: shape.rmsEps)
        let attnOut = try kernels.qkvAndAttentionInference(
            wqSurface: surf.wq, wkSurface: surf.wk, wvSurface: surf.wv, input: xn1
        )
        let oProj = try kernels.linearDD(weightSurface: surf.wo, input: attnOut, transposeWeight: false)
        let x2 = ReferenceOps.add(x, oProj)

        let (xn2, _) = TransformerBlockRef.rmsNormForward(x: x2, gamma: w.gammaFFN, dim: d, seq: s, eps: shape.rmsEps)
        let ffnOut = try kernels.ffnInference(
            w1Surface: surf.w1, w3Surface: surf.w3, w2Surface: surf.w2, input: xn2
        )
        return ReferenceOps.add(x2, ffnOut)
    }

    /// Runs backward pass of one layer using persistent fp16 weight IOSurfaces + fused backward ANE kernels (8 -> 5 dispatches!)
    /// + async CPU AMX `dW` + vectorized SwiGLU backward.
    public func backwardLayer(
        _ layerIndex: Int,
        dyScaled: [Float],
        cache: BlockForwardCache,
        weights w: BlockWeightsFP32,
        unscale: Bool = true
    ) throws -> BlockBackwardResult {
        let d = shape.dim, h = shape.hidden, s = shape.seq
        let surf = layerSurfaces[layerIndex]

        final class Box: @unchecked Sendable {
            var dW2: [Float] = [], dW1: [Float] = [], dW3: [Float] = []
            var dWo: [Float] = [], dWq: [Float] = [], dWk: [Float] = [], dWv: [Float] = []
        }
        let box = Box()
        let grp = DispatchGroup()

        grp.enter()
        dwQueue.async {
            box.dW2 = TransformerBlockRef.sgemmNT(dyScaled, cache.gate, m: d, k: s, n: h)
            grp.leave()
        }
        let dGate = try kernels.linearDH(weightSurface: surf.w2, input: dyScaled, transposeWeight: true)

        let (dH1Const, dH3Const) = swiGLUBackwardVectorized(
            dGate: dGate, h1: cache.h1, h3: cache.h3, siluH1: cache.siluH1
        )

        grp.enter()
        dwQueue.async {
            box.dW1 = TransformerBlockRef.sgemmNT(dH1Const, cache.xn2, m: h, k: s, n: d)
            box.dW3 = TransformerBlockRef.sgemmNT(dH3Const, cache.xn2, m: h, k: s, n: d)
            grp.leave()
        }
        let dXn2 = try kernels.linearHD2SumBackward(w1Surface: surf.w1, w3Surface: surf.w3, dH1: dH1Const, dH3: dH3Const)

        let (dX2Norm, dGammaFFN) = TransformerBlockRef.rmsNormBackward(
            dy: dXn2, x: cache.x2, gamma: w.gammaFFN, invRms: cache.invRms2, dim: d, seq: s
        )
        let dX2 = ReferenceOps.add(dyScaled, dX2Norm)

        grp.enter()
        dwQueue.async {
            box.dWo = TransformerBlockRef.sgemmNT(dX2, cache.attnOut, m: d, k: s, n: d)
            grp.leave()
        }
        let dAttnOut = try kernels.linearDD(weightSurface: surf.wo, input: dX2, transposeWeight: true)
        let (dQ, dK, dV) = try kernels.attentionBackward(
            dOut: dAttnOut, q: cache.q, k: cache.k, v: cache.v, probs: cache.probs
        )

        grp.enter()
        dwQueue.async {
            box.dWq = TransformerBlockRef.sgemmNT(dQ, cache.xn1, m: d, k: s, n: d)
            box.dWk = TransformerBlockRef.sgemmNT(dK, cache.xn1, m: d, k: s, n: d)
            box.dWv = TransformerBlockRef.sgemmNT(dV, cache.xn1, m: d, k: s, n: d)
            grp.leave()
        }
        let dXn1 = try kernels.linearDD3SumBackward(
            wqSurface: surf.wq, wkSurface: surf.wk, wvSurface: surf.wv, dQ: dQ, dK: dK, dV: dV
        )

        let (dXNorm, dGammaAttn) = TransformerBlockRef.rmsNormBackward(
            dy: dXn1, x: cache.x, gamma: w.gammaAttn, invRms: cache.invRms1, dim: d, seq: s
        )
        var dx = ReferenceOps.add(dX2, dXNorm)
        grp.wait()

        if !unscale || lossScale.scale == 1.0 {
            return BlockBackwardResult(
                dx: dx,
                grads: BlockWeightsFP32(
                    gammaAttn: dGammaAttn, wq: box.dWq, wk: box.dWk, wv: box.dWv, wo: box.dWo,
                    gammaFFN: dGammaFFN, w1: box.dW1, w3: box.dW3, w2: box.dW2
                )
            )
        }
        func unscaleArr(_ a: [Float]) -> [Float] {
            var out = [Float](repeating: 0, count: a.count)
            var inv = 1.0 / lossScale.scale
            vDSP_vsmul(a, 1, &inv, &out, 1, vDSP_Length(a.count))
            return out
        }
        dx = unscaleArr(dx)
        return BlockBackwardResult(
            dx: dx,
            grads: BlockWeightsFP32(
                gammaAttn: unscaleArr(dGammaAttn),
                wq: unscaleArr(box.dWq), wk: unscaleArr(box.dWk),
                wv: unscaleArr(box.dWv), wo: unscaleArr(box.dWo),
                gammaFFN: unscaleArr(dGammaFFN),
                w1: unscaleArr(box.dW1), w3: unscaleArr(box.dW3), w2: unscaleArr(box.dW2)
            )
        )
    }

    /// Forward-only pass returning normalized final hidden states in row-major `[seq, dim]`.
    public func forwardHiddenStatesSV(inputs: [Int], weights: FullLMWeights) throws -> [Float] {
        let d = shape.dim, s = shape.seq
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s {
            let tok = inputs[t]
            for c in 0..<d { x[c * s + t] = weights.embed[tok * d + c] }
        }
        for l in 0..<numLayers {
            x = try forwardLayerInference(l, x: x, weights: weights.layers[l])
        }
        let (xNormDS, _) = TransformerBlockRef.rmsNormForward(x: x, gamma: weights.finalGamma, dim: d, seq: s, eps: shape.rmsEps)
        var xNormSD = [Float](repeating: 0, count: s * d)
        vDSP_mtrans(xNormDS, 1, &xNormSD, 1, vDSP_Length(s), vDSP_Length(d))
        return xNormSD
    }

    /// Forward-only pass returning logits `[vocabSize, seq]`.
    public func forwardLogits(inputs: [Int], weights: FullLMWeights) throws -> [Float] {
        let d = shape.dim, s = shape.seq
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s {
            let tok = inputs[t]
            for c in 0..<d { x[c * s + t] = weights.embed[tok * d + c] }
        }
        for l in 0..<numLayers {
            x = try forwardLayerInference(l, x: x, weights: weights.layers[l])
        }
        let (xNorm, _) = TransformerBlockRef.rmsNormForward(x: x, gamma: weights.finalGamma, dim: d, seq: s, eps: shape.rmsEps)
        return TransformerBlockRef.sgemmNN(weights.lmHead, xNorm, m: vocabSize, k: d, n: s)
    }

    /// Runs one micro-batch forward + backward on ANE + CPU AMX and returns `(loss, unscaledGrads)`.
    public func forwardBackwardMicroBatch(
        inputs: [Int],
        targets: [Int],
        weights: FullLMWeights
    ) throws -> (loss: Float, grads: FullLMWeights) {
        let d = shape.dim, s = shape.seq, v = vocabSize
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s {
            let tok = inputs[t]
            for c in 0..<d { x[c * s + t] = weights.embed[tok * d + c] }
        }

        var caches: [BlockForwardCache] = []
        caches.reserveCapacity(numLayers)
        for l in 0..<numLayers {
            let c = try forwardLayer(l, x: x, weights: weights.layers[l])
            caches.append(c)
            x = c.y
        }

        let (xNorm, invRms) = TransformerBlockRef.rmsNormForward(x: x, gamma: weights.finalGamma, dim: d, seq: s, eps: shape.rmsEps)
        let logits = TransformerBlockRef.sgemmNN(weights.lmHead, xNorm, m: v, k: d, n: s)

        // Transpose [V, S] -> contiguous row-major [S, V] ONCE so multi-core softmax/CE has zero per-token heap allocs & zero strided cache misses!
        var logitsSV = [Float](repeating: 0, count: s * v)
        vDSP_mtrans(logits, 1, &logitsSV, 1, vDSP_Length(s), vDSP_Length(v))
        var tokenLosses = [Float](repeating: 0, count: s)
        let invS = 1.0 / Float(s)

        final class SoftmaxCtx: @unchecked Sendable {
            let rows: UnsafeMutablePointer<Float>
            let losses: UnsafeMutablePointer<Float>
            let tgts: [Int]
            var flagLock = os_unfair_lock()
            var nonFinite = false
            init(rows: UnsafeMutablePointer<Float>, losses: UnsafeMutablePointer<Float>, tgts: [Int]) {
                self.rows = rows; self.losses = losses; self.tgts = tgts
            }
            func markNonFinite() {
                os_unfair_lock_lock(&flagLock)
                nonFinite = true
                os_unfair_lock_unlock(&flagLock)
            }
        }
        var hadNonFinite = false
        logitsSV.withUnsafeMutableBufferPointer { svPtr in
            tokenLosses.withUnsafeMutableBufferPointer { lossPtr in
                let ctx = SoftmaxCtx(rows: svPtr.baseAddress!, losses: lossPtr.baseAddress!, tgts: targets)
                DispatchQueue.concurrentPerform(iterations: s) { t in
                    let row = ctx.rows.advanced(by: t * v)
                    var maxVal: Float = 0
                    vDSP_maxv(row, 1, &maxVal, vDSP_Length(v))
                    if !maxVal.isFinite {
                        ctx.markNonFinite()
                        return
                    }
                    var negMax = -maxVal
                    vDSP_vsadd(row, 1, &negMax, row, 1, vDSP_Length(v))
                    var n32 = Int32(v)
                    vvexpf(row, row, &n32)
                    var sumE: Float = 0
                    vDSP_sve(row, 1, &sumE, vDSP_Length(v))
                    if !sumE.isFinite || sumE <= 0 {
                        ctx.markNonFinite()
                        return
                    }
                    var invSum = 1.0 / sumE
                    vDSP_vsmul(row, 1, &invSum, row, 1, vDSP_Length(v))
                    let tgt = ctx.tgts[t]
                    let pTgt = max(row[tgt], 1e-12)
                    ctx.losses[t] = -logf(pTgt) * invS
                    row[tgt] -= 1.0
                    var sc = invS
                    vDSP_vsmul(row, 1, &sc, row, 1, vDSP_Length(v))
                }
                hadNonFinite = ctx.nonFinite
            }
        }
        if hadNonFinite {
            throw EngineError.nonFiniteDetected(stage: "ane.lm.logits")
        }
        var dLogits = [Float](repeating: 0, count: v * s)
        vDSP_mtrans(logitsSV, 1, &dLogits, 1, vDSP_Length(v), vDSP_Length(s))

        var loss: Float = 0
        vDSP_sve(tokenLosses, 1, &loss, vDSP_Length(s))
        guard loss.isFinite else { throw EngineError.nonFiniteDetected(stage: "ane.lm.loss") }

        let dLMHead = TransformerBlockRef.sgemmNT(dLogits, xNorm, m: v, k: s, n: d)
        let dXNorm = TransformerBlockRef.sgemmTN(weights.lmHead, dLogits, m: d, k: v, n: s)
        let (dXFinal, dFinalGamma) = TransformerBlockRef.rmsNormBackward(
            dy: dXNorm, x: x, gamma: weights.finalGamma, invRms: invRms, dim: d, seq: s
        )

        var dyScaled = [Float](repeating: 0, count: dXFinal.count)
        var ls = lossScale.scale
        vDSP_vsmul(dXFinal, 1, &ls, &dyScaled, 1, vDSP_Length(dXFinal.count))

        var layerGrads = [BlockWeightsFP32](repeating: .zeros(shape: shape), count: numLayers)
        var invScale = 1.0 / lossScale.scale
        for l in stride(from: numLayers - 1, through: 0, by: -1) {
            let bwd = try backwardLayer(l, dyScaled: dyScaled, cache: caches[l], weights: weights.layers[l], unscale: false)
            func unscale(_ a: [Float]) -> [Float] {
                var o = [Float](repeating: 0, count: a.count)
                vDSP_vsmul(a, 1, &invScale, &o, 1, vDSP_Length(a.count))
                return o
            }
            layerGrads[l] = BlockWeightsFP32(
                gammaAttn: unscale(bwd.grads.gammaAttn),
                wq: unscale(bwd.grads.wq), wk: unscale(bwd.grads.wk),
                wv: unscale(bwd.grads.wv), wo: unscale(bwd.grads.wo),
                gammaFFN: unscale(bwd.grads.gammaFFN),
                w1: unscale(bwd.grads.w1), w3: unscale(bwd.grads.w3), w2: unscale(bwd.grads.w2)
            )
            dyScaled = bwd.dx
        }

        var dy = [Float](repeating: 0, count: dyScaled.count)
        vDSP_vsmul(dyScaled, 1, &invScale, &dy, 1, vDSP_Length(dyScaled.count))
        var dEmbed = [Float](repeating: 0, count: v * d)
        for t in 0..<s {
            let tok = inputs[t]
            for c in 0..<d { dEmbed[tok * d + c] += dy[c * s + t] }
        }

        let grads = FullLMWeights(embed: dEmbed, layers: layerGrads, finalGamma: dFinalGamma, lmHead: dLMHead)
        try FiniteGuard.ensureFinite(grads.lmHead, stage: "ane.lm.dLMHead")
        return (loss, grads)
    }

    /// Periodic CPU reference drift check on layer 0 (Rule 5: stops training on stale weights or drift).
    public func driftCheckLayer0(weights: FullLMWeights, minCosine: Double = 0.995) throws -> Double {
        let x = ReferenceOps.makeDeterministic(count: shape.dim * shape.seq, seed: 31415, scale: 0.4)
        let aneY = try forwardLayer(0, x: x, weights: weights.layers[0]).y
        let refY = TransformerBlockRef.forward(x: x, weights: weights.layers[0], shape: shape).y
        let m = ReferenceOps.compare(actual: aneY, expected: refY)
        if m.hasNonFinite {
            throw EngineError.nonFiniteDetected(stage: "drift_check.layer0")
        }
        if m.cosineSimilarity < minCosine {
            throw EngineError.gradientCheckFailed(
                tensor: "drift_check.layer0.y",
                cosine: m.cosineSimilarity,
                maxAbsError: m.maxAbsError,
                requiredCosine: minCosine
            )
        }
        return m.cosineSimilarity
    }
}
