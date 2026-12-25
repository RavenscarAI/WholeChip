// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Foundation
import Reference

/// Placement manifest recording where each transformer block operation executes.
public struct BlockExecutionPlacement: Codable, Sendable {
    public let qkvProjectionsForward: String
    public let attentionForward: String
    public let outputProjectionForward: String
    public let ffnProjectionsForward: String
    public let rmsNormAndSwiGLU: String
    public let inputGradProjectionsBackward: String
    public let attentionBackward: String
    public let weightGradientsBackward: String

    public static let ne2Default = BlockExecutionPlacement(
        qkvProjectionsForward: "ANE (Door 1 dynamic fp16 matmul)",
        attentionForward: "ANE (Door 1 explicit causal mask + softmax + matmul)",
        outputProjectionForward: "ANE (Door 1 dynamic fp16 matmul)",
        ffnProjectionsForward: "ANE (Door 1 dynamic fp16 matmul)",
        rmsNormAndSwiGLU: "CPU fp32 (Accelerate / scalar exact)",
        inputGradProjectionsBackward: "ANE (Door 1 dynamic fp16 transposed matmul)",
        attentionBackward: "ANE (Door 1 attention backward kernel)",
        weightGradientsBackward: "CPU Accelerate AMX/SME (async cblas_sgemm overlapped with ANE)"
    )
}

/// Runs one transformer block's forward and backward passes across ANE (Door 1 dynamic kernels)
/// and CPU Accelerate AMX/SME (overlapped async `dW` + exact fp32 RMSNorm/SwiGLU).
public final class ANETransformerBlock {
    public let kernels: ANEBlockKernels
    public let shape: TransformerBlockShape
    public let placement: BlockExecutionPlacement = .ne2Default
    private let dwQueue = DispatchQueue(label: "ravenscar.engine.dw", qos: .userInitiated)

    public init(kernels: ANEBlockKernels) {
        self.kernels = kernels
        self.shape = kernels.shape
    }

    public func forward(x: [Float], weights w: BlockWeightsFP32) throws -> BlockForwardCache {
        let d = shape.dim, h = shape.hidden, s = shape.seq
        try FiniteGuard.ensureFinite(x, stage: "block.fwd.input")

        // 1. Pre-attention RMSNorm (CPU fp32)
        let (xn1, invRms1) = TransformerBlockRef.rmsNormForward(
            x: x, gamma: w.gammaAttn, dim: d, seq: s, eps: shape.rmsEps
        )

        // 2. Q, K, V projections (ANE)
        let q = try kernels.linearDD(weight: w.wq, input: xn1, transposeWeight: false)
        let k = try kernels.linearDD(weight: w.wk, input: xn1, transposeWeight: false)
        let v = try kernels.linearDD(weight: w.wv, input: xn1, transposeWeight: false)

        // 3. Multi-head causal attention (ANE)
        let (attnOut, probs) = try kernels.attentionForward(q: q, k: k, v: v)

        // 4. Output projection (ANE) + residual (CPU fp32)
        let oProj = try kernels.linearDD(weight: w.wo, input: attnOut, transposeWeight: false)
        let x2 = ReferenceOps.add(x, oProj)

        // 5. Pre-FFN RMSNorm (CPU fp32)
        let (xn2, invRms2) = TransformerBlockRef.rmsNormForward(
            x: x2, gamma: w.gammaFFN, dim: d, seq: s, eps: shape.rmsEps
        )

        // 6. SwiGLU FFN: W1/W3 on ANE, silu*gate on CPU fp32, W2 on ANE
        let h1 = try kernels.linearHD(weight: w.w1, input: xn2, transposeWeight: false)
        let h3 = try kernels.linearHD(weight: w.w3, input: xn2, transposeWeight: false)
        var siluH1 = [Float](repeating: 0, count: h * s)
        var gate = [Float](repeating: 0, count: h * s)
        for idx in 0..<(h * s) {
            let v1 = h1[idx]
            let sig = 1.0 / (1.0 + expf(-v1))
            let sv = v1 * sig
            siluH1[idx] = sv
            gate[idx] = sv * h3[idx]
        }
        let ffnOut = try kernels.linearDH(weight: w.w2, input: gate, transposeWeight: false)
        let y = ReferenceOps.add(x2, ffnOut)
        try FiniteGuard.ensureFinite(y, stage: "block.fwd.output")

        return BlockForwardCache(
            x: x, xn1: xn1, invRms1: invRms1,
            q: q, k: k, v: v, probs: probs, attnOut: attnOut,
            x2: x2, xn2: xn2, invRms2: invRms2,
            h1: h1, h3: h3, siluH1: siluH1, gate: gate, y: y
        )
    }

    /// Backward pass with optional fp16 loss scaling to prevent underflow on the ANE.
    /// Returns unscaled fp32 gradients unless `returnScaledGradients` is true (e.g. for direct Adam scaling).
    public func backward(
        dy: [Float],
        cache: BlockForwardCache,
        weights w: BlockWeightsFP32,
        lossScale: LossScaleConfig = LossScaleConfig(scale: 1.0),
        returnScaledGradients: Bool = false
    ) throws -> BlockBackwardResult {
        let d = shape.dim, h = shape.hidden, s = shape.seq
        try FiniteGuard.ensureFinite(dy, stage: "block.bwd.dy")

        // Scale incoming gradient before fp16 ANE backward passes
        let scale = lossScale.scale
        let dyScaled: [Float]
        if scale == 1.0 {
            dyScaled = dy
        } else {
            var tmp = [Float](repeating: 0, count: dy.count)
            var sc = scale
            vDSP_vsmul(dy, 1, &sc, &tmp, 1, vDSP_Length(dy.count))
            dyScaled = tmp
        }

        // Holder for async CPU AMX weight gradient results
        final class GradBox: @unchecked Sendable {
            var dW2: [Float] = []
            var dW1: [Float] = []
            var dW3: [Float] = []
            var dWo: [Float] = []
            var dWq: [Float] = []
            var dWk: [Float] = []
            var dWv: [Float] = []
        }
        let box = GradBox()
        let grp = DispatchGroup()

        // 6b. FFN down projection backward: dW2 async on CPU AMX, dGate on ANE
        grp.enter()
        dwQueue.async {
            box.dW2 = TransformerBlockRef.sgemmNT(dyScaled, cache.gate, m: d, k: s, n: h)
            grp.leave()
        }
        let dGate = try kernels.linearDH(weight: w.w2, input: dyScaled, transposeWeight: true)

        // SwiGLU backward (CPU fp32)
        var dH1 = [Float](repeating: 0, count: h * s)
        var dH3 = [Float](repeating: 0, count: h * s)
        for idx in 0..<(h * s) {
            let v1 = cache.h1[idx]
            let sig = 1.0 / (1.0 + expf(-v1))
            let dSilu = sig * (1.0 + v1 * (1.0 - sig))
            dH3[idx] = dGate[idx] * cache.siluH1[idx]
            dH1[idx] = dGate[idx] * cache.h3[idx] * dSilu
        }

        // W1, W3 weight grads async on CPU AMX; input grads on ANE
        let dH1Const = dH1
        let dH3Const = dH3
        grp.enter()
        dwQueue.async {
            box.dW1 = TransformerBlockRef.sgemmNT(dH1Const, cache.xn2, m: h, k: s, n: d)
            box.dW3 = TransformerBlockRef.sgemmNT(dH3Const, cache.xn2, m: h, k: s, n: d)
            grp.leave()
        }
        let dXn2From1 = try kernels.linearHD(weight: w.w1, input: dH1Const, transposeWeight: true)
        let dXn2From3 = try kernels.linearHD(weight: w.w3, input: dH3Const, transposeWeight: true)
        let dXn2 = ReferenceOps.add(dXn2From1, dXn2From3)

        // 5b. Pre-FFN RMSNorm backward + residual
        let (dX2Norm, dGammaFFN) = TransformerBlockRef.rmsNormBackward(
            dy: dXn2, x: cache.x2, gamma: w.gammaFFN, invRms: cache.invRms2, dim: d, seq: s
        )
        let dX2 = ReferenceOps.add(dyScaled, dX2Norm)

        // 4b. Output projection backward: dWo async on CPU AMX, dAttnOut on ANE
        grp.enter()
        dwQueue.async {
            box.dWo = TransformerBlockRef.sgemmNT(dX2, cache.attnOut, m: d, k: s, n: d)
            grp.leave()
        }
        let dAttnOut = try kernels.linearDD(weight: w.wo, input: dX2, transposeWeight: true)

        // 3b. Multi-head causal attention backward on ANE
        let (dQ, dK, dV) = try kernels.attentionBackward(
            dOut: dAttnOut, q: cache.q, k: cache.k, v: cache.v, probs: cache.probs
        )

        // 2b. Q, K, V backward: dWq/dWk/dWv async on CPU AMX, dXn1 on ANE
        grp.enter()
        dwQueue.async {
            box.dWq = TransformerBlockRef.sgemmNT(dQ, cache.xn1, m: d, k: s, n: d)
            box.dWk = TransformerBlockRef.sgemmNT(dK, cache.xn1, m: d, k: s, n: d)
            box.dWv = TransformerBlockRef.sgemmNT(dV, cache.xn1, m: d, k: s, n: d)
            grp.leave()
        }
        let dXn1Q = try kernels.linearDD(weight: w.wq, input: dQ, transposeWeight: true)
        let dXn1K = try kernels.linearDD(weight: w.wk, input: dK, transposeWeight: true)
        let dXn1V = try kernels.linearDD(weight: w.wv, input: dV, transposeWeight: true)
        let dXn1 = ReferenceOps.add(ReferenceOps.add(dXn1Q, dXn1K), dXn1V)

        // 1b. Pre-attention RMSNorm backward + residual
        let (dXNorm, dGammaAttn) = TransformerBlockRef.rmsNormBackward(
            dy: dXn1, x: cache.x, gamma: w.gammaAttn, invRms: cache.invRms1, dim: d, seq: s
        )
        var dx = ReferenceOps.add(dX2, dXNorm)

        grp.wait()

        func unscaleIfNeeded(_ arr: [Float]) -> [Float] {
            if returnScaledGradients || scale == 1.0 { return arr }
            var out = [Float](repeating: 0, count: arr.count)
            var inv = 1.0 / scale
            vDSP_vsmul(arr, 1, &inv, &out, 1, vDSP_Length(arr.count))
            return out
        }

        dx = unscaleIfNeeded(dx)
        let grads = BlockWeightsFP32(
            gammaAttn: unscaleIfNeeded(dGammaAttn),
            wq: unscaleIfNeeded(box.dWq),
            wk: unscaleIfNeeded(box.dWk),
            wv: unscaleIfNeeded(box.dWv),
            wo: unscaleIfNeeded(box.dWo),
            gammaFFN: unscaleIfNeeded(dGammaFFN),
            w1: unscaleIfNeeded(box.dW1),
            w3: unscaleIfNeeded(box.dW3),
            w2: unscaleIfNeeded(box.dW2)
        )

        try FiniteGuard.ensureFinite(dx, stage: "block.bwd.dx")
        try FiniteGuard.ensureFinite(grads.wq, stage: "block.bwd.dWq")
        try FiniteGuard.ensureFinite(grads.w1, stage: "block.bwd.dW1")
        try FiniteGuard.ensureFinite(grads.w2, stage: "block.bwd.dW2")

        return BlockBackwardResult(dx: dx, grads: grads)
    }
}
