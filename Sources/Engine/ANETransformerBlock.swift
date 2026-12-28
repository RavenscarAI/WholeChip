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
        qkvProjectionsForward: "ANE (Door 1 fused 3-way dynamic fp16 QKV matmul)",
        attentionForward: "ANE (Door 1 explicit causal mask + softmax + matmul, zero-copy QKV surfaces)",
        outputProjectionForward: "ANE (Door 1 dynamic fp16 matmul)",
        ffnProjectionsForward: "ANE (Door 1 fused W1+W3+SwiGLU -> zero-copy W2 matmul)",
        rmsNormAndSwiGLU: "CPU fp32 RMSNorm (Accelerate) + ANE SwiGLU fwd / vectorized Accelerate SwiGLU bwd",
        inputGradProjectionsBackward: "ANE (Door 1 fused 2-way FFN + 3-way QKV transposed matmul+sum)",
        attentionBackward: "ANE (Door 1 attention backward kernel)",
        weightGradientsBackward: "CPU Accelerate AMX/SME (async cblas_sgemm overlapped with ANE)"
    )
}

/// Vectorized Accelerate SwiGLU backward helper shared by `ANETransformerBlock` and `PersistentANELM`.
@inline(__always)
internal func swiGLUBackwardVectorized(
    dGate: [Float], h1: [Float], h3: [Float], siluH1: [Float]
) -> (dH1: [Float], dH3: [Float]) {
    let n = h1.count
    var dH3 = [Float](repeating: 0, count: n)
    var dH1 = [Float](repeating: 0, count: n)
    if n == 0 { return (dH1, dH3) }

    // dH3 = dGate * siluH1
    vDSP_vmul(dGate, 1, siluH1, 1, &dH3, 1, vDSP_Length(n))

    // sig = 1 / (1 + exp(-h1))
    var sig = [Float](repeating: 0, count: n)
    vDSP_vneg(h1, 1, &sig, 1, vDSP_Length(n))
    var n32 = Int32(n)
    vvexpf(&sig, sig, &n32)
    var one: Float = 1.0
    vDSP_vsadd(sig, 1, &one, &sig, 1, vDSP_Length(n))
    vDSP_svdiv(&one, sig, 1, &sig, 1, vDSP_Length(n))

    // dSilu = sig * (1 + h1 * (1 - sig)) = sig + siluH1 * (1 - sig)
    // Using tmp = 1 - sig, tmp = h1 * tmp + 1, dSilu = sig * tmp
    var tmp = [Float](repeating: 0, count: n)
    var negOne: Float = -1.0
    vDSP_vsmsa(sig, 1, &negOne, &one, &tmp, 1, vDSP_Length(n))  // 1 - sig
    vDSP_vma(h1, 1, tmp, 1, &one, 0, &tmp, 1, vDSP_Length(n))   // 1 + h1 * (1 - sig)
    vDSP_vmul(sig, 1, tmp, 1, &tmp, 1, vDSP_Length(n))          // dSilu
    vDSP_vmul(dGate, 1, h3, 1, &dH1, 1, vDSP_Length(n))         // dGate * h3
    vDSP_vmul(dH1, 1, tmp, 1, &dH1, 1, vDSP_Length(n))          // dH1 = dGate * h3 * dSilu
    return (dH1, dH3)
}

/// Runs one transformer block's forward and backward passes across ANE (Door 1 dynamic fused kernels)
/// and CPU Accelerate AMX/SME (overlapped async `dW` + exact fp32 RMSNorm).
public final class ANETransformerBlock {
    public let kernels: ANEBlockKernels
    public let shape: TransformerBlockShape
    public let placement: BlockExecutionPlacement = .ne2Default
    private let dwQueue = DispatchQueue(label: "ravenscar.engine.dw", qos: .userInteractive)

    public init(kernels: ANEBlockKernels) {
        self.kernels = kernels
        self.shape = kernels.shape
    }

    public func forward(x: [Float], weights w: BlockWeightsFP32) throws -> BlockForwardCache {
        let d = shape.dim, s = shape.seq
        try FiniteGuard.ensureFinite(x, stage: "block.fwd.input")

        // 1. Pre-attention RMSNorm (CPU fp32)
        let (xn1, invRms1) = TransformerBlockRef.rmsNormForward(
            x: x, gamma: w.gammaAttn, dim: d, seq: s, eps: shape.rmsEps
        )

        // 2-3. Fused Q, K, V projections -> zero-copy IOSurface handoff -> Multi-head causal attention (ANE)
        let (q, k, v, attnOut, probs) = try kernels.qkvAndAttentionForward(
            wq: w.wq, wk: w.wk, wv: w.wv, input: xn1
        )

        // 4. Output projection (ANE) + residual (CPU fp32)
        let oProj = try kernels.linearDD(weight: w.wo, input: attnOut, transposeWeight: false)
        let x2 = ReferenceOps.add(x, oProj)

        // 5. Pre-FFN RMSNorm (CPU fp32)
        let (xn2, invRms2) = TransformerBlockRef.rmsNormForward(
            x: x2, gamma: w.gammaFFN, dim: d, seq: s, eps: shape.rmsEps
        )

        // 6. Fused SwiGLU FFN on ANE: (W1, W3, SwiGLU) -> zero-copy gate surface -> W2
        let (h1, h3, siluH1, gate, ffnOut) = try kernels.ffnForward(
            w1: w.w1, w3: w.w3, w2: w.w2, input: xn2
        )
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

        // Vectorized SwiGLU backward (CPU Accelerate fp32)
        let (dH1Const, dH3Const) = swiGLUBackwardVectorized(
            dGate: dGate, h1: cache.h1, h3: cache.h3, siluH1: cache.siluH1
        )

        // W1, W3 weight grads async on CPU AMX; fused W1^T@dH1 + W3^T@dH3 in ONE ANE dispatch!
        grp.enter()
        dwQueue.async {
            box.dW1 = TransformerBlockRef.sgemmNT(dH1Const, cache.xn2, m: h, k: s, n: d)
            box.dW3 = TransformerBlockRef.sgemmNT(dH3Const, cache.xn2, m: h, k: s, n: d)
            grp.leave()
        }
        let dXn2 = try kernels.linearHD2SumBackward(w1: w.w1, w3: w.w3, dH1: dH1Const, dH3: dH3Const)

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

        // 2b. Q, K, V backward: dWq/dWk/dWv async on CPU AMX; fused 3-way dXn1 in ONE ANE dispatch!
        grp.enter()
        dwQueue.async {
            box.dWq = TransformerBlockRef.sgemmNT(dQ, cache.xn1, m: d, k: s, n: d)
            box.dWk = TransformerBlockRef.sgemmNT(dK, cache.xn1, m: d, k: s, n: d)
            box.dWv = TransformerBlockRef.sgemmNT(dV, cache.xn1, m: d, k: s, n: d)
            grp.leave()
        }
        let dXn1 = try kernels.linearDD3SumBackward(wq: w.wq, wk: w.wk, wv: w.wv, dQ: dQ, dK: dK, dV: dV)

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
