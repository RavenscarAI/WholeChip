// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Foundation
import Reference

/// Minimal multi-block byte-level language model (vocab = 256) used for the NE-2 2-block smoke test.
/// Transformer blocks run forward + backward on the ANE (`ANETransformerBlock`);
/// byte embeddings, final RMSNorm, cross-entropy loss, and AdamW run in fp32 on CPU.
public final class TinyByteLM {
    public let shape: TransformerBlockShape
    public let numLayers: Int
    public let vocabSize = 256
    public let lossScale: LossScaleConfig

    private let blockRunner: ANETransformerBlock
    public var embed: [Float]          // [vocabSize, D]
    public var layers: [BlockWeightsFP32]
    public var finalGamma: [Float]     // [D]
    public var lmHead: [Float]         // [vocabSize, D]

    private var opt: AdamWOptimizer
    private var embedState: AdamTensorState
    private var finalGammaState: AdamTensorState
    private var lmHeadState: AdamTensorState
    private var layerStates: [(
        gammaAttn: AdamTensorState, wq: AdamTensorState, wk: AdamTensorState,
        wv: AdamTensorState, wo: AdamTensorState, gammaFFN: AdamTensorState,
        w1: AdamTensorState, w3: AdamTensorState, w2: AdamTensorState
    )]

    public init(
        shape: TransformerBlockShape,
        numLayers: Int = 2,
        learningRate: Float = 1e-3,
        lossScale: LossScaleConfig = LossScaleConfig(scale: 256.0),
        seed: UInt64 = 42
    ) throws {
        self.shape = shape
        self.numLayers = numLayers
        self.lossScale = lossScale
        let kernels = try ANEBlockKernels(shape: shape)
        self.blockRunner = ANETransformerBlock(kernels: kernels)

        let d = shape.dim, h = shape.hidden
        let embScale = 0.05 as Float
        self.embed = ReferenceOps.makeDeterministic(count: vocabSize * d, seed: seed &+ 1, scale: embScale)
        self.finalGamma = [Float](repeating: 1.0, count: d)
        self.lmHead = ReferenceOps.makeDeterministic(count: vocabSize * d, seed: seed &+ 2, scale: 1.0 / sqrt(Float(d)))
        self.layers = (0..<numLayers).map { l in
            BlockWeightsFP32.deterministic(shape: shape, seed: seed &+ UInt64((l + 1) * 31))
        }

        self.opt = AdamWOptimizer(learningRate: learningRate, weightDecay: 0.01, lossScale: lossScale)
        self.embedState = AdamTensorState(count: vocabSize * d)
        self.finalGammaState = AdamTensorState(count: d)
        self.lmHeadState = AdamTensorState(count: vocabSize * d)
        self.layerStates = (0..<numLayers).map { _ in
            (
                AdamTensorState(count: d), AdamTensorState(count: d * d), AdamTensorState(count: d * d),
                AdamTensorState(count: d * d), AdamTensorState(count: d * d), AdamTensorState(count: d),
                AdamTensorState(count: h * d), AdamTensorState(count: h * d), AdamTensorState(count: d * h)
            )
        }
    }

    /// Performs one forward + backward + AdamW step on a sequence of `shape.seq` input bytes and targets.
    /// Returns cross-entropy loss (nats). Halts immediately on NaN or Inf (Rule 5).
    public func trainStep(inputs: [UInt8], targets: [UInt8]) throws -> Float {
        let d = shape.dim, s = shape.seq, v = vocabSize
        guard inputs.count == s && targets.count == s else {
            throw EngineError.invalidInput(detail: "Expected \(s) input and target bytes")
        }

        // 1. Embedding lookup -> channel-first [D, S]
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s {
            let tok = Int(inputs[t])
            for c in 0..<d {
                x[c * s + t] = embed[tok * d + c]
            }
        }

        // 2. Transformer blocks forward (ANE)
        var caches: [BlockForwardCache] = []
        caches.reserveCapacity(numLayers)
        for l in 0..<numLayers {
            let cache = try blockRunner.forward(x: x, weights: layers[l])
            caches.append(cache)
            x = cache.y
        }

        // 3. Final RMSNorm + LM head logits [V, S]
        let (xNorm, invRms) = TransformerBlockRef.rmsNormForward(x: x, gamma: finalGamma, dim: d, seq: s, eps: shape.rmsEps)
        let logits = TransformerBlockRef.sgemmNN(lmHead, xNorm, m: v, k: d, n: s)
        try FiniteGuard.ensureFinite(logits, stage: "tinylm.logits")

        // 4. Cross-entropy loss + gradient (softmax - one_hot) / S
        let probs = ReferenceOps.softmaxChannel(x: logits, channels: v, spatial: s)
        var loss: Float = 0
        var dLogits = probs
        let invS = 1.0 / Float(s)
        for t in 0..<s {
            let tgt = Int(targets[t])
            let p = max(probs[tgt * s + t], 1e-12)
            loss -= logf(p) * invS
            dLogits[tgt * s + t] -= 1.0
        }
        guard loss.isFinite else {
            throw EngineError.nonFiniteDetected(stage: "tinylm.loss")
        }

        // Scale dLogits by lossScale / S for fp16 ANE backward + scale-invariant Adam
        var sc = lossScale.scale * invS
        vDSP_vsmul(dLogits, 1, &sc, &dLogits, 1, vDSP_Length(dLogits.count))

        // 5. LM head + final RMSNorm backward (already scaled by lossScale)
        let dLMHead = TransformerBlockRef.sgemmNT(dLogits, xNorm, m: v, k: s, n: d)
        let dXNorm = TransformerBlockRef.sgemmTN(lmHead, dLogits, m: d, k: v, n: s)
        let (dXFinal, dFinalGamma) = TransformerBlockRef.rmsNormBackward(
            dy: dXNorm, x: x, gamma: finalGamma, invRms: invRms, dim: d, seq: s
        )

        // 6. Transformer blocks backward (ANE, passing already-scaled gradient with scale=1)
        var dy = dXFinal
        var layerGrads: [BlockWeightsFP32] = Array(repeating: .zeros(shape: shape), count: numLayers)
        for l in stride(from: numLayers - 1, through: 0, by: -1) {
            let bwd = try blockRunner.backward(
                dy: dy, cache: caches[l], weights: layers[l],
                lossScale: LossScaleConfig(scale: 1.0),
                returnScaledGradients: true
            )
            layerGrads[l] = bwd.grads
            dy = bwd.dx
        }

        // 7. Embedding gradient
        var dEmbed = [Float](repeating: 0, count: v * d)
        for t in 0..<s {
            let tok = Int(inputs[t])
            for c in 0..<d {
                dEmbed[tok * d + c] += dy[c * s + t]
            }
        }

        // 8. AdamW update (scale-invariant via eps * lossScale)
        opt.nextStep()
        try opt.update(param: &embed, scaledGrad: dEmbed, state: &embedState, name: "embed")
        try opt.update(param: &finalGamma, scaledGrad: dFinalGamma, state: &finalGammaState, name: "finalGamma")
        try opt.update(param: &lmHead, scaledGrad: dLMHead, state: &lmHeadState, name: "lmHead")
        for l in 0..<numLayers {
            try opt.update(param: &layers[l].gammaAttn, scaledGrad: layerGrads[l].gammaAttn, state: &layerStates[l].gammaAttn, name: "L\(l).gammaAttn")
            try opt.update(param: &layers[l].wq, scaledGrad: layerGrads[l].wq, state: &layerStates[l].wq, name: "L\(l).wq")
            try opt.update(param: &layers[l].wk, scaledGrad: layerGrads[l].wk, state: &layerStates[l].wk, name: "L\(l).wk")
            try opt.update(param: &layers[l].wv, scaledGrad: layerGrads[l].wv, state: &layerStates[l].wv, name: "L\(l).wv")
            try opt.update(param: &layers[l].wo, scaledGrad: layerGrads[l].wo, state: &layerStates[l].wo, name: "L\(l).wo")
            try opt.update(param: &layers[l].gammaFFN, scaledGrad: layerGrads[l].gammaFFN, state: &layerStates[l].gammaFFN, name: "L\(l).gammaFFN")
            try opt.update(param: &layers[l].w1, scaledGrad: layerGrads[l].w1, state: &layerStates[l].w1, name: "L\(l).w1")
            try opt.update(param: &layers[l].w3, scaledGrad: layerGrads[l].w3, state: &layerStates[l].w3, name: "L\(l).w3")
            try opt.update(param: &layers[l].w2, scaledGrad: layerGrads[l].w2, state: &layerStates[l].w2, name: "L\(l).w2")
        }

        return loss
    }
}
