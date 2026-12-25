// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Foundation

/// Shape of one LLaMA-style transformer block (pre-RMSNorm, multi-head causal attention, SwiGLU FFN).
public struct TransformerBlockShape: Codable, Equatable, Sendable {
    public let dim: Int
    public let heads: Int
    public let hidden: Int
    public let seq: Int
    public let rmsEps: Float

    public var headDim: Int { dim / heads }

    public init(dim: Int, heads: Int, hidden: Int, seq: Int, rmsEps: Float = 1e-5) {
        precondition(dim > 0 && heads > 0 && dim % heads == 0 && hidden > 0 && seq > 0)
        self.dim = dim
        self.heads = heads
        self.hidden = hidden
        self.seq = seq
        self.rmsEps = rmsEps
    }

    public static let stories110M = TransformerBlockShape(dim: 768, heads: 12, hidden: 2048, seq: 256)
}

/// All trainable weights of one transformer block in fp32 (row-major `[out, in]`).
public struct BlockWeightsFP32: Sendable {
    public var gammaAttn: [Float] // [D]
    public var wq: [Float]        // [D, D]
    public var wk: [Float]        // [D, D]
    public var wv: [Float]        // [D, D]
    public var wo: [Float]        // [D, D]
    public var gammaFFN: [Float]  // [D]
    public var w1: [Float]        // [H, D] gate
    public var w3: [Float]        // [H, D] up
    public var w2: [Float]        // [D, H] down

    public init(
        gammaAttn: [Float], wq: [Float], wk: [Float], wv: [Float], wo: [Float],
        gammaFFN: [Float], w1: [Float], w3: [Float], w2: [Float]
    ) {
        self.gammaAttn = gammaAttn
        self.wq = wq; self.wk = wk; self.wv = wv; self.wo = wo
        self.gammaFFN = gammaFFN
        self.w1 = w1; self.w3 = w3; self.w2 = w2
    }

    public static func deterministic(shape: TransformerBlockShape, seed: UInt64 = 100) -> BlockWeightsFP32 {
        let d = shape.dim, h = shape.hidden
        let sD = 1.0 / sqrt(Float(d))
        let sH = 1.0 / sqrt(Float(h))
        return BlockWeightsFP32(
            gammaAttn: ReferenceOps.makeDeterministic(count: d, seed: seed &+ 1, scale: 0.2).map { 1.0 + $0 },
            wq: ReferenceOps.makeDeterministic(count: d * d, seed: seed &+ 2, scale: sD),
            wk: ReferenceOps.makeDeterministic(count: d * d, seed: seed &+ 3, scale: sD),
            wv: ReferenceOps.makeDeterministic(count: d * d, seed: seed &+ 4, scale: sD),
            wo: ReferenceOps.makeDeterministic(count: d * d, seed: seed &+ 5, scale: sD),
            gammaFFN: ReferenceOps.makeDeterministic(count: d, seed: seed &+ 6, scale: 0.2).map { 1.0 + $0 },
            w1: ReferenceOps.makeDeterministic(count: h * d, seed: seed &+ 7, scale: sD),
            w3: ReferenceOps.makeDeterministic(count: h * d, seed: seed &+ 8, scale: sD),
            w2: ReferenceOps.makeDeterministic(count: d * h, seed: seed &+ 9, scale: sH)
        )
    }

    public static func zeros(shape: TransformerBlockShape) -> BlockWeightsFP32 {
        let d = shape.dim, h = shape.hidden
        return BlockWeightsFP32(
            gammaAttn: [Float](repeating: 0, count: d),
            wq: [Float](repeating: 0, count: d * d),
            wk: [Float](repeating: 0, count: d * d),
            wv: [Float](repeating: 0, count: d * d),
            wo: [Float](repeating: 0, count: d * d),
            gammaFFN: [Float](repeating: 0, count: d),
            w1: [Float](repeating: 0, count: h * d),
            w3: [Float](repeating: 0, count: h * d),
            w2: [Float](repeating: 0, count: d * h)
        )
    }
}

/// Forward + backward output of a single transformer block.
/// Activations use channel-first layout `[D, S]` (index `c * S + t`).
public struct BlockBackwardResult: Sendable {
    public let dx: [Float] // [D, S]
    public let grads: BlockWeightsFP32

    public init(dx: [Float], grads: BlockWeightsFP32) {
        self.dx = dx
        self.grads = grads
    }
}

public struct BlockForwardCache: Sendable {
    public let x: [Float]        // [D, S]
    public let xn1: [Float]      // [D, S]
    public let invRms1: [Float]  // [S]
    public let q: [Float]        // [D, S]
    public let k: [Float]        // [D, S]
    public let v: [Float]        // [D, S]
    public let probs: [Float]    // [heads, S, S]
    public let attnOut: [Float]  // [D, S]
    public let x2: [Float]       // [D, S] (after attention residual)
    public let xn2: [Float]      // [D, S]
    public let invRms2: [Float]  // [S]
    public let h1: [Float]       // [H, S] = W1 @ xn2
    public let h3: [Float]       // [H, S] = W3 @ xn2
    public let siluH1: [Float]   // [H, S] = silu(h1)
    public let gate: [Float]     // [H, S] = silu(h1) * h3
    public let y: [Float]        // [D, S] (final output)

    public init(
        x: [Float], xn1: [Float], invRms1: [Float],
        q: [Float], k: [Float], v: [Float], probs: [Float], attnOut: [Float],
        x2: [Float], xn2: [Float], invRms2: [Float],
        h1: [Float], h3: [Float], siluH1: [Float], gate: [Float], y: [Float]
    ) {
        self.x = x; self.xn1 = xn1; self.invRms1 = invRms1
        self.q = q; self.k = k; self.v = v; self.probs = probs; self.attnOut = attnOut
        self.x2 = x2; self.xn2 = xn2; self.invRms2 = invRms2
        self.h1 = h1; self.h3 = h3; self.siluH1 = siluH1; self.gate = gate; self.y = y
    }
}

/// Independent fp32 CPU reference for one transformer block (forward + analytic backward).
/// Written completely independently of ANE MIL programs.
public enum TransformerBlockRef {
    // MARK: - Helpers (Accelerate BLAS)

    /// `C[m, n] = A[m, k] @ B[k, n]`
    public static func sgemmNN(_ a: [Float], _ b: [Float], m: Int, k: Int, n: Int) -> [Float] {
        var c = [Float](repeating: 0, count: m * n)
        vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
        return c
    }

    /// `C[m, n] = A^T[m, k] @ B[k, n]` where `A` is stored `[k, m]`
    public static func sgemmTN(_ a: [Float], _ b: [Float], m: Int, k: Int, n: Int) -> [Float] {
        var aT = [Float](repeating: 0, count: m * k)
        vDSP_mtrans(a, 1, &aT, 1, vDSP_Length(m), vDSP_Length(k))
        var c = [Float](repeating: 0, count: m * n)
        vDSP_mmul(aT, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
        return c
    }

    /// `C[m, n] = A[m, k] @ B^T[k, n]` where `B` is stored `[n, k]`
    public static func sgemmNT(_ a: [Float], _ b: [Float], m: Int, k: Int, n: Int) -> [Float] {
        var bT = [Float](repeating: 0, count: k * n)
        vDSP_mtrans(b, 1, &bT, 1, vDSP_Length(k), vDSP_Length(n))
        var c = [Float](repeating: 0, count: m * n)
        vDSP_mmul(a, 1, bT, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
        return c
    }

    /// RMSNorm over channel dimension `D` for each position `t in 0..<S`.
    public static func rmsNormForward(x: [Float], gamma: [Float], dim: Int, seq: Int, eps: Float) -> (out: [Float], invRms: [Float]) {
        var out = [Float](repeating: 0, count: dim * seq)
        var invRms = [Float](repeating: 0, count: seq)
        let invD = 1.0 / Float(dim)
        for t in 0..<seq {
            var ss: Float = 0
            for c in 0..<dim {
                let v = x[c * seq + t]
                ss += v * v
            }
            let r = 1.0 / sqrt(ss * invD + eps)
            invRms[t] = r
            for c in 0..<dim {
                out[c * seq + t] = x[c * seq + t] * r * gamma[c]
            }
        }
        return (out, invRms)
    }

    /// Backward pass for RMSNorm.
    public static func rmsNormBackward(
        dy: [Float], x: [Float], gamma: [Float], invRms: [Float], dim: Int, seq: Int
    ) -> (dx: [Float], dGamma: [Float]) {
        var dx = [Float](repeating: 0, count: dim * seq)
        var dGamma = [Float](repeating: 0, count: dim)
        let invD = 1.0 / Float(dim)
        for t in 0..<seq {
            let r = invRms[t]
            var dot: Float = 0
            for c in 0..<dim {
                let idx = c * seq + t
                let xv = x[idx]
                let dyv = dy[idx]
                dGamma[c] += dyv * xv * r
                dot += dyv * gamma[c] * xv
            }
            let coeff = dot * r * r * invD
            for c in 0..<dim {
                let idx = c * seq + t
                dx[idx] = r * (dy[idx] * gamma[c] - x[idx] * coeff)
            }
        }
        return (dx, dGamma)
    }

    // MARK: - Block Forward

    public static func forward(
        x: [Float],
        weights w: BlockWeightsFP32,
        shape: TransformerBlockShape
    ) -> BlockForwardCache {
        let d = shape.dim, h = shape.hidden, s = shape.seq
        let heads = shape.heads, hd = shape.headDim

        // 1. Pre-attention RMSNorm
        let (xn1, invRms1) = rmsNormForward(x: x, gamma: w.gammaAttn, dim: d, seq: s, eps: shape.rmsEps)

        // 2. Q, K, V projections: [D, D] @ [D, S] -> [D, S]
        let q = sgemmNN(w.wq, xn1, m: d, k: d, n: s)
        let k = sgemmNN(w.wk, xn1, m: d, k: d, n: s)
        let v = sgemmNN(w.wv, xn1, m: d, k: d, n: s)

        // 3. Multi-head causal self-attention
        let scale = 1.0 / sqrt(Float(hd))
        var probs = [Float](repeating: 0, count: heads * s * s)
        var attnOut = [Float](repeating: 0, count: d * s)
        var scores = [Float](repeating: 0, count: s * s)

        for head in 0..<heads {
            let cOff = head * hd
            // scores[i, j] = (q[:, i] . k[:, j]) * scale, masked for j > i
            for i in 0..<s {
                var maxVal: Float = -.greatestFiniteMagnitude
                for j in 0...i {
                    var dot: Float = 0
                    for u in 0..<hd {
                        dot += q[(cOff + u) * s + i] * k[(cOff + u) * s + j]
                    }
                    let sc = dot * scale
                    scores[i * s + j] = sc
                    if sc > maxVal { maxVal = sc }
                }
                var sumExp: Float = 0
                for j in 0...i {
                    let e = exp(scores[i * s + j] - maxVal)
                    probs[(head * s + i) * s + j] = e
                    sumExp += e
                }
                let invSum = 1.0 / sumExp
                for j in 0...i {
                    probs[(head * s + i) * s + j] *= invSum
                }
                for j in (i + 1)..<s {
                    probs[(head * s + i) * s + j] = 0
                }
                // attnOut[cOff + u, i] = sum_{j<=i} probs[head, i, j] * v[cOff + u, j]
                for u in 0..<hd {
                    var acc: Float = 0
                    for j in 0...i {
                        acc += probs[(head * s + i) * s + j] * v[(cOff + u) * s + j]
                    }
                    attnOut[(cOff + u) * s + i] = acc
                }
            }
        }

        // 4. Output projection + residual
        let oProj = sgemmNN(w.wo, attnOut, m: d, k: d, n: s)
        let x2 = ReferenceOps.add(x, oProj)

        // 5. Pre-FFN RMSNorm
        let (xn2, invRms2) = rmsNormForward(x: x2, gamma: w.gammaFFN, dim: d, seq: s, eps: shape.rmsEps)

        // 6. SwiGLU FFN: W2 @ (silu(W1 @ xn2) * (W3 @ xn2))
        let h1 = sgemmNN(w.w1, xn2, m: h, k: d, n: s)
        let h3 = sgemmNN(w.w3, xn2, m: h, k: d, n: s)
        var siluH1 = [Float](repeating: 0, count: h * s)
        var gate = [Float](repeating: 0, count: h * s)
        for idx in 0..<(h * s) {
            let v1 = h1[idx]
            let sig = 1.0 / (1.0 + exp(-v1))
            let sv = v1 * sig
            siluH1[idx] = sv
            gate[idx] = sv * h3[idx]
        }
        let ffnOut = sgemmNN(w.w2, gate, m: d, k: h, n: s)
        let y = ReferenceOps.add(x2, ffnOut)

        return BlockForwardCache(
            x: x, xn1: xn1, invRms1: invRms1,
            q: q, k: k, v: v, probs: probs, attnOut: attnOut,
            x2: x2, xn2: xn2, invRms2: invRms2,
            h1: h1, h3: h3, siluH1: siluH1, gate: gate, y: y
        )
    }

    // MARK: - Block Backward

    public static func backward(
        dy: [Float],
        cache: BlockForwardCache,
        weights w: BlockWeightsFP32,
        shape: TransformerBlockShape,
        flipSignForNegativeTest: Bool = false
    ) -> BlockBackwardResult {
        let d = shape.dim, h = shape.hidden, s = shape.seq
        let heads = shape.heads, hd = shape.headDim

        // 6b. FFN down projection backward: ffnOut = W2 @ gate
        let dW2 = sgemmNT(dy, cache.gate, m: d, k: s, n: h)
        let dGate = sgemmTN(w.w2, dy, m: h, k: d, n: s)

        // SwiGLU backward: gate = silu(h1) * h3
        var dH1 = [Float](repeating: 0, count: h * s)
        var dH3 = [Float](repeating: 0, count: h * s)
        let signFactor: Float = flipSignForNegativeTest ? -1.0 : 1.0
        for idx in 0..<(h * s) {
            let v1 = cache.h1[idx]
            let sig = 1.0 / (1.0 + exp(-v1))
            let dSilu = sig * (1.0 + v1 * (1.0 - sig))
            dH3[idx] = dGate[idx] * cache.siluH1[idx]
            dH1[idx] = signFactor * dGate[idx] * cache.h3[idx] * dSilu
        }

        let dW1 = sgemmNT(dH1, cache.xn2, m: h, k: s, n: d)
        let dW3 = sgemmNT(dH3, cache.xn2, m: h, k: s, n: d)
        let dXn2From1 = sgemmTN(w.w1, dH1, m: d, k: h, n: s)
        let dXn2From3 = sgemmTN(w.w3, dH3, m: d, k: h, n: s)
        let dXn2 = ReferenceOps.add(dXn2From1, dXn2From3)

        // 5b. Pre-FFN RMSNorm backward + residual add
        let (dX2Norm, dGammaFFN) = rmsNormBackward(
            dy: dXn2, x: cache.x2, gamma: w.gammaFFN, invRms: cache.invRms2, dim: d, seq: s
        )
        let dX2 = ReferenceOps.add(dy, dX2Norm)

        // 4b. Attention output projection backward: oProj = Wo @ attnOut
        let dWo = sgemmNT(dX2, cache.attnOut, m: d, k: s, n: d)
        let dAttnOut = sgemmTN(w.wo, dX2, m: d, k: d, n: s)

        // 3b. Multi-head causal self-attention backward
        let scale = 1.0 / sqrt(Float(hd))
        var dQ = [Float](repeating: 0, count: d * s)
        var dK = [Float](repeating: 0, count: d * s)
        var dV = [Float](repeating: 0, count: d * s)

        for head in 0..<heads {
            let cOff = head * hd
            var dP = [Float](repeating: 0, count: s * s)
            var dS = [Float](repeating: 0, count: s * s)
            for i in 0..<s {
                var dotDP: Float = 0
                for j in 0...i {
                    var dp: Float = 0
                    for u in 0..<hd {
                        dp += dAttnOut[(cOff + u) * s + i] * cache.v[(cOff + u) * s + j]
                    }
                    dP[i * s + j] = dp
                    dotDP += dp * cache.probs[(head * s + i) * s + j]
                }
                for j in 0...i {
                    let p = cache.probs[(head * s + i) * s + j]
                    dS[i * s + j] = p * (dP[i * s + j] - dotDP) * scale
                    // dV[:, j] += p * dAttnOut[:, i]
                    for u in 0..<hd {
                        dV[(cOff + u) * s + j] += p * dAttnOut[(cOff + u) * s + i]
                    }
                }
            }
            for i in 0..<s {
                for j in 0...i {
                    let ds = dS[i * s + j]
                    for u in 0..<hd {
                        dQ[(cOff + u) * s + i] += ds * cache.k[(cOff + u) * s + j]
                        dK[(cOff + u) * s + j] += ds * cache.q[(cOff + u) * s + i]
                    }
                }
            }
        }

        // 2b. Q, K, V projection backward
        let dWq = sgemmNT(dQ, cache.xn1, m: d, k: s, n: d)
        let dWk = sgemmNT(dK, cache.xn1, m: d, k: s, n: d)
        let dWv = sgemmNT(dV, cache.xn1, m: d, k: s, n: d)
        let dXn1Q = sgemmTN(w.wq, dQ, m: d, k: d, n: s)
        let dXn1K = sgemmTN(w.wk, dK, m: d, k: d, n: s)
        let dXn1V = sgemmTN(w.wv, dV, m: d, k: d, n: s)
        let dXn1 = ReferenceOps.add(ReferenceOps.add(dXn1Q, dXn1K), dXn1V)

        // 1b. Pre-attention RMSNorm backward + residual add
        let (dXNorm, dGammaAttn) = rmsNormBackward(
            dy: dXn1, x: cache.x, gamma: w.gammaAttn, invRms: cache.invRms1, dim: d, seq: s
        )
        let dx = ReferenceOps.add(dX2, dXNorm)

        let grads = BlockWeightsFP32(
            gammaAttn: dGammaAttn, wq: dWq, wk: dWk, wv: dWv, wo: dWo,
            gammaFFN: dGammaFFN, w1: dW1, w3: dW3, w2: dW2
        )
        return BlockBackwardResult(dx: dx, grads: grads)
    }
}
