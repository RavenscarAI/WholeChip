// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Foundation
import os
import Reference

public enum EngineError: Error, CustomStringConvertible, Sendable {
    case nonFiniteDetected(stage: String)
    case gradientCheckFailed(tensor: String, cosine: Double, maxAbsError: Float, requiredCosine: Double)
    case invalidInput(detail: String)

    public var description: String {
        switch self {
        case let .nonFiniteDetected(stage):
            return "Non-finite value (NaN or Inf) detected at \(stage)"
        case let .gradientCheckFailed(tensor, cosine, maxAbsError, required):
            return "Gradient check failed for \(tensor): cosine=\(cosine) (< \(required)), maxAbsError=\(maxAbsError)"
        case let .invalidInput(detail):
            return "Invalid engine input: \(detail)"
        }
    }
}

public enum FiniteGuard {
    /// Bitwise-exact SIMD4 NaN/Inf scan (exponent == 0xFF catches all NaNs and +/-Inf with zero false positives).
    @inline(__always)
    private static func hasNonFinite(_ ptr: UnsafePointer<Float>, count n: Int) -> Bool {
        let uPtr = UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt32.self)
        let expMask = SIMD4<UInt32>(repeating: 0x7F80_0000)
        var i = 0
        let n16 = n & ~15
        while i < n16 {
            let v0 = UnsafeRawPointer(uPtr.advanced(by: i)).loadUnaligned(as: SIMD4<UInt32>.self)
            let v1 = UnsafeRawPointer(uPtr.advanced(by: i + 4)).loadUnaligned(as: SIMD4<UInt32>.self)
            let v2 = UnsafeRawPointer(uPtr.advanced(by: i + 8)).loadUnaligned(as: SIMD4<UInt32>.self)
            let v3 = UnsafeRawPointer(uPtr.advanced(by: i + 12)).loadUnaligned(as: SIMD4<UInt32>.self)
            let b0 = (v0 & expMask) .== expMask
            let b1 = (v1 & expMask) .== expMask
            let b2 = (v2 & expMask) .== expMask
            let b3 = (v3 & expMask) .== expMask
            if any(b0) || any(b1) || any(b2) || any(b3) { return true }
            i += 16
        }
        while i < n {
            if (uPtr[i] & 0x7F80_0000) == 0x7F80_0000 { return true }
            i += 1
        }
        return false
    }

    public static func ensureFinite(_ values: [Float], stage: String) throws {
        let bad = values.withUnsafeBufferPointer { buf -> Bool in
            guard let base = buf.baseAddress, !buf.isEmpty else { return false }
            return hasNonFinite(base, count: buf.count)
        }
        if bad {
            throw EngineError.nonFiniteDetected(stage: stage)
        }
    }
}

/// Loss scaling configuration for fp16 ANE backward passes.
/// - For SGD, the effective step divides the scaled gradient by `scale`.
/// - For Adam, scale cancels out of `m / sqrt(v)` when `eps` is scaled by `scale`,
///   so `lr` MUST NOT also be divided by `scale`.
public struct LossScaleConfig: Codable, Equatable, Sendable {
    public let scale: Float

    public init(scale: Float = 256.0) {
        precondition(scale > 0 && scale.isFinite)
        self.scale = scale
    }
}

/// Plain SGD optimizer with explicit loss-scale unscaling and NaN/Inf halt.
public struct SGDOptimizer: Sendable {
    public let learningRate: Float
    public let lossScale: LossScaleConfig

    public init(learningRate: Float, lossScale: LossScaleConfig = LossScaleConfig(scale: 1.0)) {
        self.learningRate = learningRate
        self.lossScale = lossScale
    }

    public func step(param: inout [Float], scaledGrad: [Float], name: String) throws {
        precondition(param.count == scaledGrad.count)
        try FiniteGuard.ensureFinite(scaledGrad, stage: "sgd.grad.\(name)")
        var coeff = -learningRate / lossScale.scale
        let n = param.count
        if n > 0 {
            param.withUnsafeMutableBufferPointer { pBuf in
                scaledGrad.withUnsafeBufferPointer { gBuf in
                    vDSP_vsma(gBuf.baseAddress!, 1, &coeff, pBuf.baseAddress!, 1, pBuf.baseAddress!, 1, vDSP_Length(n))
                }
            }
        }
        try FiniteGuard.ensureFinite(param, stage: "sgd.param.\(name)")
    }
}

/// Per-tensor Adam state in fp32.
public struct AdamTensorState: Sendable {
    public var m: [Float]
    public var v: [Float]

    public init(count: Int) {
        self.m = [Float](repeating: 0, count: count)
        self.v = [Float](repeating: 0, count: count)
    }
}

/// AdamW optimizer with scale-invariant loss-scale handling (`eps * scale`), single-pass multi-core SIMD4
/// vectorization, and strict fused NaN/Inf halt.
public struct AdamWOptimizer: Sendable {
    public var learningRate: Float
    public let beta1: Float
    public let beta2: Float
    public let eps: Float
    public let weightDecay: Float
    public let lossScale: LossScaleConfig
    public var stepCount: Int = 0

    public init(
        learningRate: Float = 3e-4,
        beta1: Float = 0.9,
        beta2: Float = 0.95,
        eps: Float = 1e-8,
        weightDecay: Float = 0.01,
        lossScale: LossScaleConfig = LossScaleConfig(scale: 1.0)
    ) {
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weightDecay = weightDecay
        self.lossScale = lossScale
    }

    public mutating func nextStep() {
        stepCount += 1
    }

    /// Updates `param` using `scaledGrad` (which was multiplied by `lossScale.scale` during backward).
    /// Because `m_hat` scales by `S` and `sqrt(v_hat)` scales by `S`, using `eps * S` makes the
    /// Adam update invariant to `S` without dividing `learningRate` by `S`.
    /// Algebraically simplifies `lr * (m/bc1) / (sqrt(v/bc2) + eps*S)` into
    /// `(lr * sqrt(bc2) / bc1) * m / (sqrt(v) + eps * S * sqrt(bc2))` (1 div instead of 3)
    /// and fuses input/output finiteness checks into a single NEON SIMD4 pass!
    public func update(param: inout [Float], scaledGrad: [Float], state: inout AdamTensorState, name: String) throws {
        precondition(param.count == scaledGrad.count && param.count == state.m.count)
        precondition(stepCount > 0, "Call nextStep() before update()")

        let n = param.count
        if n == 0 { return }

        let bc1 = 1.0 - powf(beta1, Float(stepCount))
        let bc2 = 1.0 - powf(beta2, Float(stepCount))
        let sqrtBC2 = sqrtf(bc2)
        let stepScale = learningRate * sqrtBC2 / bc1
        let epsEff = eps * lossScale.scale * sqrtBC2
        let b1 = beta1, b2 = beta2
        let oneMinusB1 = 1.0 - beta1
        let oneMinusB2 = 1.0 - beta2
        let wdFactor = 1.0 - learningRate * weightDecay

        @Sendable
        @inline(__always)
        func runRange(
            _ p: UnsafeMutablePointer<Float>,
            _ g: UnsafePointer<Float>,
            _ m: UnsafeMutablePointer<Float>,
            _ v: UnsafeMutablePointer<Float>,
            start: Int,
            end: Int
        ) -> Int32 {
            // Returns 0=ok, 1=bad grad, 2=bad param
            let vB1 = SIMD4<Float>(repeating: b1)
            let vB2 = SIMD4<Float>(repeating: b2)
            let v1mB1 = SIMD4<Float>(repeating: oneMinusB1)
            let v1mB2 = SIMD4<Float>(repeating: oneMinusB2)
            let vWD = SIMD4<Float>(repeating: wdFactor)
            let vStep = SIMD4<Float>(repeating: stepScale)
            let vEps = SIMD4<Float>(repeating: epsEff)
            let expMask = SIMD4<UInt32>(repeating: 0x7F80_0000)

            var i = start
            let end4 = start + ((end - start) & ~3)
            while i < end4 {
                let gv = UnsafeRawPointer(g.advanced(by: i)).loadUnaligned(as: SIMD4<Float>.self)
                let gBits = unsafeBitCast(gv, to: SIMD4<UInt32>.self)
                if any((gBits & expMask) .== expMask) { return 1 }

                let mv = vB1 * UnsafeRawPointer(m.advanced(by: i)).loadUnaligned(as: SIMD4<Float>.self) + v1mB1 * gv
                let vv = vB2 * UnsafeRawPointer(v.advanced(by: i)).loadUnaligned(as: SIMD4<Float>.self) + v1mB2 * (gv * gv)
                let pv = UnsafeRawPointer(p.advanced(by: i)).loadUnaligned(as: SIMD4<Float>.self) * vWD
                    - vStep * mv / (vv.squareRoot() + vEps)

                let pBits = unsafeBitCast(pv, to: SIMD4<UInt32>.self)
                if any((pBits & expMask) .== expMask) { return 2 }

                UnsafeMutableRawPointer(m.advanced(by: i)).storeBytes(of: mv, as: SIMD4<Float>.self)
                UnsafeMutableRawPointer(v.advanced(by: i)).storeBytes(of: vv, as: SIMD4<Float>.self)
                UnsafeMutableRawPointer(p.advanced(by: i)).storeBytes(of: pv, as: SIMD4<Float>.self)
                i += 4
            }
            while i < end {
                let gi = g[i]
                if !gi.isFinite { return 1 }
                let mi = b1 * m[i] + oneMinusB1 * gi
                let vi = b2 * v[i] + oneMinusB2 * gi * gi
                let pi = p[i] * wdFactor - stepScale * mi / (sqrtf(vi) + epsEff)
                if !pi.isFinite { return 2 }
                m[i] = mi
                v[i] = vi
                p[i] = pi
                i += 1
            }
            return 0
        }

        var statusCode: Int32 = 0
        if n >= 65_536 {
            let chunkSize = max(16_384, ((n + 7) / 8 + 3) & ~3)
            let chunks = (n + chunkSize - 1) / chunkSize
            final class RawCtx: @unchecked Sendable {
                let p: UnsafeMutablePointer<Float>
                let g: UnsafePointer<Float>
                let m: UnsafeMutablePointer<Float>
                let v: UnsafeMutablePointer<Float>
                var errLock = os_unfair_lock()
                var errCode: Int32 = 0
                init(p: UnsafeMutablePointer<Float>, g: UnsafePointer<Float>, m: UnsafeMutablePointer<Float>, v: UnsafeMutablePointer<Float>) {
                    self.p = p; self.g = g; self.m = m; self.v = v
                }
            }
            param.withUnsafeMutableBufferPointer { pBuf in
                scaledGrad.withUnsafeBufferPointer { gBuf in
                    state.m.withUnsafeMutableBufferPointer { mBuf in
                        state.v.withUnsafeMutableBufferPointer { vBuf in
                            let ctx = RawCtx(p: pBuf.baseAddress!, g: gBuf.baseAddress!, m: mBuf.baseAddress!, v: vBuf.baseAddress!)
                            DispatchQueue.concurrentPerform(iterations: chunks) { c in
                                let start = c * chunkSize
                                let end = min(start + chunkSize, n)
                                let rc = runRange(ctx.p, ctx.g, ctx.m, ctx.v, start: start, end: end)
                                if rc != 0 {
                                    os_unfair_lock_lock(&ctx.errLock)
                                    if ctx.errCode == 0 || rc == 1 { ctx.errCode = rc }
                                    os_unfair_lock_unlock(&ctx.errLock)
                                }
                            }
                            statusCode = ctx.errCode
                        }
                    }
                }
            }
        } else {
            statusCode = param.withUnsafeMutableBufferPointer { pBuf in
                scaledGrad.withUnsafeBufferPointer { gBuf in
                    state.m.withUnsafeMutableBufferPointer { mBuf in
                        state.v.withUnsafeMutableBufferPointer { vBuf in
                            runRange(pBuf.baseAddress!, gBuf.baseAddress!, mBuf.baseAddress!, vBuf.baseAddress!, start: 0, end: n)
                        }
                    }
                }
            }
        }

        if statusCode == 1 {
            throw EngineError.nonFiniteDetected(stage: "adam.grad.\(name)")
        } else if statusCode == 2 {
            throw EngineError.nonFiniteDetected(stage: "adam.param.\(name)")
        }
    }
}
