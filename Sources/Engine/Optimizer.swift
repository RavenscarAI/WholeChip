// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Foundation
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
    public static func ensureFinite(_ values: [Float], stage: String) throws {
        for v in values {
            if !v.isFinite {
                throw EngineError.nonFiniteDetected(stage: stage)
            }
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
        let coeff = -learningRate / lossScale.scale
        for i in 0..<param.count {
            param[i] += coeff * scaledGrad[i]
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

/// AdamW optimizer with scale-invariant loss-scale handling (`eps * scale`) and strict NaN/Inf halt.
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
    public func update(param: inout [Float], scaledGrad: [Float], state: inout AdamTensorState, name: String) throws {
        precondition(param.count == scaledGrad.count && param.count == state.m.count)
        precondition(stepCount > 0, "Call nextStep() before update()")
        try FiniteGuard.ensureFinite(scaledGrad, stage: "adam.grad.\(name)")

        let bc1 = 1.0 - powf(beta1, Float(stepCount))
        let bc2 = 1.0 - powf(beta2, Float(stepCount))
        let scaledEps = eps * lossScale.scale
        let oneMinusB1 = 1.0 - beta1
        let oneMinusB2 = 1.0 - beta2
        let wdFactor = 1.0 - learningRate * weightDecay

        // Parallelize across CPU cores when tensor is large (>= 65,536 elements)
        let n = param.count
        if n >= 65_536 {
            let chunkSize = max(16_384, (n + 7) / 8)
            let chunks = (n + chunkSize - 1) / chunkSize
            let lr = learningRate
            let b1 = beta1, b2 = beta2
            struct RawPtrs: @unchecked Sendable {
                let p: UnsafeMutablePointer<Float>
                let g: UnsafePointer<Float>
                let m: UnsafeMutablePointer<Float>
                let v: UnsafeMutablePointer<Float>
            }
            param.withUnsafeMutableBufferPointer { pBuf in
                scaledGrad.withUnsafeBufferPointer { gBuf in
                    state.m.withUnsafeMutableBufferPointer { mBuf in
                        state.v.withUnsafeMutableBufferPointer { vBuf in
                            let ptrs = RawPtrs(
                                p: pBuf.baseAddress!, g: gBuf.baseAddress!,
                                m: mBuf.baseAddress!, v: vBuf.baseAddress!
                            )
                            DispatchQueue.concurrentPerform(iterations: chunks) { c in
                                let start = c * chunkSize
                                let end = min(start + chunkSize, n)
                                for i in start..<end {
                                    let g = ptrs.g[i]
                                    let m = b1 * ptrs.m[i] + oneMinusB1 * g
                                    let v = b2 * ptrs.v[i] + oneMinusB2 * g * g
                                    ptrs.m[i] = m
                                    ptrs.v[i] = v
                                    let mHat = m / bc1
                                    let vHat = v / bc2
                                    ptrs.p[i] = ptrs.p[i] * wdFactor - lr * mHat / (sqrtf(vHat) + scaledEps)
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for i in 0..<n {
                let g = scaledGrad[i]
                let m = beta1 * state.m[i] + oneMinusB1 * g
                let v = beta2 * state.v[i] + oneMinusB2 * g * g
                state.m[i] = m
                state.v[i] = v
                let mHat = m / bc1
                let vHat = v / bc2
                param[i] = param[i] * wdFactor - learningRate * mHat / (sqrtf(vHat) + scaledEps)
            }
        }
        try FiniteGuard.ensureFinite(param, stage: "adam.param.\(name)")
    }
}
