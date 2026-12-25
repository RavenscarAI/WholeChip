// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Foundation

/// Comparison metrics between an engine output and the fp32 CPU reference.
public struct ErrorMetrics: Codable, Equatable, Sendable {
    public let maxAbsError: Float
    public let meanAbsError: Float
    public let cosineSimilarity: Double
    public let hasNonFinite: Bool

    public init(maxAbsError: Float, meanAbsError: Float, cosineSimilarity: Double, hasNonFinite: Bool) {
        self.maxAbsError = maxAbsError
        self.meanAbsError = meanAbsError
        self.cosineSimilarity = cosineSimilarity
        self.hasNonFinite = hasNonFinite
    }
}

/// Independent fp32 CPU reference implementations backed by Accelerate.
public enum ReferenceOps {
    public static func compare(actual: [Float], expected: [Float]) -> ErrorMetrics {
        precondition(actual.count == expected.count, "Mismatched buffer lengths")
        guard !actual.isEmpty else {
            return ErrorMetrics(maxAbsError: 0, meanAbsError: 0, cosineSimilarity: 1, hasNonFinite: false)
        }
        var maxErr: Float = 0
        var sumErr: Double = 0
        var dot: Double = 0
        var normA: Double = 0
        var normE: Double = 0
        var nonFinite = false

        for i in 0..<actual.count {
            let a = actual[i]
            let e = expected[i]
            if !a.isFinite || !e.isFinite {
                nonFinite = true
                continue
            }
            let diff = abs(a - e)
            if diff > maxErr { maxErr = diff }
            sumErr += Double(diff)
            dot += Double(a) * Double(e)
            normA += Double(a) * Double(a)
            normE += Double(e) * Double(e)
        }
        let denom = sqrt(normA) * sqrt(normE)
        let cosine: Double
        if nonFinite {
            cosine = 0
        } else if denom == 0 {
            cosine = (normA == 0 && normE == 0) ? 1.0 : 0.0
        } else {
            cosine = dot / denom
        }
        return ErrorMetrics(
            maxAbsError: nonFinite ? .infinity : maxErr,
            meanAbsError: nonFinite ? .infinity : Float(sumErr / Double(actual.count)),
            cosineSimilarity: cosine,
            hasNonFinite: nonFinite
        )
    }

    /// Elementwise addition: `out[i] = a[i] + b[i]`.
    public static func add(_ a: [Float], _ b: [Float]) -> [Float] {
        precondition(a.count == b.count)
        var out = [Float](repeating: 0, count: a.count)
        vDSP_vadd(a, 1, b, 1, &out, 1, vDSP_Length(a.count))
        return out
    }

    /// Elementwise multiplication: `out[i] = a[i] * b[i]`.
    public static func multiply(_ a: [Float], _ b: [Float]) -> [Float] {
        precondition(a.count == b.count)
        var out = [Float](repeating: 0, count: a.count)
        vDSP_vmul(a, 1, b, 1, &out, 1, vDSP_Length(a.count))
        return out
    }

    /// Matrix multiply: `C[m, n] = A[m, k] @ B[k, n]` (row-major).
    public static func matmul(a: [Float], b: [Float], m: Int, k: Int, n: Int) -> [Float] {
        precondition(a.count == m * k && b.count == k * n)
        var c = [Float](repeating: 0, count: m * n)
        vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
        return c
    }

    /// 1x1 convolution on `[1, C_in, 1, S]` with weight `[C_out, C_in, 1, 1]`.
    /// Equivalent to `W[C_out, C_in] @ X[C_in, S]`.
    public static func conv1x1(x: [Float], weight: [Float], cIn: Int, cOut: Int, spatial: Int) -> [Float] {
        matmul(a: weight, b: x, m: cOut, k: cIn, n: spatial)
    }

    /// Softmax along the channel axis (`axis = 1`) of `[1, C, 1, S]`.
    public static func softmaxChannel(x: [Float], channels: Int, spatial: Int) -> [Float] {
        precondition(x.count == channels * spatial)
        var out = [Float](repeating: 0, count: x.count)
        var col = [Float](repeating: 0, count: channels)
        var expCol = [Float](repeating: 0, count: channels)
        var count32 = Int32(channels)
        for s in 0..<spatial {
            var maxVal: Float = -.greatestFiniteMagnitude
            for c in 0..<channels {
                let v = x[c * spatial + s]
                col[c] = v
                if v > maxVal { maxVal = v }
            }
            var negMax = -maxVal
            vDSP_vsadd(col, 1, &negMax, &col, 1, vDSP_Length(channels))
            vvexpf(&expCol, col, &count32)
            var sum: Float = 0
            vDSP_sve(expCol, 1, &sum, vDSP_Length(channels))
            var invSum = 1.0 / sum
            vDSP_vsmul(expCol, 1, &invSum, &expCol, 1, vDSP_Length(channels))
            for c in 0..<channels {
                out[c * spatial + s] = expCol[c]
            }
        }
        return out
    }

    /// Softmax along the last axis (`axis = -1`) of `[rows, cols]`.
    public static func softmaxLastAxis(x: [Float], rows: Int, cols: Int) -> [Float] {
        precondition(x.count == rows * cols)
        var out = [Float](repeating: 0, count: x.count)
        var count32 = Int32(cols)
        x.withUnsafeBufferPointer { xPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                for r in 0..<rows {
                    let rowIn = xPtr.baseAddress!.advanced(by: r * cols)
                    let rowOut = oPtr.baseAddress!.advanced(by: r * cols)
                    var maxVal: Float = 0
                    vDSP_maxv(rowIn, 1, &maxVal, vDSP_Length(cols))
                    var negMax = -maxVal
                    vDSP_vsadd(rowIn, 1, &negMax, rowOut, 1, vDSP_Length(cols))
                    vvexpf(rowOut, rowOut, &count32)
                    var sum: Float = 0
                    vDSP_sve(rowOut, 1, &sum, vDSP_Length(cols))
                    var invSum = 1.0 / sum
                    vDSP_vsmul(rowOut, 1, &invSum, rowOut, 1, vDSP_Length(cols))
                }
            }
        }
        return out
    }

    /// Single-head scaled dot-product attention on `[1, 1, S, D]`, optionally with a causal mask.
    public static func attention(
        q: [Float], k: [Float], v: [Float],
        seq: Int, dim: Int, causal: Bool
    ) -> [Float] {
        precondition(q.count == seq * dim && k.count == seq * dim && v.count == seq * dim)
        let scale = 1.0 / sqrt(Float(dim))
        var scores = [Float](repeating: 0, count: seq * seq)
        for i in 0..<seq {
            for j in 0..<seq {
                if causal && j > i {
                    scores[i * seq + j] = -1e9
                } else {
                    var acc: Float = 0
                    for d in 0..<dim {
                        acc += q[i * dim + d] * k[j * dim + d]
                    }
                    scores[i * seq + j] = acc * scale
                }
            }
        }
        let probs = softmaxLastAxis(x: scores, rows: seq, cols: seq)
        return matmul(a: probs, b: v, m: seq, k: seq, n: dim)
    }

    /// Deterministic pseudo-random float generator for reproducible probe inputs.
    public static func makeDeterministic(count: Int, seed: UInt64, scale: Float = 1.0) -> [Float] {
        var state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Float((state >> 40) & 0xFFFFFF) / Float(0xFFFFFF)
            out[i] = (u * 2.0 - 1.0) * scale
        }
        return out
    }
}
