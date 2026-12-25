// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Reference
import XCTest

final class TransformerBlockRefTests: XCTestCase {
    /// Verifies our independent fp32 CPU reference backward pass against central finite differences.
    func testReferenceBackwardMatchesFiniteDifferences() {
        let shape = TransformerBlockShape(dim: 8, heads: 2, hidden: 16, seq: 6)
        let x = ReferenceOps.makeDeterministic(count: shape.dim * shape.seq, seed: 1, scale: 0.5)
        let weights = BlockWeightsFP32.deterministic(shape: shape, seed: 2)
        let dy = ReferenceOps.makeDeterministic(count: shape.dim * shape.seq, seed: 3, scale: 0.5)

        let cache = TransformerBlockRef.forward(x: x, weights: weights, shape: shape)
        let bwd = TransformerBlockRef.backward(dy: dy, cache: cache, weights: weights, shape: shape)

        func scalarLoss(_ xIn: [Float], _ wIn: BlockWeightsFP32) -> Double {
            let y = TransformerBlockRef.forward(x: xIn, weights: wIn, shape: shape).y
            var s = 0.0
            for i in 0..<y.count { s += Double(y[i]) * Double(dy[i]) }
            return s
        }

        let eps: Float = 1e-3

        // Check dx
        for idx in [0, 7, 19, 31, 47] {
            var xp = x, xm = x
            xp[idx] += eps; xm[idx] -= eps
            let num = Float((scalarLoss(xp, weights) - scalarLoss(xm, weights)) / Double(2 * eps))
            XCTAssertEqual(bwd.dx[idx], num, accuracy: 2e-3, "dx mismatch at \(idx)")
        }

        // Check every weight tensor at sample indices
        func checkWeight(_ name: String, _ keyPath: WritableKeyPath<BlockWeightsFP32, [Float]>, _ grad: [Float]) {
            let indices = [0, grad.count / 3, grad.count - 1]
            for idx in indices {
                var wp = weights, wm = weights
                wp[keyPath: keyPath][idx] += eps
                wm[keyPath: keyPath][idx] -= eps
                let num = Float((scalarLoss(x, wp) - scalarLoss(x, wm)) / Double(2 * eps))
                XCTAssertEqual(grad[idx], num, accuracy: 2e-3, "\(name) mismatch at \(idx)")
            }
        }

        checkWeight("gammaAttn", \.gammaAttn, bwd.grads.gammaAttn)
        checkWeight("wq", \.wq, bwd.grads.wq)
        checkWeight("wk", \.wk, bwd.grads.wk)
        checkWeight("wv", \.wv, bwd.grads.wv)
        checkWeight("wo", \.wo, bwd.grads.wo)
        checkWeight("gammaFFN", \.gammaFFN, bwd.grads.gammaFFN)
        checkWeight("w1", \.w1, bwd.grads.w1)
        checkWeight("w3", \.w3, bwd.grads.w3)
        checkWeight("w2", \.w2, bwd.grads.w2)
    }

    /// Deliberately flipping one sign in backward MUST fail the gradient check (NE-2 negative test).
    func testFlippedSignBackwardFailsGradientCheck() {
        let shape = TransformerBlockShape(dim: 16, heads: 4, hidden: 32, seq: 8)
        let x = ReferenceOps.makeDeterministic(count: shape.dim * shape.seq, seed: 10, scale: 0.5)
        let weights = BlockWeightsFP32.deterministic(shape: shape, seed: 11)
        let dy = ReferenceOps.makeDeterministic(count: shape.dim * shape.seq, seed: 12, scale: 0.5)

        let cache = TransformerBlockRef.forward(x: x, weights: weights, shape: shape)
        let good = TransformerBlockRef.backward(dy: dy, cache: cache, weights: weights, shape: shape)
        let bad = TransformerBlockRef.backward(
            dy: dy, cache: cache, weights: weights, shape: shape, flipSignForNegativeTest: true
        )

        let w1Metrics = ReferenceOps.compare(actual: bad.grads.w1, expected: good.grads.w1)
        XCTAssertLessThan(w1Metrics.cosineSimilarity, 0.0, "Flipped sign must fail cosine similarity check")
    }
}
