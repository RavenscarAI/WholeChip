// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Reference
import XCTest

final class ReferenceTests: XCTestCase {
    func testAddAndMultiply() {
        XCTAssertEqual(ReferenceOps.add([1, 2, 3], [4, -1, 0.5]), [5, 1, 3.5])
        XCTAssertEqual(ReferenceOps.multiply([2, -3, 4], [5, 2, 0.5]), [10, -6, 2])
    }

    func testMatmulAndConv1x1() {
        let a: [Float] = [1, 2, 3, 4, 5, 6] // 2x3
        let b: [Float] = [7, 8, 9, 10, 11, 12] // 3x2
        let expected: [Float] = [58, 64, 139, 154]
        XCTAssertEqual(ReferenceOps.matmul(a: a, b: b, m: 2, k: 3, n: 2), expected)
        XCTAssertEqual(ReferenceOps.conv1x1(x: b, weight: a, cIn: 3, cOut: 2, spatial: 2), expected)
    }

    func testSoftmaxSumsToOne() {
        let x: [Float] = [1, 2, 3, 4, 0, -1] // C=3, S=2
        let y = ReferenceOps.softmaxChannel(x: x, channels: 3, spatial: 2)
        for s in 0..<2 {
            let sum = y[0 * 2 + s] + y[1 * 2 + s] + y[2 * 2 + s]
            XCTAssertEqual(sum, 1.0, accuracy: 1e-6)
        }
    }

    func testCausalMaskBlocksFutureTokens() {
        let q: [Float] = [1, 0, 0, 1]
        let k: [Float] = [1, 0, 0, 1]
        let v: [Float] = [10, 0, 0, 20]
        let causal = ReferenceOps.attention(q: q, k: k, v: v, seq: 2, dim: 2, causal: true)
        // Row 0 may only attend to position 0 -> value [10, 0]
        XCTAssertEqual(causal[0], 10.0, accuracy: 1e-5)
        XCTAssertEqual(causal[1], 0.0, accuracy: 1e-5)
    }

    func testCompareFlagsNonFinite() {
        let m = ReferenceOps.compare(actual: [1, .nan], expected: [1, 2])
        XCTAssertTrue(m.hasNonFinite)
        XCTAssertEqual(m.cosineSimilarity, 0)
    }
}
