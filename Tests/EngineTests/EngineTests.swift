// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import Engine
import Metal
import Reference
import XCTest

final class EngineTests: XCTestCase {
    func testSGDDividesByLossScale() throws {
        var p1: [Float] = [1.0, -2.0, 0.5]
        var p2 = p1
        let g: [Float] = [0.1, -0.2, 0.3]
        let scale: Float = 256.0
        let gScaled = g.map { $0 * scale }

        let sgd1 = SGDOptimizer(learningRate: 0.1, lossScale: LossScaleConfig(scale: 1.0))
        let sgd2 = SGDOptimizer(learningRate: 0.1, lossScale: LossScaleConfig(scale: scale))
        try sgd1.step(param: &p1, scaledGrad: g, name: "p1")
        try sgd2.step(param: &p2, scaledGrad: gScaled, name: "p2")

        for i in 0..<p1.count {
            XCTAssertEqual(p1[i], p2[i], accuracy: 1e-6)
        }
    }

    func testAdamCancelsLossScaleWithoutDividingLR() throws {
        var p1: [Float] = [1.0, -2.0, 0.5]
        var p2 = p1
        let g: [Float] = [0.05, -0.1, 0.2]
        let scale: Float = 1024.0
        let gScaled = g.map { $0 * scale }

        var opt1 = AdamWOptimizer(learningRate: 1e-3, lossScale: LossScaleConfig(scale: 1.0))
        var opt2 = AdamWOptimizer(learningRate: 1e-3, lossScale: LossScaleConfig(scale: scale))
        var s1 = AdamTensorState(count: p1.count)
        var s2 = AdamTensorState(count: p2.count)

        for _ in 0..<5 {
            opt1.nextStep(); opt2.nextStep()
            try opt1.update(param: &p1, scaledGrad: g, state: &s1, name: "p1")
            try opt2.update(param: &p2, scaledGrad: gScaled, state: &s2, name: "p2")
        }

        for i in 0..<p1.count {
            XCTAssertEqual(p1[i], p2[i], accuracy: 1e-6)
        }
    }

    func testOptimizerHaltsOnNaNAndInfinity() {
        var p: [Float] = [1.0, 2.0]
        var opt = AdamWOptimizer(learningRate: 1e-3)
        var st = AdamTensorState(count: 2)
        opt.nextStep()

        XCTAssertThrowsError(try opt.update(param: &p, scaledGrad: [0.1, .nan], state: &st, name: "nan")) { err in
            guard case EngineError.nonFiniteDetected = err else {
                XCTFail("Expected nonFiniteDetected, got \(err)")
                return
            }
        }
        XCTAssertThrowsError(try opt.update(param: &p, scaledGrad: [.infinity, 0.1], state: &st, name: "inf")) { err in
            guard case EngineError.nonFiniteDetected = err else {
                XCTFail("Expected nonFiniteDetected, got \(err)")
                return
            }
        }
    }

    func testZeroCopyIOSurfaceMetalRoundTrip() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        let surf = try IOSurfaceBuffer.pageAligned(byteCount: 16_384)
        try surf.writeFloat32([10.0, 20.0, 30.0, 40.0])
        try surf.withZeroCopyMetalBuffer(device: device, readOnly: false) { mtlBuf in
            let ptr = mtlBuf.contents().bindMemory(to: Float.self, capacity: 4)
            XCTAssertEqual(ptr[0], 10.0)
            XCTAssertEqual(ptr[3], 40.0)
            ptr[2] = 999.0
        }
        let readBack = try surf.readFloat32(count: 4)
        XCTAssertEqual(readBack[2], 999.0)
    }
}
