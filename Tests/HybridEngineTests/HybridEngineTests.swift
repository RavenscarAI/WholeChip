// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Engine
import Foundation
import HybridEngine
import Reference
import XCTest

final class HybridEngineTests: XCTestCase {
    func testSafetensorsRoundTripF32AndF16() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("rnb-test-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let a: [Float] = [1.5, -2.25, 3.0, 0.125, -0.5, 4.0]
        let b: [Float] = [0.25, -1.0, 2.0, 3.5]
        let u32Vals: [UInt32] = [0x12345678, 0xCAFEBABE]
        let u32Data = u32Vals.withUnsafeBytes { Data($0) }
        try SafetensorsIO.write(
            tensors: [
                .fromFloat32(name: "layer.weight_f32", shape: [2, 3], values: a),
                .fromFloat16(name: "layer.weight_f16", shape: [2, 2], values: b),
                SafetensorsTensor(name: "layer.packed_u32", dtype: .u32, shape: [2], data: u32Data),
            ],
            metadata: ["author": "ravenscar"],
            to: tmp
        )

        let (hdr, hdrMeta) = try SafetensorsIO.readHeader(from: tmp)
        XCTAssertEqual(hdrMeta["author"], "ravenscar")
        XCTAssertEqual(hdr["layer.packed_u32"]?.dtype, .u32)
        XCTAssertEqual(hdr["layer.packed_u32"]?.byteCount, 8)

        let (loaded, meta) = try SafetensorsIO.read(from: tmp)
        XCTAssertEqual(meta["author"], "ravenscar")
        XCTAssertEqual(try loaded["layer.weight_f32"]?.asFloat32(), a)
        XCTAssertEqual(try loaded["layer.weight_f16"]?.asFloat32(), b)
        XCTAssertEqual(loaded["layer.weight_f32"]?.shape, [2, 3])
        XCTAssertEqual(loaded["layer.packed_u32"]?.dtype, .u32)
    }

    func testDatasetNonOverlappingBatchStride() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("wc-ds-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }
        var toks = [UInt16](repeating: 0, count: 4096)
        for i in 0..<toks.count { toks[i] = UInt16(i) }
        try toks.withUnsafeBytes { try Data($0).write(to: tmp) }

        let ds = try TokenDataset(path: tmp.path, format: .uint16Tokens)
        let seqsPerStep = 32
        let s0Last = ds.batch(step: 0, microBatchIndex: seqsPerStep - 1, seq: 16, sequencesPerStep: seqsPerStep)
        let s1First = ds.batch(step: 1, microBatchIndex: 0, seq: 16, sequencesPerStep: seqsPerStep)
        // Step 1's first token must immediately follow Step 0's last sequence (zero overlap!)
        XCTAssertEqual(s0Last.inputs.last! + 1, s1First.inputs.first!)
    }

    func testCheckpointResumePreservesOptimizerMomentsAndLastLoss() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("wc-ckpt-\(UUID().uuidString)")
        let dsPath = FileManager.default.temporaryDirectory.appendingPathComponent("wc-ckpt-ds-\(UUID().uuidString).txt")
        defer {
            try? FileManager.default.removeItem(at: tmpDir)
            try? FileManager.default.removeItem(at: dsPath)
        }
        try String(repeating: "WholeChip Metal 4.1 FP8 checkpoint resume verification test text. ", count: 80)
            .write(to: dsPath, atomically: true, encoding: .utf8)
        let ds = try TokenDataset(path: dsPath.path, format: .byteLevel)
        let cfg = LMModelConfig(name: "Ckpt1L", numLayers: 1, dim: 32, heads: 4, hidden: 64, seq: 16, vocabSize: 256)

        // Run A: 6 uninterrupted steps
        let continuous = try WholeChipTrainer(
            options: WholeChipTrainOptions(mode: .gpu, config: cfg, steps: 6, gpuBatchSize: 2, gpuMicroBatches: 1, learningRate: 1e-3, driftCheckEvery: 0, checkpointEvery: 0),
            dataset: ds
        )
        let sumCont = try continuous.run()

        // Run B: 3 steps -> save -> resume for 3 steps
        let part1 = try WholeChipTrainer(
            options: WholeChipTrainOptions(mode: .gpu, config: cfg, steps: 3, gpuBatchSize: 2, gpuMicroBatches: 1, learningRate: 1e-3, driftCheckEvery: 0, checkpointEvery: 3, checkpointDir: tmpDir.path),
            dataset: ds
        )
        let sum1 = try part1.run()
        let stateData = try Data(contentsOf: tmpDir.appendingPathComponent("state.json"))
        let savedState = try JSONDecoder().decode(CheckpointState.self, from: stateData)
        XCTAssertEqual(savedState.lastLoss, sum1.finalLoss, accuracy: 1e-6)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tmpDir.appendingPathComponent("optimizer.safetensors").path))

        let part2 = try WholeChipTrainer(
            options: WholeChipTrainOptions(mode: .gpu, config: cfg, steps: 3, gpuBatchSize: 2, gpuMicroBatches: 1, learningRate: 1e-3, driftCheckEvery: 0, checkpointEvery: 0, checkpointDir: tmpDir.path, resume: true),
            dataset: ds
        )
        let sum2 = try part2.run()
        XCTAssertEqual(sum2.finalLoss, sumCont.finalLoss, accuracy: 2e-3)
    }

    func testQuantized4BitMatrixCompressionAndAccuracy() {
        let rows = 128, cols = 128
        let w = ReferenceOps.makeDeterministic(count: rows * cols, seed: 55, scale: 0.2)
        let q = Quantized4BitMatrix.quantize(from: w, rows: rows, cols: cols, groupSize: 64)
        // 4-bit + fp16 scale per 64 elements should be ~7.5x smaller than fp32
        XCTAssertLessThan(q.byteCount, (w.count * 4) / 6)
        let dq = q.dequantize()
        let m = ReferenceOps.compare(actual: dq, expected: w)
        XCTAssertGreaterThan(m.cosineSimilarity, 0.99)
    }

    func testLoRAMergeAndBackwardFiniteDifferences() {
        let outD = 8, inD = 6, rank = 3, seq = 4
        let base = ReferenceOps.makeDeterministic(count: outD * inD, seed: 1, scale: 0.3)
        let x = ReferenceOps.makeDeterministic(count: inD * seq, seed: 2, scale: 0.5)
        let dy = ReferenceOps.makeDeterministic(count: outD * seq, seed: 3, scale: 0.5)
        var lora = LoRAAdapter(name: "test", outDim: outD, inDim: inD, rank: rank, alpha: 6.0, seed: 4)
        lora.b = ReferenceOps.makeDeterministic(count: outD * rank, seed: 5, scale: 0.2)

        // Verify merged(base) @ x == base @ x + lora(x)
        let baseY = TransformerBlockRef.sgemmNN(base, x, m: outD, k: inD, n: seq)
        let (loraY, mid) = lora.forward(x: x, seq: seq)
        let sumY = ReferenceOps.add(baseY, loraY)
        let mergedY = TransformerBlockRef.sgemmNN(lora.merged(into: base), x, m: outD, k: inD, n: seq)
        let mergeCheck = ReferenceOps.compare(actual: mergedY, expected: sumY)
        XCTAssertGreaterThan(mergeCheck.cosineSimilarity, 0.99999)
        XCTAssertLessThan(mergeCheck.maxAbsError, 1e-5)

        // Finite difference check on dA and dB
        let (_, dA, dB) = lora.backward(dy: dy, x: x, mid: mid, seq: seq)
        func loss(_ ad: LoRAAdapter) -> Double {
            let (y, _) = ad.forward(x: x, seq: seq)
            return zip(y, dy).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        }
        let eps: Float = 1e-3
        for idx in [0, dA.count / 2, dA.count - 1] {
            var lp = lora, lm = lora
            lp.a[idx] += eps; lm.a[idx] -= eps
            let num = Float((loss(lp) - loss(lm)) / Double(2 * eps))
            XCTAssertEqual(dA[idx], num, accuracy: 2e-3)
        }
        for idx in [0, dB.count / 2, dB.count - 1] {
            var lp = lora, lm = lora
            lp.b[idx] += eps; lm.b[idx] -= eps
            let num = Float((loss(lp) - loss(lm)) / Double(2 * eps))
            XCTAssertEqual(dB[idx], num, accuracy: 2e-3)
        }
    }

    /// Verifies native MetalGPUTransformer forward AND backward gradients match independent CPU reference!
    func testMetalGPUTransformerMatchesReference() throws {
        let cfg = LMModelConfig(name: "UnitTest1L", numLayers: 1, dim: 32, heads: 4, hidden: 64, seq: 16, vocabSize: 64)
        let weights = FullLMWeights.deterministic(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 77)
        let inputs = (0..<cfg.seq).map { ($0 * 7 + 3) % cfg.vocabSize }
        let targets = (0..<cfg.seq).map { ($0 * 7 + 4) % cfg.vocabSize }

        let gpu = try MetalGPUTransformer(config: cfg, batchSize: 1)
        gpu.syncWeights(weights)
        let (gpuLoss, gpuGrads) = try gpu.forwardBackwardBatch(inputs: inputs, targets: targets)

        // Compute exact fp32 CPU reference for the 1-layer LM
        let d = cfg.dim, s = cfg.seq, v = cfg.vocabSize
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s {
            for c in 0..<d { x[c * s + t] = weights.embed[inputs[t] * d + c] }
        }
        let c0 = TransformerBlockRef.forward(x: x, weights: weights.layers[0], shape: cfg.blockShape)
        let (xNorm, invRms) = TransformerBlockRef.rmsNormForward(x: c0.y, gamma: weights.finalGamma, dim: d, seq: s, eps: cfg.rmsEps)
        let logits = TransformerBlockRef.sgemmNN(weights.lmHead, xNorm, m: v, k: d, n: s)
        let probs = ReferenceOps.softmaxChannel(x: logits, channels: v, spatial: s)
        var refLoss: Float = 0
        var dLogits = probs
        for t in 0..<s {
            refLoss -= logf(max(probs[targets[t] * s + t], 1e-12)) / Float(s)
            dLogits[targets[t] * s + t] -= 1.0
        }
        dLogits = dLogits.map { $0 / Float(s) }
        let dLMHead = TransformerBlockRef.sgemmNT(dLogits, xNorm, m: v, k: s, n: d)
        let dXNorm = TransformerBlockRef.sgemmTN(weights.lmHead, dLogits, m: d, k: v, n: s)
        let (dXFinal, dFinalGamma) = TransformerBlockRef.rmsNormBackward(dy: dXNorm, x: c0.y, gamma: weights.finalGamma, invRms: invRms, dim: d, seq: s)
        let refBwd = TransformerBlockRef.backward(dy: dXFinal, cache: c0, weights: weights.layers[0], shape: cfg.blockShape)

        XCTAssertEqual(gpuLoss, refLoss, accuracy: 2e-2)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.lmHead, expected: dLMHead).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.finalGamma, expected: dFinalGamma).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].w2, expected: refBwd.grads.w2).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].w1, expected: refBwd.grads.w1).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wo, expected: refBwd.grads.wo).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wq, expected: refBwd.grads.wq).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wk, expected: refBwd.grads.wk).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wv, expected: refBwd.grads.wv).cosineSimilarity, 0.999)
    }

    /// Verifies GPU-resident accumulation + GPU AdamW matches CPU AdamW AND halts on NaN (Rule 5).
    func testGPUAdamWMatchesCPUAndHaltsOnNaN() throws {
        let cfg = LMModelConfig(name: "UnitTestAdam", numLayers: 1, dim: 32, heads: 4, hidden: 64, seq: 16, vocabSize: 64)
        let initW = FullLMWeights.deterministic(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 88)
        let in0 = (0..<cfg.seq).map { ($0 * 3 + 1) % cfg.vocabSize }
        let tgt0 = (0..<cfg.seq).map { ($0 * 3 + 2) % cfg.vocabSize }
        let in1 = (0..<cfg.seq).map { ($0 * 5 + 7) % cfg.vocabSize }
        let tgt1 = (0..<cfg.seq).map { ($0 * 5 + 8) % cfg.vocabSize }

        // Path A: CPU readback + CPU AdamW over 3 multi-step updates (tests beta2 parity too!)
        let gpuCPU = try MetalGPUTransformer(config: cfg, batchSize: 1)
        var cpuW = initW
        var opt = AdamWOptimizer(learningRate: 1e-3, weightDecay: 0.01)
        var sW2 = AdamTensorState(count: cpuW.layers[0].w2.count)
        var sLM = AdamTensorState(count: cpuW.lmHead.count)

        // Path B: GPU-resident accumulation + GPU AdamW over 3 multi-step updates
        let gpuRes = try MetalGPUTransformer(config: cfg, batchSize: 1)
        try gpuRes.enableGPUAdamW(from: initW)

        for step in 1...3 {
            gpuCPU.syncWeights(cpuW)
            let (_, g0) = try gpuCPU.forwardBackwardBatch(inputs: in0, targets: tgt0)
            let (_, g1) = try gpuCPU.forwardBackwardBatch(inputs: in1, targets: tgt1)
            var avgG = FullLMWeights.zeros(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize)
            avgG.accumulate(g0, scale: 0.5)
            avgG.accumulate(g1, scale: 0.5)
            opt.nextStep()
            try opt.update(param: &cpuW.layers[0].w2, scaledGrad: avgG.layers[0].w2, state: &sW2, name: "w2")
            try opt.update(param: &cpuW.lmHead, scaledGrad: avgG.lmHead, state: &sLM, name: "lmHead")

            _ = try gpuRes.forwardBackwardAccumulate(inputs: in0, targets: tgt0, accumulate: false)
            _ = try gpuRes.forwardBackwardAccumulate(inputs: in1, targets: tgt1, accumulate: true)
            try gpuRes.applyGPUAdamW(gradScale: 0.5, lr: 1e-3, weightDecay: 0.01, step: step)
            // Keep non-tested layers aligned after step 1 so step 2/3 gradients on w2/lmHead compare identically
            if step < 3 {
                var synced = cpuW
                gpuRes.exportMasterWeights(into: &synced)
                synced.layers[0].w2 = cpuW.layers[0].w2
                synced.lmHead = cpuW.lmHead
                cpuW = synced
            }
        }
        var resW = initW
        gpuRes.exportMasterWeights(into: &resW)

        XCTAssertGreaterThan(ReferenceOps.compare(actual: resW.layers[0].w2, expected: cpuW.layers[0].w2).cosineSimilarity, 0.99999)
        XCTAssertLessThan(ReferenceOps.compare(actual: resW.layers[0].w2, expected: cpuW.layers[0].w2).maxAbsError, 2e-5)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: resW.lmHead, expected: cpuW.lmHead).cosineSimilarity, 0.99999)

        // NaN gradient injection must halt GPU AdamW immediately.
        var poisoned = FullLMWeights.zeros(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize)
        poisoned.layers[0].w1[0] = Float.nan
        gpuRes.addExternalGradients(poisoned, scale: 1.0)
        XCTAssertThrowsError(try gpuRes.applyGPUAdamW(gradScale: 1.0, lr: 1e-3, weightDecay: 0.01, step: 4)) { err in
            guard case EngineError.nonFiniteDetected = err else {
                XCTFail("Expected nonFiniteDetected, got \(err)")
                return
            }
        }
    }

    /// Verifies Metal 4.1 Hardware FP8 E4M3 NAX mixed-precision training matches FP16 gradients, converges, and halts on NaN!
    func testMetalGPUTransformerFP8TrainingMatchesReferenceAndHaltsOnNaN() throws {
        guard MetalGPUTransformer.supportsHardwareFP8() else {
            throw XCTSkip("Metal 4.1 Hardware FP8 NAX not supported on this GPU")
        }
        let cfg = LMModelConfig(name: "UnitTestFP8", numLayers: 1, dim: 64, heads: 4, hidden: 128, seq: 64, vocabSize: 64)
        let weights = FullLMWeights.deterministic(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 91)
        let inputs = (0..<cfg.seq).map { ($0 * 7 + 3) % cfg.vocabSize }
        let targets = (0..<cfg.seq).map { ($0 * 7 + 4) % cfg.vocabSize }

        let gpu16 = try MetalGPUTransformer(config: cfg, batchSize: 1, useFP8: false)
        gpu16.syncWeights(weights)
        let (loss16, g16) = try gpu16.forwardBackwardBatch(inputs: inputs, targets: targets)

        let gpu8 = try MetalGPUTransformer(config: cfg, batchSize: 1, useFP8: true)
        gpu8.syncWeights(weights)
        let (loss8, g8) = try gpu8.forwardBackwardBatch(inputs: inputs, targets: targets)

        XCTAssertEqual(loss8, loss16, accuracy: 5e-2)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: g8.lmHead, expected: g16.lmHead).cosineSimilarity, 0.99)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: g8.layers[0].w2, expected: g16.layers[0].w2).cosineSimilarity, 0.99)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: g8.layers[0].w1, expected: g16.layers[0].w1).cosineSimilarity, 0.99)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: g8.layers[0].wo, expected: g16.layers[0].wo).cosineSimilarity, 0.99)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: g8.layers[0].wq, expected: g16.layers[0].wq).cosineSimilarity, 0.99)

        // Verify multi-step FP8 GPU AdamW training decreases loss cleanly + halts on NaN (Rule 5)
        try gpu8.enableGPUAdamW(from: weights)
        let l0 = try gpu8.forwardBackwardAccumulate(inputs: inputs, targets: targets, accumulate: false)
        try gpu8.applyGPUAdamW(gradScale: 1.0, lr: 5e-3, step: 1)
        var lastL = l0
        for s in 2...6 {
            lastL = try gpu8.forwardBackwardAccumulate(inputs: inputs, targets: targets, accumulate: false)
            try gpu8.applyGPUAdamW(gradScale: 1.0, lr: 5e-3, step: s)
        }
        XCTAssertLessThan(lastL, l0 - 0.5, "FP8 training loss should drop substantially over 6 steps")

        var poisoned = FullLMWeights.zeros(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize)
        poisoned.layers[0].w2[0] = Float.nan
        gpu8.addExternalGradients(poisoned, scale: 1.0)
        XCTAssertThrowsError(try gpu8.applyGPUAdamW(gradScale: 1.0, lr: 1e-3, step: 7)) { err in
            guard case EngineError.nonFiniteDetected = err else {
                XCTFail("Expected nonFiniteDetected, got \(err)")
                return
            }
        }
    }

    /// Verifies GPU-projected teacher hidden states match full CPU-computed teacher logits for online distillation!
    func testGPUProjectedTeacherHiddenDistillationMatchesExactLogits() throws {
        let cfg = LMModelConfig(name: "UnitTestDistill", numLayers: 1, dim: 64, heads: 4, hidden: 128, seq: 64, vocabSize: 64)
        let studentW = FullLMWeights.deterministic(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 11)
        let teacherW = FullLMWeights.deterministic(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 22)
        let inputs = (0..<cfg.seq).map { ($0 * 5 + 1) % cfg.vocabSize }
        let targets = (0..<cfg.seq).map { ($0 * 5 + 2) % cfg.vocabSize }

        let hiddenSD = ReferenceOps.makeDeterministic(count: cfg.seq * cfg.dim, seed: 33, scale: 0.4)
        // Compute reference teacher logits [S, V] = hiddenSD [S, D] @ teacherW.lmHead [V, D]^T
        let logitsSV = TransformerBlockRef.sgemmNT(hiddenSD, teacherW.lmHead, m: cfg.seq, k: cfg.dim, n: cfg.vocabSize)

        let gpu = try MetalGPUTransformer(config: cfg, batchSize: 1, useFP8: false)
        gpu.syncWeights(studentW)
        try gpu.setTeacherLMHead(teacherW.lmHead)
        let (lossDirect, gDirect) = try gpu.forwardBackwardBatch(inputs: inputs, targets: targets, teacherLogits: logitsSV, distillAlpha: 0.5, temperature: 2.0)
        let (lossProj, gProj) = try gpu.forwardBackwardBatch(inputs: inputs, targets: targets, teacherHidden: hiddenSD, distillAlpha: 0.5, temperature: 2.0)

        XCTAssertEqual(lossProj, lossDirect, accuracy: 1e-3)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gProj.lmHead, expected: gDirect.lmHead).cosineSimilarity, 0.9999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gProj.layers[0].w2, expected: gDirect.layers[0].w2).cosineSimilarity, 0.9999)
    }

    /// Verifies fused single-BLOBFILE conv `FrozenANETeacher` matches exact CPU fp32 reference!
    func testFrozenANETeacherMatchesCPUReference() throws {
        let cfg = LMModelConfig(name: "UnitTestANETeacher", numLayers: 2, dim: 64, heads: 4, hidden: 128, seq: 64, vocabSize: 64)
        let w = FullLMWeights.deterministic(numLayers: 2, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 123)
        let inputs = (0..<cfg.seq).map { ($0 * 7 + 1) % cfg.vocabSize }

        let teacher = try FrozenANETeacher(numLayers: 2, shape: cfg.blockShape, weights: w)
        let aneHiddenSD = try teacher.forwardHiddenStatesSV(inputs: inputs)

        // Exact CPU fp32 reference
        let d = cfg.dim, s = cfg.seq
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s { for c in 0..<d { x[c * s + t] = w.embed[inputs[t] * d + c] } }
        for l in 0..<2 {
            x = TransformerBlockRef.forward(x: x, weights: w.layers[l], shape: cfg.blockShape).y
        }
        let (xNormDS, _) = TransformerBlockRef.rmsNormForward(x: x, gamma: w.finalGamma, dim: d, seq: s, eps: cfg.rmsEps)
        var refHiddenSD = [Float](repeating: 0, count: s * d)
        for t in 0..<s { for c in 0..<d { refHiddenSD[t * d + c] = xNormDS[c * s + t] } }

        let m = ReferenceOps.compare(actual: aneHiddenSD, expected: refHiddenSD)
        XCTAssertFalse(m.hasNonFinite)
        XCTAssertGreaterThan(m.cosineSimilarity, 0.999, "Fused Door-1 BLOBFILE ANE Teacher should match CPU fp32 reference (got \(m.cosineSimilarity))")

        // Also verify spatial-batched aneBatch=2 matches aneBatch=1 identically!
        let inputs2 = (0..<cfg.seq).map { ($0 * 11 + 5) % cfg.vocabSize }
        let aneHidden2Single = try teacher.forwardHiddenStatesSV(inputs: inputs2)
        let teacherB2 = try FrozenANETeacher(numLayers: 2, shape: cfg.blockShape, weights: w, aneBatch: 2)
        let batched = try teacherB2.forwardHiddenStatesSV(inputs: inputs + inputs2)
        let b0 = Array(batched[0..<(s * d)])
        let b1 = Array(batched[(s * d)..<(2 * s * d)])
        XCTAssertGreaterThan(ReferenceOps.compare(actual: b0, expected: aneHiddenSD).cosineSimilarity, 0.9999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: b1, expected: aneHidden2Single).cosineSimilarity, 0.9999)
    }

    /// Verifies 2x-occupancy Fused Causal FlashAttention-2 (HD=64) matches independent CPU fp32 reference!
    func testFlashAttentionHD64MatchesReference() throws {
        let cfg = LMModelConfig(name: "UnitTestFlash64", numLayers: 1, dim: 128, heads: 2, hidden: 256, seq: 64, vocabSize: 64)
        let weights = FullLMWeights.deterministic(numLayers: 1, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 131)
        let inputs = (0..<cfg.seq).map { ($0 * 7 + 3) % cfg.vocabSize }
        let targets = (0..<cfg.seq).map { ($0 * 7 + 4) % cfg.vocabSize }

        let gpu = try MetalGPUTransformer(config: cfg, batchSize: 1, useFP8: false)
        gpu.syncWeights(weights)
        let (gpuLoss, gpuGrads) = try gpu.forwardBackwardBatch(inputs: inputs, targets: targets)

        let d = cfg.dim, s = cfg.seq, v = cfg.vocabSize
        var x = [Float](repeating: 0, count: d * s)
        for t in 0..<s { for c in 0..<d { x[c * s + t] = weights.embed[inputs[t] * d + c] } }
        let c0 = TransformerBlockRef.forward(x: x, weights: weights.layers[0], shape: cfg.blockShape)
        let (xNorm, invRms) = TransformerBlockRef.rmsNormForward(x: c0.y, gamma: weights.finalGamma, dim: d, seq: s, eps: cfg.rmsEps)
        let logits = TransformerBlockRef.sgemmNN(weights.lmHead, xNorm, m: v, k: d, n: s)
        let probs = ReferenceOps.softmaxChannel(x: logits, channels: v, spatial: s)
        var refLoss: Float = 0
        var dLogits = probs
        for t in 0..<s {
            refLoss -= logf(max(probs[targets[t] * s + t], 1e-12)) / Float(s)
            dLogits[targets[t] * s + t] -= 1.0
        }
        dLogits = dLogits.map { $0 / Float(s) }
        let dLMHead = TransformerBlockRef.sgemmNT(dLogits, xNorm, m: v, k: s, n: d)
        let dXNorm = TransformerBlockRef.sgemmTN(weights.lmHead, dLogits, m: d, k: v, n: s)
        let (dXFinal, _) = TransformerBlockRef.rmsNormBackward(dy: dXNorm, x: c0.y, gamma: weights.finalGamma, invRms: invRms, dim: d, seq: s)
        let refBwd = TransformerBlockRef.backward(dy: dXFinal, cache: c0, weights: weights.layers[0], shape: cfg.blockShape)

        XCTAssertEqual(gpuLoss, refLoss, accuracy: 2e-2)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.lmHead, expected: dLMHead).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wo, expected: refBwd.grads.wo).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wq, expected: refBwd.grads.wq).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wk, expected: refBwd.grads.wk).cosineSimilarity, 0.999)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: gpuGrads.layers[0].wv, expected: refBwd.grads.wv).cosineSimilarity, 0.999)
    }

    /// Verifies Metal 4.1 NAX FlashAttention-2 (HD=64) + multi-layer zero-quant fused delayed-FP8 matches FP16!
    func testNAXFlashAttentionAndDelayedFP8MatchesFP16Reference() throws {
        guard MetalGPUTransformer.supportsHardwareFP8() else {
            throw XCTSkip("Metal 4.1 Hardware FP8 NAX unavailable on this GPU")
        }
        let cfg = LMModelConfig(name: "UnitTestNAXFlashFP8", numLayers: 2, dim: 128, heads: 2, hidden: 256, seq: 64, vocabSize: 128)
        let weights = FullLMWeights.deterministic(numLayers: 2, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 271)
        let inputs = (0..<cfg.seq).map { ($0 * 9 + 1) % cfg.vocabSize }
        let targets = (0..<cfg.seq).map { ($0 * 9 + 2) % cfg.vocabSize }

        let gpu16 = try MetalGPUTransformer(config: cfg, batchSize: 1, useFP8: false)
        gpu16.syncWeights(weights)
        let (loss16, g16) = try gpu16.forwardBackwardBatch(inputs: inputs, targets: targets)

        let gpu8 = try MetalGPUTransformer(config: cfg, batchSize: 1, useFP8: true)
        gpu8.syncWeights(weights)
        // Call 1 warms exact scales; Call 2 exercises the 100% fused delayed-scale + NAX FlashAttention-2 fast path!
        _ = try gpu8.forwardBackwardBatch(inputs: inputs, targets: targets)
        let (loss8Delayed, g8Delayed) = try gpu8.forwardBackwardBatch(inputs: inputs, targets: targets)

        XCTAssertEqual(loss8Delayed, loss16, accuracy: 5e-2)
        XCTAssertGreaterThan(ReferenceOps.compare(actual: g8Delayed.lmHead, expected: g16.lmHead).cosineSimilarity, 0.99)
        for l in 0..<2 {
            let tol = 0.985
            XCTAssertGreaterThan(ReferenceOps.compare(actual: g8Delayed.layers[l].w2, expected: g16.layers[l].w2).cosineSimilarity, 0.99)
            XCTAssertGreaterThan(ReferenceOps.compare(actual: g8Delayed.layers[l].w1, expected: g16.layers[l].w1).cosineSimilarity, 0.99)
            XCTAssertGreaterThan(ReferenceOps.compare(actual: g8Delayed.layers[l].wo, expected: g16.layers[l].wo).cosineSimilarity, 0.99)
            XCTAssertGreaterThan(ReferenceOps.compare(actual: g8Delayed.layers[l].wq, expected: g16.layers[l].wq).cosineSimilarity, tol)
            XCTAssertGreaterThan(ReferenceOps.compare(actual: g8Delayed.layers[l].wk, expected: g16.layers[l].wk).cosineSimilarity, tol)
            XCTAssertGreaterThan(ReferenceOps.compare(actual: g8Delayed.layers[l].wv, expected: g16.layers[l].wv).cosineSimilarity, tol)
        }

        // Also verify BF16 2D grad microbatch accumulation (accFlag=1) + BF16 AdamW moments + wLMHeadT transpose!
        try gpu8.enableGPUAdamW(from: weights)
        let inputs2 = (0..<cfg.seq).map { ($0 * 5 + 3) % cfg.vocabSize }
        let targets2 = (0..<cfg.seq).map { ($0 * 5 + 4) % cfg.vocabSize }
        let l0 = try gpu8.forwardBackwardAccumulate(inputs: inputs, targets: targets, accumulate: false)
        _ = try gpu8.forwardBackwardAccumulate(inputs: inputs2, targets: targets2, accumulate: true)
        try gpu8.applyGPUAdamW(gradScale: 0.5, lr: 5e-3, step: 1)
        var lastL = l0
        for s in 2...5 {
            lastL = try gpu8.forwardBackwardAccumulate(inputs: inputs, targets: targets, accumulate: false)
            _ = try gpu8.forwardBackwardAccumulate(inputs: inputs2, targets: targets2, accumulate: true)
            try gpu8.applyGPUAdamW(gradScale: 0.5, lr: 5e-3, step: s)
        }
        XCTAssertLessThan(lastL, l0 - 0.5, "Direct-Device NAX FlashAttn + fused QKV/W13 + BF16 grad/AdamW should converge cleanly")
    }
}
