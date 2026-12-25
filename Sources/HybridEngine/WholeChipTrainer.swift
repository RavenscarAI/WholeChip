import Accelerate
import Engine
import Foundation
import Reference

public struct WholeChipTrainOptions: Sendable {
    public var mode: TrainingMode
    public var config: LMModelConfig
    public var steps: Int
    public var gpuBatchSize: Int
    public var gpuMicroBatches: Int
    public var aneMicroBatches: Int
    public var learningRate: Float
    public var lossScale: Float
    public var driftCheckEvery: Int
    public var checkpointEvery: Int
    public var checkpointDir: String?
    public var resume: Bool
    public var logPath: String?
    public var loraRank: Int
    public var loraAlpha: Float
    public var useFP8: Bool

    public init(
        mode: TrainingMode = .hybrid,
        config: LMModelConfig = .stories110M,
        steps: Int = 100,
        gpuBatchSize: Int = 4,
        gpuMicroBatches: Int = 1,
        aneMicroBatches: Int = 2,
        learningRate: Float = 3e-4,
        lossScale: Float = 256.0,
        driftCheckEvery: Int = 25,
        checkpointEvery: Int = 50,
        checkpointDir: String? = nil,
        resume: Bool = false,
        logPath: String? = nil,
        loraRank: Int = 8,
        loraAlpha: Float = 16.0,
        useFP8: Bool = false
    ) {
        self.mode = mode
        self.config = config
        self.steps = steps
        self.gpuBatchSize = gpuBatchSize
        self.gpuMicroBatches = gpuMicroBatches
        self.aneMicroBatches = aneMicroBatches
        self.learningRate = learningRate
        self.lossScale = lossScale
        self.driftCheckEvery = driftCheckEvery
        self.checkpointEvery = checkpointEvery
        self.checkpointDir = checkpointDir
        self.resume = resume
        self.logPath = logPath
        self.loraRank = loraRank
        self.loraAlpha = loraAlpha
        self.useFP8 = useFP8
    }
}

public struct TrainingSummary: Codable, Sendable {
    public let mode: TrainingMode
    public let modelName: String
    public let stepsCompleted: Int
    public let initialLoss: Float
    public let finalLoss: Float
    public let bestLoss: Float
    public let valLossBefore: Float?
    public let valLossAfter: Float?
    public let medianMsPerStep: Double
    public let medianTokensPerSec: Double
    public let medianGPUMs: Double
    public let medianANEMs: Double
    public let totalElapsedMs: Double
}

/// Whole-Chip Hybrid Training Coordinator orchestrating Metal GPU, Neural Engine (Door 1),
/// and CPU Accelerate AMX/SME simultaneously with checkpointing, drift checks, and JSONL logging.
public final class WholeChipTrainer: @unchecked Sendable {
    public let options: WholeChipTrainOptions
    public let dataset: TokenDataset
    public var weights: FullLMWeights
    public var currentStep: Int = 0
    public var bestLoss: Float = .greatestFiniteMagnitude

    private var opt: AdamWOptimizer
    private var embedState: AdamTensorState
    private var finalGammaState: AdamTensorState
    private var lmHeadState: AdamTensorState
    private var layerStates: [(
        ga: AdamTensorState, wq: AdamTensorState, wk: AdamTensorState,
        wv: AdamTensorState, wo: AdamTensorState, gf: AdamTensorState,
        w1: AdamTensorState, w3: AdamTensorState, w2: AdamTensorState
    )]

    private var gpuEngine: MetalGPUTransformer?
    private var aneEngine: PersistentANELM?
    private var frozenANETeacher: FrozenANETeacher?
    private var logger: JSONLLogger?

    public init(options: WholeChipTrainOptions, dataset: TokenDataset, initialWeights: FullLMWeights? = nil) throws {
        self.options = options
        self.dataset = dataset
        let cfg = options.config
        self.weights = initialWeights ?? FullLMWeights.deterministic(
            numLayers: cfg.numLayers, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 42
        )

        self.opt = AdamWOptimizer(learningRate: options.learningRate, weightDecay: 0.01)
        let d = cfg.dim, h = cfg.hidden, v = cfg.vocabSize
        let useGPUAdam = (options.mode == .gpu || options.mode == .hybrid || options.mode == .distill)
        if useGPUAdam {
            // GPU holds master fp32 weights + m/v directly in unified Metal buffers (saves 1.07 GB RAM!)
            self.embedState = AdamTensorState(count: 0)
            self.finalGammaState = AdamTensorState(count: 0)
            self.lmHeadState = AdamTensorState(count: 0)
            self.layerStates = []
        } else {
            self.embedState = AdamTensorState(count: v * d)
            self.finalGammaState = AdamTensorState(count: d)
            self.lmHeadState = AdamTensorState(count: v * d)
            self.layerStates = (0..<cfg.numLayers).map { _ in
                (
                    AdamTensorState(count: d), AdamTensorState(count: d * d), AdamTensorState(count: d * d),
                    AdamTensorState(count: d * d), AdamTensorState(count: d * d), AdamTensorState(count: d),
                    AdamTensorState(count: h * d), AdamTensorState(count: h * d), AdamTensorState(count: d * h)
                )
            }
        }

        if let logPath = options.logPath {
            self.logger = try JSONLLogger(path: logPath)
        }

        if options.resume, let ckptDir = options.checkpointDir {
            try loadCheckpoint(from: URL(fileURLWithPath: ckptDir))
        }

        switch options.mode {
        case .ane:
            self.aneEngine = try PersistentANELM(
                numLayers: cfg.numLayers, shape: cfg.blockShape, vocabSize: cfg.vocabSize,
                lossScale: LossScaleConfig(scale: options.lossScale)
            )
            try self.aneEngine?.syncWeights(self.weights)
        case .gpu:
            self.gpuEngine = try MetalGPUTransformer(config: cfg, batchSize: options.gpuBatchSize, useFP8: options.useFP8)
            try self.gpuEngine?.enableGPUAdamW(from: self.weights)
        case .hybrid:
            self.gpuEngine = try MetalGPUTransformer(config: cfg, batchSize: options.gpuBatchSize, useFP8: options.useFP8)
            self.aneEngine = try PersistentANELM(
                numLayers: cfg.numLayers, shape: cfg.blockShape, vocabSize: cfg.vocabSize,
                lossScale: LossScaleConfig(scale: options.lossScale)
            )
            try self.gpuEngine?.enableGPUAdamW(from: self.weights)
            try self.aneEngine?.syncWeights(self.weights)
        case .distill:
            // Frozen Fused Single-BLOBFILE ANE Teacher + Metal 4.1 FP8 GPU Student running in an ASYNC DOUBLE-BUFFERED PIPELINE!
            self.gpuEngine = try MetalGPUTransformer(config: cfg, batchSize: options.gpuBatchSize, useFP8: options.useFP8)
            try self.gpuEngine?.enableGPUAdamW(from: self.weights)
            let teacherW = FullLMWeights.deterministic(
                numLayers: cfg.numLayers, shape: cfg.blockShape, vocabSize: cfg.vocabSize, seed: 9001
            )
            let aneB = (options.gpuBatchSize % 8 == 0) ? 8 : ((options.gpuBatchSize % 4 == 0) ? 4 : ((options.gpuBatchSize % 2 == 0) ? 2 : 1))
            self.frozenANETeacher = try FrozenANETeacher(numLayers: cfg.numLayers, shape: cfg.blockShape, weights: teacherW, aneBatch: aneB)
            try self.gpuEngine?.setTeacherLMHead(teacherW.lmHead)
        case .qlora:
            break
        }
    }

    public func run(
        isPaused: (() -> Bool)? = nil,
        shouldStop: (() -> Bool)? = nil,
        onStep: ((StepLogEntry) -> Void)? = nil
    ) throws -> TrainingSummary {
        if options.mode == .qlora {
            return try runQLoRA(isPaused: isPaused, shouldStop: shouldStop, onStep: onStep)
        }

        let cfg = options.config
        let startStep = currentStep
        let targetEndStep = startStep + options.steps
        var stepTimes: [Double] = []
        var tokRates: [Double] = []
        var gpuTimes: [Double] = []
        var aneTimes: [Double] = []
        var firstLoss: Float = 0
        var lastLoss: Float = 0

        let runStart = DispatchTime.now().uptimeNanoseconds
        let qGPU = DispatchQueue(label: "ravenscar.hybrid.gpu", qos: .userInteractive)
        let qANE = DispatchQueue(label: "ravenscar.hybrid.ane", qos: .userInteractive)

        // Helper for pipelined Fused-BLOBFILE ANE teacher hidden states ([gpuBS * S, D])!
        // Runs ALL transformer layers on Apple Neural Engine via 1 fused conv+attention program/layer (zero CPU copies!)
        // and offloads the V=32,000 lmHead to Metal GPU (38.6 TFLOPS FP8 NAX)!
        let distillBS = options.gpuBatchSize
        let distillDS = self.dataset
        @Sendable func runANETeacherMicroBatch(stepIdx: Int, microIdx: Int, teacher: FrozenANETeacher) throws -> (hiddenSD: [Float], ms: Double) {
            let bs = distillBS
            let ab = teacher.aneBatch
            let s = cfg.seq, d = cfg.dim
            let baseSeq = microIdx * bs
            let a0 = DispatchTime.now().uptimeNanoseconds
            var out = [Float](repeating: 0, count: bs * s * d)
            var bi = 0
            while bi < bs {
                var chunkIn: [Int] = []
                chunkIn.reserveCapacity(ab * s)
                for j in 0..<ab {
                    let b = distillDS.batch(step: stepIdx, microBatchIndex: baseSeq + bi + j, seq: s)
                    chunkIn.append(contentsOf: b.inputs)
                }
                let hSD = try teacher.forwardHiddenStatesSV(inputs: chunkIn)
                let dstOff = bi * s * d
                out.withUnsafeMutableBufferPointer { dst in
                    hSD.withUnsafeBufferPointer { src in
                        dst.baseAddress!.advanced(by: dstOff).update(from: src.baseAddress!, count: ab * s * d)
                    }
                }
                bi += ab
            }
            return (out, Double(DispatchTime.now().uptimeNanoseconds - a0) / 1_000_000.0)
        }

        // Prefetch (step=startStep, micro=0) hidden states on ANE for double-buffered pipelined online distillation!
        var prefetchedTeacherHidden: [Float]? = nil
        if options.mode == .distill, let teacher = frozenANETeacher, options.steps > 0 {
            let (t0Hidden, _) = try runANETeacherMicroBatch(stepIdx: startStep, microIdx: 0, teacher: teacher)
            prefetchedTeacherHidden = t0Hidden
        }

        var executedSteps = 0
        for localIdx in 0..<options.steps {
            while isPaused?() == true && shouldStop?() != true {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if shouldStop?() == true { break }
            executedSteps += 1
            let step = startStep + localIdx
            let t0 = DispatchTime.now().uptimeNanoseconds

            var stepLoss: Float = 0
            var gpuMs = 0.0
            var aneMs = 0.0
            var gpuSeqs = 0
            var aneSeqs = 0
            var mergedGrads: FullLMWeights? = nil

            switch options.mode {
            case .ane:
                guard let ane = aneEngine else { throw EngineError.invalidInput(detail: "ANE engine missing") }
                let k = max(1, options.aneMicroBatches)
                var acc = FullLMWeights.zeros(numLayers: cfg.numLayers, shape: cfg.blockShape, vocabSize: cfg.vocabSize)
                let a0 = DispatchTime.now().uptimeNanoseconds
                for mb in 0..<k {
                    let b = dataset.batch(step: step, microBatchIndex: mb, seq: cfg.seq)
                    let (l, g) = try ane.forwardBackwardMicroBatch(inputs: b.inputs, targets: b.targets, weights: weights)
                    stepLoss += l / Float(k)
                    acc.accumulate(g, scale: 1.0 / Float(k))
                }
                aneMs = Double(DispatchTime.now().uptimeNanoseconds - a0) / 1_000_000.0
                aneSeqs = k
                mergedGrads = acc

            case .gpu:
                guard let gpu = gpuEngine else { throw EngineError.invalidInput(detail: "GPU engine missing") }
                let k = max(1, options.gpuMicroBatches)
                let g0 = DispatchTime.now().uptimeNanoseconds
                for mb in 0..<k {
                    var flatIn: [Int] = []
                    var flatTgt: [Int] = []
                    flatIn.reserveCapacity(options.gpuBatchSize * cfg.seq)
                    flatTgt.reserveCapacity(options.gpuBatchSize * cfg.seq)
                    for bi in 0..<options.gpuBatchSize {
                        let b = dataset.batch(step: step, microBatchIndex: mb * options.gpuBatchSize + bi, seq: cfg.seq)
                        flatIn.append(contentsOf: b.inputs)
                        flatTgt.append(contentsOf: b.targets)
                    }
                    let l = try gpu.forwardBackwardAccumulate(inputs: flatIn, targets: flatTgt, accumulate: mb > 0)
                    stepLoss += l / Float(k)
                }
                gpuMs = Double(DispatchTime.now().uptimeNanoseconds - g0) / 1_000_000.0
                gpuSeqs = k * options.gpuBatchSize
                // GPU-resident fused AdamW (zero CPU readbacks, zero fp32->fp16 re-uploads!)
                opt.nextStep()
                try gpu.applyGPUAdamW(
                    gradScale: 1.0 / Float(k),
                    lr: options.learningRate,
                    step: opt.stepCount
                )

            case .hybrid:
                guard let gpu = gpuEngine, let ane = aneEngine else {
                    throw EngineError.invalidInput(detail: "Hybrid requires both GPU and ANE engines")
                }
                let kGPU = max(1, options.gpuMicroBatches)
                let kANE = max(1, options.aneMicroBatches)
                let totalSeqs = kGPU * options.gpuBatchSize + kANE
                gpuSeqs = kGPU * options.gpuBatchSize
                aneSeqs = kANE

                final class WorkerOut: @unchecked Sendable {
                    var loss: Float = 0
                    var grads: FullLMWeights?
                    var elapsedMs: Double = 0
                    var error: Error?
                }
                let gOut = WorkerOut()
                let aOut = WorkerOut()
                let wSnapshot = self.weights
                let ds = self.dataset
                let gpuBS = options.gpuBatchSize

                // Launch Metal GPU (zero-readback in-place accumulation!) and Neural Engine CONCURRENTLY!
                let grp = DispatchGroup()
                grp.enter()
                qGPU.async {
                    do {
                        let s0 = DispatchTime.now().uptimeNanoseconds
                        for mb in 0..<kGPU {
                            var flatIn: [Int] = []
                            var flatTgt: [Int] = []
                            flatIn.reserveCapacity(gpuBS * cfg.seq)
                            flatTgt.reserveCapacity(gpuBS * cfg.seq)
                            for bi in 0..<gpuBS {
                                let b = ds.batch(step: step, microBatchIndex: mb * gpuBS + bi, seq: cfg.seq)
                                flatIn.append(contentsOf: b.inputs)
                                flatTgt.append(contentsOf: b.targets)
                            }
                            let l = try gpu.forwardBackwardAccumulate(inputs: flatIn, targets: flatTgt, accumulate: mb > 0)
                            gOut.loss += l * Float(gpuBS)
                        }
                        gOut.elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - s0) / 1_000_000.0
                    } catch {
                        gOut.error = error
                    }
                    grp.leave()
                }
                grp.enter()
                qANE.async {
                    do {
                        var acc = FullLMWeights.zeros(numLayers: cfg.numLayers, shape: cfg.blockShape, vocabSize: cfg.vocabSize)
                        let s0 = DispatchTime.now().uptimeNanoseconds
                        for mb in 0..<kANE {
                            let b = ds.batch(step: step, microBatchIndex: kGPU * gpuBS + mb, seq: cfg.seq)
                            let (l, g) = try ane.forwardBackwardMicroBatch(inputs: b.inputs, targets: b.targets, weights: wSnapshot)
                            aOut.loss += l
                            acc.accumulate(g, scale: 1.0)
                        }
                        aOut.elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - s0) / 1_000_000.0
                        aOut.grads = acc
                    } catch {
                        aOut.error = error
                    }
                    grp.leave()
                }
                grp.wait()

                if let err = gOut.error { throw err }
                if let err = aOut.error { throw err }

                let invTotal = 1.0 / Float(totalSeqs)
                stepLoss = (gOut.loss + aOut.loss) * invTotal
                // Exact mathematical merge: gpu_acc holds (1/gpuBS)*sum_gpu; add (1/gpuBS)*sum_ane, then scale by gpuBS/totalSeqs!
                if let ag = aOut.grads {
                    gpu.addExternalGradients(ag, scale: 1.0 / Float(gpuBS))
                }
                opt.nextStep()
                try gpu.applyGPUAdamW(
                    gradScale: Float(gpuBS) * invTotal,
                    lr: options.learningRate,
                    step: opt.stepCount
                )
                try gpu.syncHybridStateToANE(ane, cpuWeights: &weights)
                gpuMs = gOut.elapsedMs
                aneMs = aOut.elapsedMs

            case .distill:
                guard let gpu = gpuEngine, let teacher = frozenANETeacher else {
                    throw EngineError.invalidInput(detail: "Distillation requires GPU student + fused ANE teacher")
                }
                let bs = options.gpuBatchSize
                let k = max(1, options.gpuMicroBatches)
                opt.nextStep()
                let adamStep = opt.stepCount
                let lrNow = options.learningRate
                var totalGPUMs = 0.0
                var totalANEMs = 0.0
                var totalANESeqs = 0

                // TRUE WHOLE-CHIP MICROBATCH-PIPELINED ONLINE DISTILLATION:
                // For every microbatch `mb = 0..<k`:
                //   Metal 4.1 FP8 GPU projects Teacher LM-Head + trains Student (fwd+bwd, and AdamW on mb==k-1)
                //   CONCURRENTLY while Apple M6 Neural Engine computes the NEXT microbatch's full frozen Teacher backbone!
                final class DistillBox: @unchecked Sendable {
                    var loss: Float = 0
                    var gpuMs: Double = 0
                    var aneMs: Double = 0
                    var nextTeacherHidden: [Float]?
                    var gpuErr: Error?
                    var aneErr: Error?
                }

                for mb in 0..<k {
                    guard let curTeacherHidden = prefetchedTeacherHidden else {
                        throw EngineError.invalidInput(detail: "Missing prefetched ANE teacher hidden states")
                    }
                    var flatIn: [Int] = []
                    var flatTgt: [Int] = []
                    flatIn.reserveCapacity(bs * cfg.seq)
                    flatTgt.reserveCapacity(bs * cfg.seq)
                    for bi in 0..<bs {
                        let b = dataset.batch(step: step, microBatchIndex: mb * bs + bi, seq: cfg.seq)
                        flatIn.append(contentsOf: b.inputs)
                        flatTgt.append(contentsOf: b.targets)
                    }

                    let isLastMicro = (mb + 1 == k)
                    let hasNext = !isLastMicro || (localIdx + 1 < options.steps)
                    let nextStepIdx = isLastMicro ? (step + 1) : step
                    let nextMicroIdx = isLastMicro ? 0 : (mb + 1)

                    let box = DistillBox()
                    let inCopy = flatIn, tgtCopy = flatTgt
                    let accNow = (mb > 0)
                    let doAdam = isLastMicro
                    let gradScaleNow = 1.0 / Float(k)

                    let grp = DispatchGroup()
                    grp.enter()
                    qGPU.async {
                        do {
                            let g0 = DispatchTime.now().uptimeNanoseconds
                            box.loss = try gpu.forwardBackwardAccumulate(
                                inputs: inCopy, targets: tgtCopy, accumulate: accNow,
                                teacherHidden: curTeacherHidden, distillAlpha: 0.5, temperature: 2.0
                            )
                            if doAdam {
                                try gpu.applyGPUAdamW(gradScale: gradScaleNow, lr: lrNow, step: adamStep)
                            }
                            box.gpuMs = Double(DispatchTime.now().uptimeNanoseconds - g0) / 1_000_000.0
                        } catch {
                            box.gpuErr = error
                        }
                        grp.leave()
                    }
                    if hasNext {
                        grp.enter()
                        qANE.async {
                            do {
                                let (nextHidden, aMs) = try runANETeacherMicroBatch(stepIdx: nextStepIdx, microIdx: nextMicroIdx, teacher: teacher)
                                box.nextTeacherHidden = nextHidden
                                box.aneMs = aMs
                            } catch {
                                box.aneErr = error
                            }
                            grp.leave()
                        }
                    }
                    grp.wait()
                    if let e = box.gpuErr { throw e }
                    if let e = box.aneErr { throw e }
                    prefetchedTeacherHidden = box.nextTeacherHidden
                    stepLoss += box.loss / Float(k)
                    totalGPUMs += box.gpuMs
                    totalANEMs += box.aneMs
                    if hasNext { totalANESeqs += bs }
                }
                gpuMs = totalGPUMs
                aneMs = totalANEMs
                gpuSeqs = k * bs
                aneSeqs = totalANESeqs

            case .qlora:
                break
            }

            // CPU AdamW path (for .ane and .distill modes; .gpu and .hybrid already ran GPU-resident AdamW above!)
            if let mg = mergedGrads {
                try applyAdamStep(grads: mg)
                gpuEngine?.syncWeights(weights)
                if options.mode == .ane {
                    try aneEngine?.syncWeights(weights)
                }
            }

            currentStep = step + 1
            if localIdx == 0 { firstLoss = stepLoss }
            lastLoss = stepLoss
            if stepLoss < bestLoss { bestLoss = stepLoss }

            // Periodic drift check (Rule 5)
            var driftCos: Double? = nil
            if let ane = aneEngine, options.mode != .distill,
               options.driftCheckEvery > 0, (localIdx + 1) % options.driftCheckEvery == 0
            {
                if options.mode == .hybrid {
                    gpuEngine?.exportMasterWeights(into: &weights)
                }
                driftCos = try ane.driftCheckLayer0(weights: weights, minCosine: 0.99)
            }

            // Periodic checkpoint
            var ckptOut: String? = nil
            if let ckptDir = options.checkpointDir,
               options.checkpointEvery > 0,
               ((localIdx + 1) % options.checkpointEvery == 0 || localIdx == options.steps - 1)
            {
                if options.mode == .gpu || options.mode == .hybrid || options.mode == .distill {
                    gpuEngine?.exportMasterWeights(into: &weights)
                }
                let url = URL(fileURLWithPath: ckptDir)
                try saveCheckpoint(to: url)
                ckptOut = url.path
            }

            let stepMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
            let stepTokens = Double(max(1, gpuSeqs + (options.mode == .distill ? 0 : aneSeqs)) * cfg.seq)
            let tokSec = stepTokens / (stepMs / 1000.0)
            stepTimes.append(stepMs)
            tokRates.append(tokSec)
            gpuTimes.append(gpuMs)
            aneTimes.append(aneMs)

            let entry = StepLogEntry(
                timestampUTC: ISO8601DateFormatter().string(from: Date()),
                step: currentStep,
                totalSteps: targetEndStep,
                mode: options.mode,
                loss: stepLoss,
                msPerStep: stepMs,
                tokensPerSec: tokSec,
                gpuMs: gpuMs,
                aneMs: aneMs,
                gpuMicroBatches: gpuSeqs,
                aneMicroBatches: aneSeqs,
                learningRate: options.learningRate,
                driftCosine: driftCos,
                checkpointPath: ckptOut
            )
            try logger?.append(entry)
            onStep?(entry)
        }

        if options.mode == .gpu || options.mode == .hybrid || options.mode == .distill {
            gpuEngine?.exportMasterWeights(into: &weights)
        }
        let totalMs = Double(DispatchTime.now().uptimeNanoseconds - runStart) / 1_000_000.0
        func med(_ a: [Double]) -> Double {
            let s = a.sorted()
            return s.isEmpty ? 0 : s[s.count / 2]
        }
        return TrainingSummary(
            mode: options.mode,
            modelName: cfg.name,
            stepsCompleted: executedSteps,
            initialLoss: firstLoss,
            finalLoss: lastLoss,
            bestLoss: bestLoss,
            valLossBefore: nil,
            valLossAfter: nil,
            medianMsPerStep: med(stepTimes),
            medianTokensPerSec: med(tokRates),
            medianGPUMs: med(gpuTimes),
            medianANEMs: med(aneTimes),
            totalElapsedMs: totalMs
        )
    }

    private func runQLoRA(
        isPaused: (() -> Bool)?,
        shouldStop: (() -> Bool)?,
        onStep: ((StepLogEntry) -> Void)?
    ) throws -> TrainingSummary {
        let cfg = options.config
        let tuner = try QLoRAFineTuner(
            config: cfg, baseWeights: weights,
            rank: options.loraRank, alpha: options.loraAlpha,
            learningRate: options.learningRate
        )
        let valBatch = dataset.batch(step: 0, microBatchIndex: 0, seq: cfg.seq, validation: true)
        let valBefore = try tuner.evaluateLoss(inputs: valBatch.inputs, targets: valBatch.targets)

        var stepTimes: [Double] = []
        var tokRates: [Double] = []
        var firstLoss: Float = 0
        var lastLoss: Float = 0
        let tStart = DispatchTime.now().uptimeNanoseconds

        var executed = 0
        for s in 0..<options.steps {
            while isPaused?() == true && shouldStop?() != true {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if shouldStop?() == true { break }
            executed += 1
            let t0 = DispatchTime.now().uptimeNanoseconds
            let b = dataset.batch(step: s, microBatchIndex: 0, seq: cfg.seq)
            let loss = try tuner.trainStep(inputs: b.inputs, targets: b.targets)
            let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
            let tokSec = Double(cfg.seq) / (dt / 1000.0)
            if s == 0 { firstLoss = loss }
            lastLoss = loss
            if loss < bestLoss { bestLoss = loss }
            stepTimes.append(dt)
            tokRates.append(tokSec)

            let entry = StepLogEntry(
                timestampUTC: ISO8601DateFormatter().string(from: Date()),
                step: s + 1,
                totalSteps: options.steps,
                mode: .qlora,
                loss: loss,
                msPerStep: dt,
                tokensPerSec: tokSec,
                gpuMs: 0,
                aneMs: dt,
                gpuMicroBatches: 0,
                aneMicroBatches: 1,
                learningRate: options.learningRate
            )
            try logger?.append(entry)
            onStep?(entry)
        }

        let valAfter = try tuner.evaluateLoss(inputs: valBatch.inputs, targets: valBatch.targets)
        if let ckptDir = options.checkpointDir {
            let dir = URL(fileURLWithPath: ckptDir)
            try tuner.exportAdapterSafetensors(to: dir.appendingPathComponent("lora_adapter.safetensors"))
            try tuner.exportMergedSafetensors(to: dir.appendingPathComponent("merged_model.safetensors"))
        }

        let totalMs = Double(DispatchTime.now().uptimeNanoseconds - tStart) / 1_000_000.0
        stepTimes.sort(); tokRates.sort()
        return TrainingSummary(
            mode: .qlora,
            modelName: cfg.name,
            stepsCompleted: executed,
            initialLoss: firstLoss,
            finalLoss: lastLoss,
            bestLoss: bestLoss,
            valLossBefore: valBefore,
            valLossAfter: valAfter,
            medianMsPerStep: stepTimes.isEmpty ? 0 : stepTimes[stepTimes.count / 2],
            medianTokensPerSec: tokRates.isEmpty ? 0 : tokRates[tokRates.count / 2],
            medianGPUMs: 0,
            medianANEMs: stepTimes.isEmpty ? 0 : stepTimes[stepTimes.count / 2],
            totalElapsedMs: totalMs
        )
    }

    private func applyAdamStep(grads: FullLMWeights) throws {
        opt.nextStep()
        try opt.update(param: &weights.embed, scaledGrad: grads.embed, state: &embedState, name: "embed")
        try opt.update(param: &weights.finalGamma, scaledGrad: grads.finalGamma, state: &finalGammaState, name: "finalGamma")
        try opt.update(param: &weights.lmHead, scaledGrad: grads.lmHead, state: &lmHeadState, name: "lmHead")
        for l in 0..<options.config.numLayers {
            try opt.update(param: &weights.layers[l].gammaAttn, scaledGrad: grads.layers[l].gammaAttn, state: &layerStates[l].ga, name: "L\(l).ga")
            try opt.update(param: &weights.layers[l].wq, scaledGrad: grads.layers[l].wq, state: &layerStates[l].wq, name: "L\(l).wq")
            try opt.update(param: &weights.layers[l].wk, scaledGrad: grads.layers[l].wk, state: &layerStates[l].wk, name: "L\(l).wk")
            try opt.update(param: &weights.layers[l].wv, scaledGrad: grads.layers[l].wv, state: &layerStates[l].wv, name: "L\(l).wv")
            try opt.update(param: &weights.layers[l].wo, scaledGrad: grads.layers[l].wo, state: &layerStates[l].wo, name: "L\(l).wo")
            try opt.update(param: &weights.layers[l].gammaFFN, scaledGrad: grads.layers[l].gammaFFN, state: &layerStates[l].gf, name: "L\(l).gf")
            try opt.update(param: &weights.layers[l].w1, scaledGrad: grads.layers[l].w1, state: &layerStates[l].w1, name: "L\(l).w1")
            try opt.update(param: &weights.layers[l].w3, scaledGrad: grads.layers[l].w3, state: &layerStates[l].w3, name: "L\(l).w3")
            try opt.update(param: &weights.layers[l].w2, scaledGrad: grads.layers[l].w2, state: &layerStates[l].w2, name: "L\(l).w2")
        }
    }

    // MARK: - Checkpoint Save & Resume (Safetensors + JSON state)

    public func saveCheckpoint(to dir: URL) throws {
        let cfg = options.config
        let d = cfg.dim, h = cfg.hidden, v = cfg.vocabSize
        var tensors: [SafetensorsTensor] = [
            .fromFloat32(name: "embed", shape: [v, d], values: weights.embed),
            .fromFloat32(name: "final_gamma", shape: [d], values: weights.finalGamma),
            .fromFloat32(name: "lm_head", shape: [v, d], values: weights.lmHead),
        ]
        for l in 0..<cfg.numLayers {
            let bw = weights.layers[l]
            tensors.append(.fromFloat32(name: "L\(l).gamma_attn", shape: [d], values: bw.gammaAttn))
            tensors.append(.fromFloat32(name: "L\(l).wq", shape: [d, d], values: bw.wq))
            tensors.append(.fromFloat32(name: "L\(l).wk", shape: [d, d], values: bw.wk))
            tensors.append(.fromFloat32(name: "L\(l).wv", shape: [d, d], values: bw.wv))
            tensors.append(.fromFloat32(name: "L\(l).wo", shape: [d, d], values: bw.wo))
            tensors.append(.fromFloat32(name: "L\(l).gamma_ffn", shape: [d], values: bw.gammaFFN))
            tensors.append(.fromFloat32(name: "L\(l).w1", shape: [h, d], values: bw.w1))
            tensors.append(.fromFloat32(name: "L\(l).w3", shape: [h, d], values: bw.w3))
            tensors.append(.fromFloat32(name: "L\(l).w2", shape: [d, h], values: bw.w2))
        }
        try SafetensorsIO.write(tensors: tensors, metadata: ["step": "\(currentStep)"], to: dir.appendingPathComponent("weights.safetensors"))
        let st = CheckpointState(
            step: currentStep, mode: options.mode, config: cfg,
            lastLoss: bestLoss, bestLoss: bestLoss, learningRate: options.learningRate
        )
        let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(st).write(to: dir.appendingPathComponent("state.json"), options: .atomic)
    }

    public func loadCheckpoint(from dir: URL) throws {
        let stateData = try Data(contentsOf: dir.appendingPathComponent("state.json"))
        let st = try JSONDecoder().decode(CheckpointState.self, from: stateData)
        let (tensors, _) = try SafetensorsIO.read(from: dir.appendingPathComponent("weights.safetensors"))

        func need(_ name: String) throws -> [Float] {
            guard let t = tensors[name] else { throw SafetensorsError.tensorNotFound(name) }
            return try t.asFloat32()
        }
        var layers: [BlockWeightsFP32] = []
        for l in 0..<options.config.numLayers {
            layers.append(BlockWeightsFP32(
                gammaAttn: try need("L\(l).gamma_attn"),
                wq: try need("L\(l).wq"), wk: try need("L\(l).wk"),
                wv: try need("L\(l).wv"), wo: try need("L\(l).wo"),
                gammaFFN: try need("L\(l).gamma_ffn"),
                w1: try need("L\(l).w1"), w3: try need("L\(l).w3"), w2: try need("L\(l).w2")
            ))
        }
        self.weights = FullLMWeights(
            embed: try need("embed"), layers: layers,
            finalGamma: try need("final_gamma"), lmHead: try need("lm_head")
        )
        self.currentStep = st.step
        self.bestLoss = st.bestLoss
        self.opt.stepCount = st.step
    }

    /// Greedy / temperature sampling from current weights (works for byte-level or token models).
    public func sampleTokens(prompt: [Int], maxNewTokens: Int) throws -> [Int] {
        let cfg = options.config
        var ctx = prompt
        if ctx.isEmpty { ctx = [0] }
        let gpu = try MetalGPUTransformer(config: cfg, batchSize: 1)
        gpu.syncWeights(weights)
        for _ in 0..<maxNewTokens {
            let slice = Array(ctx.suffix(cfg.seq))
            var padded = [Int](repeating: 0, count: cfg.seq)
            for i in 0..<slice.count { padded[i] = slice[i] }
            let logits = try gpu.forwardLogits(inputs: padded)
            let pos = slice.count - 1
            let base = pos * cfg.vocabSize
            var bestTok = 0
            var bestVal: Float = -.greatestFiniteMagnitude
            for v in 0..<cfg.vocabSize {
                let lv = logits[base + v]
                if lv > bestVal { bestVal = lv; bestTok = v }
            }
            ctx.append(bestTok)
        }
        return ctx
    }
}
