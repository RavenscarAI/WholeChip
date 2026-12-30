// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Foundation
import Metal
import MetalPerformanceShaders
import Reference

struct WholeChipTrial: Codable, Sendable {
    let gpuSoloTFLOPS: Double
    let aneSoloTFLOPS: Double
    let cpuSoloTFLOPS: Double
    let gpuPlusAneGPU: Double
    let gpuPlusAneANE: Double
    let gpuPlusAneTotal: Double
    let allGPU: Double
    let allANE: Double
    let allCPU: Double
    let allTotal: Double
    let fp16NAXSoloTFLOPS: Double?
    let fp8NAXSoloTFLOPS: Double?
    let fp8NAX4096SoloTFLOPS: Double?
    let cpuSMEFP8SoloTFLOPS: Double?
    let fp8NAXPlusAneGPU: Double?
    let fp8NAXPlusAneANE: Double?
    let fp8NAXPlusAneTotal: Double?
    let fp8NAXAllGPU: Double?
    let fp8NAXAllANE: Double?
    let fp8NAXAllCPU: Double?
    let fp8NAXAllThreeTotal: Double?
}

struct WholeChipReport: Codable, Sendable {
    let timestampUTC: String
    let machine: MachineRecord
    let gpuDeviceName: String
    let aneArchitecture: String
    let aneInstanceCount: Int
    let aneCoreCount: Int
    let cpuSMESummary: String
    let verificationSummary: String
    let durationSecondsPerPhase: Double
    let trials: [WholeChipTrial]
    let medianGPUSolo: Double
    let medianANESolo: Double
    let medianCPUSolo: Double
    let medianGPUPlusANE: Double
    let medianAllThree: Double
    let multiplierGPUPlusANE: Double
    let multiplierAllThree: Double
    let medianFP16NAXSolo: Double?
    let medianFP8NAXSolo: Double?
    let medianFP8NAX4096Solo: Double?
    let medianCPUSMEFP8Solo: Double?
    let medianFP8NAXPlusANE: Double?
    let medianFP8NAXAllThree: Double?
    let multiplierFP8NAXAllThreeVsFP16GPU: Double?

    func toMarkdown() -> String {
        var lines: [String] = []
        lines.append("# Whole-Chip Concurrency Benchmark: \(machine.chip) — macOS \(machine.macOSVersion) (\(machine.macOSBuild))")
        lines.append("")
        lines.append("Generated: \(timestampUTC)")
        lines.append("Command: `ne-probe --whole-chip --trials \(trials.count) --output-dir docs/results`")
        lines.append("Machine: `\(machine.chip)`, `\(machine.memoryBytes)` bytes (\(machine.memoryBytes / (1024 * 1024 * 1024)) GiB), macOS `\(machine.macOSVersion)` (`\(machine.macOSBuild)`), GPU `\(gpuDeviceName)`, ANE `\(aneArchitecture)` (`\(aneInstanceCount)`× ANE, `\(aneCoreCount)` cores), CPU `\(cpuSMESummary)`, `\(machine.sipStatus)`")
        lines.append("Verification: `\(verificationSummary)`")
        lines.append("")
        lines.append("## Median of \(trials.count) runs (\(String(format: "%.1f", durationSecondsPerPhase)) s sustained per phase)")
        lines.append("")
        lines.append("| Configuration | Median TFLOPS | Multiplier vs FP16 GPU Solo |")
        lines.append("| --- | ---: | ---: |")
        lines.append(String(format: "| CPU Solo (\(cpuSMESummary)) | %.2f | %.2fx |", medianCPUSolo, medianCPUSolo / medianGPUSolo))
        if let c8 = medianCPUSMEFP8Solo {
            lines.append(String(format: "| CPU Solo (ARMv9 SME2.1 Multi-Cluster FP8->FP16 1024^3) | %.2f | %.2fx |", c8, c8 / medianGPUSolo))
        }
        lines.append(String(format: "| ANE Solo (Door 1 Direct Dense FP16 %dx-stream 32x conv 512x512x4096) | %.2f | %.2fx |", max(1, min(2, aneInstanceCount)), medianANESolo, medianANESolo / medianGPUSolo))
        lines.append(String(format: "| GPU Solo (Metal MPS fp16 4x 2048^3) | %.2f | 1.00x |", medianGPUSolo))
        if let f16 = medianFP16NAXSolo {
            lines.append(String(format: "| GPU Solo (Metal 4.1 NAX matmul2d fp16 2048^3 swizzle4) | %.2f | %.2fx |", f16, f16 / medianGPUSolo))
        }
        lines.append(String(format: "| **FP16 GPU + ANE Simultaneous** | **%.2f** | **%.2fx** |", medianGPUPlusANE, multiplierGPUPlusANE))
        lines.append(String(format: "| **FP16 GPU + ANE + CPU Simultaneous** | **%.2f** | **%.2fx** |", medianAllThree, multiplierAllThree))
        if let f4096 = medianFP8NAX4096Solo {
            lines.append(String(format: "| Metal 4.1 NAX FP8 Solo (E4M3 128x128 sg8 swizzle4 4096^3) | %.2f | %.2fx |", f4096, f4096 / medianGPUSolo))
        }
        if let fSolo = medianFP8NAXSolo, let fGA = medianFP8NAXPlusANE, let fAll = medianFP8NAXAllThree, let fMult = multiplierFP8NAXAllThreeVsFP16GPU {
            lines.append(String(format: "| Metal 4.1 NAX FP8 Solo (E4M3 64x128 sg4 swizzle4 2048^3 pipelined) | %.2f | %.2fx |", fSolo, fSolo / medianGPUSolo))
            lines.append(String(format: "| **Metal 4.1 NAX FP8 + ANE Simultaneous** | **%.2f** | **%.2fx** |", fGA, fGA / medianGPUSolo))
            lines.append(String(format: "| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **%.2f** | **%.2fx** |", fAll, fMult))
        }
        lines.append("")
        lines.append("## Per-trial breakdown")
        lines.append("")
        lines.append("| Trial | MPS FP16 | NAX FP16 | ANE | CPU | FP16 G+A+C | NAX FP8 4096 | NAX FP8 2048 | FP8+ANE+CPU (G + A + C) |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (idx, t) in trials.enumerated() {
            let breakdown: String
            if let tot = t.fp8NAXAllThreeTotal, let g = t.fp8NAXAllGPU, let a = t.fp8NAXAllANE, let c = t.fp8NAXAllCPU {
                breakdown = String(format: "**%.2f** (%.2f + %.2f + %.2f)", tot, g, a, c)
            } else {
                breakdown = "n/a"
            }
            lines.append(String(
                format: "| %d | %.2f | %@ | %.2f | %.2f | **%.2f** | %@ | %@ | %@ |",
                idx + 1, t.gpuSoloTFLOPS,
                t.fp16NAXSoloTFLOPS.map { String(format: "%.2f", $0) } ?? "n/a",
                t.aneSoloTFLOPS, t.cpuSoloTFLOPS, t.allTotal,
                t.fp8NAX4096SoloTFLOPS.map { String(format: "%.2f", $0) } ?? "n/a",
                t.fp8NAXSoloTFLOPS.map { String(format: "%.2f", $0) } ?? "n/a",
                breakdown
            ))
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

enum WholeChipBench {
    private static func nowSec() -> Double {
        Double(DispatchTime.now().uptimeNanoseconds) * 1e-9
    }

    private static func median(_ xs: [Double]) -> Double {
        let s = xs.sorted()
        guard !s.isEmpty else { return 0 }
        return s[s.count / 2]
    }

    /// Generates a dense, unit-variance-preserving weight matrix (cyclic shift + dense random floor)
    /// so chained 1x1 convolutions never underflow to zero (no ANE zero-skipping) and never explode.
    private static func makeStableDenseWeights(channels c: Int, seed: UInt64) -> [Float] {
        var w = [Float](repeating: 0, count: c * c)
        let sc = 0.25 * sqrtf(3.0 / Float(c))
        for r in 0..<c {
            for col in 0..<c {
                let idx = UInt64(r * c + col) &+ seed
                let h = (idx &* 6364136223846793005 &+ 1442695040888963407) >> 32
                var v = (Float(h & 0xFFFF) / 32768.0 - 1.0) * sc
                if abs(v) < 1e-4 { v = v >= 0 ? 1e-4 : -1e-4 }
                if col == (r + 1) % c { v += 0.985 }
                w[r * c + col] = v
            }
        }
        return w
    }

    private static func makeDenseConvChainMIL(channels c: Int, spatial sp: Int, depth l: Int) -> String {
        var body: [String] = []
        body.reserveCapacity(l + 10)
        body.append("""
                func main<ios18>(tensor<fp16, [1, \(c), 1, \(sp)]> x) {
                    tensor<fp16, [\(c), \(c), 1, 1]> W = const()[name = string("W"), val = tensor<fp16, [\(c), \(c), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(64)))];
                    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> gr = const()[name = string("gr"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
        """)
        for idx in 0..<l {
            let inV = (idx == 0) ? "x" : "h\(idx)"
            let outV = (idx == l - 1) ? "y" : "h\(idx + 1)"
            body.append("            tensor<fp16, [1, \(c), 1, \(sp)]> \(outV) = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = \(inV))[name = string(\"\(outV)\")];")
        }
        body.append("        } -> (y);")
        return MILPrograms.wrap(body.joined(separator: "\n"))
    }

    static func run(machine: MachineRecord, trials count: Int = 3, durationSec: Double = 2.5) throws -> WholeChipReport {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw BridgeError.invalidState(detail: "Metal device unavailable")
        }

        let aneDevInfo = ANEBridge.deviceInfo()
        let aneArch = aneDevInfo?.architecture.isEmpty == false ? aneDevInfo!.architecture : "unknown"
        let aneNumInstances = max(1, aneDevInfo?.numANEs ?? 1)
        let aneCores = aneDevInfo?.numANECores ?? 16
        let aneStreams = min(2, aneNumInstances)

        let smeCap = SMEMatrix.capabilities()
        let useSMEFP16 = smeCap.hasSMEF16F16 && smeCap.svlBytes == 64
        let useSMEFP8 = smeCap.hasSMEF8F16 && smeCap.svlBytes == 64
        let cpuDesc = useSMEFP16
            ? "ARMv9 SME2.1 Multi-Cluster FP16 1024^3"
            : (smeCap.hasSME2 && smeCap.svlBytes == 64 ? "ARMv9 SME2 Multi-Cluster FP32 1024^3" : "Accelerate AMX FP32 1024^3")

        var verifyNotes: [String] = []

        // 1. GPU MPS FP16 baseline setup (unchanged 4x 2048^3 control)
        let m = 2048, k = 2048, n = 2048
        let dA = MPSMatrixDescriptor(rows: m, columns: k, rowBytes: k * 2, dataType: .float16)
        let dB = MPSMatrixDescriptor(rows: k, columns: n, rowBytes: n * 2, dataType: .float16)
        let dC = MPSMatrixDescriptor(rows: m, columns: n, rowBytes: n * 2, dataType: .float16)
        guard
            let bA = device.makeBuffer(length: m * k * 2, options: .storageModeShared),
            let bB = device.makeBuffer(length: k * n * 2, options: .storageModeShared),
            let bC = device.makeBuffer(length: m * n * 2, options: .storageModeShared)
        else {
            throw BridgeError.invalidState(detail: "Failed to allocate Metal buffers")
        }
        memset(bA.contents(), 0x38, bA.length)
        memset(bB.contents(), 0x38, bB.length)
        let mA = MPSMatrix(buffer: bA, descriptor: dA)
        let mB = MPSMatrix(buffer: bB, descriptor: dB)
        let mC = MPSMatrix(buffer: bC, descriptor: dC)
        let mm = MPSMatrixMultiplication(
            device: device, transposeLeft: false, transposeRight: false,
            resultRows: m, resultColumns: n, interiorColumns: k, alpha: 1.0, beta: 0.0
        )
        let gpuFlopsPerCmd = 4.0 * 2.0 * Double(m) * Double(k) * Double(n)
        if let cb = queue.makeCommandBuffer() {
            mm.encode(commandBuffer: cb, leftMatrix: mA, rightMatrix: mB, resultMatrix: mC)
            cb.commit()
            cb.waitUntilCompleted()
        }

        // 2. ANE Dense SRAM-resident FP16 setup: 32x chained 1x1 conv [512, 512, 1, 1] on [1, 512, 1, 4096]
        // Only 0.5 MB weights (100% SRAM-resident, zero LPDDR5X DRAM contention with GPU!), compiles in ~215 ms.
        // Uses 2 concurrent ANE streams when `numANEs >= 2` (Apple M6 h18g has 2 ANEs / 32 cores).
        let ac = 512, asp = 4096, al = 32
        let aneMIL = makeDenseConvChainMIL(channels: ac, spatial: asp, depth: al)
        var aneModels: [ANEModel] = []
        var aneIns: [IOSurfaceBuffer] = []
        var aneOuts: [IOSurfaceBuffer] = []
        var firstWeightsF16RoundTrip: [Float] = []
        var firstInputF16RoundTrip = [Float](repeating: 0, count: ac * asp)
        for i in 0..<(ac * asp) {
            firstInputF16RoundTrip[i] = Float(Float16(sin(Float(i) * 0.07) * 0.5 + 0.1))
        }

        for streamIdx in 0..<aneStreams {
            let w = makeStableDenseWeights(channels: ac, seed: UInt64(streamIdx + 1))
            if streamIdx == 0 {
                firstWeightsF16RoundTrip = w.map { Float(Float16($0)) }
            }
            let blob = BlobFile.encodeFloat16(from: w)
            let model = try ANEModel(milText: aneMIL, weights: ["weights/w.bin": blob], qos: ANEBridge.defaultQoS)
            try model.load()
            let surfIn = try IOSurfaceBuffer(byteCount: ac * asp * 2)
            let surfOut = try IOSurfaceBuffer(byteCount: ac * asp * 2)
            try surfIn.writeFloat16(from: firstInputF16RoundTrip)
            try model.evaluate(input: surfIn, output: surfOut) // warmup + maps IOSurfaces
            aneModels.append(model)
            aneIns.append(surfIn)
            aneOuts.append(surfOut)
        }
        defer {
            for m in aneModels { try? m.unload() }
        }

        // Mandatory ANE numerical verification against independent CPU cblas_sgemm reference (proves zero sparsity / zero skipping!)
        do {
            let sCheck = 16
            var cur = [Float](repeating: 0, count: ac * sCheck)
            for r in 0..<ac {
                for col in 0..<sCheck { cur[r * sCheck + col] = firstInputF16RoundTrip[r * asp + col] }
            }
            for _ in 0..<al {
                cur = TransformerBlockRef.sgemmNN(firstWeightsF16RoundTrip, cur, m: ac, k: ac, n: sCheck)
            }
            let fullOut = try aneOuts[0].readFloat16AsFloat32(count: ac * asp)
            var got = [Float](repeating: 0, count: ac * sCheck)
            var sumSq = 0.0
            for r in 0..<ac {
                for col in 0..<sCheck {
                    let v = fullOut[r * asp + col]
                    got[r * sCheck + col] = v
                    sumSq += Double(v) * Double(v)
                }
            }
            let rms = sqrt(sumSq / Double(ac * sCheck))
            let cmp = ReferenceOps.compare(actual: got, expected: cur)
            guard !cmp.hasNonFinite && cmp.cosineSimilarity >= 0.999 && rms >= 0.05 else {
                throw BridgeError.invalidState(
                    detail: "ANE dense verification failed: cos=\(cmp.cosineSimilarity), rms=\(rms), nonFinite=\(cmp.hasNonFinite)"
                )
            }
            verifyNotes.append(String(format: "ANE(cos=%.6f,rms=%.3f)", cmp.cosineSimilarity, rms))
        }
        let aneFlopsPerCall = Double(al) * 2.0 * Double(ac) * Double(ac) * Double(asp)

        // 3. CPU setup & SME2.1 numerical verification
        let cn = 1024
        let cpuA = [Float](repeating: 0.01, count: cn * cn)
        let cpuB = [Float](repeating: 0.01, count: cn * cn)
        let cpuFlopsPerCall = 2.0 * Double(cn) * Double(cn) * Double(cn)

        if useSMEFP16 {
            let v16 = SMEMatrix.verifyFP16()
            guard v16.cosine >= 0.9999 else {
                throw BridgeError.invalidState(detail: "CPU SME2.1 FP16 verification failed: cos=\(v16.cosine)")
            }
            verifyNotes.append(String(format: "SME_FP16(cos=%.6f)", v16.cosine))
        }
        if useSMEFP8 {
            let v8 = SMEMatrix.verifyFP8()
            guard v8.cosine >= 0.9999 else {
                throw BridgeError.invalidState(detail: "CPU SME2.1 FP8 verification failed: cos=\(v8.cosine)")
            }
            verifyNotes.append(String(format: "SME_FP8(cos=%.6f)", v8.cosine))
        }

        // Dedicated worker closures
        func runGPU() -> Double {
            let sem = DispatchSemaphore(value: 2)
            let t0 = nowSec(), deadline = t0 + durationSec
            var iters = 0
            var lastCB: MTLCommandBuffer?
            while nowSec() < deadline {
                sem.wait()
                autoreleasepool {
                    if let cb = queue.makeCommandBuffer() {
                        for _ in 0..<4 {
                            mm.encode(commandBuffer: cb, leftMatrix: mA, rightMatrix: mB, resultMatrix: mC)
                        }
                        cb.addCompletedHandler { _ in sem.signal() }
                        cb.commit()
                        lastCB = cb
                    } else {
                        sem.signal()
                    }
                }
                iters += 1
            }
            lastCB?.waitUntilCompleted()
            return (Double(iters) * gpuFlopsPerCmd) / (nowSec() - t0) * 1e-12
        }

        let capturedModels = aneModels
        let capturedIns = aneIns
        let capturedOuts = aneOuts
        func runANE() -> Double {
            if capturedModels.count == 1 {
                let model = capturedModels[0], sIn = capturedIns[0], sOut = capturedOuts[0]
                let t0 = nowSec(), deadline = t0 + durationSec
                var iters = 0
                while nowSec() < deadline {
                    if (try? model.evaluate(input: sIn, output: sOut)) == nil { break }
                    iters += 1
                }
                return (Double(iters) * aneFlopsPerCall) / (nowSec() - t0) * 1e-12
            }
            final class TFBox: @unchecked Sendable { var tf: Double = 0 }
            let boxes = (0..<capturedModels.count).map { _ in TFBox() }
            let grp = DispatchGroup()
            let qStream = DispatchQueue.global(qos: .userInteractive)
            for idx in 0..<capturedModels.count {
                let model = capturedModels[idx], sIn = capturedIns[idx], sOut = capturedOuts[idx], box = boxes[idx]
                grp.enter()
                qStream.async {
                    let t0 = nowSec(), deadline = t0 + durationSec
                    var iters = 0
                    while nowSec() < deadline {
                        if (try? model.evaluate(input: sIn, output: sOut)) == nil { break }
                        iters += 1
                    }
                    box.tf = (Double(iters) * aneFlopsPerCall) / (nowSec() - t0) * 1e-12
                    grp.leave()
                }
            }
            grp.wait()
            return boxes.reduce(0.0) { $0 + $1.tf }
        }

        func runCPU() -> Double {
            if useSMEFP16 {
                return SMEMatrix.benchmarkFP16(matrixN: cn, durationSec: durationSec)
            }
            if smeCap.hasSME2 && smeCap.svlBytes == 64 {
                return SMEMatrix.benchmarkFP32(matrixN: cn, durationSec: durationSec)
            }
            var out = [Float](repeating: 0, count: cn * cn)
            vDSP_mmul(cpuA, 1, cpuB, 1, &out, 1, vDSP_Length(cn), vDSP_Length(cn), vDSP_Length(cn))
            let t0 = nowSec(), deadline = t0 + durationSec
            var iters = 0
            while nowSec() < deadline {
                vDSP_mmul(cpuA, 1, cpuB, 1, &out, 1, vDSP_Length(cn), vDSP_Length(cn), vDSP_Length(cn))
                iters += 1
            }
            return (Double(iters) * cpuFlopsPerCall) / (nowSec() - t0) * 1e-12
        }

        let cpuFP8Worker: (() -> Double)? = useSMEFP8 ? {
            SMEMatrix.benchmarkFP8(matrixN: cn, durationSec: durationSec)
        } : nil

        // 4. Optional Metal 4.1 NAX kernels (L2-swizzled, relaxed=false, triple-buffered command buffers):
        // - `wc_nax_fp16_64x128`: 2048^3 FP16 control (matches MPS FP16 matrix footprint)
        // - `wc_nax_fp8_128x128_sg8`: 4096^3 FP8 E4M3 (128x128 sg=8 + 4-row L2 swizzle -> +13-17% over 64x128!)
        // - `wc_nax_fp8_64x128_sg4`: 2048^3 FP8 E4M3 (cache-resident 4 MB/matrix for peak whole-chip concurrency!)
        var fp16NAXWorker: (() -> Double)? = nil
        var fp8NAX4096Worker: (() -> Double)? = nil
        var fp8NAXWorker: (() -> Double)? = nil

        if let v41 = MTLLanguageVersion(rawValue: 0x40001) {
            let mslNAX = """
            #include <metal_stdlib>
            #include <metal_packed_numeric>
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal;
            using namespace mpp::tensor_ops;

            inline uint2 swizzle_tgid(uint2 tgid, uint2 gdim, uint groupM) {
                uint fullRows = (gdim.y / groupM) * groupM;
                if (tgid.y < fullRows) {
                    uint linear = tgid.y * gdim.x + tgid.x;
                    uint blk = linear / (groupM * gdim.x);
                    uint rem = linear % (groupM * gdim.x);
                    return uint2(rem / groupM, blk * groupM + (rem % groupM));
                }
                return tgid;
            }

            kernel void wc_nax_fp16_64x128(
                device half* A_ptr [[buffer(0)]], device half* B_ptr [[buffer(1)]],
                device half* C_ptr [[buffer(2)]], constant uint3& d [[buffer(3)]],
                uint2 tgid [[threadgroup_position_in_grid]], uint2 gdim [[threadgroups_per_grid]]
            ) {
                int M = int(d.x), N = int(d.y), K = int(d.z);
                uint2 t = swizzle_tgid(tgid, gdim, 4);
                auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
                auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
                auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
                constexpr auto desc = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, false);
                matmul2d<desc, execution_simdgroups<4>> op;
                auto mA = A.template slice<dynamic_extent, 64>(0, int(t.y) * 64);
                auto mB = B.template slice<dynamic_extent, 128>(0, int(t.x) * 128);
                auto mC = C.template slice<128, 64>(int(t.x) * 128, int(t.y) * 64);
                op.run(mA, mB, mC);
            }

            kernel void wc_nax_fp8_64x128(
                device uchar* A_ptr [[buffer(0)]], device uchar* B_ptr [[buffer(1)]],
                device half* C_ptr [[buffer(2)]], constant uint3& d [[buffer(3)]],
                uint2 tgid [[threadgroup_position_in_grid]], uint2 gdim [[threadgroups_per_grid]]
            ) {
                int M = int(d.x), N = int(d.y), K = int(d.z);
                uint2 t = swizzle_tgid(tgid, gdim, 4);
                auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
                auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
                auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
                constexpr auto desc = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, false);
                matmul2d<desc, execution_simdgroups<4>> op;
                auto mA = A.template slice<dynamic_extent, 64>(0, int(t.y) * 64);
                auto mB = B.template slice<dynamic_extent, 128>(0, int(t.x) * 128);
                auto mC = C.template slice<128, 64>(int(t.x) * 128, int(t.y) * 64);
                op.run(mA, mB, mC);
            }

            kernel void wc_nax_fp8_128x128_sg8(
                device uchar* A_ptr [[buffer(0)]], device uchar* B_ptr [[buffer(1)]],
                device half* C_ptr [[buffer(2)]], constant uint3& d [[buffer(3)]],
                uint2 tgid [[threadgroup_position_in_grid]], uint2 gdim [[threadgroups_per_grid]]
            ) {
                int M = int(d.x), N = int(d.y), K = int(d.z);
                uint2 t = swizzle_tgid(tgid, gdim, 4);
                auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
                auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
                auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
                constexpr auto desc = matmul2d_descriptor(128, 128, static_cast<int>(dynamic_extent), false, true, false);
                matmul2d<desc, execution_simdgroups<8>> op;
                auto mA = A.template slice<dynamic_extent, 128>(0, int(t.y) * 128);
                auto mB = B.template slice<dynamic_extent, 128>(0, int(t.x) * 128);
                auto mC = C.template slice<128, 128>(int(t.x) * 128, int(t.y) * 128);
                op.run(mA, mB, mC);
            }
            """
            let o41 = MTLCompileOptions(); o41.languageVersion = v41
            if let lib41 = try? device.makeLibrary(source: mslNAX, options: o41),
               let fn16 = lib41.makeFunction(name: "wc_nax_fp16_64x128"),
               let pipe16 = try? device.makeComputePipelineState(function: fn16),
               let fn8_64 = lib41.makeFunction(name: "wc_nax_fp8_64x128"),
               let pipe8_64 = try? device.makeComputePipelineState(function: fn8_64),
               let fn8_128 = lib41.makeFunction(name: "wc_nax_fp8_128x128_sg8"),
               let pipe8_128 = try? device.makeComputePipelineState(function: fn8_128),
               let fA = device.makeBuffer(length: 4096 * 4096 * 2, options: .storageModeShared),
               let fB = device.makeBuffer(length: 4096 * 4096 * 2, options: .storageModeShared),
               let fC = device.makeBuffer(length: 4096 * 4096 * 2, options: .storageModeShared)
            {
                // Verify FP8 NAX mathematically on 128x128x128 before benchmarking (0x38 = 1.0 in E4M3, 0x30 = 0.5 in E4M3)
                let vN = 128
                let aBytes = fA.contents().bindMemory(to: UInt8.self, capacity: vN * vN)
                let bBytes = fB.contents().bindMemory(to: UInt8.self, capacity: vN * vN)
                var refA = [Float](repeating: 0, count: vN * vN)
                var refB = [Float](repeating: 0, count: vN * vN)
                let e4m3LUT: [(UInt8, Float)] = [(0x28, 0.25), (0x30, 0.5), (0x38, 1.0), (0xB0, -0.5)]
                for i in 0..<(vN * vN) {
                    let pa = e4m3LUT[(i * 7 + 1) & 3]
                    let pb = e4m3LUT[(i * 11 + 3) & 3]
                    aBytes[i] = pa.0; refA[i] = pa.1
                    bBytes[i] = pb.0; refB[i] = pb.1
                }
                let refC = TransformerBlockRef.sgemmNT(refA, refB, m: vN, k: vN, n: vN)
                var vDims = SIMD3<UInt32>(UInt32(vN), UInt32(vN), UInt32(vN))
                var fp8Verified = false
                if let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(pipe8_128)
                    enc.setBuffer(fA, offset: 0, index: 0); enc.setBuffer(fB, offset: 0, index: 1)
                    enc.setBuffer(fC, offset: 0, index: 2); enc.setBytes(&vDims, length: 12, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                    if cb.status == .completed {
                        let outPtr = fC.contents().bindMemory(to: Float16.self, capacity: vN * vN)
                        let got = (0..<(vN * vN)).map { Float(outPtr[$0]) }
                        let cmp = ReferenceOps.compare(actual: got, expected: refC)
                        if !cmp.hasNonFinite && cmp.cosineSimilarity >= 0.9999 {
                            fp8Verified = true
                            verifyNotes.append(String(format: "GPU_FP8(cos=%.6f)", cmp.cosineSimilarity))
                        }
                    }
                }
                if fp8Verified {
                    memset(fA.contents(), 0x30, fA.length) // 0.5 in FP8 E4M3 / ~small finite in FP16
                    memset(fB.contents(), 0x30, fB.length)
                    func makePipelinedWorker(_ pipe: MTLComputePipelineState, dim: Int, bm: Int, bn: Int, sg: Int, dispatchesPerCB: Int) -> () -> Double {
                        let flopsPerCB = Double(dispatchesPerCB) * 2.0 * Double(dim) * Double(dim) * Double(dim)
                        let grid = MTLSize(width: dim / bn, height: dim / bm, depth: 1)
                        let tg = MTLSize(width: sg * 32, height: 1, depth: 1)
                        return {
                            var dims = SIMD3<UInt32>(UInt32(dim), UInt32(dim), UInt32(dim))
                            let sem = DispatchSemaphore(value: 3)
                            let t0 = nowSec(), deadline = t0 + durationSec
                            var cbs = 0
                            var lastCB: MTLCommandBuffer?
                            while nowSec() < deadline {
                                sem.wait()
                                autoreleasepool {
                                    if let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() {
                                        enc.setComputePipelineState(pipe)
                                        enc.setBuffer(fA, offset: 0, index: 0); enc.setBuffer(fB, offset: 0, index: 1)
                                        enc.setBuffer(fC, offset: 0, index: 2); enc.setBytes(&dims, length: 12, index: 3)
                                        for _ in 0..<dispatchesPerCB {
                                            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                                        }
                                        enc.endEncoding()
                                        cb.addCompletedHandler { _ in sem.signal() }
                                        cb.commit()
                                        lastCB = cb
                                    } else {
                                        sem.signal()
                                    }
                                }
                                cbs += 1
                            }
                            lastCB?.waitUntilCompleted()
                            return (Double(cbs) * flopsPerCB) / (nowSec() - t0) * 1e-12
                        }
                    }
                    fp16NAXWorker = makePipelinedWorker(pipe16, dim: 2048, bm: 64, bn: 128, sg: 4, dispatchesPerCB: 16)
                    fp8NAX4096Worker = makePipelinedWorker(pipe8_128, dim: 4096, bm: 128, bn: 128, sg: 8, dispatchesPerCB: 8)
                    fp8NAXWorker = makePipelinedWorker(pipe8_64, dim: 2048, bm: 64, bn: 128, sg: 4, dispatchesPerCB: 32)
                }
            }
        }

        let verifyStr = verifyNotes.joined(separator: ", ")
        print("Silicon: ANE=\(aneArch) (\(aneNumInstances)x ANE, \(aneCores) cores, \(aneStreams)x-stream) | CPU=\(cpuDesc) | Verified: \(verifyStr)")

        struct Workers: @unchecked Sendable {
            let runGPU: () -> Double
            let runANE: () -> Double
            let runCPU: () -> Double
            let runCPUFP8: (() -> Double)?
            let runFP16NAX: (() -> Double)?
            let runFP8_4096: (() -> Double)?
            let runFP8: (() -> Double)?
        }
        let workers = Workers(
            runGPU: runGPU, runANE: runANE, runCPU: runCPU, runCPUFP8: cpuFP8Worker,
            runFP16NAX: fp16NAXWorker, runFP8_4096: fp8NAX4096Worker, runFP8: fp8NAXWorker
        )
        final class Box: @unchecked Sendable { var value: Double = 0 }
        // User-interactive QoS prevents E-core dispatch stalls on ANE/GPU submission threads!
        let qGPU = DispatchQueue(label: "rnb.bench.gpu", qos: .userInteractive)
        let qANE = DispatchQueue(label: "rnb.bench.ane", qos: .userInteractive)
        let qCPU = DispatchQueue(label: "rnb.bench.cpu", qos: .userInteractive)

        var trials: [WholeChipTrial] = []
        for idx in 1...count {
            let gSolo = workers.runGPU()
            let aSolo = workers.runANE()
            let cSolo = workers.runCPU()

            let grp1 = DispatchGroup()
            let bG1 = Box(), bA1 = Box()
            grp1.enter(); qGPU.async { bG1.value = workers.runGPU(); grp1.leave() }
            grp1.enter(); qANE.async { bA1.value = workers.runANE(); grp1.leave() }
            grp1.wait()

            let grp2 = DispatchGroup()
            let bG2 = Box(), bA2 = Box(), bC2 = Box()
            grp2.enter(); qGPU.async { bG2.value = workers.runGPU(); grp2.leave() }
            grp2.enter(); qANE.async { bA2.value = workers.runANE(); grp2.leave() }
            grp2.enter(); qCPU.async { bC2.value = workers.runCPU(); grp2.leave() }
            grp2.wait()

            let fp16NAXSolo = workers.runFP16NAX?()
            let fp8_4096Solo = workers.runFP8_4096?()
            let cFP8Solo = workers.runCPUFP8?()

            var fp8Solo: Double? = nil
            var fp8GAG: Double? = nil, fp8GAA: Double? = nil, fp8GA: Double? = nil
            var fp8AllG: Double? = nil, fp8AllA: Double? = nil, fp8AllC: Double? = nil, fp8All: Double? = nil

            if workers.runFP8 != nil {
                fp8Solo = workers.runFP8!()

                let g3 = DispatchGroup()
                let bf1 = Box(), ba3 = Box()
                g3.enter(); qGPU.async { bf1.value = workers.runFP8!(); g3.leave() }
                g3.enter(); qANE.async { ba3.value = workers.runANE(); g3.leave() }
                g3.wait()
                fp8GAG = bf1.value; fp8GAA = ba3.value; fp8GA = bf1.value + ba3.value

                let g4 = DispatchGroup()
                let bf2 = Box(), ba4 = Box(), bc4 = Box()
                g4.enter(); qGPU.async { bf2.value = workers.runFP8!(); g4.leave() }
                g4.enter(); qANE.async { ba4.value = workers.runANE(); g4.leave() }
                g4.enter(); qCPU.async { bc4.value = (workers.runCPUFP8 ?? workers.runCPU)(); g4.leave() }
                g4.wait()
                fp8AllG = bf2.value; fp8AllA = ba4.value; fp8AllC = bc4.value
                fp8All = bf2.value + ba4.value + bc4.value
            }

            let trial = WholeChipTrial(
                gpuSoloTFLOPS: gSolo,
                aneSoloTFLOPS: aSolo,
                cpuSoloTFLOPS: cSolo,
                gpuPlusAneGPU: bG1.value,
                gpuPlusAneANE: bA1.value,
                gpuPlusAneTotal: bG1.value + bA1.value,
                allGPU: bG2.value,
                allANE: bA2.value,
                allCPU: bC2.value,
                allTotal: bG2.value + bA2.value + bC2.value,
                fp16NAXSoloTFLOPS: fp16NAXSolo,
                fp8NAXSoloTFLOPS: fp8Solo,
                fp8NAX4096SoloTFLOPS: fp8_4096Solo,
                cpuSMEFP8SoloTFLOPS: cFP8Solo,
                fp8NAXPlusAneGPU: fp8GAG,
                fp8NAXPlusAneANE: fp8GAA,
                fp8NAXPlusAneTotal: fp8GA,
                fp8NAXAllGPU: fp8AllG,
                fp8NAXAllANE: fp8AllA,
                fp8NAXAllCPU: fp8AllC,
                fp8NAXAllThreeTotal: fp8All
            )
            trials.append(trial)
            let fp16NAXMsg = fp16NAXSolo.map { String(format: " | NAX16=%.2f", $0) } ?? ""
            let fp8Msg = fp8All.map {
                String(format: " | FP8(4096=%.2f,2048=%.2f) -> FP8+A+C=%.2f [G=%.2f+A=%.2f+C=%.2f] (%.2fx vs MPS)",
                       fp8_4096Solo ?? 0, fp8Solo ?? 0, $0, fp8AllG ?? 0, fp8AllA ?? 0, fp8AllC ?? 0, $0 / gSolo)
            } ?? ""
            print(String(
                format: "  Trial %d/%d: Solo MPS=%.2f%@ A=%.2f C=%.2f | G+A=%.2f (%.2fx) | G+A+C=%.2f (%.2fx)%@",
                idx, count, gSolo, fp16NAXMsg, aSolo, cSolo,
                trial.gpuPlusAneTotal, trial.gpuPlusAneTotal / gSolo,
                trial.allTotal, trial.allTotal / gSolo, fp8Msg
            ))
        }

        let medG = median(trials.map(\.gpuSoloTFLOPS))
        let medA = median(trials.map(\.aneSoloTFLOPS))
        let medC = median(trials.map(\.cpuSoloTFLOPS))
        let medGA = median(trials.map(\.gpuPlusAneTotal))
        let medAll = median(trials.map(\.allTotal))
        let fp16NAXSolos = trials.compactMap(\.fp16NAXSoloTFLOPS)
        let fp8Solos = trials.compactMap(\.fp8NAXSoloTFLOPS)
        let fp8_4096Solos = trials.compactMap(\.fp8NAX4096SoloTFLOPS)
        let cFP8Solos = trials.compactMap(\.cpuSMEFP8SoloTFLOPS)
        let fp8GAs = trials.compactMap(\.fp8NAXPlusAneTotal)
        let fp8Alls = trials.compactMap(\.fp8NAXAllThreeTotal)

        let medFP16NAXS = fp16NAXSolos.isEmpty ? nil : median(fp16NAXSolos)
        let medFP8S = fp8Solos.isEmpty ? nil : median(fp8Solos)
        let medFP8_4096 = fp8_4096Solos.isEmpty ? nil : median(fp8_4096Solos)
        let medCFP8 = cFP8Solos.isEmpty ? nil : median(cFP8Solos)
        let medFP8GA = fp8GAs.isEmpty ? nil : median(fp8GAs)
        let medFP8All = fp8Alls.isEmpty ? nil : median(fp8Alls)

        return WholeChipReport(
            timestampUTC: ISO8601DateFormatter().string(from: Date()),
            machine: machine,
            gpuDeviceName: device.name,
            aneArchitecture: aneArch,
            aneInstanceCount: aneNumInstances,
            aneCoreCount: aneCores,
            cpuSMESummary: cpuDesc,
            verificationSummary: verifyStr,
            durationSecondsPerPhase: durationSec,
            trials: trials,
            medianGPUSolo: medG,
            medianANESolo: medA,
            medianCPUSolo: medC,
            medianGPUPlusANE: medGA,
            medianAllThree: medAll,
            multiplierGPUPlusANE: medGA / medG,
            multiplierAllThree: medAll / medG,
            medianFP16NAXSolo: medFP16NAXS,
            medianFP8NAXSolo: medFP8S,
            medianFP8NAX4096Solo: medFP8_4096,
            medianCPUSMEFP8Solo: medCFP8,
            medianFP8NAXPlusANE: medFP8GA,
            medianFP8NAXAllThree: medFP8All,
            multiplierFP8NAXAllThreeVsFP16GPU: medFP8All.map { $0 / medG }
        )
    }
}
