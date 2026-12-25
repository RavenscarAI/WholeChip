// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Foundation
import Metal
import MetalPerformanceShaders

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
    let fp8NAXPlusAneTotal: Double?
    let fp8NAXAllThreeTotal: Double?
}

struct WholeChipReport: Codable, Sendable {
    let timestampUTC: String
    let machine: MachineRecord
    let gpuDeviceName: String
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
    let medianFP8NAXPlusANE: Double?
    let medianFP8NAXAllThree: Double?
    let multiplierFP8NAXAllThreeVsFP16GPU: Double?

    func toMarkdown() -> String {
        var lines: [String] = []
        lines.append("# Whole-Chip Concurrency Benchmark: \(machine.chip) — macOS \(machine.macOSVersion) (\(machine.macOSBuild))")
        lines.append("")
        lines.append("Generated: \(timestampUTC)")
        lines.append("Command: `ne-probe --whole-chip --trials \(trials.count) --output-dir docs/results`")
        lines.append("Machine: `\(machine.chip)`, `\(machine.memoryBytes)` bytes (\(machine.memoryBytes / (1024 * 1024 * 1024)) GiB), macOS `\(machine.macOSVersion)` (`\(machine.macOSBuild)`), GPU `\(gpuDeviceName)`, `\(machine.sipStatus)`")
        lines.append("")
        lines.append("## Median of \(trials.count) runs (\(String(format: "%.1f", durationSecondsPerPhase)) s sustained per phase)")
        lines.append("")
        lines.append("| Configuration | Median TFLOPS | Multiplier vs FP16 GPU Solo |")
        lines.append("| --- | ---: | ---: |")
        lines.append(String(format: "| CPU Solo (Accelerate AMX/SME fp32 1024^3) | %.2f | %.2fx |", medianCPUSolo, medianCPUSolo / medianGPUSolo))
        lines.append(String(format: "| ANE Solo (Door 1 fp16 4x conv 2048x2048x256) | %.2f | %.2fx |", medianANESolo, medianANESolo / medianGPUSolo))
        lines.append(String(format: "| GPU Solo (Metal MPS fp16 4x 2048^3) | %.2f | 1.00x |", medianGPUSolo))
        if let f16 = medianFP16NAXSolo {
            lines.append(String(format: "| GPU Solo (Metal 4.1 NAX matmul2d fp16 4x 4096^3 control) | %.2f | %.2fx |", f16, f16 / medianGPUSolo))
        }
        lines.append(String(format: "| **FP16 GPU + ANE Simultaneous** | **%.2f** | **%.2fx** |", medianGPUPlusANE, multiplierGPUPlusANE))
        lines.append(String(format: "| **FP16 GPU + ANE + CPU Simultaneous** | **%.2f** | **%.2fx** |", medianAllThree, multiplierAllThree))
        if let fSolo = medianFP8NAXSolo, let fGA = medianFP8NAXPlusANE, let fAll = medianFP8NAXAllThree, let fMult = multiplierFP8NAXAllThreeVsFP16GPU {
            lines.append(String(format: "| Metal 4.1 NAX FP8 Solo (E4M3 64x128 4x 4096^3) | %.2f | %.2fx |", fSolo, fSolo / medianGPUSolo))
            lines.append(String(format: "| **Metal 4.1 NAX FP8 + ANE Simultaneous** | **%.2f** | **%.2fx** |", fGA, fGA / medianGPUSolo))
            lines.append(String(format: "| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **%.2f** | **%.2fx** |", fAll, fMult))
        }
        lines.append("")
        lines.append("## Per-trial breakdown")
        lines.append("")
        lines.append("| Trial | MPS FP16 | NAX FP16 4096^3 | ANE | CPU | FP16 G+A+C | NAX FP8 4096^3 | NAX FP8+ANE+CPU |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (idx, t) in trials.enumerated() {
            lines.append(String(
                format: "| %d | %.2f | %@ | %.2f | %.2f | **%.2f** | %@ | **%@** |",
                idx + 1, t.gpuSoloTFLOPS,
                t.fp16NAXSoloTFLOPS.map { String(format: "%.2f", $0) } ?? "n/a",
                t.aneSoloTFLOPS, t.cpuSoloTFLOPS, t.allTotal,
                t.fp8NAXSoloTFLOPS.map { String(format: "%.2f", $0) } ?? "n/a",
                t.fp8NAXAllThreeTotal.map { String(format: "%.2f", $0) } ?? "n/a"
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

    static func run(machine: MachineRecord, trials count: Int = 3, durationSec: Double = 2.5) throws -> WholeChipReport {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw BridgeError.invalidState(detail: "Metal device unavailable")
        }

        // GPU setup: 4x 2048x2048x2048 fp16 GEMM per command buffer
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
        let mA = MPSMatrix(buffer: bA, descriptor: dA)
        let mB = MPSMatrix(buffer: bB, descriptor: dB)
        let mC = MPSMatrix(buffer: bC, descriptor: dC)
        let mm = MPSMatrixMultiplication(
            device: device, transposeLeft: false, transposeRight: false,
            resultRows: m, resultColumns: n, interiorColumns: k, alpha: 1.0, beta: 0.0
        )
        let gpuFlopsPerCmd = 4.0 * 2.0 * Double(m) * Double(k) * Double(n)
        // GPU warmup
        if let cb = queue.makeCommandBuffer() {
            mm.encode(commandBuffer: cb, leftMatrix: mA, rightMatrix: mB, resultMatrix: mC)
            cb.commit()
            cb.waitUntilCompleted()
        }

        // ANE setup: 4 chained 1x1 convs [2048, 2048, 1, 1] on [1, 2048, 1, 256] (fp16 I/O)
        let c = 2048, sp = 256
        let aneMIL = MILPrograms.wrap("""
                func main<ios18>(tensor<fp16, [1, \(c), 1, \(sp)]> x) {
                    tensor<fp16, [\(c), \(c), 1, 1]> W = const()[name = string("W"), val = tensor<fp16, [\(c), \(c), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(64)))];
                    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> gr = const()[name = string("gr"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<fp16, [1, \(c), 1, \(sp)]> h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = x)[name = string("h1")];
                    tensor<fp16, [1, \(c), 1, \(sp)]> h2 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = h1)[name = string("h2")];
                    tensor<fp16, [1, \(c), 1, \(sp)]> h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = h2)[name = string("h3")];
                    tensor<fp16, [1, \(c), 1, \(sp)]> y  = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = h3)[name = string("y")];
                } -> (y);
            """)
        let weights = [Float](repeating: 0.01, count: c * c)
        let blob = BlobFile.encodeFloat16(from: weights)
        let aneModel = try ANEModel(milText: aneMIL, weights: ["weights/w.bin": blob])
        try aneModel.load()
        defer { try? aneModel.unload() }
        let aneIn = try IOSurfaceBuffer(byteCount: c * sp * 2)
        let aneOut = try IOSurfaceBuffer(byteCount: c * sp * 2)
        try aneIn.writeFloat16(from: [Float](repeating: 0.01, count: c * sp))
        try aneModel.evaluate(inputs: [aneIn], outputs: [aneOut]) // warmup
        let aneFlopsPerCall = 4.0 * 2.0 * Double(c) * Double(c) * Double(sp)

        // CPU setup: Accelerate vDSP_mmul fp32 1024^3
        let cn = 1024
        let cpuA = [Float](repeating: 0.01, count: cn * cn)
        let cpuB = [Float](repeating: 0.01, count: cn * cn)
        let cpuFlopsPerCall = 2.0 * Double(cn) * Double(cn) * Double(cn)

        func runGPU() -> Double {
            let t0 = nowSec(), deadline = t0 + durationSec
            var iters = 0
            while nowSec() < deadline {
                autoreleasepool {
                    if let cb = queue.makeCommandBuffer() {
                        for _ in 0..<4 {
                            mm.encode(commandBuffer: cb, leftMatrix: mA, rightMatrix: mB, resultMatrix: mC)
                        }
                        cb.commit()
                        cb.waitUntilCompleted()
                    }
                }
                iters += 1
            }
            return (Double(iters) * gpuFlopsPerCmd) / (nowSec() - t0) * 1e-12
        }

        func runANE() -> Double {
            let t0 = nowSec(), deadline = t0 + durationSec
            var iters = 0
            while nowSec() < deadline {
                if (try? aneModel.evaluate(inputs: [aneIn], outputs: [aneOut])) == nil { break }
                iters += 1
            }
            return (Double(iters) * aneFlopsPerCall) / (nowSec() - t0) * 1e-12
        }

        func runCPU() -> Double {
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

        // Optional Metal 4.1 NAX 4096^3 kernels: IDENTICAL matmul2d (64x128, sg=4) for both FP16 control and FP8 E4M3.
        let fp16NAXWorker: (() -> Double)?
        let fp8NAXWorker: (() -> Double)?
        if let v41 = MTLLanguageVersion(rawValue: 0x40001) {
            let mslNAX = """
            #include <metal_stdlib>
            #include <metal_packed_numeric>
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal;
            using namespace mpp::tensor_ops;
            kernel void wc_nax_fp16(
                device half* A_ptr [[buffer(0)]], device half* B_ptr [[buffer(1)]],
                device half* C_ptr [[buffer(2)]], constant uint3& d [[buffer(3)]],
                uint2 tgid [[threadgroup_position_in_grid]]
            ) {
                int M = int(d.x), N = int(d.y), K = int(d.z);
                auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
                auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
                auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
                constexpr auto desc = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true);
                matmul2d<desc, execution_simdgroups<4>> op;
                auto mA = A.template slice<dynamic_extent, 64>(0, int(tgid.y) * 64);
                auto mB = B.template slice<dynamic_extent, 128>(0, int(tgid.x) * 128);
                auto mC = C.template slice<128, 64>(int(tgid.x) * 128, int(tgid.y) * 64);
                op.run(mA, mB, mC);
            }
            kernel void wc_nax_fp8(
                device uchar* A_ptr [[buffer(0)]], device uchar* B_ptr [[buffer(1)]],
                device half* C_ptr [[buffer(2)]], constant uint3& d [[buffer(3)]],
                uint2 tgid [[threadgroup_position_in_grid]]
            ) {
                int M = int(d.x), N = int(d.y), K = int(d.z);
                auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
                auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
                auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
                constexpr auto desc = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true);
                matmul2d<desc, execution_simdgroups<4>> op;
                auto mA = A.template slice<dynamic_extent, 64>(0, int(tgid.y) * 64);
                auto mB = B.template slice<dynamic_extent, 128>(0, int(tgid.x) * 128);
                auto mC = C.template slice<128, 64>(int(tgid.x) * 128, int(tgid.y) * 64);
                op.run(mA, mB, mC);
            }
            """
            let o41 = MTLCompileOptions(); o41.languageVersion = v41
            if let lib41 = try? device.makeLibrary(source: mslNAX, options: o41),
               let fn16 = lib41.makeFunction(name: "wc_nax_fp16"),
               let pipe16 = try? device.makeComputePipelineState(function: fn16),
               let fn8 = lib41.makeFunction(name: "wc_nax_fp8"),
               let pipe8 = try? device.makeComputePipelineState(function: fn8),
               let fA = device.makeBuffer(length: 4096 * 4096 * 2, options: .storageModeShared),
               let fB = device.makeBuffer(length: 4096 * 4096 * 2, options: .storageModeShared),
               let fC = device.makeBuffer(length: 4096 * 4096 * 2, options: .storageModeShared)
            {
                memset(fA.contents(), 0x38, fA.length); memset(fB.contents(), 0x38, fB.length)
                let flopsPerCmd = 4.0 * 2.0 * 4096.0 * 4096.0 * 4096.0
                func makeWorker(_ pipe: MTLComputePipelineState) -> () -> Double {
                    return {
                        var dims = SIMD3<UInt32>(4096, 4096, 4096)
                        let t0 = nowSec(), deadline = t0 + durationSec
                        var iters = 0
                        while nowSec() < deadline {
                            autoreleasepool {
                                if let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() {
                                    enc.setComputePipelineState(pipe)
                                    enc.setBuffer(fA, offset: 0, index: 0); enc.setBuffer(fB, offset: 0, index: 1)
                                    enc.setBuffer(fC, offset: 0, index: 2); enc.setBytes(&dims, length: 12, index: 3)
                                    for _ in 0..<4 {
                                        enc.dispatchThreadgroups(MTLSize(width: 4096 / 128, height: 4096 / 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                                    }
                                    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                                }
                            }
                            iters += 1
                        }
                        return (Double(iters) * flopsPerCmd) / (nowSec() - t0) * 1e-12
                    }
                }
                fp16NAXWorker = makeWorker(pipe16)
                fp8NAXWorker = makeWorker(pipe8)
            } else { fp16NAXWorker = nil; fp8NAXWorker = nil }
        } else { fp16NAXWorker = nil; fp8NAXWorker = nil }

        // Unchecked sendable holder for dedicated single-queue workers
        struct Workers: @unchecked Sendable {
            let runGPU: () -> Double
            let runANE: () -> Double
            let runCPU: () -> Double
            let runFP16NAX: (() -> Double)?
            let runFP8: (() -> Double)?
        }
        let workers = Workers(runGPU: runGPU, runANE: runANE, runCPU: runCPU, runFP16NAX: fp16NAXWorker, runFP8: fp8NAXWorker)
        final class Box: @unchecked Sendable { var value: Double = 0 }
        let qGPU = DispatchQueue(label: "rnb.bench.gpu")
        let qANE = DispatchQueue(label: "rnb.bench.ane")
        let qCPU = DispatchQueue(label: "rnb.bench.cpu")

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
            var fp8Solo: Double? = nil
            var fp8GA: Double? = nil
            var fp8All: Double? = nil
            if workers.runFP8 != nil {
                fp8Solo = workers.runFP8!()
                let g3 = DispatchGroup()
                let bf1 = Box(), ba3 = Box()
                g3.enter(); qGPU.async { bf1.value = workers.runFP8!(); g3.leave() }
                g3.enter(); qANE.async { ba3.value = workers.runANE(); g3.leave() }
                g3.wait()
                fp8GA = bf1.value + ba3.value

                let g4 = DispatchGroup()
                let bf2 = Box(), ba4 = Box(), bc4 = Box()
                g4.enter(); qGPU.async { bf2.value = workers.runFP8!(); g4.leave() }
                g4.enter(); qANE.async { ba4.value = workers.runANE(); g4.leave() }
                g4.enter(); qCPU.async { bc4.value = workers.runCPU(); g4.leave() }
                g4.wait()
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
                fp8NAXPlusAneTotal: fp8GA,
                fp8NAXAllThreeTotal: fp8All
            )
            trials.append(trial)
            let fp16NAXMsg = fp16NAXSolo.map { String(format: " | NAX FP16=%.2f", $0) } ?? ""
            let fp8Msg = fp8All.map { String(format: " | NAX FP8=%.2f -> FP8+A+C=%.2f (%.2fx vs MPS FP16)", fp8Solo ?? 0, $0, $0 / gSolo) } ?? ""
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
        let fp8GAs = trials.compactMap(\.fp8NAXPlusAneTotal)
        let fp8Alls = trials.compactMap(\.fp8NAXAllThreeTotal)
        let medFP16NAXS = fp16NAXSolos.isEmpty ? nil : median(fp16NAXSolos)
        let medFP8S = fp8Solos.isEmpty ? nil : median(fp8Solos)
        let medFP8GA = fp8GAs.isEmpty ? nil : median(fp8GAs)
        let medFP8All = fp8Alls.isEmpty ? nil : median(fp8Alls)

        return WholeChipReport(
            timestampUTC: ISO8601DateFormatter().string(from: Date()),
            machine: machine,
            gpuDeviceName: device.name,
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
            medianFP8NAXPlusANE: medFP8GA,
            medianFP8NAXAllThree: medFP8All,
            multiplierFP8NAXAllThreeVsFP16GPU: medFP8All.map { $0 / medG }
        )
    }
}
