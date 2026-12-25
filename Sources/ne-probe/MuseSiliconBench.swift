// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Foundation
import Metal
import Reference

/// Step 1 Silicon Micro-Benchmark for running Muse Glimmer 1.5 (30B) + DFlash-2 on 16 GB Apple M6:
/// 1. True Metal LPDDR5X streaming memory bandwidth (GB/s)
/// 2. Fused Metal dequant-GEMV (M=1) vs simdgroup_matrix tiled dequant-GEMM (M=16) at exact Muse Glimmer FFN shape (19968 x 6656)
///    for 4-bit, 3-bit, and 2-bit MLX-compatible groupSize=64 asymmetric quantization
/// 3. M6 ANE Door 1 hardware int8/int4 weight decompression probe (constexpr_affine_dequantize / lut)
enum MuseSiliconBench {
    static func run(machine: MachineRecord) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
            throw BridgeError.compileFailed(detail: "No Metal device")
        }
        let lib = try dev.makeLibrary(source: mslSource, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw BridgeError.compileFailed(detail: "Missing MSL kernel \(name)")
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        let pBw = try pipe("stream_read_f4")
        let pQmv4 = try pipe("qmv_q4_g64")
        let pQmm4 = try pipe("qmm_q4_g64_m16_v2")
        let pQmv2 = try pipe("qmv_q2_g64")
        let pQmm2 = try pipe("qmm_q2_g64_m16_pad")
        let pQmv3 = try pipe("qmv_q3_g64")
        let pQmm3 = try pipe("qmm_q3_g64_m16_v2")
        let pQmm2M8 = try pipe("qmm_q2_g64_m8_4row")
        let pQmm3M8 = try pipe("qmm_q3_g64_m8_fast")
        let pQmm4M8 = try pipe("qmm_q4_g64_m8_reg")

        print("=== WholeChip Muse Glimmer 30B Silicon Probe ===")
        print("Chip: \(machine.chip) | RAM: \(machine.memoryBytes / (1024*1024*1024)) GB | macOS \(machine.macOSVersion) (\(machine.macOSBuild))")

        // 1. Streaming Memory Bandwidth (512 MB read)
        let bwBytes = 512 * 1024 * 1024
        let bwCount = bwBytes / 16 // float4 count
        guard let bwBuf = dev.makeBuffer(length: bwBytes, options: .storageModeShared),
              let bwOut = dev.makeBuffer(length: 4096 * 4, options: .storageModeShared)
        else { throw BridgeError.compileFailed(detail: "Failed to allocate 512 MB Metal buffer") }
        memset(bwBuf.contents(), 0x3C, bwBytes)

        func runBW() -> Double {
            let t0 = DispatchTime.now().uptimeNanoseconds
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pBw)
            var n = UInt32(bwCount)
            enc.setBuffer(bwBuf, offset: 0, index: 0)
            enc.setBuffer(bwOut, offset: 0, index: 1)
            enc.setBytes(&n, length: 4, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 2048, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit(); cb.waitUntilCompleted()
            let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
            return (Double(bwBytes) / 1e9) / dt
        }
        _ = runBW()
        var bwTrials: [Double] = []
        for _ in 0..<5 { bwTrials.append(runBW()) }
        bwTrials.sort()
        let medBW = bwTrials[2]
        print(String(format: "\n[1] M6 Unified Memory Streaming Read Bandwidth (512 MB): %.1f GB/s (trials: %@)",
                     medBW, bwTrials.map { String(format: "%.1f", $0) }.joined(separator: ", ")))

        // 2. Accuracy verification on small shape (N=128, K=256, M=1 and M=16) for Q4, Q3, Q2
        try verifyQuantAccuracy(dev: dev, queue: queue, pQmv4: pQmv4, pQmm4: pQmm4, pQmv3: pQmv3, pQmm3: pQmm3, pQmv2: pQmv2, pQmm2: pQmm2)

        // 3. Exact Muse Glimmer 1.5 FFN Slab Benchmark: N=19968, K=6656 (132.9M params per slab, 3 slabs/layer x 52 layers)
        let N = 19968
        let K = 6656
        let groups = K / 64
        print("\n[2] Exact Muse Glimmer 1.5 FFN Matrix (N=\(N), K=\(K), 132.9M params) — M=1 GEMV vs M=16 Tiled simdgroup_matrix GEMM:")

        let bufX1 = dev.makeBuffer(length: 1 * K * 2, options: .storageModeShared)!
        let bufX16 = dev.makeBuffer(length: 16 * K * 2, options: .storageModeShared)!
        let bufY1 = dev.makeBuffer(length: 1 * N * 2, options: .storageModeShared)!
        let bufY16 = dev.makeBuffer(length: 16 * N * 2, options: .storageModeShared)!
        let bufScales = dev.makeBuffer(length: N * groups * 2, options: .storageModeShared)!
        let bufBiases = dev.makeBuffer(length: N * groups * 2, options: .storageModeShared)!
        memset(bufX1.contents(), 0x38, 1 * K * 2)
        memset(bufX16.contents(), 0x38, 16 * K * 2)
        memset(bufScales.contents(), 0x30, N * groups * 2)
        memset(bufBiases.contents(), 0x00, N * groups * 2)

        func benchBits(name: String, bits: Int, packedBytes: Int, pMv: MTLComputePipelineState, pMm: MTLComputePipelineState) {
            let bufW = dev.makeBuffer(length: packedBytes, options: .storageModeShared)!
            memset(bufW.contents(), 0x55, packedBytes)
            let totalBytes = packedBytes + 2 * N * groups * 2

            func runMV(iters: Int) -> Double {
                let t0 = DispatchTime.now().uptimeNanoseconds
                let cb = queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pMv)
                var p = (UInt32(1), UInt32(N), UInt32(K))
                for _ in 0..<iters {
                    enc.setBuffer(bufX1, offset: 0, index: 0)
                    enc.setBuffer(bufW, offset: 0, index: 1)
                    enc.setBuffer(bufScales, offset: 0, index: 2)
                    enc.setBuffer(bufBiases, offset: 0, index: 3)
                    enc.setBuffer(bufY1, offset: 0, index: 4)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                    // 4 simdgroups (128 threads) per TG; each simdgroup computes 1 row -> 4 rows/TG
                    if bits == 2 {
                        // 4 rows per simdgroup -> 16 rows per TG (4 simdgroups)
                        enc.dispatchThreadgroups(MTLSize(width: (N + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    } else {
                        enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    }
                }
                enc.endEncoding()
                cb.commit(); cb.waitUntilCompleted()
                return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 / Double(iters)
            }

            func runMM16(iters: Int) -> Double {
                let t0 = DispatchTime.now().uptimeNanoseconds
                let cb = queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pMm)
                var p = (UInt32(16), UInt32(N), UInt32(K))
                for _ in 0..<iters {
                    enc.setBuffer(bufX16, offset: 0, index: 0)
                    enc.setBuffer(bufW, offset: 0, index: 1)
                    enc.setBuffer(bufScales, offset: 0, index: 2)
                    enc.setBuffer(bufBiases, offset: 0, index: 3)
                    enc.setBuffer(bufY16, offset: 0, index: 4)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                enc.endEncoding()
                cb.commit(); cb.waitUntilCompleted()
                return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 / Double(iters)
            }

            func runMM8Reg(pReg: MTLComputePipelineState, iters: Int) -> Double {
                let t0 = DispatchTime.now().uptimeNanoseconds
                let cb = queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pReg)
                var p = (UInt32(8), UInt32(N), UInt32(K))
                for _ in 0..<iters {
                    enc.setBuffer(bufX16, offset: 0, index: 0)
                    enc.setBuffer(bufW, offset: 0, index: 1)
                    enc.setBuffer(bufScales, offset: 0, index: 2)
                    enc.setBuffer(bufBiases, offset: 0, index: 3)
                    enc.setBuffer(bufY16, offset: 0, index: 4)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                    if bits == 2 {
                        // 4 rows per simdgroup -> 16 rows per TG (4 simdgroups)
                        enc.dispatchThreadgroups(MTLSize(width: (N + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    } else {
                        enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    }
                }
                enc.endEncoding()
                cb.commit(); cb.waitUntilCompleted()
                return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 / Double(iters)
            }

            _ = runMV(iters: 3); _ = runMM16(iters: 3)
            var mvTimes: [Double] = [], mmTimes: [Double] = []
            for _ in 0..<5 {
                mvTimes.append(runMV(iters: 10))
                mmTimes.append(runMM16(iters: 10))
            }
            mvTimes.sort(); mmTimes.sort()
            let mvMs = mvTimes[2], mmMs = mmTimes[2]
            let mvGBs = (Double(totalBytes) / 1e9) / (mvMs / 1e3)
            let mmGBs = (Double(totalBytes) / 1e9) / (mmMs / 1e3)
            let mmTFLOPS = (2.0 * 16.0 * Double(N) * Double(K) / 1e12) / (mmMs / 1e3)
            let ratio = mmMs / mvMs
            let scale27B = 27.8e9 / Double(N * K)
            let estTotalGB = (Double(totalBytes) * scale27B) / 1e9
            let estM1Ms = mvMs * scale27B
            let estM16Ms = mmMs * scale27B
            let cName = (name as NSString).utf8String!
            print(String(
                format: "  %-5s (%5.1f MB/slab, %4.1f GB for 27.8B): M=1 %5.3f ms (%5.1f GB/s) | M=16 %5.3f ms (%5.1f GB/s, %4.1f TF) | M16/M1 = %.2fx | Est 30B: M1=%.1f tok/s, M16(acc=6)=%.1f tok/s",
                cName, Double(totalBytes) / 1e6, estTotalGB, mvMs, mvGBs, mmMs, mmGBs, mmTFLOPS, ratio,
                1000.0 / estM1Ms, 6.0 * 1000.0 / (estM16Ms + 4.0)
            ))
            let pReg = (bits == 2) ? pQmm2M8 : ((bits == 3) ? pQmm3M8 : pQmm4M8)
            _ = runMM8Reg(pReg: pReg, iters: 3)
            var m8Times: [Double] = []
            for _ in 0..<5 { m8Times.append(runMM8Reg(pReg: pReg, iters: 10)) }
            m8Times.sort()
            let m8Ms = m8Times[2]
            let m8GBs = (Double(totalBytes) / 1e9) / (m8Ms / 1e3)
            let estM8Ms = m8Ms * scale27B
            print(String(
                format: "        -> M=8 Fast-TG-X+Half4: %5.3f ms (%5.1f GB/s, M8/M1 = %.2fx) | Est 30B M8(acc=5)=%.1f tok/s, M8(acc=6)=%.1f tok/s",
                m8Ms, m8GBs, m8Ms / mvMs, 5.0 * 1000.0 / (estM8Ms + 4.0), 6.0 * 1000.0 / (estM8Ms + 4.0)
            ))
        }

        benchBits(name: "Q4_64", bits: 4, packedBytes: N * (K / 8) * 4, pMv: pQmv4, pMm: pQmm4)
        benchBits(name: "Q3_64", bits: 3, packedBytes: N * (K / 32) * 3 * 4, pMv: pQmv3, pMm: pQmm3)
        benchBits(name: "Q2_64", bits: 2, packedBytes: N * (K / 16) * 4, pMv: pQmv2, pMm: pQmm2)

        // 4. Probe M6 ANE Native Compressed Weight Decompression (constexpr_affine_dequantize int8 & int4)
        print("\n[3] M6 ANE Native Compressed Weights & DFlash-2 Parallel Block-Diffusion Latency Probe:")
        probeANECompressedWeights()
    }

    private static func verifyQuantAccuracy(
        dev: MTLDevice, queue: MTLCommandQueue,
        pQmv4: MTLComputePipelineState, pQmm4: MTLComputePipelineState,
        pQmv3: MTLComputePipelineState, pQmm3: MTLComputePipelineState,
        pQmv2: MTLComputePipelineState, pQmm2: MTLComputePipelineState
    ) throws {
        let N = 128, K = 256, G = 64, groups = K / G, M = 16
        let wFP32 = ReferenceOps.makeDeterministic(count: N * K, seed: 101, scale: 0.3)
        let xFP32 = ReferenceOps.makeDeterministic(count: M * K, seed: 202, scale: 0.5)

        func packAndVerify(bits: Int, pMv: MTLComputePipelineState, pMm: MTLComputePipelineState) throws {
            let maxQ = Float((1 << bits) - 1)
            var scales = [Float16](repeating: 0, count: N * groups)
            var biases = [Float16](repeating: 0, count: N * groups)
            var wDequant = [Float](repeating: 0, count: N * K)
            var packedWords: [UInt32]
            if bits == 4 { packedWords = [UInt32](repeating: 0, count: N * (K / 8)) }
            else if bits == 2 { packedWords = [UInt32](repeating: 0, count: N * (K / 16)) }
            else { packedWords = [UInt32](repeating: 0, count: N * (K / 32) * 3) }

            for r in 0..<N {
                for g in 0..<groups {
                    var lo = Float.greatestFiniteMagnitude
                    var hi = -Float.greatestFiniteMagnitude
                    for j in 0..<G {
                        let v = wFP32[r * K + g * G + j]
                        if v < lo { lo = v }
                        if v > hi { hi = v }
                    }
                    let sc = max((hi - lo) / maxQ, 1e-6)
                    let sc16 = Float16(sc)
                    let bi16 = Float16(lo)
                    scales[r * groups + g] = sc16
                    biases[r * groups + g] = bi16
                    let scF = Float(sc16), biF = Float(bi16)
                    for j in 0..<G {
                        let k = g * G + j
                        let q = UInt32(max(0, min(Int(maxQ), Int(roundf((wFP32[r * K + k] - biF) / scF)))))
                        wDequant[r * K + k] = Float(q) * scF + biF
                        if bits == 4 {
                            let wIdx = r * (K / 8) + (k / 8)
                            packedWords[wIdx] |= (q << ((k % 8) * 4))
                        } else if bits == 2 {
                            let wIdx = r * (K / 16) + (k / 16)
                            packedWords[wIdx] |= (q << ((k % 16) * 2))
                        } else {
                            // 32 3-bit values packed in 3 uint32s (96 bits), exact MLX bit packing!
                            let blk = k / 32
                            let pos = k % 32
                            let bitOff = pos * 3
                            let wordInBlk = bitOff / 32
                            let shift = bitOff % 32
                            let base = (r * (K / 32) + blk) * 3
                            packedWords[base + wordInBlk] |= (q << shift)
                            if shift > 29 {
                                packedWords[base + wordInBlk + 1] |= (q >> (32 - shift))
                            }
                        }
                    }
                }
            }

            // Reference: Y[M, N] = X[M, K] @ W_dequant[N, K]^T
            let refY = TransformerBlockRef.sgemmNT(xFP32, wDequant, m: M, k: K, n: N)
            let x16 = xFP32.map { Float16($0) }

            let bX = dev.makeBuffer(bytes: x16, length: x16.count * 2, options: .storageModeShared)!
            let bW = dev.makeBuffer(bytes: packedWords, length: packedWords.count * 4, options: .storageModeShared)!
            let bS = dev.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared)!
            let bB = dev.makeBuffer(bytes: biases, length: biases.count * 2, options: .storageModeShared)!
            let bY1 = dev.makeBuffer(length: N * 2, options: .storageModeShared)!
            let bY16 = dev.makeBuffer(length: M * N * 2, options: .storageModeShared)!

            let cb = queue.makeCommandBuffer()!
            do {
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pMv)
                var p = (UInt32(1), UInt32(N), UInt32(K))
                enc.setBuffer(bX, offset: 0, index: 0); enc.setBuffer(bW, offset: 0, index: 1)
                enc.setBuffer(bS, offset: 0, index: 2); enc.setBuffer(bB, offset: 0, index: 3)
                enc.setBuffer(bY1, offset: 0, index: 4); enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.endEncoding()
            }
            do {
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pMm)
                var p = (UInt32(M), UInt32(N), UInt32(K))
                enc.setBuffer(bX, offset: 0, index: 0); enc.setBuffer(bW, offset: 0, index: 1)
                enc.setBuffer(bS, offset: 0, index: 2); enc.setBuffer(bB, offset: 0, index: 3)
                enc.setBuffer(bY16, offset: 0, index: 4); enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.endEncoding()
            }
            cb.commit(); cb.waitUntilCompleted()

            let y1Ptr = bY1.contents().bindMemory(to: Float16.self, capacity: N)
            let y1Actual = (0..<N).map { Float(y1Ptr[$0]) }
            let y16Ptr = bY16.contents().bindMemory(to: Float16.self, capacity: M * N)
            let y16Actual = (0..<(M * N)).map { Float(y16Ptr[$0]) }

            let m1 = ReferenceOps.compare(actual: y1Actual, expected: Array(refY[0..<N]))
            let m16 = ReferenceOps.compare(actual: y16Actual, expected: refY)
            print(String(format: "  [CHECK Q%d_64] M=1 cos=%.6f (maxErr=%.4e) | M=16 cos=%.6f (maxErr=%.4e)",
                         bits, m1.cosineSimilarity, m1.maxAbsError, m16.cosineSimilarity, m16.maxAbsError))
            if m1.cosineSimilarity < 0.9999 || m16.cosineSimilarity < 0.9999 {
                throw BridgeError.compileFailed(detail: "Quantized kernel Q\(bits) accuracy check failed!")
            }
        }
        try packAndVerify(bits: 4, pMv: pQmv4, pMm: pQmm4)
        try packAndVerify(bits: 3, pMv: pQmv3, pMm: pQmm3)
        try packAndVerify(bits: 2, pMv: pQmv2, pMm: pQmm2)
    }

    private static func probeANECompressedWeights() {
        do {
            try ANEBridge.verifyAvailability()
            // Test 1: FP16 DFlash-2 parallel block projection on ANE (spatial=64 covers B=16 draft tokens in ONE pass!)
            for (label, cIn, cOut, s) in [
                ("DFlash-Draft-1024x1024 (S=64)", 1024, 1024, 64),
                ("DFlash-Draft-2048x2048 (S=64)", 2048, 2048, 64),
                ("DFlash-Draft-2048x4096 (S=64)", 2048, 4096, 64),
                ("Glimmer-Proj-6656x2048 (S=64)", 6656, 2048, 64),
            ] {
                let w = ReferenceOps.makeDeterministic(count: cOut * cIn, seed: 42, scale: 0.02)
                let blob = BlobFile.encodeFloat16(from: w)
                let mil = """
                program(1.3)
                [buildInfo = dict<string, string>({
                    {"coremlc-component-MIL", "3520.4.1"},
                    {"coremlc-version", "3520.5.1"}
                })]
                {
                    func main<ios18>(tensor<fp16, [1, \(cIn), 1, \(s)]> x) {
                        tensor<fp16, [\(cOut), \(cIn), 1, 1]> W = const()[name = string("W"), val = tensor<fp16, [\(cOut), \(cIn), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(64)))];
                        tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];
                        tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];
                        tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                        tensor<int32, []> groups = const()[name = string("groups"), val = int32(1)];
                        string pt = const()[name = string("pt"), val = string("valid")];
                        tensor<fp16, [1, \(cOut), 1, \(s)]> y = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pt, strides = strides, weight = W, x = x)[name = string("y")];
                    } -> (y);
                }
                """
                let t0 = DispatchTime.now().uptimeNanoseconds
                let prog = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
                try prog.load()
                let compMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                defer { try? prog.unload() }
                let inSurf = try IOSurfaceBuffer(byteCount: cIn * s * 2)
                let outSurf = try IOSurfaceBuffer(byteCount: cOut * s * 2)
                try prog.evaluate(inputs: [inSurf], outputs: [outSurf])
                var times: [Double] = []
                for _ in 0..<15 {
                    let e0 = DispatchTime.now().uptimeNanoseconds
                    try prog.evaluate(inputs: [inSurf], outputs: [outSurf])
                    times.append(Double(DispatchTime.now().uptimeNanoseconds - e0) / 1e3)
                }
                times.sort()
                let medUs = times[times.count / 2]
                let tflops = (2.0 * Double(cIn) * Double(cOut) * Double(s) / 1e12) / (medUs / 1e6)
                let cLabel = (label as NSString).utf8String!
                print(String(format: "  [ANE FP16] %-32s compile=%5.1f ms | eval=%6.1f us (%5.2f TFLOPS)", cLabel, compMs, medUs, tflops))
            }

            // Test 2: Hardware int8 affine weight decompression on M6 ANE (constexpr_affine_dequantize)
            do {
                let cIn = 1024, cOut = 1024, s = 64
                let qBytes = [UInt8](repeating: 1, count: cOut * cIn)
                let qData = encodeRawBlob(payload: Data(qBytes))
                let milInt8 = """
                program(1.3)
                [buildInfo = dict<string, string>({
                    {"coremlc-component-MIL", "3520.4.1"},
                    {"coremlc-version", "3520.5.1"}
                })]
                {
                    func main<ios18>(tensor<fp16, [1, \(cIn), 1, \(s)]> x) {
                        tensor<int8, [\(cOut), \(cIn), 1, 1]> qW = const()[name = string("qW"), val = tensor<int8, [\(cOut), \(cIn), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(64)))];
                        tensor<fp16, []> sc = const()[name = string("sc"), val = fp16(0.01)];
                        tensor<int8, []> zp = const()[name = string("zp"), val = int8(0)];
                        int32 ax = const()[name = string("ax"), val = int32(0)];
                        tensor<fp16, [\(cOut), \(cIn), 1, 1]> W = constexpr_affine_dequantize(axis = ax, quantized_data = qW, scale = sc, zero_point = zp)[name = string("W")];
                        tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];
                        tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];
                        tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                        tensor<int32, []> groups = const()[name = string("groups"), val = int32(1)];
                        string pt = const()[name = string("pt"), val = string("valid")];
                        tensor<fp16, [1, \(cOut), 1, \(s)]> y = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pt, strides = strides, weight = W, x = x)[name = string("y")];
                    } -> (y);
                }
                """
                let t0 = DispatchTime.now().uptimeNanoseconds
                let prog = try ANEModel(milText: milInt8, weights: ["weights/w.bin": qData])
                try prog.load()
                let compMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                defer { try? prog.unload() }
                let inSurf = try IOSurfaceBuffer(byteCount: cIn * s * 2)
                let outSurf = try IOSurfaceBuffer(byteCount: cOut * s * 2)
                try prog.evaluate(inputs: [inSurf], outputs: [outSurf])
                var times: [Double] = []
                for _ in 0..<15 {
                    let e0 = DispatchTime.now().uptimeNanoseconds
                    try prog.evaluate(inputs: [inSurf], outputs: [outSurf])
                    times.append(Double(DispatchTime.now().uptimeNanoseconds - e0) / 1e3)
                }
                times.sort()
                print(String(format: "  [ANE INT8 constexpr_affine_dequantize] PASS! compile=%5.1f ms | eval=%6.1f us", compMs, times[times.count / 2]))
            } catch {
                print("  [ANE INT8 constexpr_affine_dequantize] Unsupported on Door 1: \(error)")
            }

            // Test 3: 4-bit LUT weights on ANE (constexpr_lut_to_dense) — numerical CPU reference + blob/footprint check
            do {
                let cIn = 1024, cOut = 1024, s = 64
                // 16 distinct non-zero fp16 LUT entries + varied uint4 indices (2 indices/byte)
                var lutVals = [Float](repeating: 0, count: 16)
                var lutF16 = [UInt16](repeating: 0, count: 16)
                for k in 0..<16 {
                    let h = Float16(Float(k - 8) * 0.05 + 0.025)
                    lutF16[k] = h.bitPattern
                    lutVals[k] = Float(h)
                }
                let lutData = lutF16.withUnsafeBytes { Data($0) }
                var idxBytes = [UInt8](repeating: 0, count: (cOut * cIn) / 2)
                for r in 0..<cOut {
                    for cp in 0..<(cIn / 2) {
                        let lo = UInt8((r * 13 + cp * 7 + 1) & 0x0F)
                        let hi = UInt8((r * 5 + cp * 11 + 6) & 0x0F)
                        idxBytes[r * (cIn / 2) + cp] = lo | (hi << 4)
                    }
                }
                let idxData = Data(idxBytes)
                var blob = Data(count: 128 + ((lutData.count + 63) & ~63) + 64 + idxData.count)
                let lutOff = 64
                let idxHeaderOff = 128 + ((lutData.count + 63) & ~63)
                let idxDataOff = idxHeaderOff + 64
                blob.withUnsafeMutableBytes { raw in
                    let b = raw.bindMemory(to: UInt8.self)
                    b[0] = 0x01; b[4] = 0x02
                    raw.storeBytes(of: UInt32(0xDEADBEEF).littleEndian, toByteOffset: 64, as: UInt32.self)
                    b[68] = 0x01
                    raw.storeBytes(of: UInt32(lutData.count).littleEndian, toByteOffset: 72, as: UInt32.self)
                    raw.storeBytes(of: UInt32(128).littleEndian, toByteOffset: 80, as: UInt32.self)
                    lutData.withUnsafeBytes { raw.baseAddress!.advanced(by: 128).copyMemory(from: $0.baseAddress!, byteCount: lutData.count) }
                    raw.storeBytes(of: UInt32(0xDEADBEEF).littleEndian, toByteOffset: idxHeaderOff, as: UInt32.self)
                    b[idxHeaderOff + 4] = 0x01
                    raw.storeBytes(of: UInt32(idxData.count).littleEndian, toByteOffset: idxHeaderOff + 8, as: UInt32.self)
                    raw.storeBytes(of: UInt32(idxDataOff).littleEndian, toByteOffset: idxHeaderOff + 16, as: UInt32.self)
                    idxData.withUnsafeBytes { raw.baseAddress!.advanced(by: idxDataOff).copyMemory(from: $0.baseAddress!, byteCount: idxData.count) }
                }
                let milLUT4 = """
                program(1.3)
                [buildInfo = dict<string, string>({
                    {"coremlc-component-MIL", "3520.4.1"},
                    {"coremlc-version", "3520.5.1"}
                })]
                {
                    func main<ios18>(tensor<fp16, [1, \(cIn), 1, \(s)]> x) {
                        tensor<fp16, [1, 1, 1, 1, 16, 1]> lut = const()[name = string("lut"), val = tensor<fp16, [1, 1, 1, 1, 16, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(lutOff))))];
                        tensor<uint4, [\(cOut), \(cIn), 1, 1]> idx = const()[name = string("idx"), val = tensor<uint4, [\(cOut), \(cIn), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(idxHeaderOff))))];
                        tensor<fp16, [\(cOut), \(cIn), 1, 1]> W = constexpr_lut_to_dense(indices = idx, lut = lut)[name = string("W")];
                        tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];
                        tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];
                        tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                        tensor<int32, []> groups = const()[name = string("groups"), val = int32(1)];
                        string pt = const()[name = string("pt"), val = string("valid")];
                        tensor<fp16, [1, \(cOut), 1, \(s)]> y = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pt, strides = strides, weight = W, x = x)[name = string("y")];
                    } -> (y);
                }
                """
                let t0 = DispatchTime.now().uptimeNanoseconds
                let prog = try ANEModel(milText: milLUT4, weights: ["weights/w.bin": blob])
                try prog.load()
                let compMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                defer { try? prog.unload() }
                let inSurf = try IOSurfaceBuffer(byteCount: cIn * s * 2)
                let outSurf = try IOSurfaceBuffer(byteCount: cOut * s * 2)

                // Feed non-zero deterministic input [cIn, s] (round-tripped through fp16 to match ANE input precision)
                var xInput = [Float](repeating: 0, count: cIn * s)
                for i in 0..<(cIn * s) {
                    xInput[i] = Float(Float16(sin(Float(i) * 0.13) * 0.5 + cos(Float(i) * 0.07) * 0.25))
                }
                try inSurf.writeFloat16(from: xInput)
                try prog.evaluate(inputs: [inSurf], outputs: [outSurf])
                let aneOut = try outSurf.readFloat16AsFloat32(count: cOut * s)

                // Independent CPU FP32 reference checking both lo-nibble-first and hi-nibble-first uint4 packing
                var wLo = [Float](repeating: 0, count: cOut * cIn)
                var wHi = [Float](repeating: 0, count: cOut * cIn)
                for r in 0..<cOut {
                    for cp in 0..<(cIn / 2) {
                        let byte = idxBytes[r * (cIn / 2) + cp]
                        let loVal = lutVals[Int(byte & 0x0F)]
                        let hiVal = lutVals[Int((byte >> 4) & 0x0F)]
                        wLo[r * cIn + cp * 2] = loVal
                        wLo[r * cIn + cp * 2 + 1] = hiVal
                        wHi[r * cIn + cp * 2] = hiVal
                        wHi[r * cIn + cp * 2 + 1] = loVal
                    }
                }
                var refLo = [Float](repeating: 0, count: cOut * s)
                var refHi = [Float](repeating: 0, count: cOut * s)
                vDSP_mmul(wLo, 1, xInput, 1, &refLo, 1, vDSP_Length(cOut), vDSP_Length(s), vDSP_Length(cIn))
                vDSP_mmul(wHi, 1, xInput, 1, &refHi, 1, vDSP_Length(cOut), vDSP_Length(s), vDSP_Length(cIn))
                func compareVec(_ a: [Float], _ b: [Float]) -> (cos: Double, maxErr: Float) {
                    var dot = 0.0, na = 0.0, nb = 0.0
                    var maxE: Float = 0
                    for i in 0..<a.count {
                        let da = Double(a[i]), db = Double(b[i])
                        dot += da * db; na += da * da; nb += db * db
                        maxE = max(maxE, abs(a[i] - b[i]))
                    }
                    let c = (na > 0 && nb > 0) ? dot / (sqrt(na) * sqrt(nb)) : 0
                    return (c, maxE)
                }
                let cmpLo = compareVec(aneOut, refLo)
                let cmpHi = compareVec(aneOut, refHi)
                let packing = cmpLo.cos >= cmpHi.cos ? "lo-nibble-first" : "hi-nibble-first"
                let bestCmp = cmpLo.cos >= cmpHi.cos ? cmpLo : cmpHi

                var times: [Double] = []
                for _ in 0..<15 {
                    let e0 = DispatchTime.now().uptimeNanoseconds
                    try prog.evaluate(inputs: [inSurf], outputs: [outSurf])
                    times.append(Double(DispatchTime.now().uptimeNanoseconds - e0) / 1e3)
                }
                times.sort()
                let fp16BlobBytes = cOut * cIn * 2
                let statusStr = bestCmp.cos > 0.999 ? "PASS (verified vs CPU)" : "WRONG_NUMBERS"
                print(String(
                    format: "  [ANE LUT4 constexpr_lut_to_dense]      %@ | compile=%5.1f ms | eval=%6.1f us | cos=%.6f maxErr=%.4f (%@) | input blob %.2f MB vs %.2f MB fp16 (note: aned compile-time expansion not observable from user-space)",
                    statusStr, compMs, times[times.count / 2], bestCmp.cos, bestCmp.maxErr, packing,
                    Double(blob.count) / 1e6, Double(fp16BlobBytes) / 1e6
                ))
            } catch {
                print("  [ANE LUT4 constexpr_lut_to_dense]      Unsupported on Door 1: \(error)")
            }
        } catch {
            print("  [ANE Probe Error] \(error)")
        }
    }

    private static func encodeRawBlob(payload: Data) -> Data {
        var data = Data(count: 128 + payload.count)
        data.withUnsafeMutableBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            bytes[0] = 0x01; bytes[4] = 0x02
            raw.storeBytes(of: UInt32(0xDEADBEEF).littleEndian, toByteOffset: 64, as: UInt32.self)
            bytes[68] = 0x01
            raw.storeBytes(of: UInt32(payload.count).littleEndian, toByteOffset: 72, as: UInt32.self)
            raw.storeBytes(of: UInt32(128).littleEndian, toByteOffset: 80, as: UInt32.self)
            payload.withUnsafeBytes { src in
                raw.baseAddress!.advanced(by: 128).copyMemory(from: src.baseAddress!, byteCount: payload.count)
            }
        }
        return data
    }

    // MARK: - Custom M6 Metal Shaders (Fused Q4/Q3/Q2 Dequant-GEMV + simdgroup_matrix Tiled Dequant-GEMM)

    private static let mslSource = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    struct QDims { uint M; uint N; uint K; };

    // Streaming read bandwidth test (coalesced float4 loads)
    kernel void stream_read_f4(
        device const float4* src [[buffer(0)]],
        device float* sink [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint gid [[thread_position_in_grid]],
        uint gsize [[threads_per_grid]]
    ) {
        float4 acc = float4(0.0f);
        for (uint i = gid; i < n; i += gsize) {
            acc += src[i];
        }
        if (gid < 4096) sink[gid] = acc.x + acc.y + acc.z + acc.w;
    }

    // ==================== 4-BIT (groupSize=64, 8 nibbles/uint32, MLX format) ====================

    kernel void qmv_q4_g64(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 3);
        uint sbRow = row * numGroups;

        float acc = 0.0f;
        // 32 lanes process 4 groups (256 elements) per step: 8 lanes per group, 1 uint32 (8 nibbles) per lane!
        uint gInWave = lane >> 3;      // 0..3
        uint wordInGroup = lane & 7;   // 0..7 (8 uint32s = 64 elements per group!)
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                float sc = float(S[sbRow + g]);
                float bi = float(B[sbRow + g]);
                uint packed = W[wRow + g * 8 + wordInGroup];
                uint kBase = (g << 6) + (wordInGroup << 3);
                half4 x0 = *(device const half4*)(X + kBase);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                float4 w0 = float4(float(packed & 0xFu), float((packed >> 4) & 0xFu), float((packed >> 8) & 0xFu), float((packed >> 12) & 0xFu)) * sc + bi;
                float4 w1 = float4(float((packed >> 16) & 0xFu), float((packed >> 20) & 0xFu), float((packed >> 24) & 0xFu), float((packed >> 28) & 0xFu)) * sc + bi;
                acc += dot(float4(x0), w0) + dot(float4(x1), w1);
            }
        }
        // Reduce within each 8-lane sub-group? No, all 32 lanes belong to the SAME row! Sum all 32 lanes!
        acc = simd_sum(acc);
        if (lane == 0) Y[row] = half(acc);
    }

    kernel void qmm_q4_g64_m16(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]]
    ) {
        // Tile: BM=16 tokens, BN=32 output rows, BK=64 (1 quant group!)
        // 128 threads = 4 simdgroups; each simdgroup computes 16 x 8 output tile (two 8x8 MMA accumulators)
        uint rowBase = tgId * 32;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 3;

        threadgroup half sX[16 * 64];
        threadgroup half sW[32 * 64];

        simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            // Cooperatively load X[16, 64] = 1024 halfs across 128 threads -> 8 halfs (two half4) per thread!
            {
                uint mIdx = tid >> 3;       // 0..15
                uint k8 = (tid & 7) << 3;   // 0, 8, ..., 56
                *(threadgroup half4*)(sX + mIdx * 64 + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * 64 + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            // Cooperatively load & dequant W[32, 64] = 2048 weights across 128 threads -> 16 weights (2 uint32) per thread!
            {
                uint rLocal = tid >> 2;       // 0..31
                uint pair = tid & 3;          // 0..3 -> 2 uint32s = 16 weights
                uint rGlobal = rowBase + rLocal;
                threadgroup half* dst = sW + rLocal * 64 + pair * 16;
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    uint w0 = W[rGlobal * wStride + g * 8 + pair * 2];
                    uint w1 = W[rGlobal * wStride + g * 8 + pair * 2 + 1];
                    *(threadgroup half4*)(dst + 0)  = half4(half(w0 & 0xFu), half((w0 >> 4) & 0xFu), half((w0 >> 8) & 0xFu), half((w0 >> 12) & 0xFu)) * sc + bi;
                    *(threadgroup half4*)(dst + 4)  = half4(half((w0 >> 16) & 0xFu), half((w0 >> 20) & 0xFu), half((w0 >> 24) & 0xFu), half((w0 >> 28) & 0xFu)) * sc + bi;
                    *(threadgroup half4*)(dst + 8)  = half4(half(w1 & 0xFu), half((w1 >> 4) & 0xFu), half((w1 >> 8) & 0xFu), half((w1 >> 12) & 0xFu)) * sc + bi;
                    *(threadgroup half4*)(dst + 12) = half4(half((w1 >> 16) & 0xFu), half((w1 >> 20) & 0xFu), half((w1 >> 24) & 0xFu), half((w1 >> 28) & 0xFu)) * sc + bi;
                } else {
                    *(threadgroup half4*)(dst + 0) = half4(0); *(threadgroup half4*)(dst + 4) = half4(0);
                    *(threadgroup half4*)(dst + 8) = half4(0); *(threadgroup half4*)(dst + 12) = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint nLocal = sgId * 8;
            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b;
                simdgroup_load(a0, sX + 0 * 64 + kk, 64);
                simdgroup_load(a1, sX + 8 * 64 + kk, 64);
                simdgroup_load(b,  sW + nLocal * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Store 16 x 8 tile via small threadgroup staging (safe even when N is not multiple of 32)
        threadgroup float sOut[16 * 32];
        simdgroup_store(acc0, sOut + 0 * 32 + sgId * 8, 32);
        simdgroup_store(acc1, sOut + 8 * 32 + sgId * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16 * 32; idx += 128) {
            uint m = idx >> 5;
            uint n = idx & 31;
            uint rGlobal = rowBase + n;
            if (m < p.M && rGlobal < p.N) {
                Y[m * p.N + rGlobal] = half(sOut[idx]);
            }
        }
    }

    // ==================== 2-BIT (groupSize=64, 16 vals/uint32, MLX format) ====================

    kernel void qmv_q2_g64(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 4);
        uint sbRow = row * numGroups;

        float acc = 0.0f;
        // 4 uint32s per group (64 elements); 32 lanes = 8 groups (512 elements) per iteration!
        uint gInWave = lane >> 2;     // 0..7
        uint wordInGroup = lane & 3;  // 0..3
        for (uint gBase = 0; gBase < numGroups; gBase += 8) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                float sc = float(S[sbRow + g]);
                float bi = float(B[sbRow + g]);
                uint pk = W[wRow + g * 4 + wordInGroup];
                uint kBase = (g << 6) + (wordInGroup << 4);
                half4 x0 = *(device const half4*)(X + kBase + 0);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 x2 = *(device const half4*)(X + kBase + 8);
                half4 x3 = *(device const half4*)(X + kBase + 12);
                float4 w0 = float4(float(pk & 3u), float((pk >> 2) & 3u), float((pk >> 4) & 3u), float((pk >> 6) & 3u)) * sc + bi;
                float4 w1 = float4(float((pk >> 8) & 3u), float((pk >> 10) & 3u), float((pk >> 12) & 3u), float((pk >> 14) & 3u)) * sc + bi;
                float4 w2 = float4(float((pk >> 16) & 3u), float((pk >> 18) & 3u), float((pk >> 20) & 3u), float((pk >> 22) & 3u)) * sc + bi;
                float4 w3 = float4(float((pk >> 24) & 3u), float((pk >> 26) & 3u), float((pk >> 28) & 3u), float((pk >> 30) & 3u)) * sc + bi;
                acc += dot(float4(x0), w0) + dot(float4(x1), w1) + dot(float4(x2), w2) + dot(float4(x3), w3);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) Y[row] = half(acc);
    }

    kernel void qmm_q2_g64_m16(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]]
    ) {
        uint rowBase = tgId * 32;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 4;

        threadgroup half sX[16 * 64];
        threadgroup half sW[32 * 64];

        simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                *(threadgroup half4*)(sX + mIdx * 64 + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * 64 + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            // ONLY 1 uint32 read per thread unpacks 16 2-bit weights!!
            {
                uint rLocal = tid >> 2;       // 0..31
                uint word = tid & 3;          // 0..3
                uint rGlobal = rowBase + rLocal;
                threadgroup half* dst = sW + rLocal * 64 + word * 16;
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    uint pk = W[rGlobal * wStride + g * 4 + word];
                    *(threadgroup half4*)(dst + 0)  = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 4)  = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 8)  = half4(half((pk >> 16) & 3u), half((pk >> 18) & 3u), half((pk >> 20) & 3u), half((pk >> 22) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 12) = half4(half((pk >> 24) & 3u), half((pk >> 26) & 3u), half((pk >> 28) & 3u), half((pk >> 30) & 3u)) * sc + bi;
                } else {
                    *(threadgroup half4*)(dst + 0) = half4(0); *(threadgroup half4*)(dst + 4) = half4(0);
                    *(threadgroup half4*)(dst + 8) = half4(0); *(threadgroup half4*)(dst + 12) = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint nLocal = sgId * 8;
            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b;
                simdgroup_load(a0, sX + 0 * 64 + kk, 64);
                simdgroup_load(a1, sX + 8 * 64 + kk, 64);
                simdgroup_load(b,  sW + nLocal * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOut[16 * 32];
        simdgroup_store(acc0, sOut + 0 * 32 + sgId * 8, 32);
        simdgroup_store(acc1, sOut + 8 * 32 + sgId * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16 * 32; idx += 128) {
            uint m = idx >> 5;
            uint n = idx & 31;
            uint rGlobal = rowBase + n;
            if (m < p.M && rGlobal < p.N) {
                Y[m * p.N + rGlobal] = half(sOut[idx]);
            }
        }
    }

    // ==================== 3-BIT (groupSize=64, 32 vals in 3 uint32s, exact MLX format) ====================

    inline void unpack32_3bit(uint w0, uint w1, uint w2, half sc, half bi, threadgroup half* dst) {
        // 32 3-bit values across 96 bits (w0: bits 0..31, w1: bits 32..63, w2: bits 64..95)
        dst[0]  = half(w0 & 7u) * sc + bi;
        dst[1]  = half((w0 >> 3) & 7u) * sc + bi;
        dst[2]  = half((w0 >> 6) & 7u) * sc + bi;
        dst[3]  = half((w0 >> 9) & 7u) * sc + bi;
        dst[4]  = half((w0 >> 12) & 7u) * sc + bi;
        dst[5]  = half((w0 >> 15) & 7u) * sc + bi;
        dst[6]  = half((w0 >> 18) & 7u) * sc + bi;
        dst[7]  = half((w0 >> 21) & 7u) * sc + bi;
        dst[8]  = half((w0 >> 24) & 7u) * sc + bi;
        dst[9]  = half((w0 >> 27) & 7u) * sc + bi;
        dst[10] = half(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u) * sc + bi;
        dst[11] = half((w1 >> 1) & 7u) * sc + bi;
        dst[12] = half((w1 >> 4) & 7u) * sc + bi;
        dst[13] = half((w1 >> 7) & 7u) * sc + bi;
        dst[14] = half((w1 >> 10) & 7u) * sc + bi;
        dst[15] = half((w1 >> 13) & 7u) * sc + bi;
        dst[16] = half((w1 >> 16) & 7u) * sc + bi;
        dst[17] = half((w1 >> 19) & 7u) * sc + bi;
        dst[18] = half((w1 >> 22) & 7u) * sc + bi;
        dst[19] = half((w1 >> 25) & 7u) * sc + bi;
        dst[20] = half((w1 >> 28) & 7u) * sc + bi;
        dst[21] = half(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u) * sc + bi;
        dst[22] = half((w2 >> 2) & 7u) * sc + bi;
        dst[23] = half((w2 >> 5) & 7u) * sc + bi;
        dst[24] = half((w2 >> 8) & 7u) * sc + bi;
        dst[25] = half((w2 >> 11) & 7u) * sc + bi;
        dst[26] = half((w2 >> 14) & 7u) * sc + bi;
        dst[27] = half((w2 >> 17) & 7u) * sc + bi;
        dst[28] = half((w2 >> 20) & 7u) * sc + bi;
        dst[29] = half((w2 >> 23) & 7u) * sc + bi;
        dst[30] = half((w2 >> 26) & 7u) * sc + bi;
        dst[31] = half((w2 >> 29) & 7u) * sc + bi;
    }

    kernel void qmv_q3_g64(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * ((p.K >> 5) * 3);
        uint sbRow = row * numGroups;

        float acc = 0.0f;
        // 2 32-val blocks per group -> 32 lanes handle 16 groups (1024 elements) per step!
        uint gInWave = lane >> 1;   // 0..15
        uint halfG = lane & 1;      // 0 or 1 (32 vals)
        for (uint gBase = 0; gBase < numGroups; gBase += 16) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                float sc = float(S[sbRow + g]);
                float bi = float(B[sbRow + g]);
                uint base = wRow + (g * 2 + halfG) * 3;
                uint w0 = W[base + 0], w1 = W[base + 1], w2 = W[base + 2];
                uint kBase = (g << 6) + (halfG << 5);
                // Dot 32 unpacked values directly in registers
                float q[32] = {
                    float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u),
                    float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u),
                    float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u), float((w1 >> 1) & 7u),
                    float((w1 >> 4) & 7u), float((w1 >> 7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u),
                    float((w1 >> 16) & 7u), float((w1 >> 19) & 7u), float((w1 >> 22) & 7u), float((w1 >> 25) & 7u),
                    float((w1 >> 28) & 7u), float(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u), float((w2 >> 2) & 7u), float((w2 >> 5) & 7u),
                    float((w2 >> 8) & 7u), float((w2 >> 11) & 7u), float((w2 >> 14) & 7u), float((w2 >> 17) & 7u),
                    float((w2 >> 20) & 7u), float((w2 >> 23) & 7u), float((w2 >> 26) & 7u), float((w2 >> 29) & 7u)
                };
                float sumX = 0.0f, sumQX = 0.0f;
                for (uint j = 0; j < 32; j++) {
                    float xv = float(X[kBase + j]);
                    sumX += xv;
                    sumQX += q[j] * xv;
                }
                acc += sumQX * sc + sumX * bi;
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) Y[row] = half(acc);
    }

    kernel void qmm_q3_g64_m16(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]]
    ) {
        uint rowBase = tgId * 32;
        uint numGroups = p.K >> 6;
        uint wStride = (p.K >> 5) * 3;

        threadgroup half sX[16 * 64];
        threadgroup half sW[32 * 64];

        simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                *(threadgroup half4*)(sX + mIdx * 64 + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * 64 + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            // First 64 threads unpack 32 rows x 2 blocks of 32 weights = 2048 weights!
            if (tid < 64) {
                uint rLocal = tid >> 1;
                uint halfG = tid & 1;
                uint rGlobal = rowBase + rLocal;
                threadgroup half* dst = sW + rLocal * 64 + halfG * 32;
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    uint base = rGlobal * wStride + (g * 2 + halfG) * 3;
                    unpack32_3bit(W[base], W[base + 1], W[base + 2], sc, bi, dst);
                } else {
                    for (uint j = 0; j < 32; j++) dst[j] = half(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint nLocal = sgId * 8;
            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b;
                simdgroup_load(a0, sX + 0 * 64 + kk, 64);
                simdgroup_load(a1, sX + 8 * 64 + kk, 64);
                simdgroup_load(b,  sW + nLocal * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOut[16 * 32];
        simdgroup_store(acc0, sOut + 0 * 32 + sgId * 8, 32);
        simdgroup_store(acc1, sOut + 8 * 32 + sgId * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16 * 32; idx += 128) {
            uint m = idx >> 5;
            uint n = idx & 31;
            uint rGlobal = rowBase + n;
            if (m < p.M && rGlobal < p.N) {
                Y[m * p.N + rGlobal] = half(sOut[idx]);
            }
        }
    }

    // ==================== V2 HIGH-SPEED BN=64 (16x16/simdgroup) + REGISTER-DIRECT M=8 ====================

    kernel void qmm_q4_g64_m16_v2(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint sgRowBase = tgId * 64 + sgId * 16;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 3;

        threadgroup half sX[16 * 64];
        threadgroup half sWAll[4 * 16 * 64];
        threadgroup half* sW = sWAll + sgId * (16 * 64);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                *(threadgroup half4*)(sX + mIdx * 64 + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * 64 + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            {
                uint rLocal = lane >> 1;
                uint halfG = lane & 1;
                uint rGlobal = sgRowBase + rLocal;
                threadgroup half* dst = sW + rLocal * 64 + halfG * 32;
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    device const uint4* wPtr = (device const uint4*)(W + rGlobal * wStride + g * 8 + halfG * 4);
                    uint4 pk = *wPtr;
                    uint ws[4] = { pk.x, pk.y, pk.z, pk.w };
                    for (uint i = 0; i < 4; i++) {
                        uint w = ws[i];
                        *(threadgroup half4*)(dst + i * 8 + 0) = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)) * sc + bi;
                        *(threadgroup half4*)(dst + i * 8 + 4) = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)) * sc + bi;
                    }
                } else {
                    for (uint i = 0; i < 8; i++) *(threadgroup half4*)(dst + i * 4) = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 64 + kk, 64);
                simdgroup_load(a1, sX + 8 * 64 + kk, 64);
                simdgroup_load(b0, sW + 0 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    kernel void qmm_q2_g64_m16_v2(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint sgRowBase = tgId * 64 + sgId * 16;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 4;

        threadgroup half sX[16 * 64];
        threadgroup half sWAll[4 * 16 * 64];
        threadgroup half* sW = sWAll + sgId * (16 * 64);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                *(threadgroup half4*)(sX + mIdx * 64 + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * 64 + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            {
                uint rLocal = lane >> 1;
                uint halfG = lane & 1;
                uint rGlobal = sgRowBase + rLocal;
                threadgroup half* dst = sW + rLocal * 64 + halfG * 32;
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    uint2 pk = *(device const uint2*)(W + rGlobal * wStride + g * 4 + halfG * 2);
                    uint w0 = pk.x, w1 = pk.y;
                    *(threadgroup half4*)(dst + 0)  = half4(half(w0 & 3u), half((w0 >> 2) & 3u), half((w0 >> 4) & 3u), half((w0 >> 6) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 4)  = half4(half((w0 >> 8) & 3u), half((w0 >> 10) & 3u), half((w0 >> 12) & 3u), half((w0 >> 14) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 8)  = half4(half((w0 >> 16) & 3u), half((w0 >> 18) & 3u), half((w0 >> 20) & 3u), half((w0 >> 22) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 12) = half4(half((w0 >> 24) & 3u), half((w0 >> 26) & 3u), half((w0 >> 28) & 3u), half((w0 >> 30) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 16) = half4(half(w1 & 3u), half((w1 >> 2) & 3u), half((w1 >> 4) & 3u), half((w1 >> 6) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 20) = half4(half((w1 >> 8) & 3u), half((w1 >> 10) & 3u), half((w1 >> 12) & 3u), half((w1 >> 14) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 24) = half4(half((w1 >> 16) & 3u), half((w1 >> 18) & 3u), half((w1 >> 20) & 3u), half((w1 >> 22) & 3u)) * sc + bi;
                    *(threadgroup half4*)(dst + 28) = half4(half((w1 >> 24) & 3u), half((w1 >> 26) & 3u), half((w1 >> 28) & 3u), half((w1 >> 30) & 3u)) * sc + bi;
                } else {
                    for (uint i = 0; i < 8; i++) *(threadgroup half4*)(dst + i * 4) = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 64 + kk, 64);
                simdgroup_load(a1, sX + 8 * 64 + kk, 64);
                simdgroup_load(b0, sW + 0 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    kernel void qmm_q3_g64_m16_v2(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint sgRowBase = tgId * 64 + sgId * 16;
        uint numGroups = p.K >> 6;
        uint wStride = (p.K >> 5) * 3;

        threadgroup half sX[16 * 64];
        threadgroup half sWAll[4 * 16 * 64];
        threadgroup half* sW = sWAll + sgId * (16 * 64);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                *(threadgroup half4*)(sX + mIdx * 64 + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * 64 + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            {
                uint rLocal = lane >> 1;
                uint halfG = lane & 1;
                uint rGlobal = sgRowBase + rLocal;
                threadgroup half* dst = sW + rLocal * 64 + halfG * 32;
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    uint base = rGlobal * wStride + (g * 2 + halfG) * 3;
                    unpack32_3bit(W[base], W[base + 1], W[base + 2], sc, bi, dst);
                } else {
                    for (uint j = 0; j < 32; j++) dst[j] = half(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 64 + kk, 64);
                simdgroup_load(a1, sX + 8 * 64 + kk, 64);
                simdgroup_load(b0, sW + 0 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    kernel void qmm_q2_g64_m8_reg(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 4);
        uint sbRow = row * numGroups;

        float acc[8] = {0,0,0,0,0,0,0,0};
        uint gInWave = lane >> 2;
        uint wordInGroup = lane & 3;
        for (uint gBase = 0; gBase < numGroups; gBase += 8) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                float sc = float(S[sbRow + g]);
                float bi = float(B[sbRow + g]);
                uint pk = W[wRow + g * 4 + wordInGroup];
                float4 w0 = float4(float(pk & 3u), float((pk >> 2) & 3u), float((pk >> 4) & 3u), float((pk >> 6) & 3u)) * sc + bi;
                float4 w1 = float4(float((pk >> 8) & 3u), float((pk >> 10) & 3u), float((pk >> 12) & 3u), float((pk >> 14) & 3u)) * sc + bi;
                float4 w2 = float4(float((pk >> 16) & 3u), float((pk >> 18) & 3u), float((pk >> 20) & 3u), float((pk >> 22) & 3u)) * sc + bi;
                float4 w3 = float4(float((pk >> 24) & 3u), float((pk >> 26) & 3u), float((pk >> 28) & 3u), float((pk >> 30) & 3u)) * sc + bi;
                uint kBase = (g << 6) + (wordInGroup << 4);
                for (uint m = 0; m < 8; m++) {
                    device const half* xm = X + m * p.K + kBase;
                    acc[m] += dot(float4(*(device const half4*)(xm + 0)), w0)
                            + dot(float4(*(device const half4*)(xm + 4)), w1)
                            + dot(float4(*(device const half4*)(xm + 8)), w2)
                            + dot(float4(*(device const half4*)(xm + 12)), w3);
                }
            }
        }
        for (uint m = 0; m < 8; m++) {
            float s = simd_sum(acc[m]);
            if (lane == 0 && m < p.M) Y[m * p.N + row] = half(s);
        }
    }

    kernel void qmm_q4_g64_m8_reg(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 3);
        uint sbRow = row * numGroups;

        float acc[8] = {0,0,0,0,0,0,0,0};
        uint gInWave = lane >> 3;
        uint wordInGroup = lane & 7;
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                float sc = float(S[sbRow + g]);
                float bi = float(B[sbRow + g]);
                uint pk = W[wRow + g * 8 + wordInGroup];
                float4 w0 = float4(float(pk & 0xFu), float((pk >> 4) & 0xFu), float((pk >> 8) & 0xFu), float((pk >> 12) & 0xFu)) * sc + bi;
                float4 w1 = float4(float((pk >> 16) & 0xFu), float((pk >> 20) & 0xFu), float((pk >> 24) & 0xFu), float((pk >> 28) & 0xFu)) * sc + bi;
                uint kBase = (g << 6) + (wordInGroup << 3);
                for (uint m = 0; m < 8; m++) {
                    device const half* xm = X + m * p.K + kBase;
                    acc[m] += dot(float4(*(device const half4*)(xm + 0)), w0)
                            + dot(float4(*(device const half4*)(xm + 4)), w1);
                }
            }
        }
        for (uint m = 0; m < 8; m++) {
            float s = simd_sum(acc[m]);
            if (lane == 0 && m < p.M) Y[m * p.N + row] = half(s);
        }
    }

    // ==================== V3 ULTRA-FAST Q2/Q3/Q4 M=8 & M=16 (Register LUT + TG X + half4 FMA) ====================

    kernel void qmm_q2_g64_m16_v3(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        // Pure zero-multiply LUT unpack for 2-bit + BN=64 (16x16 per simdgroup)
        uint sgRowBase = tgId * 64 + sgId * 16;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 4;

        threadgroup half sX[16 * 64];
        threadgroup half sWAll[4 * 16 * 64];
        threadgroup half* sW = sWAll + sgId * (16 * 64);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                *(threadgroup half4*)(sX + mIdx * 64 + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * 64 + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            {
                uint rLocal = lane >> 1;
                uint halfG = lane & 1;
                uint rGlobal = sgRowBase + rLocal;
                threadgroup half4* dst4 = (threadgroup half4*)(sW + rLocal * 64 + halfG * 32);
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    half lut[4] = { bi, bi + sc, bi + sc + sc, bi + sc * half(3.0h) };
                    uint2 pk = *(device const uint2*)(W + rGlobal * wStride + g * 4 + halfG * 2);
                    uint w0 = pk.x, w1 = pk.y;
                    dst4[0] = half4(lut[w0 & 3u], lut[(w0 >> 2) & 3u], lut[(w0 >> 4) & 3u], lut[(w0 >> 6) & 3u]);
                    dst4[1] = half4(lut[(w0 >> 8) & 3u], lut[(w0 >> 10) & 3u], lut[(w0 >> 12) & 3u], lut[(w0 >> 14) & 3u]);
                    dst4[2] = half4(lut[(w0 >> 16) & 3u], lut[(w0 >> 18) & 3u], lut[(w0 >> 20) & 3u], lut[(w0 >> 22) & 3u]);
                    dst4[3] = half4(lut[(w0 >> 24) & 3u], lut[(w0 >> 26) & 3u], lut[(w0 >> 28) & 3u], lut[(w0 >> 30) & 3u]);
                    dst4[4] = half4(lut[w1 & 3u], lut[(w1 >> 2) & 3u], lut[(w1 >> 4) & 3u], lut[(w1 >> 6) & 3u]);
                    dst4[5] = half4(lut[(w1 >> 8) & 3u], lut[(w1 >> 10) & 3u], lut[(w1 >> 12) & 3u], lut[(w1 >> 14) & 3u]);
                    dst4[6] = half4(lut[(w1 >> 16) & 3u], lut[(w1 >> 18) & 3u], lut[(w1 >> 20) & 3u], lut[(w1 >> 22) & 3u]);
                    dst4[7] = half4(lut[(w1 >> 24) & 3u], lut[(w1 >> 26) & 3u], lut[(w1 >> 28) & 3u], lut[(w1 >> 30) & 3u]);
                } else {
                    for (uint i = 0; i < 8; i++) dst4[i] = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 64 + kk, 64);
                simdgroup_load(a1, sX + 8 * 64 + kk, 64);
                simdgroup_load(b0, sW + 0 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * 64 + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    // Ultra-fast M=8 Q2: caches X[8, 512] in TG? No, 8 groups = 512 halfs * 8 tokens = 8 KB in TG!
    // Uses half4 FMA + 4-entry LUT -> ZERO float conversions inside inner loop!
    kernel void qmm_q2_g64_m8_fast(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 4);
        uint sbRow = row * numGroups;

        threadgroup half sX[8 * 512]; // 8 tokens x 8 groups (512 elems) = 8 KB
        float acc[8] = {0,0,0,0,0,0,0,0};
        uint gInWave = lane >> 2;
        uint wordInGroup = lane & 3;
        uint kLocal = (gInWave << 6) + (wordInGroup << 4);

        for (uint gBase = 0; gBase < numGroups; gBase += 8) {
            uint kGlobBase = gBase << 6;
            // Cooperatively load X[8, 512] = 1024 half4s across 128 threads -> 8 half4s per thread!
            for (uint i = tid; i < 1024; i += 128) {
                uint m = i >> 7;
                uint k4 = (i & 127) << 2;
                uint kg = kGlobBase + k4;
                *(threadgroup half4*)(sX + m * 512 + k4) = (kg < p.K) ? *(device const half4*)(X + m * p.K + kg) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = gBase + gInWave;
            if (row < p.N && g < numGroups) {
                half sc = S[sbRow + g];
                half bi = B[sbRow + g];
                half lut[4] = { bi, bi + sc, bi + sc + sc, bi + sc * half(3.0h) };
                uint pk = W[wRow + g * 4 + wordInGroup];
                half4 w0 = half4(lut[pk & 3u], lut[(pk >> 2) & 3u], lut[(pk >> 4) & 3u], lut[(pk >> 6) & 3u]);
                half4 w1 = half4(lut[(pk >> 8) & 3u], lut[(pk >> 10) & 3u], lut[(pk >> 12) & 3u], lut[(pk >> 14) & 3u]);
                half4 w2 = half4(lut[(pk >> 16) & 3u], lut[(pk >> 18) & 3u], lut[(pk >> 20) & 3u], lut[(pk >> 22) & 3u]);
                half4 w3 = half4(lut[(pk >> 24) & 3u], lut[(pk >> 26) & 3u], lut[(pk >> 28) & 3u], lut[(pk >> 30) & 3u]);
                for (uint m = 0; m < 8; m++) {
                    threadgroup const half4* xm = (threadgroup const half4*)(sX + m * 512 + kLocal);
                    half4 sum4 = xm[0] * w0 + xm[1] * w1 + xm[2] * w2 + xm[3] * w3;
                    acc[m] += float(sum4.x) + float(sum4.y) + float(sum4.z) + float(sum4.w);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row < p.N) {
            for (uint m = 0; m < 8; m++) {
                float s = simd_sum(acc[m]);
                if (lane == 0 && m < p.M) Y[m * p.N + row] = half(s);
            }
        }
    }

    kernel void qmm_q4_g64_m8_fast(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 3);
        uint sbRow = row * numGroups;

        threadgroup half sX[8 * 256]; // 8 tokens x 4 groups (256 elems) = 4 KB
        float acc[8] = {0,0,0,0,0,0,0,0};
        uint gInWave = lane >> 3;
        uint wordInGroup = lane & 7;
        uint kLocal = (gInWave << 6) + (wordInGroup << 3);

        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint kGlobBase = gBase << 6;
            for (uint i = tid; i < 512; i += 128) {
                uint m = i >> 6;
                uint k4 = (i & 63) << 2;
                uint kg = kGlobBase + k4;
                *(threadgroup half4*)(sX + m * 256 + k4) = (kg < p.K) ? *(device const half4*)(X + m * p.K + kg) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = gBase + gInWave;
            if (row < p.N && g < numGroups) {
                half sc = S[sbRow + g];
                half bi = B[sbRow + g];
                uint pk = W[wRow + g * 8 + wordInGroup];
                half4 w0 = half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)) * sc + bi;
                half4 w1 = half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) * sc + bi;
                for (uint m = 0; m < 8; m++) {
                    threadgroup const half4* xm = (threadgroup const half4*)(sX + m * 256 + kLocal);
                    half4 sum4 = xm[0] * w0 + xm[1] * w1;
                    acc[m] += float(sum4.x) + float(sum4.y) + float(sum4.z) + float(sum4.w);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row < p.N) {
            for (uint m = 0; m < 8; m++) {
                float s = simd_sum(acc[m]);
                if (lane == 0 && m < p.M) Y[m * p.N + row] = half(s);
            }
        }
    }

    kernel void qmm_q3_g64_m8_fast(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        uint numGroups = p.K >> 6;
        uint wRow = row * ((p.K >> 5) * 3);
        uint sbRow = row * numGroups;

        float acc[8] = {0,0,0,0,0,0,0,0};
        uint gInWave = lane >> 1;
        uint halfG = lane & 1;
        for (uint gBase = 0; gBase < numGroups; gBase += 16) {
            uint g = gBase + gInWave;
            if (row < p.N && g < numGroups) {
                half sc = S[sbRow + g];
                half bi = B[sbRow + g];
                uint base = wRow + (g * 2 + halfG) * 3;
                uint w0 = W[base + 0], w1 = W[base + 1], w2 = W[base + 2];
                half q[32] = {
                    half(w0 & 7u), half((w0 >> 3) & 7u), half((w0 >> 6) & 7u), half((w0 >> 9) & 7u),
                    half((w0 >> 12) & 7u), half((w0 >> 15) & 7u), half((w0 >> 18) & 7u), half((w0 >> 21) & 7u),
                    half((w0 >> 24) & 7u), half((w0 >> 27) & 7u), half(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u), half((w1 >> 1) & 7u),
                    half((w1 >> 4) & 7u), half((w1 >> 7) & 7u), half((w1 >> 10) & 7u), half((w1 >> 13) & 7u),
                    half((w1 >> 16) & 7u), half((w1 >> 19) & 7u), half((w1 >> 22) & 7u), half((w1 >> 25) & 7u),
                    half((w1 >> 28) & 7u), half(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u), half((w2 >> 2) & 7u), half((w2 >> 5) & 7u),
                    half((w2 >> 8) & 7u), half((w2 >> 11) & 7u), half((w2 >> 14) & 7u), half((w2 >> 17) & 7u),
                    half((w2 >> 20) & 7u), half((w2 >> 23) & 7u), half((w2 >> 26) & 7u), half((w2 >> 29) & 7u)
                };
                uint kBase = (g << 6) + (halfG << 5);
                for (uint m = 0; m < 8; m++) {
                    device const half* xm = X + m * p.K + kBase;
                    half sx = 0, sqx = 0;
                    for (uint j = 0; j < 32; j++) {
                        half xv = xm[j];
                        sx += xv;
                        sqx += q[j] * xv;
                    }
                    acc[m] += float(sqx * sc + sx * bi);
                }
            }
        }
        if (row < p.N) {
            for (uint m = 0; m < 8; m++) {
                float s = simd_sum(acc[m]);
                if (lane == 0 && m < p.M) Y[m * p.N + row] = half(s);
            }
        }
    }

    // Bank-conflict-free stride-72 simdgroup_matrix Q2 M=16 + 4-way double-unrolled MMA
    kernel void qmm_q2_g64_m16_pad(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        // Stride 72 (64 + 8 padding) breaks all 32-bank power-of-2 conflicts on M6!
        constexpr uint STRIDE = 72;
        uint sgRowBase = tgId * 64 + sgId * 16;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 4;

        threadgroup half sX[16 * STRIDE];
        threadgroup half sWAll[4 * 16 * STRIDE];
        threadgroup half* sW = sWAll + sgId * (16 * STRIDE);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                *(threadgroup half4*)(sX + mIdx * STRIDE + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                *(threadgroup half4*)(sX + mIdx * STRIDE + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
            }
            {
                uint rLocal = lane >> 1;
                uint halfG = lane & 1;
                uint rGlobal = sgRowBase + rLocal;
                threadgroup half4* dst4 = (threadgroup half4*)(sW + rLocal * STRIDE + halfG * 32);
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    half lut[4] = { bi, bi + sc, bi + sc + sc, bi + sc * half(3.0h) };
                    uint2 pk = *(device const uint2*)(W + rGlobal * wStride + g * 4 + halfG * 2);
                    uint w0 = pk.x, w1 = pk.y;
                    dst4[0] = half4(lut[w0 & 3u], lut[(w0 >> 2) & 3u], lut[(w0 >> 4) & 3u], lut[(w0 >> 6) & 3u]);
                    dst4[1] = half4(lut[(w0 >> 8) & 3u], lut[(w0 >> 10) & 3u], lut[(w0 >> 12) & 3u], lut[(w0 >> 14) & 3u]);
                    dst4[2] = half4(lut[(w0 >> 16) & 3u], lut[(w0 >> 18) & 3u], lut[(w0 >> 20) & 3u], lut[(w0 >> 22) & 3u]);
                    dst4[3] = half4(lut[(w0 >> 24) & 3u], lut[(w0 >> 26) & 3u], lut[(w0 >> 28) & 3u], lut[(w0 >> 30) & 3u]);
                    dst4[4] = half4(lut[w1 & 3u], lut[(w1 >> 2) & 3u], lut[(w1 >> 4) & 3u], lut[(w1 >> 6) & 3u]);
                    dst4[5] = half4(lut[(w1 >> 8) & 3u], lut[(w1 >> 10) & 3u], lut[(w1 >> 12) & 3u], lut[(w1 >> 14) & 3u]);
                    dst4[6] = half4(lut[(w1 >> 16) & 3u], lut[(w1 >> 18) & 3u], lut[(w1 >> 20) & 3u], lut[(w1 >> 22) & 3u]);
                    dst4[7] = half4(lut[(w1 >> 24) & 3u], lut[(w1 >> 26) & 3u], lut[(w1 >> 28) & 3u], lut[(w1 >> 30) & 3u]);
                } else {
                    for (uint i = 0; i < 8; i++) dst4[i] = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sW + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    // Ultra-fast zero-TG-memory, zero-barrier Q2 M=8 kernel (8 elems/lane via ushort + L1-cached X + pure half4 FMA!)
    kernel void qmm_q2_g64_m8_ultra(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        device const ushort* W16 = (device const ushort*)W;
        uint wRow16 = row * (p.K >> 3); // 8 ushort per 64-elem group!
        uint sbRow = row * numGroups;

        float acc[8] = {0,0,0,0,0,0,0,0};
        // 8 lanes per group -> 32 lanes cover 4 groups (256 elems) per iter, ZERO barriers, ZERO TG mem!
        uint gInWave = lane >> 3;      // 0..3
        uint subInGroup = lane & 7;    // 0..7 -> 1 ushort = 8 2-bit weights!
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                half sc = S[sbRow + g];
                half bi = B[sbRow + g];
                ushort pk = W16[wRow16 + g * 8 + subInGroup];
                half4 w0 = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                half4 w1 = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                uint kBase = (g << 6) + (subInGroup << 3);
                for (uint m = 0; m < 8; m++) {
                    device const half* xm = X + m * p.K + kBase;
                    half4 sum4 = (*(device const half4*)(xm)) * w0 + (*(device const half4*)(xm + 4)) * w1;
                    acc[m] += float(sum4.x + sum4.y) + float(sum4.z + sum4.w);
                }
            }
        }
        for (uint m = 0; m < 8; m++) {
            float s = simd_sum(acc[m]);
            if (lane == 0 && m < p.M) Y[m * p.N + row] = half(s);
        }
    }

    // 4-row-per-simdgroup X-reuse Q2 M=8 kernel: loads X[0..7] ONCE and multiplies 4 weight rows in registers!
    kernel void qmm_q2_g64_m8_4row(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= p.N) return;
        uint numGroups = p.K >> 6;
        device const ushort* W16 = (device const ushort*)W;
        uint wStride16 = p.K >> 3;

        half acc0[8] = {0,0,0,0,0,0,0,0};
        half acc1[8] = {0,0,0,0,0,0,0,0};
        half acc2[8] = {0,0,0,0,0,0,0,0};
        half acc3[8] = {0,0,0,0,0,0,0,0};
        // Wait: accumulate in float for zero fp16 overflow over K=6656!
        float f0[8] = {0,0,0,0,0,0,0,0};
        float f1[8] = {0,0,0,0,0,0,0,0};
        float f2[8] = {0,0,0,0,0,0,0,0};
        float f3[8] = {0,0,0,0,0,0,0,0};
        (void)acc0; (void)acc1; (void)acc2; (void)acc3;

        uint gInWave = lane >> 3;
        uint sub = lane & 7;
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint wOff = g * 8 + sub;
                uint kBase = (g << 6) + (sub << 3);

                // Unpack 4 rows' 8 weights each (only 4 ushort reads!)
                half4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
                {
                    uint r = row0;
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r0a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r0b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }
                {
                    uint r = min(row0 + 1, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r1a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r1b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }
                {
                    uint r = min(row0 + 2, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r2a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r2b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }
                {
                    uint r = min(row0 + 3, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r3a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r3b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }

                // Load each token's X ONCE and reuse across all 4 weight rows!
                for (uint m = 0; m < 8; m++) {
                    device const half* xm = X + m * p.K + kBase;
                    half4 xa = *(device const half4*)(xm);
                    half4 xb = *(device const half4*)(xm + 4);
                    half4 t0 = xa * r0a + xb * r0b;
                    half4 t1 = xa * r1a + xb * r1b;
                    half4 t2 = xa * r2a + xb * r2b;
                    half4 t3 = xa * r3a + xb * r3b;
                    f0[m] += float(t0.x + t0.y) + float(t0.z + t0.w);
                    f1[m] += float(t1.x + t1.y) + float(t1.z + t1.w);
                    f2[m] += float(t2.x + t2.y) + float(t2.z + t2.w);
                    f3[m] += float(t3.x + t3.y) + float(t3.z + t3.w);
                }
            }
        }
        for (uint m = 0; m < 8; m++) {
            float s0 = simd_sum(f0[m]);
            float s1 = simd_sum(f1[m]);
            float s2 = simd_sum(f2[m]);
            float s3 = simd_sum(f3[m]);
            if (lane == 0 && m < p.M) {
                Y[m * p.N + row0] = half(s0);
                if (row0 + 1 < p.N) Y[m * p.N + row0 + 1] = half(s1);
                if (row0 + 2 < p.N) Y[m * p.N + row0 + 2] = half(s2);
                if (row0 + 3 < p.N) Y[m * p.N + row0 + 3] = half(s3);
            }
        }
    }
    """
}
