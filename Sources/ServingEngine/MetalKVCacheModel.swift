// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Engine
import Foundation
import HybridEngine
import Metal
import MetalPerformanceShaders
import Reference

/// Fast KV-cached Metal GPU target model supporting BOTH single-token decode (`N = 1`)
/// and batched parallel speculative verification (`N = K + 1` tokens in ONE GPU pass).
public final class MetalKVCacheModel: @unchecked Sendable {
    public let config: LMModelConfig
    public let maxSeq: Int
    public let maxBatchTokens: Int
    public let device: MTLDevice
    private let queue: MTLCommandQueue

    private let pEmbedGather: MTLComputePipelineState
    private let pRMSFwd: MTLComputePipelineState
    private let pKVAppendAttn: MTLComputePipelineState
    private let pSwiGLUFwd: MTLComputePipelineState
    private let pAdd2: MTLComputePipelineState
    private let pArgmax: MTLComputePipelineState

    private let wEmbed: MTLBuffer
    private let wFinalGamma: MTLBuffer
    private let wLMHead: MTLBuffer

    private struct LayerBufs {
        let gammaAttn: MTLBuffer
        let wq: MTLBuffer
        let wk: MTLBuffer
        let wv: MTLBuffer
        let wo: MTLBuffer
        let gammaFFN: MTLBuffer
        let w1: MTLBuffer
        let w3: MTLBuffer
        let w2: MTLBuffer
        // KV cache: [maxSeq, D] fp16
        let kCache: MTLBuffer
        let vCache: MTLBuffer
    }
    private let layers: [LayerBufs]

    // Scratch buffers sized for up to `maxBatchTokens` tokens at once
    private let bufTokens: MTLBuffer
    private let bufX: MTLBuffer
    private let bufXn: MTLBuffer
    private let bufQ: MTLBuffer
    private let bufK: MTLBuffer
    private let bufV: MTLBuffer
    private let bufAttnOut: MTLBuffer
    private let bufTmpD: MTLBuffer
    private let bufH1: MTLBuffer
    private let bufH3: MTLBuffer
    private let bufGate: MTLBuffer
    private let bufLogits: MTLBuffer
    private let bufArgmaxOut: MTLBuffer

    public init(config: LMModelConfig, weights: FullLMWeights, maxSeq: Int = 512, maxBatchTokens: Int = 16) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw EngineError.invalidInput(detail: "Metal device unavailable")
        }
        self.config = config
        self.maxSeq = maxSeq
        self.maxBatchTokens = maxBatchTokens
        self.device = dev
        self.queue = q

        let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw EngineError.invalidInput(detail: "Missing MSL function \(name)")
            }
            return try dev.makeComputePipelineState(function: fn)
        }
        pEmbedGather = try pipe("kv_embed_gather_f16")
        pRMSFwd = try pipe("kv_rmsnorm_f16")
        pKVAppendAttn = try pipe("kv_append_and_attn_f16")
        pSwiGLUFwd = try pipe("kv_swiglu_f16")
        pAdd2 = try pipe("kv_add2_f16")
        pArgmax = try pipe("kv_argmax_f16")

        let d = config.dim, h = config.hidden, v = config.vocabSize

        func alloc(_ bytes: Int) throws -> MTLBuffer {
            guard let b = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw EngineError.invalidInput(detail: "Metal buffer alloc failed")
            }
            return b
        }
        func uploadF16(_ src: [Float]) throws -> MTLBuffer {
            let b = try alloc(src.count * 2)
            src.withUnsafeBufferPointer { sPtr in
                var sBuf = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: sPtr.baseAddress!), height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 4)
                var dBuf = vImage_Buffer(data: b.contents(), height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 2)
                vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
            }
            return b
        }
        func uploadF32(_ src: [Float]) throws -> MTLBuffer {
            let b = try alloc(src.count * 4)
            src.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: src.count * 4) }
            return b
        }

        wEmbed = try uploadF16(weights.embed)
        wFinalGamma = try uploadF32(weights.finalGamma)
        wLMHead = try uploadF16(weights.lmHead)

        var lbs: [LayerBufs] = []
        for l in 0..<config.numLayers {
            let bw = weights.layers[l]
            lbs.append(LayerBufs(
                gammaAttn: try uploadF32(bw.gammaAttn),
                wq: try uploadF16(bw.wq), wk: try uploadF16(bw.wk),
                wv: try uploadF16(bw.wv), wo: try uploadF16(bw.wo),
                gammaFFN: try uploadF32(bw.gammaFFN),
                w1: try uploadF16(bw.w1), w3: try uploadF16(bw.w3), w2: try uploadF16(bw.w2),
                kCache: try alloc(maxSeq * d * 2),
                vCache: try alloc(maxSeq * d * 2)
            ))
        }
        self.layers = lbs

        bufTokens = try alloc(maxBatchTokens * 4)
        bufX = try alloc(maxBatchTokens * d * 2)
        bufXn = try alloc(maxBatchTokens * d * 2)
        bufQ = try alloc(maxBatchTokens * d * 2)
        bufK = try alloc(maxBatchTokens * d * 2)
        bufV = try alloc(maxBatchTokens * d * 2)
        bufAttnOut = try alloc(maxBatchTokens * d * 2)
        bufTmpD = try alloc(maxBatchTokens * d * 2)
        bufH1 = try alloc(maxBatchTokens * h * 2)
        bufH3 = try alloc(maxBatchTokens * h * 2)
        bufGate = try alloc(maxBatchTokens * h * 2)
        bufLogits = try alloc(maxBatchTokens * v * 2)
        bufArgmaxOut = try alloc(maxBatchTokens * 4)
    }

    private func mat(_ buf: MTLBuffer, rows: Int, cols: Int) -> MPSMatrix {
        MPSMatrix(buffer: buf, descriptor: MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: cols * 2, dataType: .float16))
    }

    private func dispatch1D(_ enc: MTLComputeCommandEncoder, _ pipe: MTLComputePipelineState, count: Int) {
        enc.setComputePipelineState(pipe)
        let tg = min(pipe.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    /// Evaluates `tokens` placed at cache positions `startPos ..< startPos + tokens.count` in ONE Metal command buffer.
    /// Returns the greedy argmax token ID for each input position (and optionally full fp32 logits).
    public func forwardStep(tokens: [Int], startPos: Int, returnLogits: Bool = false) throws -> (argmax: [Int], logits: [Float]?) {
        let n = tokens.count
        guard n > 0 && n <= maxBatchTokens && startPos + n <= maxSeq else {
            throw EngineError.invalidInput(detail: "Invalid KV step: n=\(n), startPos=\(startPos), maxSeq=\(maxSeq)")
        }
        let d = config.dim, h = config.hidden, v = config.vocabSize
        let heads = config.heads, hd = d / heads

        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: n)
        for i in 0..<n { tokPtr[i] = UInt32(tokens[i]) }

        let mmDD = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: true, resultRows: n, resultColumns: d, interiorColumns: d, alpha: 1, beta: 0)
        let mmHD = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: true, resultRows: n, resultColumns: h, interiorColumns: d, alpha: 1, beta: 0)
        let mmDH = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: true, resultRows: n, resultColumns: d, interiorColumns: h, alpha: 1, beta: 0)
        let mmHead = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: true, resultRows: n, resultColumns: v, interiorColumns: d, alpha: 1, beta: 0)

        guard let cb = queue.makeCommandBuffer() else {
            throw EngineError.invalidInput(detail: "Failed creating Metal command buffer")
        }

        // Embed
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(n), UInt32(d))
            enc.setBuffer(bufTokens, offset: 0, index: 0)
            enc.setBuffer(wEmbed, offset: 0, index: 1)
            enc.setBuffer(bufX, offset: 0, index: 2)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
            dispatch1D(enc, pEmbedGather, count: n * d)
            enc.endEncoding()
        }

        for l in 0..<config.numLayers {
            let lb = layers[l]
            // Pre-attn RMSNorm
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var p = (UInt32(n), UInt32(d), config.rmsEps)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.gammaAttn, offset: 0, index: 1)
                enc.setBuffer(bufXn, offset: 0, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                dispatch1D(enc, pRMSFwd, count: n)
                enc.endEncoding()
            }
            let mXn = mat(bufXn, rows: n, cols: d)
            mmDD.encode(commandBuffer: cb, leftMatrix: mXn, rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(bufQ, rows: n, cols: d))
            mmDD.encode(commandBuffer: cb, leftMatrix: mXn, rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(bufK, rows: n, cols: d))
            mmDD.encode(commandBuffer: cb, leftMatrix: mXn, rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(bufV, rows: n, cols: d))

            // Append K/V to cache at [startPos ..< startPos+n] + causal attention over [0 ..< startPos+i]
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var p = (UInt32(n), UInt32(startPos), UInt32(heads), UInt32(hd), Float(1.0 / sqrt(Float(hd))))
                enc.setBuffer(bufQ, offset: 0, index: 0)
                enc.setBuffer(bufK, offset: 0, index: 1)
                enc.setBuffer(bufV, offset: 0, index: 2)
                enc.setBuffer(lb.kCache, offset: 0, index: 3)
                enc.setBuffer(lb.vCache, offset: 0, index: 4)
                enc.setBuffer(bufAttnOut, offset: 0, index: 5)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 6)
                dispatch1D(enc, pKVAppendAttn, count: n * heads)
                enc.endEncoding()
            }

            // Wo + residual
            mmDD.encode(commandBuffer: cb, leftMatrix: mat(bufAttnOut, rows: n, cols: d), rightMatrix: mat(lb.wo, rows: d, cols: d), resultMatrix: mat(bufTmpD, rows: n, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var cnt = UInt32(n * d)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBytes(&cnt, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: n * d)

                var p = (UInt32(n), UInt32(d), config.rmsEps)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.gammaFFN, offset: 0, index: 1)
                enc.setBuffer(bufXn, offset: 0, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                dispatch1D(enc, pRMSFwd, count: n)
                enc.endEncoding()
            }

            // SwiGLU FFN + residual
            mmHD.encode(commandBuffer: cb, leftMatrix: mXn, rightMatrix: mat(lb.w1, rows: h, cols: d), resultMatrix: mat(bufH1, rows: n, cols: h))
            mmHD.encode(commandBuffer: cb, leftMatrix: mXn, rightMatrix: mat(lb.w3, rows: h, cols: d), resultMatrix: mat(bufH3, rows: n, cols: h))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var cnt = UInt32(n * h)
                enc.setBuffer(bufH1, offset: 0, index: 0)
                enc.setBuffer(bufH3, offset: 0, index: 1)
                enc.setBuffer(bufGate, offset: 0, index: 2)
                enc.setBytes(&cnt, length: 4, index: 3)
                dispatch1D(enc, pSwiGLUFwd, count: n * h)
                enc.endEncoding()
            }
            mmDH.encode(commandBuffer: cb, leftMatrix: mat(bufGate, rows: n, cols: h), rightMatrix: mat(lb.w2, rows: d, cols: h), resultMatrix: mat(bufTmpD, rows: n, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var cnt = UInt32(n * d)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBytes(&cnt, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: n * d)
                enc.endEncoding()
            }
        }

        // Final RMSNorm + LM Head + GPU Argmax
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(n), UInt32(d), config.rmsEps)
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(wFinalGamma, offset: 0, index: 1)
            enc.setBuffer(bufXn, offset: 0, index: 2)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
            dispatch1D(enc, pRMSFwd, count: n)
            enc.endEncoding()
        }
        mmHead.encode(commandBuffer: cb, leftMatrix: mat(bufXn, rows: n, cols: d), rightMatrix: mat(wLMHead, rows: v, cols: d), resultMatrix: mat(bufLogits, rows: n, cols: v))
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(n), UInt32(v))
            enc.setBuffer(bufLogits, offset: 0, index: 0)
            enc.setBuffer(bufArgmaxOut, offset: 0, index: 1)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 2)
            dispatch1D(enc, pArgmax, count: n)
            enc.endEncoding()
        }

        cb.commit()
        cb.waitUntilCompleted()

        let argPtr = bufArgmaxOut.contents().bindMemory(to: UInt32.self, capacity: n)
        let argmax = (0..<n).map { Int(argPtr[$0]) }
        if !returnLogits { return (argmax, nil) }

        var logitsOut = [Float](repeating: 0, count: n * v)
        logitsOut.withUnsafeMutableBufferPointer { dst in
            var sBuf = vImage_Buffer(data: bufLogits.contents(), height: 1, width: vImagePixelCount(n * v), rowBytes: n * v * 2)
            var dBuf = vImage_Buffer(data: dst.baseAddress!, height: 1, width: vImagePixelCount(n * v), rowBytes: n * v * 4)
            vImageConvert_Planar16FtoPlanarF(&sBuf, &dBuf, 0)
        }
        return (argmax, logitsOut)
    }

    private static let mslSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct Dim2 { uint N; uint D; };
    struct RMSP { uint N; uint D; float eps; };
    struct KVP { uint N; uint startPos; uint H; uint HD; float scale; };

    kernel void kv_embed_gather_f16(
        device const uint* tokens [[buffer(0)]],
        device const half* embed [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant Dim2& p [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= p.N * p.D) return;
        uint i = gid / p.D;
        uint c = gid % p.D;
        out[gid] = embed[tokens[i] * p.D + c];
    }

    kernel void kv_rmsnorm_f16(
        device const half* x [[buffer(0)]],
        device const float* gamma [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant RMSP& p [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= p.N) return;
        uint base = i * p.D;
        float ss = 0.0f;
        for (uint c = 0; c < p.D; c++) {
            float v = float(x[base + c]);
            ss += v * v;
        }
        float r = rsqrt(ss / float(p.D) + p.eps);
        for (uint c = 0; c < p.D; c++) out[base + c] = half(float(x[base + c]) * r * gamma[c]);
    }

    kernel void kv_append_and_attn_f16(
        device const half* Q [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device half* kCache [[buffer(3)]],
        device half* vCache [[buffer(4)]],
        device half* out [[buffer(5)]],
        constant KVP& p [[buffer(6)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= p.N * p.H) return;
        uint i = gid / p.H;
        uint h = gid % p.H;
        uint D = p.H * p.HD;
        uint pos = p.startPos + i;

        // Write K, V for this token & head into KV cache
        uint srcBase = i * D + h * p.HD;
        uint dstBase = pos * D + h * p.HD;
        for (uint u = 0; u < p.HD; u++) {
            kCache[dstBase + u] = K[srcBase + u];
            vCache[dstBase + u] = V[srcBase + u];
        }
        threadgroup_barrier(mem_flags::mem_device);

        // Single-pass Flash-style online softmax over 0 .. pos (zero redundant K dot products!)
        float m = -1e30f;
        float l = 0.0f;
        float acc[128];
        for (uint u = 0; u < p.HD; u++) acc[u] = 0.0f;

        for (uint j = 0; j <= pos; j++) {
            uint kvBase = j * D + h * p.HD;
            float dot = 0.0f;
            for (uint u = 0; u < p.HD; u++) dot += float(Q[srcBase + u]) * float(kCache[kvBase + u]);
            float sc = dot * p.scale;
            float mNew = max(m, sc);
            float alpha = exp(m - mNew);
            float beta = exp(sc - mNew);
            l = l * alpha + beta;
            for (uint u = 0; u < p.HD; u++) {
                acc[u] = acc[u] * alpha + beta * float(vCache[kvBase + u]);
            }
            m = mNew;
        }
        float invL = 1.0f / l;
        for (uint u = 0; u < p.HD; u++) out[srcBase + u] = half(acc[u] * invL);
    }

    kernel void kv_swiglu_f16(
        device const half* h1 [[buffer(0)]],
        device const half* h3 [[buffer(1)]],
        device half* gate [[buffer(2)]],
        constant uint& n [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n) return;
        float v1 = float(h1[i]);
        gate[i] = half((v1 / (1.0f + exp(-v1))) * float(h3[i]));
    }

    kernel void kv_add2_f16(
        device const half* a [[buffer(0)]],
        device const half* b [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant uint& n [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n) return;
        out[i] = half(float(a[i]) + float(b[i]));
    }

    kernel void kv_argmax_f16(
        device const half* logits [[buffer(0)]],
        device uint* argmaxOut [[buffer(1)]],
        constant Dim2& p [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= p.N) return;
        uint base = i * p.D;
        uint bestIdx = 0;
        float bestVal = -1e30f;
        for (uint v = 0; v < p.D; v++) {
            float lv = float(logits[base + v]);
            if (lv > bestVal) { bestVal = lv; bestIdx = v; }
        }
        argmaxOut[i] = bestIdx;
    }
    """
}
