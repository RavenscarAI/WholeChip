// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Engine
import Foundation
import Metal
import MetalPerformanceShaders
import Reference

/// Native Metal GPU Transformer (`MPSMatrixMultiplication` fp16 + runtime-compiled MSL kernels).
/// Weight layout is identical to `FullLMWeights` (`[out, in]` row-major) so GPU and ANE share
/// weights and gradients with zero transposes.
public final class MetalGPUTransformer: @unchecked Sendable {
    public let config: LMModelConfig
    public let batchSize: Int
    public let useFP8: Bool
    public let device: MTLDevice
    private let queue: MTLCommandQueue

    private static let hardwareFP8Cache: Bool = {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue(),
              let ver41 = MTLLanguageVersion(rawValue: 0x40001)
        else { return false }
        let opts = MTLCompileOptions()
        opts.languageVersion = ver41
        let probe = """
        #include <metal_stdlib>
        #include <metal_packed_numeric>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        kernel void p_fp8(device uchar* a [[buffer(0)]], device uchar* b [[buffer(1)]], device half* c [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]]) {
            auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(1024, 1024));
            auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(1024, 1024));
            auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(1024, 1024));
            constexpr auto desc = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true);
            matmul2d<desc, execution_simdgroups<4>> op;
            auto mA = A.template slice<dynamic_extent, 64>(0, int(tgid.y) * 64);
            auto mB = B.template slice<dynamic_extent, 128>(0, int(tgid.x) * 128);
            auto mC = C.template slice<128, 64>(int(tgid.x) * 128, int(tgid.y) * 64);
            op.run(mA, mB, mC);
        }
        kernel void p_fp16(device half* a [[buffer(0)]], device half* b [[buffer(1)]], device half* c [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]]) {
            auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(1024, 1024));
            auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(1024, 1024));
            auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(1024, 1024));
            constexpr auto desc = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true);
            matmul2d<desc, execution_simdgroups<4>> op;
            auto mA = A.template slice<dynamic_extent, 64>(0, int(tgid.y) * 64);
            auto mB = B.template slice<dynamic_extent, 128>(0, int(tgid.x) * 128);
            auto mC = C.template slice<128, 64>(int(tgid.x) * 128, int(tgid.y) * 64);
            op.run(mA, mB, mC);
        }
        """
        guard let lib = try? dev.makeLibrary(source: probe, options: opts),
              let f8 = lib.makeFunction(name: "p_fp8"),
              let f16 = lib.makeFunction(name: "p_fp16"),
              let p8 = try? dev.makeComputePipelineState(function: f8),
              let p16 = try? dev.makeComputePipelineState(function: f16),
              let a = dev.makeBuffer(length: 1024 * 1024 * 2, options: .storageModeShared),
              let b = dev.makeBuffer(length: 1024 * 1024 * 2, options: .storageModeShared),
              let c = dev.makeBuffer(length: 1024 * 1024 * 2, options: .storageModeShared)
        else { return false }
        memset(a.contents(), 0x38, a.length)
        memset(b.contents(), 0x38, b.length)
        let grid = MTLSize(width: 1024 / 128, height: 1024 / 64, depth: 1)
        let tg = MTLSize(width: 128, height: 1, depth: 1)
        func measure(_ pipe: MTLComputePipelineState) -> Double {
            // 1 warmup + 6 timed dispatches in a single command buffer
            if let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() {
                enc.setComputePipelineState(pipe)
                enc.setBuffer(a, offset: 0, index: 0); enc.setBuffer(b, offset: 0, index: 1); enc.setBuffer(c, offset: 0, index: 2)
                enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            if let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() {
                enc.setComputePipelineState(pipe)
                enc.setBuffer(a, offset: 0, index: 0); enc.setBuffer(b, offset: 0, index: 1); enc.setBuffer(c, offset: 0, index: 2)
                for _ in 0..<6 { enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg) }
                enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                if cb.error != nil { return .infinity }
            }
            return Double(DispatchTime.now().uptimeNanoseconds - t0)
        }
        let t16 = measure(p16)
        let t8 = measure(p8)
        // Require measurable hardware acceleration (>=1.15x over FP16 matmul2d) so pre-M6 GPUs
        // without hardware FP8 acceleration (e.g. M4/M5) stay on FP16.
        return t8.isFinite && t16.isFinite && t8 > 0 && (t16 / t8) >= 1.15
    }()

    /// Returns true if the current Apple Silicon GPU both compiles Metal 4.1 FP8 E4M3 `matmul2d` AND
    /// accelerates it measurably faster (`>= 1.15x`) than identical FP16 `matmul2d` (preventing slow
    /// non-accelerated FP8 fallback on pre-M6 GPUs).
    public static func supportsHardwareFP8() -> Bool {
        hardwareFP8Cache
    }

    // Compiled MSL compute pipelines
    private let pEmbedGather: MTLComputePipelineState
    private let pEmbedScatter: MTLComputePipelineState
    private let pRMSFwd: MTLComputePipelineState
    private let pRMSBwdDX: MTLComputePipelineState
    private let pRMSBwdDG: MTLComputePipelineState
    private let pAttnFwd: MTLComputePipelineState
    private let pAttnBwdDQ: MTLComputePipelineState
    private let pAttnBwdDKV: MTLComputePipelineState
    private let pBSHDToBHSD: MTLComputePipelineState
    private let pBHSDToBSHD: MTLComputePipelineState
    private let pCausalSoftmax: MTLComputePipelineState
    private let pSoftmaxBwdDS: MTLComputePipelineState
    private let pSwiGLUFwd: MTLComputePipelineState
    private let pSwiGLUBwd: MTLComputePipelineState
    private let pAddInPlace: MTLComputePipelineState
    private let pAdd2: MTLComputePipelineState
    private let pCELossGrad: MTLComputePipelineState
    private let pDistillGrad: MTLComputePipelineState
    private let pF32ToF16: MTLComputePipelineState
    private let pF16ToF32: MTLComputePipelineState
    private let pZeroBuf: MTLComputePipelineState
    private let pAdamWF32ToF16: MTLComputePipelineState
    private let pAdamWF32: MTLComputePipelineState
    private let pFlashFwdHD64: MTLComputePipelineState
    private let pFlashBwdPrepHD64: MTLComputePipelineState
    private let pFlashBwdAllHD64: MTLComputePipelineState
    private let pF32ToF16Vec4: MTLComputePipelineState
    private let useFlashHD64: Bool

    // Weight buffers on GPU (fp16 for MPS GEMMs; gammas in fp32)
    private var wEmbed: MTLBuffer
    private var wFinalGamma: MTLBuffer
    private var wLMHead: MTLBuffer

    // Optional GPU-resident fp32 master weights + AdamW moments (lazily allocated for GPU/Hybrid training)
    private struct GPUAdamLayer {
        var gaM: MTLBuffer; var gaV: MTLBuffer
        var wqF32: MTLBuffer; var wqM: MTLBuffer; var wqV: MTLBuffer
        var wkF32: MTLBuffer; var wkM: MTLBuffer; var wkV: MTLBuffer
        var wvF32: MTLBuffer; var wvM: MTLBuffer; var wvV: MTLBuffer
        var woF32: MTLBuffer; var woM: MTLBuffer; var woV: MTLBuffer
        var gfM: MTLBuffer; var gfV: MTLBuffer
        var w1F32: MTLBuffer; var w1M: MTLBuffer; var w1V: MTLBuffer
        var w3F32: MTLBuffer; var w3M: MTLBuffer; var w3V: MTLBuffer
        var w2F32: MTLBuffer; var w2M: MTLBuffer; var w2V: MTLBuffer
    }
    private struct GPUAdamState {
        var embedF32: MTLBuffer; var embedM: MTLBuffer; var embedV: MTLBuffer
        var finalGammaM: MTLBuffer; var finalGammaV: MTLBuffer
        var lmHeadF32: MTLBuffer; var lmHeadM: MTLBuffer; var lmHeadV: MTLBuffer
        var layers: [GPUAdamLayer]
        var nonFiniteFlag: MTLBuffer
    }
    private var gpuAdam: GPUAdamState?

    // Optional Metal 4.1 Hardware FP8 E4M3 NAX mixed-precision state (32-38.6 TFLOPS on Apple M6!)
    private struct FP8LayerBuffers {
        var wQKV: MTLBuffer; var wo: MTLBuffer
        var w13: MTLBuffer; var w2: MTLBuffer
        var xn1: MTLBuffer; var attnOut: MTLBuffer; var xn2: MTLBuffer; var gate: MTLBuffer
    }
    private struct FP8State {
        let pAmaxF16: MTLComputePipelineState
        let pQuantF16: MTLComputePipelineState
        let pTransposeFP8: MTLComputePipelineState
        let pNT_64x128: MTLComputePipelineState
        let pNT_64x64: MTLComputePipelineState
        let pNT_Res_64x128: MTLComputePipelineState
        let pNT_Res_64x64: MTLComputePipelineState
        let pNN_64x128: MTLComputePipelineState
        let pNN_64x64: MTLComputePipelineState
        let pTN_64x128: MTLComputePipelineState
        let pTN_64x64: MTLComputePipelineState
        let pCELossGradFP8: MTLComputePipelineState
        let pDistillGradFP8: MTLComputePipelineState
        let pAdamWF32ToFP8Vec4: MTLComputePipelineState
        let pAdamWF32ToF16BF16Vec4: MTLComputePipelineState
        let pFinalizeWeightScales: MTLComputePipelineState
        let pFinalizeActScales: MTLComputePipelineState
        let pRMSFwdFP8: MTLComputePipelineState
        let pRMSBwdDXFP8: MTLComputePipelineState
        let pRMSBwdDXResFP8: MTLComputePipelineState
        let pSwiGLUFwdH13F16: MTLComputePipelineState
        let pSwiGLUBwdH13F16: MTLComputePipelineState
        let pSwiGLUFwdH13FP8: MTLComputePipelineState
        let pSwiGLUBwdH13FP8: MTLComputePipelineState
        let pNAXFlashFwdHD64: MTLComputePipelineState
        let pNAXFlashBwdHD64: MTLComputePipelineState
        let pF32ToFP8QKVdQ: MTLComputePipelineState
        let pF32ToF16QKVdQ: MTLComputePipelineState
        var hasDelayedActScales: Bool = false

        var wLMHead: MTLBuffer
        var wLMHeadT: MTLBuffer
        var bufXNorm: MTLBuffer
        var bufDLogits: MTLBuffer
        var bufGradD0: MTLBuffer
        var bufGradQKV: MTLBuffer
        var bufGradH13: MTLBuffer
        var layers: [FP8LayerBuffers]

        // Per-tensor amax & scale pools (weight slots: numLayers*7 + 2; act/grad slots: numLayers*11 + 5)
        var bufWeightAmax: MTLBuffer
        var bufWeightScales: MTLBuffer
        var bufActAmax: MTLBuffer
        var bufActScales: MTLBuffer
        let weightSlotCount: Int
        let actSlotCount: Int
    }
    private var fp8: FP8State?
    private var fp16WeightsDirty = false

    private struct LayerBuffers {
        var gammaAttn: MTLBuffer
        var wq: MTLBuffer
        var wk: MTLBuffer
        var wv: MTLBuffer
        var wo: MTLBuffer
        var gammaFFN: MTLBuffer
        var w1: MTLBuffer
        var w3: MTLBuffer
        var w2: MTLBuffer
        // Activation cache for backward (qkv packs [q,k,v] or [T,3D]; h13 packs [h1,h3] or [T,2H])
        var x: MTLBuffer
        var xn1: MTLBuffer
        var invRms1: MTLBuffer
        var qkv: MTLBuffer
        var probs: MTLBuffer
        var lse: MTLBuffer
        var attnOut: MTLBuffer
        var x2: MTLBuffer
        var xn2: MTLBuffer
        var invRms2: MTLBuffer
        var h13: MTLBuffer
        var gate: MTLBuffer
        // Gradients (fp32 for accumulation accuracy; dWqkv=[dWq;dWk;dWv], dW13=[dW1;dW3])
        var dGammaAttn: MTLBuffer
        var dWqkv: MTLBuffer
        var dWo: MTLBuffer
        var dGammaFFN: MTLBuffer
        var dW13: MTLBuffer
        var dW2: MTLBuffer
    }
    private var layerBufs: [LayerBuffers] = []

    // Scratch buffers
    private var bufTokens: MTLBuffer
    private var bufTargets: MTLBuffer
    private var bufXCur: MTLBuffer
    private var bufXNorm: MTLBuffer
    private var bufInvRmsFinal: MTLBuffer
    private var bufLogits: MTLBuffer
    private var bufTeacherLogits: MTLBuffer?
    private var bufTeacherHidden: MTLBuffer?
    private var wTeacherLMHead: MTLBuffer?
    private var wTeacherLMHeadFP8: MTLBuffer?
    private var bufTeacherHiddenFP8: MTLBuffer?
    private var bufLosses: MTLBuffer
    private var bufDLogits: MTLBuffer
    private var bufDY: MTLBuffer
    private var bufDX2: MTLBuffer
    private var bufDXn2: MTLBuffer
    private var bufDGate: MTLBuffer
    private var bufDH13: MTLBuffer
    private var bufDAttnOut: MTLBuffer
    private var bufDQKV: MTLBuffer
    private var bufDS: MTLBuffer
    private var bufDP: MTLBuffer
    private var bufFlashD: MTLBuffer
    private var bufFlashDQ32: MTLBuffer
    // Head-major [B*H, S, HD] scratch buffers for batched MPS tensor-core attention!
    private var bufQBH: MTLBuffer
    private var bufKBH: MTLBuffer
    private var bufVBH: MTLBuffer
    private var bufOBH: MTLBuffer
    private var bufDOBH: MTLBuffer
    private var bufDQBH: MTLBuffer
    private var bufDKBH: MTLBuffer
    private var bufDVBH: MTLBuffer
    private var bufDXn1: MTLBuffer
    private var bufTmpD: MTLBuffer
    private var bufDEmbed: MTLBuffer
    private var bufDFinalGamma: MTLBuffer
    private var bufDLMHead: MTLBuffer

    // Cached MPS matrix multipliers
    private let mmDD_Fwd: MPSMatrixMultiplication   // [T, D] @ [D, D]^T -> [T, D]
    private let mmDD_BwdX: MPSMatrixMultiplication  // [T, D] @ [D, D]   -> [T, D]
    private let mmDD_BwdW: MPSMatrixMultiplication  // [D, T] @ [T, D]   -> [D, D] (fp32 out, beta=0)
    private let mmDD_BwdW_Acc: MPSMatrixMultiplication // beta=1 for zero-copy micro-batch accumulation
    private let mmHD_Fwd: MPSMatrixMultiplication   // [T, D] @ [H, D]^T -> [T, H]
    private let mmHD_BwdX: MPSMatrixMultiplication  // [T, H] @ [H, D]   -> [T, D]
    private let mmHD_BwdW: MPSMatrixMultiplication  // [H, T] @ [T, D]   -> [H, D] (fp32 out, beta=0)
    private let mmHD_BwdW_Acc: MPSMatrixMultiplication
    private let mmDH_Fwd: MPSMatrixMultiplication   // [T, H] @ [D, H]^T -> [T, D]
    private let mmDH_BwdX: MPSMatrixMultiplication  // [T, D] @ [D, H]   -> [T, H]
    private let mmDH_BwdW: MPSMatrixMultiplication  // [D, T] @ [T, H]   -> [D, H] (fp32 out, beta=0)
    private let mmDH_BwdW_Acc: MPSMatrixMultiplication
    private let mmHead_Fwd: MPSMatrixMultiplication // [T, D] @ [V, D]^T -> [T, V]
    private let mmHead_BwdX: MPSMatrixMultiplication // [T, V] @ [V, D]  -> [T, D]
    private let mmHead_BwdW: MPSMatrixMultiplication // [V, T] @ [T, D]  -> [V, D] (fp32 out, beta=0)
    private let mmHead_BwdW_Acc: MPSMatrixMultiplication

    // Batched MPS tensor-core attention GEMMs (batchSize = B * H)
    private let mmAttnQK: MPSMatrixMultiplication    // [S, HD] @ [S, HD]^T -> [S, S] (scaled)
    private let mmAttnPV: MPSMatrixMultiplication    // [S, S]  @ [S, HD]   -> [S, HD]
    private let mmAttnDOV: MPSMatrixMultiplication   // [S, HD] @ [S, HD]^T -> [S, S]
    private let mmAttnDSK: MPSMatrixMultiplication   // [S, S]  @ [S, HD]   -> [S, HD]
    private let mmAttnDSQ: MPSMatrixMultiplication   // [S, S]^T @ [S, HD]  -> [S, HD]
    private let mmAttnPDO: MPSMatrixMultiplication   // [S, S]^T @ [S, HD]  -> [S, HD]

    public init(config: LMModelConfig, batchSize: Int = 1, useFP8: Bool = false) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw EngineError.invalidInput(detail: "Metal device unavailable")
        }
        self.config = config
        self.batchSize = batchSize
        self.useFP8 = useFP8
        self.device = dev
        self.queue = q

        let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw EngineError.invalidInput(detail: "Missing MSL function \(name)")
            }
            return try dev.makeComputePipelineState(function: fn)
        }
        pEmbedGather = try pipe("embed_gather_f16")
        pEmbedScatter = try pipe("embed_scatter_add_f32")
        pRMSFwd = try pipe("rmsnorm_fwd_f16")
        pRMSBwdDX = try pipe("rmsnorm_bwd_dx_f16")
        pRMSBwdDG = try pipe("rmsnorm_bwd_dg_f32")
        pAttnFwd = try pipe("attn_fwd_f16")
        pAttnBwdDQ = try pipe("attn_bwd_dq_f16")
        pAttnBwdDKV = try pipe("attn_bwd_dkv_f16")
        pBSHDToBHSD = try pipe("bshd_to_bhsd_f16")
        pBHSDToBSHD = try pipe("bhsd_to_bshd_f16")
        pCausalSoftmax = try pipe("causal_softmax_f16")
        pSoftmaxBwdDS = try pipe("softmax_bwd_ds_f16")
        pSwiGLUFwd = try pipe("swiglu_fwd_f16")
        pSwiGLUBwd = try pipe("swiglu_bwd_f16")
        pAddInPlace = try pipe("add_inplace_f16")
        pAdd2 = try pipe("add2_f16")
        pCELossGrad = try pipe("ce_loss_grad_f16")
        pDistillGrad = try pipe("distill_grad_f16")
        pF32ToF16 = try pipe("f32_to_f16")
        pF16ToF32 = try pipe("f16_to_f32")
        pZeroBuf = try pipe("zero_f32")
        pAdamWF32ToF16 = try pipe("adamw_step_f32_to_f16")
        pAdamWF32 = try pipe("adamw_step_f32")
        pFlashFwdHD64 = try pipe("flash_attn_fwd_hd64")
        pFlashBwdPrepHD64 = try pipe("flash_attn_bwd_prep_hd64")
        pFlashBwdAllHD64 = try pipe("flash_attn_bwd_all_hd64")
        pF32ToF16Vec4 = try pipe("f32_to_f16_vec4")

        let t = batchSize * config.seq
        let d = config.dim, h = config.hidden, v = config.vocabSize, s = config.seq, heads = config.heads
        self.useFlashHD64 = (d / heads == 64 && s >= 32)

        func alloc(_ bytes: Int) throws -> MTLBuffer {
            guard let b = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw EngineError.invalidInput(detail: "Metal allocation failed (\(bytes) bytes)")
            }
            return b
        }

        wEmbed = try alloc(v * d * 2)
        wFinalGamma = try alloc(d * 4)
        wLMHead = try alloc(v * d * 2)

        bufTokens = try alloc(t * 4)
        bufTargets = try alloc(t * 4)
        bufXCur = try alloc(t * d * 2)
        bufXNorm = try alloc(t * d * 2)
        bufInvRmsFinal = try alloc(t * 4)
        bufLogits = try alloc(t * v * 2)
        bufLosses = try alloc(t * 4)
        bufDLogits = try alloc(t * v * 2)
        bufDY = try alloc(t * d * 2)
        bufDX2 = try alloc(t * d * 2)
        bufDXn2 = try alloc(t * d * 2)
        bufDGate = try alloc(t * h * 2)
        bufDH13 = try alloc(2 * t * h * 2)
        bufDAttnOut = try alloc(t * d * 2)
        bufDQKV = try alloc(3 * t * d * 2)
        bufDS = try alloc(useFlashHD64 ? 16 : batchSize * heads * s * s * 2)
        bufDP = try alloc(useFlashHD64 ? 16 : batchSize * heads * s * s * 2)
        bufFlashD = try alloc(useFlashHD64 ? batchSize * heads * s * 4 : 16)
        bufFlashDQ32 = try alloc(useFlashHD64 ? t * d * 4 : 16)
        bufQBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufKBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufVBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufOBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufDOBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufDQBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufDKBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufDVBH = try alloc(useFlashHD64 ? 16 : t * d * 2)
        bufDXn1 = try alloc(t * d * 2)
        bufTmpD = try alloc(t * d * 2)
        let dWBytes = useFP8 ? 2 : 4
        bufDEmbed = try alloc(v * d * 4)
        bufDFinalGamma = try alloc(d * 4)
        bufDLMHead = try alloc(v * d * dWBytes)

        for _ in 0..<config.numLayers {
            layerBufs.append(LayerBuffers(
                gammaAttn: try alloc(d * 4),
                wq: try alloc(d * d * 2), wk: try alloc(d * d * 2),
                wv: try alloc(d * d * 2), wo: try alloc(d * d * 2),
                gammaFFN: try alloc(d * 4),
                w1: try alloc(h * d * 2), w3: try alloc(h * d * 2), w2: try alloc(d * h * 2),
                x: try alloc(t * d * 2), xn1: try alloc(t * d * 2), invRms1: try alloc(t * 4),
                qkv: try alloc(3 * t * d * 2),
                probs: try alloc(useFlashHD64 ? 16 : batchSize * heads * s * s * 2),
                lse: try alloc(useFlashHD64 ? batchSize * heads * s * 4 : 16),
                attnOut: try alloc(t * d * 2),
                x2: try alloc(t * d * 2), xn2: try alloc(t * d * 2), invRms2: try alloc(t * 4),
                h13: try alloc(2 * t * h * 2), gate: try alloc(t * h * 2),
                dGammaAttn: try alloc(d * 4),
                dWqkv: try alloc(3 * d * d * dWBytes),
                dWo: try alloc(d * d * dWBytes),
                dGammaFFN: try alloc(d * 4),
                dW13: try alloc(2 * h * d * dWBytes), dW2: try alloc(d * h * dWBytes)
            ))
        }

        // Pre-create MPSMatrixMultiplication kernels
        mmDD_Fwd = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: true, resultRows: t, resultColumns: d, interiorColumns: d, alpha: 1, beta: 0)
        mmDD_BwdX = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: t, resultColumns: d, interiorColumns: d, alpha: 1, beta: 0)
        mmDD_BwdW = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: d, resultColumns: d, interiorColumns: t, alpha: 1, beta: 0)
        mmDD_BwdW_Acc = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: d, resultColumns: d, interiorColumns: t, alpha: 1, beta: 1)

        mmHD_Fwd = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: true, resultRows: t, resultColumns: h, interiorColumns: d, alpha: 1, beta: 0)
        mmHD_BwdX = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: t, resultColumns: d, interiorColumns: h, alpha: 1, beta: 0)
        mmHD_BwdW = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: h, resultColumns: d, interiorColumns: t, alpha: 1, beta: 0)
        mmHD_BwdW_Acc = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: h, resultColumns: d, interiorColumns: t, alpha: 1, beta: 1)

        mmDH_Fwd = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: true, resultRows: t, resultColumns: d, interiorColumns: h, alpha: 1, beta: 0)
        mmDH_BwdX = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: t, resultColumns: h, interiorColumns: d, alpha: 1, beta: 0)
        mmDH_BwdW = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: d, resultColumns: h, interiorColumns: t, alpha: 1, beta: 0)
        mmDH_BwdW_Acc = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: d, resultColumns: h, interiorColumns: t, alpha: 1, beta: 1)

        let invT = 1.0 / Double(t)
        mmHead_Fwd = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: true, resultRows: t, resultColumns: v, interiorColumns: d, alpha: 1, beta: 0)
        mmHead_BwdX = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: t, resultColumns: d, interiorColumns: v, alpha: invT, beta: 0)
        mmHead_BwdW = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: v, resultColumns: d, interiorColumns: t, alpha: invT, beta: 0)
        mmHead_BwdW_Acc = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: v, resultColumns: d, interiorColumns: t, alpha: invT, beta: 1)

        let hd = d / heads
        let scale = 1.0 / sqrt(Double(hd))
        mmAttnQK = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: true, resultRows: s, resultColumns: s, interiorColumns: hd, alpha: scale, beta: 0)
        mmAttnPV = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: s, resultColumns: hd, interiorColumns: s, alpha: 1, beta: 0)
        mmAttnDOV = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: true, resultRows: s, resultColumns: s, interiorColumns: hd, alpha: 1, beta: 0)
        mmAttnDSK = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: s, resultColumns: hd, interiorColumns: s, alpha: 1, beta: 0)
        mmAttnDSQ = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: s, resultColumns: hd, interiorColumns: s, alpha: 1, beta: 0)
        mmAttnPDO = MPSMatrixMultiplication(device: dev, transposeLeft: true, transposeRight: false, resultRows: s, resultColumns: hd, interiorColumns: s, alpha: 1, beta: 0)

        if useFP8 {
            guard let ver41 = MTLLanguageVersion(rawValue: 0x40001) else {
                throw EngineError.invalidInput(detail: "Metal 4.1 (0x40001) unavailable for FP8 NAX training")
            }
            let opts41 = MTLCompileOptions()
            opts41.languageVersion = ver41
            let lib41: MTLLibrary
            do {
                lib41 = try dev.makeLibrary(source: Self.mslFP8Source, options: opts41)
            } catch {
                throw EngineError.invalidInput(detail: "Metal 4.1 Hardware FP8 NAX compilation failed on \(dev.name): \(error.localizedDescription)")
            }
            func pipe41(_ name: String) throws -> MTLComputePipelineState {
                guard let fn = lib41.makeFunction(name: name) else {
                    throw EngineError.invalidInput(detail: "Missing Metal 4.1 FP8 function \(name)")
                }
                return try dev.makeComputePipelineState(function: fn)
            }
            var fp8Layers: [FP8LayerBuffers] = []
            fp8Layers.reserveCapacity(config.numLayers)
            for _ in 0..<config.numLayers {
                fp8Layers.append(FP8LayerBuffers(
                    wQKV: try alloc(3 * d * d), wo: try alloc(d * d),
                    w13: try alloc(2 * h * d), w2: try alloc(d * h),
                    xn1: try alloc(t * d), attnOut: try alloc(t * d), xn2: try alloc(t * d), gate: try alloc(t * h)
                ))
            }
            let wSlots = config.numLayers * 7 + 2 // +1 lmHead, +1 optional frozen teacher lmHead
            let aSlots = config.numLayers * 11 + 5 // +1 optional teacherHidden
            let wAmax = try alloc(wSlots * 4)
            let wScales = try alloc(wSlots * 4)
            let aAmax = try alloc(aSlots * 4)
            let aScales = try alloc(aSlots * 4)
            memset(wAmax.contents(), 0, wSlots * 4)
            memset(wScales.contents(), 0, wSlots * 4)
            memset(aAmax.contents(), 0, aSlots * 4)
            memset(aScales.contents(), 0, aSlots * 4)
            self.fp8 = FP8State(
                pAmaxF16: try pipe41("fp8_amax_f16"),
                pQuantF16: try pipe41("fp8_quant_e4m3_f16"),
                pTransposeFP8: try pipe41("fp8_transpose_2d"),
                pNT_64x128: try pipe41("fp8_gemm_nt_64x128"),
                pNT_64x64: try pipe41("fp8_gemm_nt_64x64"),
                pNT_Res_64x128: try pipe41("fp8_gemm_nt_res_64x128"),
                pNT_Res_64x64: try pipe41("fp8_gemm_nt_res_64x64"),
                pNN_64x128: try pipe41("fp8_gemm_nn_64x128"),
                pNN_64x64: try pipe41("fp8_gemm_nn_64x64"),
                pTN_64x128: try pipe41("fp8_gemm_tn_64x128"),
                pTN_64x64: try pipe41("fp8_gemm_tn_64x64"),
                pCELossGradFP8: try pipe41("ce_loss_grad_fp8_e4m3"),
                pDistillGradFP8: try pipe41("distill_grad_fp8_e4m3"),
                pAdamWF32ToFP8Vec4: try pipe41("adamw_step_f32_to_fp8_bf16mv_vec4"),
                pAdamWF32ToF16BF16Vec4: try pipe41("adamw_step_f32_to_f16_bf16mv_vec4"),
                pFinalizeWeightScales: try pipe41("fp8_finalize_weight_scales"),
                pFinalizeActScales: try pipe41("fp8_finalize_act_scales"),
                pRMSFwdFP8: try pipe41("rmsnorm_fwd_fp8_delayed"),
                pRMSBwdDXFP8: try pipe41("rmsnorm_bwd_dx_fp8_delayed"),
                pRMSBwdDXResFP8: try pipe41("rmsnorm_bwd_dx_res_fp8_delayed"),
                pSwiGLUFwdH13F16: try pipe41("swiglu_fwd_h13_f16"),
                pSwiGLUBwdH13F16: try pipe41("swiglu_bwd_h13_f16"),
                pSwiGLUFwdH13FP8: try pipe41("swiglu_fwd_h13_fp8_delayed"),
                pSwiGLUBwdH13FP8: try pipe41("swiglu_bwd_h13_fp8_delayed"),
                pNAXFlashFwdHD64: try pipe41("nax_flash_fwd_direct_qkv3"),
                pNAXFlashBwdHD64: try pipe41("nax_flash_bwd_direct_qkv3"),
                pF32ToFP8QKVdQ: try pipe41("f32_to_fp8_qkv_dq_delayed"),
                pF32ToF16QKVdQ: try pipe41("f32_to_f16_qkv_dq"),
                hasDelayedActScales: false,
                wLMHead: try alloc(v * d),
                wLMHeadT: try alloc(v * d),
                bufXNorm: try alloc(t * d),
                bufDLogits: try alloc(t * v),
                bufGradD0: try alloc(t * d),
                bufGradQKV: try alloc(3 * t * d),
                bufGradH13: try alloc(2 * t * h),
                layers: fp8Layers,
                bufWeightAmax: wAmax,
                bufWeightScales: wScales,
                bufActAmax: aAmax,
                bufActScales: aScales,
                weightSlotCount: wSlots,
                actSlotCount: aSlots
            )
        }
    }

    private func matBatched(_ buf: MTLBuffer, offset: Int = 0, rows: Int, cols: Int, batches: Int) -> MPSMatrix {
        let rb = cols * 2
        return MPSMatrix(
            buffer: buf,
            offset: offset,
            descriptor: MPSMatrixDescriptor(rows: rows, columns: cols, matrices: batches, rowBytes: rb, matrixBytes: rows * rb, dataType: .float16)
        )
    }

    private func encodeFlashAttentionForward(
        _ enc: MTLComputeCommandEncoder, q: MTLBuffer, qOff: Int = 0, k: MTLBuffer, kOff: Int = 0, v: MTLBuffer, vOff: Int = 0, out: MTLBuffer, lse: MTLBuffer
    ) {
        let s = config.seq, heads = config.heads, hd = 64
        var p = (UInt32(batchSize), UInt32(heads), UInt32(s), UInt32(hd), Float(1.0 / sqrt(Float(hd))))
        enc.setComputePipelineState(pFlashFwdHD64)
        enc.setBuffer(q, offset: qOff, index: 0)
        enc.setBuffer(k, offset: kOff, index: 1)
        enc.setBuffer(v, offset: vOff, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        enc.setBuffer(lse, offset: 0, index: 4)
        enc.setBytes(&p, length: 20, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (s + 31) / 32, height: batchSize * heads, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    private func encodeFlashAttentionBackward(
        _ enc: MTLComputeCommandEncoder, q: MTLBuffer, qOff: Int = 0, k: MTLBuffer, kOff: Int = 0, v: MTLBuffer, vOff: Int = 0, out: MTLBuffer,
        dOut: MTLBuffer, lse: MTLBuffer, dQ: MTLBuffer, dQOff: Int = 0, dK: MTLBuffer, dKOff: Int = 0, dV: MTLBuffer, dVOff: Int = 0
    ) {
        let s = config.seq, heads = config.heads, hd = 64, td = batchSize * s * config.dim
        var p = (UInt32(batchSize), UInt32(heads), UInt32(s), UInt32(hd), Float(1.0 / sqrt(Float(hd))))
        // 1. Pre-pass: D = rowsum(O * dO) + zero bufFlashDQ32 in one pass
        enc.setComputePipelineState(pFlashBwdPrepHD64)
        enc.setBuffer(out, offset: 0, index: 0)
        enc.setBuffer(dOut, offset: 0, index: 1)
        enc.setBuffer(bufFlashD, offset: 0, index: 2)
        enc.setBuffer(bufFlashDQ32, offset: 0, index: 3)
        enc.setBytes(&p, length: 20, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (s + 3) / 4, height: batchSize * heads, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        // 2. Single-pass 2x-occupancy Fused Causal FlashAttention-2 Backward (dK, dV, AND dQ in one pass!)
        enc.setComputePipelineState(pFlashBwdAllHD64)
        enc.setBuffer(q, offset: qOff, index: 0)
        enc.setBuffer(k, offset: kOff, index: 1)
        enc.setBuffer(v, offset: vOff, index: 2)
        enc.setBuffer(dOut, offset: 0, index: 3)
        enc.setBuffer(lse, offset: 0, index: 4)
        enc.setBuffer(bufFlashD, offset: 0, index: 5)
        enc.setBuffer(bufFlashDQ32, offset: 0, index: 6)
        enc.setBuffer(dK, offset: dKOff, index: 7)
        enc.setBuffer(dV, offset: dVOff, index: 8)
        enc.setBytes(&p, length: 20, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: (s + 31) / 32, height: batchSize * heads, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        // 3. Cast dQ_f32 -> dQ_f16 (float4 -> half4)
        var n4 = UInt32(td / 4)
        enc.setComputePipelineState(pF32ToF16Vec4)
        enc.setBuffer(bufFlashDQ32, offset: 0, index: 0)
        enc.setBuffer(dQ, offset: dQOff, index: 1)
        enc.setBytes(&n4, length: 4, index: 2)
        let tg = min(pF32ToF16Vec4.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: td / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    private func encodeBatchedAttentionForward(
        cb: MTLCommandBuffer, qRaw: MTLBuffer, kRaw: MTLBuffer, vRaw: MTLBuffer,
        qBH: MTLBuffer, qOff: Int = 0, kBH: MTLBuffer, kOff: Int = 0, vBH: MTLBuffer, vOff: Int = 0, probs: MTLBuffer, out: MTLBuffer
    ) {
        let s = config.seq, heads = config.heads, hd = config.dim / heads, bh = batchSize * heads, td = batchSize * s * config.dim
        // 1. Permute Q, K, V from [B, S, H, HD] -> persistent head-major [B*H, S, HD] (half4 vectorized!)
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(batchSize), UInt32(s), UInt32(heads), UInt32(hd), Float(0))
            for (src, dst, dOff) in [(qRaw, qBH, qOff), (kRaw, kBH, kOff), (vRaw, vBH, vOff)] {
                enc.setBuffer(src, offset: 0, index: 0)
                enc.setBuffer(dst, offset: dOff, index: 1)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 2)
                dispatch1D(enc, pBSHDToBHSD, count: td / 4)
            }
            enc.endEncoding()
        }
        // 2. Scores = (Q @ K^T) * scale on M6 tensor cores (batched over B*H)
        let mQ = matBatched(qBH, offset: qOff, rows: s, cols: hd, batches: bh)
        let mK = matBatched(kBH, offset: kOff, rows: s, cols: hd, batches: bh)
        let mV = matBatched(vBH, offset: vOff, rows: s, cols: hd, batches: bh)
        let mP = matBatched(probs, rows: s, cols: s, batches: bh)
        let mO = matBatched(bufOBH, rows: s, cols: hd, batches: bh)
        mmAttnQK.encode(commandBuffer: cb, leftMatrix: mQ, rightMatrix: mK, resultMatrix: mP)
        // 3. Simdgroup-parallel causal mask + softmax in-place on probs [B*H, S, S] (1 simdgroup = 32 threads per row, 4 rows/TG)
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(bh), UInt32(s))
            enc.setComputePipelineState(pCausalSoftmax)
            enc.setBuffer(probs, offset: 0, index: 0)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 1)
            let rows = bh * s
            enc.dispatchThreadgroups(MTLSize(width: (rows + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
        }
        // 4. Out = P @ V on M6 tensor cores, then permute back to [B, S, H, HD]
        mmAttnPV.encode(commandBuffer: cb, leftMatrix: mP, rightMatrix: mV, resultMatrix: mO)
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(batchSize), UInt32(s), UInt32(heads), UInt32(hd), Float(0))
            enc.setBuffer(bufOBH, offset: 0, index: 0)
            enc.setBuffer(out, offset: 0, index: 1)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 2)
            dispatch1D(enc, pBHSDToBSHD, count: td / 4)
            enc.endEncoding()
        }
    }

    private func encodeBatchedAttentionBackward(
        cb: MTLCommandBuffer, dOut: MTLBuffer, qBH: MTLBuffer, qOff: Int = 0, kBH: MTLBuffer, kOff: Int = 0, vBH: MTLBuffer, vOff: Int = 0, probs: MTLBuffer,
        dQ: MTLBuffer, dQOff: Int = 0, dK: MTLBuffer, dKOff: Int = 0, dV: MTLBuffer, dVOff: Int = 0
    ) {
        let s = config.seq, heads = config.heads, hd = config.dim / heads, bh = batchSize * heads, td = batchSize * s * config.dim
        let scale = Float(1.0 / sqrt(Float(hd)))
        // Only permute dOut! Q, K, V are already cached in head-major [B*H, S, HD] from forward!
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(batchSize), UInt32(s), UInt32(heads), UInt32(hd), scale)
            enc.setBuffer(dOut, offset: 0, index: 0)
            enc.setBuffer(bufDOBH, offset: 0, index: 1)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 2)
            dispatch1D(enc, pBSHDToBHSD, count: td / 4)
            enc.endEncoding()
        }
        let mDO = matBatched(bufDOBH, rows: s, cols: hd, batches: bh)
        let mQ = matBatched(qBH, offset: qOff, rows: s, cols: hd, batches: bh)
        let mK = matBatched(kBH, offset: kOff, rows: s, cols: hd, batches: bh)
        let mV = matBatched(vBH, offset: vOff, rows: s, cols: hd, batches: bh)
        let mP = matBatched(probs, rows: s, cols: s, batches: bh)
        let mDP = matBatched(bufDP, rows: s, cols: s, batches: bh)
        let mDS = matBatched(bufDS, rows: s, cols: s, batches: bh)
        let mDQ = matBatched(bufDQBH, rows: s, cols: hd, batches: bh)
        let mDK = matBatched(bufDKBH, rows: s, cols: hd, batches: bh)
        let mDV = matBatched(bufDVBH, rows: s, cols: hd, batches: bh)

        // dV = P^T @ dO ; dP = dO @ V^T (all on M6 tensor cores!)
        mmAttnPDO.encode(commandBuffer: cb, leftMatrix: mP, rightMatrix: mDO, resultMatrix: mDV)
        mmAttnDOV.encode(commandBuffer: cb, leftMatrix: mDO, rightMatrix: mV, resultMatrix: mDP)
        // Simdgroup-parallel dS = P * (dP - rowsum(dP * P)) * scale (1 simdgroup/row, 4 rows/TG)
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(bh), UInt32(s), scale)
            enc.setComputePipelineState(pSoftmaxBwdDS)
            enc.setBuffer(probs, offset: 0, index: 0)
            enc.setBuffer(bufDP, offset: 0, index: 1)
            enc.setBuffer(bufDS, offset: 0, index: 2)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
            let rows = bh * s
            enc.dispatchThreadgroups(MTLSize(width: (rows + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
        }
        // dQ = dS @ K ; dK = dS^T @ Q (all on M6 tensor cores!)
        mmAttnDSK.encode(commandBuffer: cb, leftMatrix: mDS, rightMatrix: mK, resultMatrix: mDQ)
        mmAttnDSQ.encode(commandBuffer: cb, leftMatrix: mDS, rightMatrix: mQ, resultMatrix: mDK)

        do {
            let enc = cb.makeComputeCommandEncoder()!
            var p = (UInt32(batchSize), UInt32(s), UInt32(heads), UInt32(hd), scale)
            for (src, dst, dOff) in [(bufDQBH, dQ, dQOff), (bufDKBH, dK, dKOff), (bufDVBH, dV, dVOff)] {
                enc.setBuffer(src, offset: 0, index: 0)
                enc.setBuffer(dst, offset: dOff, index: 1)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 2)
                dispatch1D(enc, pBHSDToBSHD, count: td / 4)
            }
            enc.endEncoding()
        }
    }

    // MARK: - Weight sync (SIMD fp32 -> fp16 directly into unified Metal buffers)

    private func writeFP16(_ src: [Float], to buf: MTLBuffer) {
        if src.isEmpty { return }
        src.withUnsafeBufferPointer { sPtr in
            var sBuf = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: sPtr.baseAddress!), height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 4)
            var dBuf = vImage_Buffer(data: buf.contents(), height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 2)
            vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
        }
    }

    private func writeFP32(_ src: [Float], to buf: MTLBuffer) {
        if src.isEmpty { return }
        src.withUnsafeBytes { raw in
            buf.contents().copyMemory(from: raw.baseAddress!, byteCount: src.count * 4)
        }
    }

    private func readFP32(from buf: MTLBuffer, offset: Int = 0, count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBytes { dst in
            dst.baseAddress!.copyMemory(from: buf.contents().advanced(by: offset), byteCount: count * 4)
        }
        return out
    }

    private func readGrad2D(from buf: MTLBuffer, offsetElems: Int = 0, count: Int) -> [Float] {
        if !useFP8 {
            return readFP32(from: buf, offset: offsetElems * 4, count: count)
        }
        let src = buf.contents().advanced(by: offsetElems * 2).bindMemory(to: UInt16.self, capacity: count)
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
            out[i] = Float(bitPattern: UInt32(src[i]) << 16)
        }
        return out
    }

    public func syncWeights(_ w: FullLMWeights) {
        writeFP16(w.embed, to: wEmbed)
        writeFP32(w.finalGamma, to: wFinalGamma)
        writeFP16(w.lmHead, to: wLMHead)
        for l in 0..<config.numLayers {
            writeFP32(w.layers[l].gammaAttn, to: layerBufs[l].gammaAttn)
            writeFP16(w.layers[l].wq, to: layerBufs[l].wq)
            writeFP16(w.layers[l].wk, to: layerBufs[l].wk)
            writeFP16(w.layers[l].wv, to: layerBufs[l].wv)
            writeFP16(w.layers[l].wo, to: layerBufs[l].wo)
            writeFP32(w.layers[l].gammaFFN, to: layerBufs[l].gammaFFN)
            writeFP16(w.layers[l].w1, to: layerBufs[l].w1)
            writeFP16(w.layers[l].w3, to: layerBufs[l].w3)
            writeFP16(w.layers[l].w2, to: layerBufs[l].w2)
        }
        if let st = gpuAdam {
            writeFP32(w.embed, to: st.embedF32)
            writeFP32(w.lmHead, to: st.lmHeadF32)
            for l in 0..<config.numLayers {
                writeFP32(w.layers[l].wq, to: st.layers[l].wqF32)
                writeFP32(w.layers[l].wk, to: st.layers[l].wkF32)
                writeFP32(w.layers[l].wv, to: st.layers[l].wvF32)
                writeFP32(w.layers[l].wo, to: st.layers[l].woF32)
                writeFP32(w.layers[l].w1, to: st.layers[l].w1F32)
                writeFP32(w.layers[l].w3, to: st.layers[l].w3F32)
                writeFP32(w.layers[l].w2, to: st.layers[l].w2F32)
            }
        }
        if fp8 != nil {
            quantizeAllWeightsToFP8()
            fp8?.hasDelayedActScales = false
        }
        fp16WeightsDirty = false
    }

    private func ensureFP16WeightsSynced() {
        guard fp16WeightsDirty, let st = gpuAdam, let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return }
        let d = config.dim, h = config.hidden, v = config.vocabSize
        func cp(_ s32: MTLBuffer, _ d16: MTLBuffer, count: Int) {
            var n = UInt32(count)
            enc.setBuffer(s32, offset: 0, index: 0)
            enc.setBuffer(d16, offset: 0, index: 1)
            enc.setBytes(&n, length: 4, index: 2)
            dispatch1D(enc, pF32ToF16, count: count)
        }
        cp(st.lmHeadF32, wLMHead, count: v * d)
        for l in 0..<config.numLayers {
            let lb = layerBufs[l], sl = st.layers[l]
            cp(sl.wqF32, lb.wq, count: d * d); cp(sl.wkF32, lb.wk, count: d * d)
            cp(sl.wvF32, lb.wv, count: d * d); cp(sl.woF32, lb.wo, count: d * d)
            cp(sl.w1F32, lb.w1, count: h * d); cp(sl.w3F32, lb.w3, count: h * d)
            cp(sl.w2F32, lb.w2, count: d * h)
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        fp16WeightsDirty = false
    }

    private func encodeFP8Transpose(_ enc: MTLComputeCommandEncoder, f8: FP8State, src: MTLBuffer, dst: MTLBuffer, rows: Int, cols: Int) {
        var tp = (UInt32(rows), UInt32(cols))
        enc.setComputePipelineState(f8.pTransposeFP8)
        enc.setBuffer(src, offset: 0, index: 0)
        enc.setBuffer(dst, offset: 0, index: 1)
        enc.setBytes(&tp, length: 8, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: (cols + 31) / 32, height: (rows + 31) / 32, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1)
        )
    }

    private func quantizeAllWeightsToFP8() {
        guard let f8 = fp8, let cb = queue.makeCommandBuffer() else { return }
        if let blit = cb.makeBlitCommandEncoder() {
            blit.fill(buffer: f8.bufWeightAmax, range: 0..<(f8.weightSlotCount * 4), value: 0)
            blit.endEncoding()
        }
        let enc = cb.makeComputeCommandEncoder()!
        let d = config.dim, h = config.hidden, v = config.vocabSize
        func amaxW(_ src16: MTLBuffer, slot: Int, count: Int) {
            var p = (UInt32(count / 4), UInt32(slot))
            enc.setComputePipelineState(f8.pAmaxF16)
            enc.setBuffer(src16, offset: 0, index: 0)
            enc.setBuffer(f8.bufWeightAmax, offset: 0, index: 1)
            enc.setBytes(&p, length: 8, index: 2)
            let tgs = min(64, max(1, (count / 4 + 255) / 256))
            enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        func quantW(_ src16: MTLBuffer, _ dst8: MTLBuffer, dstOff: Int = 0, slot: Int, count: Int) {
            var p = (UInt32(count / 4), UInt32(slot))
            enc.setComputePipelineState(f8.pQuantF16)
            enc.setBuffer(src16, offset: 0, index: 0)
            enc.setBuffer(dst8, offset: dstOff, index: 1)
            enc.setBuffer(f8.bufWeightAmax, offset: 0, index: 2)
            enc.setBuffer(f8.bufWeightScales, offset: 0, index: 3)
            enc.setBytes(&p, length: 8, index: 4)
            let n4 = count / 4
            let tg = min(f8.pQuantF16.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreads(MTLSize(width: n4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }
        func qW(_ src16: MTLBuffer, _ dst8: MTLBuffer, slot: Int, count: Int) {
            amaxW(src16, slot: slot, count: count)
            quantW(src16, dst8, slot: slot, count: count)
        }
        qW(wLMHead, f8.wLMHead, slot: config.numLayers * 7, count: v * d)
        encodeFP8Transpose(enc, f8: f8, src: f8.wLMHead, dst: f8.wLMHeadT, rows: v, cols: d)
        for l in 0..<config.numLayers {
            let lb = layerBufs[l], fl = f8.layers[l], base = l * 7
            // Fused QKV shares slot (base + 0) across [wq; wk; wv] in contiguous fl.wQKV!
            amaxW(lb.wq, slot: base + 0, count: d * d)
            amaxW(lb.wk, slot: base + 0, count: d * d)
            amaxW(lb.wv, slot: base + 0, count: d * d)
            quantW(lb.wq, fl.wQKV, dstOff: 0, slot: base + 0, count: d * d)
            quantW(lb.wk, fl.wQKV, dstOff: d * d, slot: base + 0, count: d * d)
            quantW(lb.wv, fl.wQKV, dstOff: 2 * d * d, slot: base + 0, count: d * d)
            qW(lb.wo, fl.wo, slot: base + 3, count: d * d)
            // Fused W13 shares slot (base + 4) across [w1; w3] in contiguous fl.w13!
            amaxW(lb.w1, slot: base + 4, count: h * d)
            amaxW(lb.w3, slot: base + 4, count: h * d)
            quantW(lb.w1, fl.w13, dstOff: 0, slot: base + 4, count: h * d)
            quantW(lb.w3, fl.w13, dstOff: h * d, slot: base + 4, count: h * d)
            qW(lb.w2, fl.w2, slot: base + 6, count: d * h)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    private func encodeFP8Quant(
        _ enc: MTLComputeCommandEncoder,
        f8: FP8State,
        srcF16: MTLBuffer,
        srcOff: Int = 0,
        dstFP8: MTLBuffer,
        dstOff: Int = 0,
        amaxBuf: MTLBuffer,
        scaleBuf: MTLBuffer,
        slot: Int,
        count: Int
    ) {
        var p = (UInt32(count / 4), UInt32(slot))
        enc.setComputePipelineState(f8.pAmaxF16)
        enc.setBuffer(srcF16, offset: srcOff, index: 0)
        enc.setBuffer(amaxBuf, offset: 0, index: 1)
        enc.setBytes(&p, length: 8, index: 2)
        let tgs = min(64, max(1, (count / 4 + 255) / 256))
        enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(f8.pQuantF16)
        enc.setBuffer(srcF16, offset: srcOff, index: 0)
        enc.setBuffer(dstFP8, offset: dstOff, index: 1)
        enc.setBuffer(amaxBuf, offset: 0, index: 2)
        enc.setBuffer(scaleBuf, offset: 0, index: 3)
        enc.setBytes(&p, length: 8, index: 4)
        let n4 = count / 4
        let tg = min(f8.pQuantF16.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: n4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    private func encodeFP8QuantFromAmax(
        _ enc: MTLComputeCommandEncoder,
        f8: FP8State,
        srcF16: MTLBuffer,
        dstFP8: MTLBuffer,
        amaxBuf: MTLBuffer,
        scaleBuf: MTLBuffer,
        slot: Int,
        count: Int
    ) {
        var p = (UInt32(count / 4), UInt32(slot))
        enc.setComputePipelineState(f8.pQuantF16)
        enc.setBuffer(srcF16, offset: 0, index: 0)
        enc.setBuffer(dstFP8, offset: 0, index: 1)
        enc.setBuffer(amaxBuf, offset: 0, index: 2)
        enc.setBuffer(scaleBuf, offset: 0, index: 3)
        enc.setBytes(&p, length: 8, index: 4)
        let n4 = count / 4
        let tg = min(f8.pQuantF16.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: n4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    private func encodeFP8NT(
        _ enc: MTLComputeCommandEncoder, f8: FP8State,
        a: MTLBuffer, aOff: Int = 0, b: MTLBuffer, bOff: Int = 0, c: MTLBuffer, cOff: Int = 0,
        sABuf: MTLBuffer, sASlot: Int, sBBuf: MTLBuffer, sBSlot: Int,
        m: Int, n: Int, k: Int
    ) {
        let small = (n < 128)
        let bm = 64, bn = small ? 64 : 128
        var params = (UInt32(m), UInt32(n), UInt32(k), UInt32(sASlot), UInt32(sBSlot), UInt32(0))
        enc.setComputePipelineState(small ? f8.pNT_64x64 : f8.pNT_64x128)
        enc.setBuffer(a, offset: aOff, index: 0)
        enc.setBuffer(b, offset: bOff, index: 1)
        enc.setBuffer(c, offset: cOff, index: 2)
        enc.setBuffer(sABuf, offset: 0, index: 3)
        enc.setBuffer(sBBuf, offset: 0, index: 4)
        enc.setBytes(&params, length: 24, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (n + bn - 1) / bn, height: (m + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeFP8NTRes(
        _ enc: MTLComputeCommandEncoder, f8: FP8State,
        a: MTLBuffer, b: MTLBuffer, res: MTLBuffer, c: MTLBuffer,
        sABuf: MTLBuffer, sASlot: Int, sBBuf: MTLBuffer, sBSlot: Int,
        m: Int, n: Int, k: Int
    ) {
        let small = (n < 128)
        let bm = 64, bn = small ? 64 : 128
        var params = (UInt32(m), UInt32(n), UInt32(k), UInt32(sASlot), UInt32(sBSlot), UInt32(0))
        enc.setComputePipelineState(small ? f8.pNT_Res_64x64 : f8.pNT_Res_64x128)
        enc.setBuffer(a, offset: 0, index: 0)
        enc.setBuffer(b, offset: 0, index: 1)
        enc.setBuffer(res, offset: 0, index: 2)
        enc.setBuffer(c, offset: 0, index: 3)
        enc.setBuffer(sABuf, offset: 0, index: 4)
        enc.setBuffer(sBBuf, offset: 0, index: 5)
        enc.setBytes(&params, length: 24, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (n + bn - 1) / bn, height: (m + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeFP8NN(
        _ enc: MTLComputeCommandEncoder, f8: FP8State,
        a: MTLBuffer, aOff: Int = 0, b: MTLBuffer, bOff: Int = 0, c: MTLBuffer, cOff: Int = 0,
        sABuf: MTLBuffer, sASlot: Int, sBBuf: MTLBuffer, sBSlot: Int,
        m: Int, n: Int, k: Int, accFlag: UInt32 = 0
    ) {
        let small = (n < 128)
        let bm = 64, bn = small ? 64 : 128
        var params = (UInt32(m), UInt32(n), UInt32(k), UInt32(sASlot), UInt32(sBSlot), accFlag)
        enc.setComputePipelineState(small ? f8.pNN_64x64 : f8.pNN_64x128)
        enc.setBuffer(a, offset: aOff, index: 0)
        enc.setBuffer(b, offset: bOff, index: 1)
        enc.setBuffer(c, offset: cOff, index: 2)
        enc.setBuffer(sABuf, offset: 0, index: 3)
        enc.setBuffer(sBBuf, offset: 0, index: 4)
        enc.setBytes(&params, length: 24, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (n + bn - 1) / bn, height: (m + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeFP8TN(
        _ enc: MTLComputeCommandEncoder, f8: FP8State,
        a: MTLBuffer, aOff: Int = 0, b: MTLBuffer, bOff: Int = 0, c: MTLBuffer, cOff: Int = 0,
        sABuf: MTLBuffer, sASlot: Int, sBBuf: MTLBuffer, sBSlot: Int,
        m: Int, n: Int, k: Int, accFlag: UInt32
    ) {
        let small = (n < 128)
        let bm = 64, bn = small ? 64 : 128
        var params = (UInt32(m), UInt32(n), UInt32(k), UInt32(sASlot), UInt32(sBSlot), accFlag)
        enc.setComputePipelineState(small ? f8.pTN_64x64 : f8.pTN_64x128)
        enc.setBuffer(a, offset: aOff, index: 0)
        enc.setBuffer(b, offset: bOff, index: 1)
        enc.setBuffer(c, offset: cOff, index: 2)
        enc.setBuffer(sABuf, offset: 0, index: 3)
        enc.setBuffer(sBBuf, offset: 0, index: 4)
        enc.setBytes(&params, length: 24, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (n + bn - 1) / bn, height: (m + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// Enables GPU-resident fp32 master weights + GPU AdamW (eliminates 536 MB gradient readbacks and CPU AdamW).
    /// When `useFP8` is active, stores 2D AdamW moments `(m, v)` in BF16 (exact FP32 exponent range) for -28% AdamW
    /// DRAM traffic and -536 MB (Stories110M) to -1.79 GB (Qwen3-0.6B) unified memory savings!
    public func enableGPUAdamW(from w: FullLMWeights) throws {
        let d = config.dim, h = config.hidden, v = config.vocabSize
        let mvElemBytes = useFP8 ? 2 : 4
        func allocZeroBytes(_ bytes: Int) throws -> MTLBuffer {
            let nBytes = max(bytes, 16)
            guard let b = device.makeBuffer(length: nBytes, options: .storageModeShared) else {
                throw EngineError.invalidInput(detail: "Metal AdamW allocation failed (\(nBytes) bytes)")
            }
            memset(b.contents(), 0, nBytes)
            return b
        }
        func allocZeroF32(_ count: Int) throws -> MTLBuffer { try allocZeroBytes(count * 4) }
        func allocZeroMV(_ count: Int) throws -> MTLBuffer { try allocZeroBytes(count * mvElemBytes) }
        func allocFrom(_ arr: [Float]) throws -> MTLBuffer {
            let b = try allocZeroF32(arr.count)
            writeFP32(arr, to: b)
            return b
        }
        var layers: [GPUAdamLayer] = []
        layers.reserveCapacity(config.numLayers)
        for l in 0..<config.numLayers {
            let lw = w.layers[l]
            layers.append(GPUAdamLayer(
                gaM: try allocZeroF32(d), gaV: try allocZeroF32(d),
                wqF32: try allocFrom(lw.wq), wqM: try allocZeroMV(d * d), wqV: try allocZeroMV(d * d),
                wkF32: try allocFrom(lw.wk), wkM: try allocZeroMV(d * d), wkV: try allocZeroMV(d * d),
                wvF32: try allocFrom(lw.wv), wvM: try allocZeroMV(d * d), wvV: try allocZeroMV(d * d),
                woF32: try allocFrom(lw.wo), woM: try allocZeroMV(d * d), woV: try allocZeroMV(d * d),
                gfM: try allocZeroF32(d), gfV: try allocZeroF32(d),
                w1F32: try allocFrom(lw.w1), w1M: try allocZeroMV(h * d), w1V: try allocZeroMV(h * d),
                w3F32: try allocFrom(lw.w3), w3M: try allocZeroMV(h * d), w3V: try allocZeroMV(h * d),
                w2F32: try allocFrom(lw.w2), w2M: try allocZeroMV(d * h), w2V: try allocZeroMV(d * h)
            ))
        }
        self.gpuAdam = GPUAdamState(
            embedF32: try allocFrom(w.embed), embedM: try allocZeroMV(v * d), embedV: try allocZeroMV(v * d),
            finalGammaM: try allocZeroF32(d), finalGammaV: try allocZeroF32(d),
            lmHeadF32: try allocFrom(w.lmHead), lmHeadM: try allocZeroMV(v * d), lmHeadV: try allocZeroMV(v * d),
            layers: layers,
            nonFiniteFlag: try allocZeroF32(4)
        )
        syncWeights(w)
    }

    /// Exports GPU-resident AdamW `(m, v)` moment buffers for exact checkpoint resume.
    public func exportAdamMoments() -> [SafetensorsTensor] {
        guard let st = gpuAdam else { return [] }
        let d = config.dim, h = config.hidden, v = config.vocabSize
        let mvDType: SafetensorsDType = useFP8 ? .bf16 : .f32
        let mvElemBytes = mvDType.byteWidth
        func pack(_ name: String, _ buf: MTLBuffer, shape: [Int], dtype: SafetensorsDType) -> SafetensorsTensor {
            let byteCount = shape.reduce(1, *) * dtype.byteWidth
            let data = Data(bytes: buf.contents(), count: byteCount)
            return SafetensorsTensor(name: name, dtype: dtype, shape: shape, data: data)
        }
        var out: [SafetensorsTensor] = [
            pack("embed.m", st.embedM, shape: [v, d], dtype: mvDType),
            pack("embed.v", st.embedV, shape: [v, d], dtype: mvDType),
            pack("final_gamma.m", st.finalGammaM, shape: [d], dtype: .f32),
            pack("final_gamma.v", st.finalGammaV, shape: [d], dtype: .f32),
            pack("lm_head.m", st.lmHeadM, shape: [v, d], dtype: mvDType),
            pack("lm_head.v", st.lmHeadV, shape: [v, d], dtype: mvDType),
        ]
        _ = mvElemBytes
        for l in 0..<config.numLayers {
            let sl = st.layers[l]
            out.append(pack("L\(l).gamma_attn.m", sl.gaM, shape: [d], dtype: .f32))
            out.append(pack("L\(l).gamma_attn.v", sl.gaV, shape: [d], dtype: .f32))
            out.append(pack("L\(l).wq.m", sl.wqM, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).wq.v", sl.wqV, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).wk.m", sl.wkM, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).wk.v", sl.wkV, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).wv.m", sl.wvM, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).wv.v", sl.wvV, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).wo.m", sl.woM, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).wo.v", sl.woV, shape: [d, d], dtype: mvDType))
            out.append(pack("L\(l).gamma_ffn.m", sl.gfM, shape: [d], dtype: .f32))
            out.append(pack("L\(l).gamma_ffn.v", sl.gfV, shape: [d], dtype: .f32))
            out.append(pack("L\(l).w1.m", sl.w1M, shape: [h, d], dtype: mvDType))
            out.append(pack("L\(l).w1.v", sl.w1V, shape: [h, d], dtype: mvDType))
            out.append(pack("L\(l).w3.m", sl.w3M, shape: [h, d], dtype: mvDType))
            out.append(pack("L\(l).w3.v", sl.w3V, shape: [h, d], dtype: mvDType))
            out.append(pack("L\(l).w2.m", sl.w2M, shape: [d, h], dtype: mvDType))
            out.append(pack("L\(l).w2.v", sl.w2V, shape: [d, h], dtype: mvDType))
        }
        return out
    }

    /// Restores GPU-resident AdamW `(m, v)` moment buffers from checkpoint tensors (converting F32 <-> BF16 if needed).
    public func importAdamMoments(_ tensors: [String: SafetensorsTensor]) throws {
        guard let st = gpuAdam else { return }
        let mvDType: SafetensorsDType = useFP8 ? .bf16 : .f32
        func load(_ name: String, into buf: MTLBuffer, targetDType: SafetensorsDType) throws {
            guard let t = tensors[name] else { throw SafetensorsError.tensorNotFound(name) }
            if t.dtype == targetDType {
                t.data.withUnsafeBytes { raw in
                    buf.contents().copyMemory(from: raw.baseAddress!, byteCount: min(buf.length, t.data.count))
                }
                return
            }
            let vals = try t.asFloat32()
            if targetDType == .f32 {
                writeFP32(vals, to: buf)
            } else {
                let dst = buf.contents().bindMemory(to: UInt16.self, capacity: vals.count)
                for i in 0..<vals.count {
                    let bits = vals[i].bitPattern
                    if (bits & 0x7F80_0000) == 0x7F80_0000 {
                        dst[i] = UInt16(bits >> 16) | ((bits & 0x007F_FFFF) != 0 ? 0x0040 : 0)
                    } else {
                        dst[i] = UInt16((bits &+ 0x7FFF &+ ((bits >> 16) & 1)) >> 16)
                    }
                }
            }
        }
        try load("embed.m", into: st.embedM, targetDType: mvDType)
        try load("embed.v", into: st.embedV, targetDType: mvDType)
        try load("final_gamma.m", into: st.finalGammaM, targetDType: .f32)
        try load("final_gamma.v", into: st.finalGammaV, targetDType: .f32)
        try load("lm_head.m", into: st.lmHeadM, targetDType: mvDType)
        try load("lm_head.v", into: st.lmHeadV, targetDType: mvDType)
        for l in 0..<config.numLayers {
            let sl = st.layers[l]
            try load("L\(l).gamma_attn.m", into: sl.gaM, targetDType: .f32)
            try load("L\(l).gamma_attn.v", into: sl.gaV, targetDType: .f32)
            try load("L\(l).wq.m", into: sl.wqM, targetDType: mvDType)
            try load("L\(l).wq.v", into: sl.wqV, targetDType: mvDType)
            try load("L\(l).wk.m", into: sl.wkM, targetDType: mvDType)
            try load("L\(l).wk.v", into: sl.wkV, targetDType: mvDType)
            try load("L\(l).wv.m", into: sl.wvM, targetDType: mvDType)
            try load("L\(l).wv.v", into: sl.wvV, targetDType: mvDType)
            try load("L\(l).wo.m", into: sl.woM, targetDType: mvDType)
            try load("L\(l).wo.v", into: sl.woV, targetDType: mvDType)
            try load("L\(l).gamma_ffn.m", into: sl.gfM, targetDType: .f32)
            try load("L\(l).gamma_ffn.v", into: sl.gfV, targetDType: .f32)
            try load("L\(l).w1.m", into: sl.w1M, targetDType: mvDType)
            try load("L\(l).w1.v", into: sl.w1V, targetDType: mvDType)
            try load("L\(l).w3.m", into: sl.w3M, targetDType: mvDType)
            try load("L\(l).w3.v", into: sl.w3V, targetDType: mvDType)
            try load("L\(l).w2.m", into: sl.w2M, targetDType: mvDType)
            try load("L\(l).w2.v", into: sl.w2V, targetDType: mvDType)
        }
    }

    /// Exports GPU-resident fp32 master weights back to `FullLMWeights` (only needed on checkpoint/drift/end).
    public func exportMasterWeights(into w: inout FullLMWeights) {
        guard let st = gpuAdam else { return }
        let d = config.dim, h = config.hidden, v = config.vocabSize
        w.embed = readFP32(from: st.embedF32, count: v * d)
        w.finalGamma = readFP32(from: wFinalGamma, count: d)
        w.lmHead = readFP32(from: st.lmHeadF32, count: v * d)
        for l in 0..<config.numLayers {
            w.layers[l].gammaAttn = readFP32(from: layerBufs[l].gammaAttn, count: d)
            w.layers[l].wq = readFP32(from: st.layers[l].wqF32, count: d * d)
            w.layers[l].wk = readFP32(from: st.layers[l].wkF32, count: d * d)
            w.layers[l].wv = readFP32(from: st.layers[l].wvF32, count: d * d)
            w.layers[l].wo = readFP32(from: st.layers[l].woF32, count: d * d)
            w.layers[l].gammaFFN = readFP32(from: layerBufs[l].gammaFFN, count: d)
            w.layers[l].w1 = readFP32(from: st.layers[l].w1F32, count: h * d)
            w.layers[l].w3 = readFP32(from: st.layers[l].w3F32, count: h * d)
            w.layers[l].w2 = readFP32(from: st.layers[l].w2F32, count: d * h)
        }
    }

    /// Fast hybrid sync: copies GPU-updated fp16 layer weights straight to ANE IOSurfaces (zero fp32->fp16 conversion!)
    /// and updates only the CPU-side `embed`, `lmHead`, and `gamma` buffers that `PersistentANELM` reads on CPU.
    public func syncHybridStateToANE(_ ane: PersistentANELM, cpuWeights w: inout FullLMWeights) throws {
        guard let st = gpuAdam else {
            try ane.syncWeights(w)
            return
        }
        ensureFP16WeightsSynced()
        let d = config.dim, v = config.vocabSize
        // Copy embed, lmHead, finalGamma, and per-layer gammas in parallel with raw fp16 IOSurface sync!
        w.embed.withUnsafeMutableBytes { dst in
            dst.baseAddress!.copyMemory(from: st.embedF32.contents(), byteCount: v * d * 4)
        }
        w.lmHead.withUnsafeMutableBytes { dst in
            dst.baseAddress!.copyMemory(from: st.lmHeadF32.contents(), byteCount: v * d * 4)
        }
        w.finalGamma.withUnsafeMutableBytes { dst in
            dst.baseAddress!.copyMemory(from: wFinalGamma.contents(), byteCount: d * 4)
        }
        for l in 0..<config.numLayers {
            let lb = layerBufs[l]
            w.layers[l].gammaAttn.withUnsafeMutableBytes { dst in
                dst.baseAddress!.copyMemory(from: lb.gammaAttn.contents(), byteCount: d * 4)
            }
            w.layers[l].gammaFFN.withUnsafeMutableBytes { dst in
                dst.baseAddress!.copyMemory(from: lb.gammaFFN.contents(), byteCount: d * 4)
            }
            try ane.syncLayerRawFP16(
                l,
                wq: lb.wq.contents(), wk: lb.wk.contents(), wv: lb.wv.contents(), wo: lb.wo.contents(),
                w1: lb.w1.contents(), w3: lb.w3.contents(), w2: lb.w2.contents()
            )
        }
    }

    /// Merges external fp32 gradients (from ANE micro-batches in Hybrid mode) directly into shared Metal gradient buffers.
    public func addExternalGradients(_ ext: FullLMWeights, scale: Float) {
        let d = config.dim, h = config.hidden, v = config.vocabSize
        let bf16Grad = self.useFP8
        @Sendable func saxpyF32(_ dst: MTLBuffer, _ src: [Float], count: Int) {
            var sc = scale
            let dPtr = dst.contents().bindMemory(to: Float.self, capacity: count)
            src.withUnsafeBufferPointer { sPtr in
                vDSP_vsma(sPtr.baseAddress!, 1, &sc, dPtr, 1, dPtr, 1, vDSP_Length(count))
            }
        }
        @Sendable func saxpyGrad2D(_ dst: MTLBuffer, offsetElems: Int = 0, _ src: [Float], count: Int) {
            if !bf16Grad {
                var sc = scale
                let dPtr = dst.contents().advanced(by: offsetElems * 4).bindMemory(to: Float.self, capacity: count)
                src.withUnsafeBufferPointer { sPtr in
                    vDSP_vsma(sPtr.baseAddress!, 1, &sc, dPtr, 1, dPtr, 1, vDSP_Length(count))
                }
                return
            }
            let dPtr = dst.contents().advanced(by: offsetElems * 2).bindMemory(to: UInt16.self, capacity: count)
            src.withUnsafeBufferPointer { sPtr in
                for i in 0..<count {
                    let cur = Float(bitPattern: UInt32(dPtr[i]) << 16)
                    let val = cur + scale * sPtr[i]
                    let bits = val.bitPattern
                    if (bits & 0x7F80_0000) == 0x7F80_0000 {
                        dPtr[i] = UInt16(bits >> 16) | ((bits & 0x007F_FFFF) != 0 ? 0x0040 : 0)
                    } else {
                        dPtr[i] = UInt16((bits &+ 0x7FFF &+ ((bits >> 16) & 1)) >> 16)
                    }
                }
            }
        }
        saxpyF32(bufDEmbed, ext.embed, count: v * d)
        saxpyF32(bufDFinalGamma, ext.finalGamma, count: d)
        saxpyGrad2D(bufDLMHead, ext.lmHead, count: v * d)
        DispatchQueue.concurrentPerform(iterations: config.numLayers) { l in
            let lb = self.layerBufs[l]
            let el = ext.layers[l]
            saxpyF32(lb.dGammaAttn, el.gammaAttn, count: d)
            saxpyGrad2D(lb.dWqkv, offsetElems: 0, el.wq, count: d * d)
            saxpyGrad2D(lb.dWqkv, offsetElems: d * d, el.wk, count: d * d)
            saxpyGrad2D(lb.dWqkv, offsetElems: 2 * d * d, el.wv, count: d * d)
            saxpyGrad2D(lb.dWo, el.wo, count: d * d)
            saxpyF32(lb.dGammaFFN, el.gammaFFN, count: d)
            saxpyGrad2D(lb.dW13, offsetElems: 0, el.w1, count: h * d)
            saxpyGrad2D(lb.dW13, offsetElems: h * d, el.w3, count: h * d)
            saxpyGrad2D(lb.dW2, el.w2, count: d * h)
        }
    }

    /// Runs fused decoupled AdamW across all 134M+ parameters on the M6 GPU in a single command buffer,
    /// updating fp32 master weights, moments, and fp16 compute weights in-place with Rule-5 NaN/Inf detection.
    public func applyGPUAdamW(
        gradScale: Float,
        lr: Float,
        beta1: Float = 0.9,
        beta2: Float = 0.95,
        eps: Float = 1e-8,
        weightDecay: Float = 0.01,
        step: Int
    ) throws {
        guard let st = gpuAdam else {
            throw EngineError.invalidInput(detail: "GPU AdamW not enabled")
        }
        guard let cb = queue.makeCommandBuffer() else {
            throw EngineError.invalidInput(detail: "Failed to create Metal command buffer for AdamW")
        }
        if let f8 = fp8, let blit = cb.makeBlitCommandEncoder() {
            blit.fill(buffer: f8.bufWeightAmax, range: 0..<(f8.weightSlotCount * 4), value: 0)
            blit.endEncoding()
        }
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw EngineError.invalidInput(detail: "Failed to create Metal compute encoder for AdamW")
        }
        st.nonFiniteFlag.contents().bindMemory(to: UInt32.self, capacity: 1).pointee = 0
        let invBias1 = Float(1.0 / (1.0 - pow(Double(beta1), Double(step))))
        let invBias2 = Float(1.0 / (1.0 - pow(Double(beta2), Double(step))))

        struct AdamP {
            var n: UInt32; var gradScale: Float; var lr: Float; var beta1: Float
            var beta2: Float; var invBias1: Float; var invBias2: Float; var eps: Float; var weightDecay: Float; var amaxSlot: UInt32
        }

        func stepF32ToF16(w32: MTLBuffer, w16: MTLBuffer, g: MTLBuffer, gOff: Int = 0, m: MTLBuffer, v: MTLBuffer, count: Int, fp8Dst: MTLBuffer? = nil, fp8DstOff: Int = 0, fp8Slot: Int = -1) {
            if let f8 = fp8, let dst8 = fp8Dst, fp8Slot >= 0 {
                // Single-pass float4/bfloat4 vectorized AdamW -> delayed-scale FP8 E4M3 pack in registers (21 B/param!)
                var p = AdamP(n: UInt32(count / 4), gradScale: gradScale, lr: lr, beta1: beta1, beta2: beta2, invBias1: invBias1, invBias2: invBias2, eps: eps, weightDecay: weightDecay, amaxSlot: UInt32(fp8Slot))
                enc.setComputePipelineState(f8.pAdamWF32ToFP8Vec4)
                enc.setBuffer(w32, offset: 0, index: 0)
                enc.setBuffer(dst8, offset: fp8DstOff, index: 1)
                enc.setBuffer(g, offset: gOff, index: 2)
                enc.setBuffer(m, offset: 0, index: 3)
                enc.setBuffer(v, offset: 0, index: 4)
                enc.setBuffer(st.nonFiniteFlag, offset: 0, index: 5)
                enc.setBuffer(f8.bufWeightScales, offset: 0, index: 6)
                enc.setBuffer(f8.bufWeightAmax, offset: 0, index: 7)
                enc.setBytes(&p, length: MemoryLayout<AdamP>.stride, index: 8)
                let tg = min(f8.pAdamWF32ToFP8Vec4.maxTotalThreadsPerThreadgroup, 256)
                enc.dispatchThreads(MTLSize(width: count / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
            } else if let f8 = fp8 {
                // Embed table when useFP8: BF16 m/v moments -> FP32 master + FP16 embed!
                var p = AdamP(n: UInt32(count / 4), gradScale: gradScale, lr: lr, beta1: beta1, beta2: beta2, invBias1: invBias1, invBias2: invBias2, eps: eps, weightDecay: weightDecay, amaxSlot: 0)
                enc.setBuffer(w32, offset: 0, index: 0)
                enc.setBuffer(w16, offset: 0, index: 1)
                enc.setBuffer(g, offset: gOff, index: 2)
                enc.setBuffer(m, offset: 0, index: 3)
                enc.setBuffer(v, offset: 0, index: 4)
                enc.setBuffer(st.nonFiniteFlag, offset: 0, index: 5)
                enc.setBytes(&p, length: MemoryLayout<AdamP>.stride, index: 6)
                dispatch1D(enc, f8.pAdamWF32ToF16BF16Vec4, count: count / 4)
            } else {
                var p = AdamP(n: UInt32(count / 4), gradScale: gradScale, lr: lr, beta1: beta1, beta2: beta2, invBias1: invBias1, invBias2: invBias2, eps: eps, weightDecay: weightDecay, amaxSlot: 0)
                enc.setBuffer(w32, offset: 0, index: 0)
                enc.setBuffer(w16, offset: 0, index: 1)
                enc.setBuffer(g, offset: gOff, index: 2)
                enc.setBuffer(m, offset: 0, index: 3)
                enc.setBuffer(v, offset: 0, index: 4)
                enc.setBuffer(st.nonFiniteFlag, offset: 0, index: 5)
                enc.setBytes(&p, length: MemoryLayout<AdamP>.stride, index: 6)
                dispatch1D(enc, pAdamWF32ToF16, count: count / 4)
            }
        }
        func stepF32(w32: MTLBuffer, g: MTLBuffer, m: MTLBuffer, v: MTLBuffer, count: Int) {
            var p = AdamP(n: UInt32(count), gradScale: gradScale, lr: lr, beta1: beta1, beta2: beta2, invBias1: invBias1, invBias2: invBias2, eps: eps, weightDecay: weightDecay, amaxSlot: 0)
            enc.setBuffer(w32, offset: 0, index: 0)
            enc.setBuffer(g, offset: 0, index: 1)
            enc.setBuffer(m, offset: 0, index: 2)
            enc.setBuffer(v, offset: 0, index: 3)
            enc.setBuffer(st.nonFiniteFlag, offset: 0, index: 4)
            enc.setBytes(&p, length: MemoryLayout<AdamP>.stride, index: 5)
            dispatch1D(enc, pAdamWF32, count: count)
        }

        let d = config.dim, h = config.hidden, v = config.vocabSize
        let dWBytes = useFP8 ? 2 : 4
        stepF32ToF16(w32: st.embedF32, w16: wEmbed, g: bufDEmbed, m: st.embedM, v: st.embedV, count: v * d)
        stepF32(w32: wFinalGamma, g: bufDFinalGamma, m: st.finalGammaM, v: st.finalGammaV, count: d)
        stepF32ToF16(w32: st.lmHeadF32, w16: wLMHead, g: bufDLMHead, m: st.lmHeadM, v: st.lmHeadV, count: v * d, fp8Dst: fp8?.wLMHead, fp8Slot: config.numLayers * 7)
        if let f8 = fp8 {
            encodeFP8Transpose(enc, f8: f8, src: f8.wLMHead, dst: f8.wLMHeadT, rows: v, cols: d)
        }
        for l in 0..<config.numLayers {
            let lb = layerBufs[l]
            let sl = st.layers[l]
            let fl = fp8?.layers[l]
            let wb = l * 7
            stepF32(w32: lb.gammaAttn, g: lb.dGammaAttn, m: sl.gaM, v: sl.gaV, count: d)
            stepF32ToF16(w32: sl.wqF32, w16: lb.wq, g: lb.dWqkv, gOff: 0, m: sl.wqM, v: sl.wqV, count: d * d, fp8Dst: fl?.wQKV, fp8DstOff: 0, fp8Slot: wb + 0)
            stepF32ToF16(w32: sl.wkF32, w16: lb.wk, g: lb.dWqkv, gOff: d * d * dWBytes, m: sl.wkM, v: sl.wkV, count: d * d, fp8Dst: fl?.wQKV, fp8DstOff: d * d, fp8Slot: wb + 0)
            stepF32ToF16(w32: sl.wvF32, w16: lb.wv, g: lb.dWqkv, gOff: 2 * d * d * dWBytes, m: sl.wvM, v: sl.wvV, count: d * d, fp8Dst: fl?.wQKV, fp8DstOff: 2 * d * d, fp8Slot: wb + 0)
            stepF32ToF16(w32: sl.woF32, w16: lb.wo, g: lb.dWo, m: sl.woM, v: sl.woV, count: d * d, fp8Dst: fl?.wo, fp8Slot: wb + 3)
            stepF32(w32: lb.gammaFFN, g: lb.dGammaFFN, m: sl.gfM, v: sl.gfV, count: d)
            stepF32ToF16(w32: sl.w1F32, w16: lb.w1, g: lb.dW13, gOff: 0, m: sl.w1M, v: sl.w1V, count: h * d, fp8Dst: fl?.w13, fp8DstOff: 0, fp8Slot: wb + 4)
            stepF32ToF16(w32: sl.w3F32, w16: lb.w3, g: lb.dW13, gOff: h * d * dWBytes, m: sl.w3M, v: sl.w3V, count: h * d, fp8Dst: fl?.w13, fp8DstOff: h * d, fp8Slot: wb + 4)
            stepF32ToF16(w32: sl.w2F32, w16: lb.w2, g: lb.dW2, m: sl.w2M, v: sl.w2V, count: d * h, fp8Dst: fl?.w2, fp8Slot: wb + 6)
        }
        if let f8 = fp8 {
            var nSlots = UInt32(config.numLayers * 7 + 1) // Leave frozen teacher lmHead slot untouched!
            enc.setComputePipelineState(f8.pFinalizeWeightScales)
            enc.setBuffer(f8.bufWeightAmax, offset: 0, index: 0)
            enc.setBuffer(f8.bufWeightScales, offset: 0, index: 1)
            enc.setBytes(&nSlots, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: config.numLayers * 7 + 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(64, config.numLayers * 7 + 1), height: 1, depth: 1))
            fp16WeightsDirty = true
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw EngineError.invalidInput(detail: "Metal GPU AdamW failed: \(err.localizedDescription)")
        }
        if st.nonFiniteFlag.contents().bindMemory(to: UInt32.self, capacity: 1).pointee != 0 {
            throw EngineError.nonFiniteDetected(stage: "gpu.adamw")
        }
    }

    private func mat(_ buf: MTLBuffer, offset: Int = 0, rows: Int, cols: Int, f32: Bool = false) -> MPSMatrix {
        let dt: MPSDataType = f32 ? .float32 : .float16
        let rb = cols * (f32 ? 4 : 2)
        return MPSMatrix(buffer: buf, offset: offset, descriptor: MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: rb, dataType: dt))
    }

    private func dispatch1D(_ enc: MTLComputeCommandEncoder, _ pipe: MTLComputePipelineState, count: Int) {
        enc.setComputePipelineState(pipe)
        let tg = min(pipe.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    private func encodeRMSFwd(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, gamma: MTLBuffer, out: MTLBuffer, invRms: MTLBuffer, t: Int, d: Int) {
        var params = (UInt32(t), UInt32(d), config.rmsEps)
        enc.setComputePipelineState(pRMSFwd)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(gamma, offset: 0, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.setBuffer(invRms, offset: 0, index: 3)
        enc.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (t + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeRMSBwd(_ enc: MTLComputeCommandEncoder, dy: MTLBuffer, x: MTLBuffer, gamma: MTLBuffer, invRms: MTLBuffer, dx: MTLBuffer, dGamma: MTLBuffer, t: Int, d: Int, accFlag: UInt32) {
        var params = (UInt32(t), UInt32(d))
        var dgParams = (UInt32(t), UInt32(d), accFlag)
        enc.setComputePipelineState(pRMSBwdDX)
        enc.setBuffer(dy, offset: 0, index: 0)
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(gamma, offset: 0, index: 2)
        enc.setBuffer(invRms, offset: 0, index: 3)
        enc.setBuffer(dx, offset: 0, index: 4)
        enc.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (t + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pRMSBwdDG)
        enc.setBuffer(dy, offset: 0, index: 0)
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(invRms, offset: 0, index: 2)
        enc.setBuffer(dGamma, offset: 0, index: 3)
        enc.setBytes(&dgParams, length: MemoryLayout.size(ofValue: dgParams), index: 4)
        // 16 half4 columns (= 64 scalar cols) x 16 row-workers = 256 threads/TG!
        enc.dispatchThreadgroups(MTLSize(width: (d / 4 + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeRMSBwdDGOnly(_ enc: MTLComputeCommandEncoder, dy: MTLBuffer, x: MTLBuffer, invRms: MTLBuffer, dGamma: MTLBuffer, t: Int, d: Int, accFlag: UInt32) {
        var dgParams = (UInt32(t), UInt32(d), accFlag)
        enc.setComputePipelineState(pRMSBwdDG)
        enc.setBuffer(dy, offset: 0, index: 0)
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(invRms, offset: 0, index: 2)
        enc.setBuffer(dGamma, offset: 0, index: 3)
        enc.setBytes(&dgParams, length: MemoryLayout.size(ofValue: dgParams), index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (d / 4 + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Uploads a frozen teacher's `lmHead` (`[V, D]`) ONCE to GPU memory so online ANE-Teacher -> GPU-Student
    /// distillation only transfers tiny `[T, D]` hidden states from the ANE and projects logits on GPU at 38.6 TFLOPS!
    public func setTeacherLMHead(_ lmHeadWeights: [Float]) throws {
        let d = config.dim, v = config.vocabSize, t = batchSize * config.seq
        guard lmHeadWeights.count == v * d else {
            throw EngineError.invalidInput(detail: "Teacher lmHead expected \(v * d) floats, got \(lmHeadWeights.count)")
        }
        if wTeacherLMHead == nil {
            wTeacherLMHead = device.makeBuffer(length: v * d * 2, options: .storageModeShared)
        }
        if bufTeacherHidden == nil {
            bufTeacherHidden = device.makeBuffer(length: t * d * 2, options: .storageModeShared)
        }
        if bufTeacherLogits == nil {
            bufTeacherLogits = device.makeBuffer(length: t * v * 2, options: .storageModeShared)
        }
        guard let wT = wTeacherLMHead else {
            throw EngineError.invalidInput(detail: "Failed to allocate teacher lmHead buffer")
        }
        writeFP16(lmHeadWeights, to: wT)
        if let f8 = fp8 {
            if wTeacherLMHeadFP8 == nil {
                wTeacherLMHeadFP8 = device.makeBuffer(length: v * d, options: .storageModeShared)
            }
            if bufTeacherHiddenFP8 == nil {
                bufTeacherHiddenFP8 = device.makeBuffer(length: t * d, options: .storageModeShared)
            }
            if let wT8 = wTeacherLMHeadFP8, let cb = queue.makeCommandBuffer() {
                let slot = config.numLayers * 7 + 1
                if let blit = cb.makeBlitCommandEncoder() {
                    blit.fill(buffer: f8.bufWeightAmax, range: (slot * 4)..<((slot + 1) * 4), value: 0)
                    blit.endEncoding()
                }
                let enc = cb.makeComputeCommandEncoder()!
                encodeFP8Quant(enc, f8: f8, srcF16: wT, dstFP8: wT8, amaxBuf: f8.bufWeightAmax, scaleBuf: f8.bufWeightScales, slot: slot, count: v * d)
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
            }
        }
    }

    /// Zero-readback GPU forward + backward that accumulates ALL gradients (including dEmbed!) directly on GPU!
    /// Pass either full `teacherLogits` (`[T, V]`) OR ANE-produced `teacherHidden` (`[T, D]`, projected on GPU via `setTeacherLMHead`!).
    public func forwardBackwardAccumulate(
        inputs: [Int],
        targets: [Int],
        accumulate: Bool,
        teacherLogits: [Float]? = nil,
        teacherHidden: [Float]? = nil,
        distillAlpha: Float = 0.5,
        temperature: Float = 2.0
    ) throws -> Float {
        return try runForwardBackwardOnGPU(
            inputs: inputs, targets: targets, accumulate: accumulate, scatterDEmbedOnGPU: true,
            teacherLogits: teacherLogits, teacherHidden: teacherHidden, distillAlpha: distillAlpha, temperature: temperature
        )
    }

    /// Runs ONE batched forward + backward pass on the M6 Metal GPU (`batchSize * seq` tokens) and returns CPU gradients.
    /// Optionally blends KL-divergence distillation gradients from `teacherLogits` or `teacherHidden` (produced in parallel on ANE!).
    public func forwardBackwardBatch(
        inputs: [Int],
        targets: [Int],
        teacherLogits: [Float]? = nil,
        teacherHidden: [Float]? = nil,
        distillAlpha: Float = 0.5,
        temperature: Float = 2.0
    ) throws -> (loss: Float, grads: FullLMWeights) {
        let d = config.dim, h = config.hidden, v = config.vocabSize
        let meanLoss = try runForwardBackwardOnGPU(
            inputs: inputs, targets: targets, accumulate: false, scatterDEmbedOnGPU: true,
            teacherLogits: teacherLogits, teacherHidden: teacherHidden, distillAlpha: distillAlpha, temperature: temperature
        )

        let dEmbed = readFP32(from: bufDEmbed, count: v * d)

        let layerGrads: [BlockWeightsFP32] = layerBufs.map { lb in
            BlockWeightsFP32(
                gammaAttn: readFP32(from: lb.dGammaAttn, count: d),
                wq: readGrad2D(from: lb.dWqkv, offsetElems: 0, count: d * d),
                wk: readGrad2D(from: lb.dWqkv, offsetElems: d * d, count: d * d),
                wv: readGrad2D(from: lb.dWqkv, offsetElems: 2 * d * d, count: d * d),
                wo: readGrad2D(from: lb.dWo, count: d * d),
                gammaFFN: readFP32(from: lb.dGammaFFN, count: d),
                w1: readGrad2D(from: lb.dW13, offsetElems: 0, count: h * d),
                w3: readGrad2D(from: lb.dW13, offsetElems: h * d, count: h * d),
                w2: readGrad2D(from: lb.dW2, count: d * h)
            )
        }

        let grads = FullLMWeights(
            embed: dEmbed,
            layers: layerGrads,
            finalGamma: readFP32(from: bufDFinalGamma, count: d),
            lmHead: readGrad2D(from: bufDLMHead, count: v * d)
        )
        return (meanLoss, grads)
    }

    private func runForwardBackwardOnGPU(
        inputs: [Int],
        targets: [Int],
        accumulate: Bool,
        scatterDEmbedOnGPU: Bool,
        teacherLogits: [Float]?,
        teacherHidden: [Float]?,
        distillAlpha: Float,
        temperature: Float
    ) throws -> Float {
        let t = batchSize * config.seq
        let d = config.dim, h = config.hidden, v = config.vocabSize
        guard inputs.count == t && targets.count == t else {
            throw EngineError.invalidInput(detail: "Expected \(t) tokens, got \(inputs.count)")
        }
        let accFlag: UInt32 = accumulate ? 1 : 0
        let bwdW_DD = accumulate ? mmDD_BwdW_Acc : mmDD_BwdW
        let bwdW_HD = accumulate ? mmHD_BwdW_Acc : mmHD_BwdW
        let bwdW_DH = accumulate ? mmDH_BwdW_Acc : mmDH_BwdW
        let bwdW_Head = accumulate ? mmHead_BwdW_Acc : mmHead_BwdW

        // Write token IDs
        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: t)
        let tgtPtr = bufTargets.contents().bindMemory(to: UInt32.self, capacity: t)
        for i in 0..<t {
            tokPtr[i] = UInt32(inputs[i])
            tgtPtr[i] = UInt32(targets[i])
        }

        var useGPUProjectedTeacher = false
        if let th = teacherHidden {
            guard th.count == t * d, let bTH = bufTeacherHidden, wTeacherLMHead != nil, bufTeacherLogits != nil else {
                throw EngineError.invalidInput(detail: "Call setTeacherLMHead before passing teacherHidden (\(th.count) vs \(t * d))")
            }
            writeFP16(th, to: bTH)
            useGPUProjectedTeacher = true
        } else if let tl = teacherLogits {
            if bufTeacherLogits == nil {
                bufTeacherLogits = device.makeBuffer(length: t * v * 2, options: .storageModeShared)
            }
            if let tb = bufTeacherLogits {
                writeFP16(tl, to: tb)
            }
        }
        let hasTeacher = useGPUProjectedTeacher || (bufTeacherLogits != nil && teacherLogits != nil)

        guard let cb = queue.makeCommandBuffer() else {
            throw EngineError.invalidInput(detail: "Failed to create Metal command buffer")
        }

        if let f8 = fp8 {
            encodeForwardBackwardFP8(
                cb: cb, f8: f8, accumulate: accumulate, scatterDEmbedOnGPU: scatterDEmbedOnGPU,
                hasTeacherLogits: hasTeacher, projectTeacherHidden: useGPUProjectedTeacher,
                distillAlpha: distillAlpha, temperature: temperature
            )
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error {
                throw EngineError.invalidInput(detail: "Metal GPU FP8 execution failed: \(err.localizedDescription)")
            }
            fp8?.hasDelayedActScales = true
            let losses = readFP32(from: bufLosses, count: t)
            var meanLoss: Float = 0
            vDSP_sve(losses, 1, &meanLoss, vDSP_Length(t))
            meanLoss /= Float(t)
            guard meanLoss.isFinite else {
                throw EngineError.nonFiniteDetected(stage: "gpu.fp8.loss")
            }
            return meanLoss
        }

        // 1. Embedding gather
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var dims = (UInt32(t), UInt32(d))
            enc.setBuffer(bufTokens, offset: 0, index: 0)
            enc.setBuffer(wEmbed, offset: 0, index: 1)
            enc.setBuffer(layerBufs[0].x, offset: 0, index: 2)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
            dispatch1D(enc, pEmbedGather, count: t * d)
            enc.endEncoding()
        }

        // 2. Transformer layers forward
        for l in 0..<config.numLayers {
            let lb = layerBufs[l]
            let nextX = (l + 1 < config.numLayers) ? layerBufs[l + 1].x : bufXCur

            // Pre-attention RMSNorm (simdgroup-parallel 256 threads/row)
            do {
                let enc = cb.makeComputeCommandEncoder()!
                encodeRMSFwd(enc, x: lb.x, gamma: lb.gammaAttn, out: lb.xn1, invRms: lb.invRms1, t: t, d: d)
                enc.endEncoding()
            }

            // Q, K, V projections + Causal Attention (2x-occupancy Fused FlashAttention-2 when HD==64, batched MPS otherwise!)
            let mXn1 = mat(lb.xn1, rows: t, cols: d)
            let qkvPlaneBytes = t * d * 2
            if useFlashHD64 {
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: 0, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: qkvPlaneBytes, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: 2 * qkvPlaneBytes, rows: t, cols: d))
                let enc = cb.makeComputeCommandEncoder()!
                encodeFlashAttentionForward(enc, q: lb.qkv, qOff: 0, k: lb.qkv, kOff: qkvPlaneBytes, v: lb.qkv, vOff: 2 * qkvPlaneBytes, out: lb.attnOut, lse: lb.lse)
                enc.endEncoding()
            } else {
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(bufQBH, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(bufKBH, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(bufVBH, rows: t, cols: d))
                encodeBatchedAttentionForward(cb: cb, qRaw: bufQBH, kRaw: bufKBH, vRaw: bufVBH, qBH: lb.qkv, qOff: 0, kBH: lb.qkv, kOff: qkvPlaneBytes, vBH: lb.qkv, vOff: 2 * qkvPlaneBytes, probs: lb.probs, out: lb.attnOut)
            }

            // Wo projection + residual -> x2 + pre-FFN RMSNorm in one compute encoder!
            mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mat(lb.attnOut, rows: t, cols: d), rightMatrix: mat(lb.wo, rows: d, cols: d), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(lb.x, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(lb.x2, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)

                encodeRMSFwd(enc, x: lb.x2, gamma: lb.gammaFFN, out: lb.xn2, invRms: lb.invRms2, t: t, d: d)
                enc.endEncoding()
            }

            // W1, W3 projections -> SwiGLU -> W2 -> residual
            let mXn2 = mat(lb.xn2, rows: t, cols: d)
            let hPlaneBytes = t * h * 2
            mmHD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn2, rightMatrix: mat(lb.w1, rows: h, cols: d), resultMatrix: mat(lb.h13, offset: 0, rows: t, cols: h))
            mmHD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn2, rightMatrix: mat(lb.w3, rows: h, cols: d), resultMatrix: mat(lb.h13, offset: hPlaneBytes, rows: t, cols: h))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * h)
                enc.setBuffer(lb.h13, offset: 0, index: 0)
                enc.setBuffer(lb.h13, offset: hPlaneBytes, index: 1)
                enc.setBuffer(lb.gate, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pSwiGLUFwd, count: (t * h) / 4)
                enc.endEncoding()
            }
            mmDH_Fwd.encode(commandBuffer: cb, leftMatrix: mat(lb.gate, rows: t, cols: h), rightMatrix: mat(lb.w2, rows: d, cols: h), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(lb.x2, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(nextX, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)
                enc.endEncoding()
            }
        }

        // 3. Final RMSNorm + LM Head + Cross-Entropy (or Distillation)
        do {
            let enc = cb.makeComputeCommandEncoder()!
            encodeRMSFwd(enc, x: bufXCur, gamma: wFinalGamma, out: bufXNorm, invRms: bufInvRmsFinal, t: t, d: d)
            enc.endEncoding()
        }
        mmHead_Fwd.encode(commandBuffer: cb, leftMatrix: mat(bufXNorm, rows: t, cols: d), rightMatrix: mat(wLMHead, rows: v, cols: d), resultMatrix: mat(bufLogits, rows: t, cols: v))
        if useGPUProjectedTeacher, let bTH = bufTeacherHidden, let wT = wTeacherLMHead, let tb = bufTeacherLogits {
            mmHead_Fwd.encode(commandBuffer: cb, leftMatrix: mat(bTH, rows: t, cols: d), rightMatrix: mat(wT, rows: v, cols: d), resultMatrix: mat(tb, rows: t, cols: v))
        }

        do {
            let enc = cb.makeComputeCommandEncoder()!
            if hasTeacher, let tb = bufTeacherLogits {
                var params = (UInt32(t), UInt32(v), distillAlpha, temperature)
                enc.setComputePipelineState(pDistillGrad)
                enc.setBuffer(bufLogits, offset: 0, index: 0)
                enc.setBuffer(tb, offset: 0, index: 1)
                enc.setBuffer(bufTargets, offset: 0, index: 2)
                enc.setBuffer(bufLosses, offset: 0, index: 3)
                enc.setBuffer(bufDLogits, offset: 0, index: 4)
                enc.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                var params = (UInt32(t), UInt32(v))
                enc.setComputePipelineState(pCELossGrad)
                enc.setBuffer(bufLogits, offset: 0, index: 0)
                enc.setBuffer(bufTargets, offset: 0, index: 1)
                enc.setBuffer(bufLosses, offset: 0, index: 2)
                enc.setBuffer(bufDLogits, offset: 0, index: 3)
                enc.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            enc.endEncoding()
        }

        // 4. Backward: LM Head + Final RMSNorm
        bwdW_Head.encode(commandBuffer: cb, leftMatrix: mat(bufDLogits, rows: t, cols: v), rightMatrix: mat(bufXNorm, rows: t, cols: d), resultMatrix: mat(bufDLMHead, rows: v, cols: d, f32: true))
        mmHead_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDLogits, rows: t, cols: v), rightMatrix: mat(wLMHead, rows: v, cols: d), resultMatrix: mat(bufTmpD, rows: t, cols: d))
        do {
            let enc = cb.makeComputeCommandEncoder()!
            encodeRMSBwd(enc, dy: bufTmpD, x: bufXCur, gamma: wFinalGamma, invRms: bufInvRmsFinal, dx: bufDY, dGamma: bufDFinalGamma, t: t, d: d, accFlag: accFlag)
            enc.endEncoding()
        }

        // 5. Transformer layers backward
        for l in stride(from: config.numLayers - 1, through: 0, by: -1) {
            let lb = layerBufs[l]
            // W2 backward
            bwdW_DH.encode(commandBuffer: cb, leftMatrix: mat(bufDY, rows: t, cols: d), rightMatrix: mat(lb.gate, rows: t, cols: h), resultMatrix: mat(lb.dW2, rows: d, cols: h, f32: true))
            mmDH_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDY, rows: t, cols: d), rightMatrix: mat(lb.w2, rows: d, cols: h), resultMatrix: mat(bufDGate, rows: t, cols: h))
            // SwiGLU backward
            let hPlaneBytes = t * h * 2
            let qkvPlaneBytes = t * d * 2
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * h)
                enc.setBuffer(bufDGate, offset: 0, index: 0)
                enc.setBuffer(lb.h13, offset: 0, index: 1)
                enc.setBuffer(lb.h13, offset: hPlaneBytes, index: 2)
                enc.setBuffer(bufDH13, offset: 0, index: 3)
                enc.setBuffer(bufDH13, offset: hPlaneBytes, index: 4)
                enc.setBytes(&n, length: 4, index: 5)
                dispatch1D(enc, pSwiGLUBwd, count: (t * h) / 4)
                enc.endEncoding()
            }
            // W1, W3 backward
            let mXn2 = mat(lb.xn2, rows: t, cols: d)
            bwdW_HD.encode(commandBuffer: cb, leftMatrix: mat(bufDH13, offset: 0, rows: t, cols: h), rightMatrix: mXn2, resultMatrix: mat(lb.dW13, offset: 0, rows: h, cols: d, f32: true))
            bwdW_HD.encode(commandBuffer: cb, leftMatrix: mat(bufDH13, offset: hPlaneBytes, rows: t, cols: h), rightMatrix: mXn2, resultMatrix: mat(lb.dW13, offset: h * d * 4, rows: h, cols: d, f32: true))
            mmHD_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDH13, offset: 0, rows: t, cols: h), rightMatrix: mat(lb.w1, rows: h, cols: d), resultMatrix: mat(bufDXn2, rows: t, cols: d))
            mmHD_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDH13, offset: hPlaneBytes, rows: t, cols: h), rightMatrix: mat(lb.w3, rows: h, cols: d), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(bufDXn2, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBytes(&n, length: 4, index: 2)
                dispatch1D(enc, pAddInPlace, count: (t * d) / 4)

                encodeRMSBwd(enc, dy: bufDXn2, x: lb.x2, gamma: lb.gammaFFN, invRms: lb.invRms2, dx: bufTmpD, dGamma: lb.dGammaFFN, t: t, d: d, accFlag: accFlag)

                enc.setBuffer(bufDY, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(bufDX2, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)
                enc.endEncoding()
            }

            // Wo backward
            bwdW_DD.encode(commandBuffer: cb, leftMatrix: mat(bufDX2, rows: t, cols: d), rightMatrix: mat(lb.attnOut, rows: t, cols: d), resultMatrix: mat(lb.dWo, rows: d, cols: d, f32: true))
            mmDD_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDX2, rows: t, cols: d), rightMatrix: mat(lb.wo, rows: d, cols: d), resultMatrix: mat(bufDAttnOut, rows: t, cols: d))

            // Multi-head attention backward (2x-occupancy single-pass FlashAttention-2 when HD==64!)
            if useFlashHD64 {
                let enc = cb.makeComputeCommandEncoder()!
                encodeFlashAttentionBackward(enc, q: lb.qkv, qOff: 0, k: lb.qkv, kOff: qkvPlaneBytes, v: lb.qkv, vOff: 2 * qkvPlaneBytes, out: lb.attnOut, dOut: bufDAttnOut, lse: lb.lse, dQ: bufDQKV, dQOff: 0, dK: bufDQKV, dKOff: qkvPlaneBytes, dV: bufDQKV, dVOff: 2 * qkvPlaneBytes)
                enc.endEncoding()
            } else {
                encodeBatchedAttentionBackward(
                    cb: cb, dOut: bufDAttnOut, qBH: lb.qkv, qOff: 0, kBH: lb.qkv, kOff: qkvPlaneBytes, vBH: lb.qkv, vOff: 2 * qkvPlaneBytes, probs: lb.probs,
                    dQ: bufDQKV, dQOff: 0, dK: bufDQKV, dKOff: qkvPlaneBytes, dV: bufDQKV, dVOff: 2 * qkvPlaneBytes
                )
            }

            // Q, K, V backward
            let mXn1 = mat(lb.xn1, rows: t, cols: d)
            bwdW_DD.encode(commandBuffer: cb, leftMatrix: mat(bufDQKV, offset: 0, rows: t, cols: d), rightMatrix: mXn1, resultMatrix: mat(lb.dWqkv, offset: 0, rows: d, cols: d, f32: true))
            bwdW_DD.encode(commandBuffer: cb, leftMatrix: mat(bufDQKV, offset: qkvPlaneBytes, rows: t, cols: d), rightMatrix: mXn1, resultMatrix: mat(lb.dWqkv, offset: d * d * 4, rows: d, cols: d, f32: true))
            bwdW_DD.encode(commandBuffer: cb, leftMatrix: mat(bufDQKV, offset: 2 * qkvPlaneBytes, rows: t, cols: d), rightMatrix: mXn1, resultMatrix: mat(lb.dWqkv, offset: 2 * d * d * 4, rows: d, cols: d, f32: true))
            mmDD_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDQKV, offset: 0, rows: t, cols: d), rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(bufDXn1, rows: t, cols: d))
            mmDD_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDQKV, offset: qkvPlaneBytes, rows: t, cols: d), rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(bufDXn1, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBytes(&n, length: 4, index: 2)
                dispatch1D(enc, pAddInPlace, count: (t * d) / 4)
                enc.endEncoding()
            }
            mmDD_BwdX.encode(commandBuffer: cb, leftMatrix: mat(bufDQKV, offset: 2 * qkvPlaneBytes, rows: t, cols: d), rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(bufDXn1, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBytes(&n, length: 4, index: 2)
                dispatch1D(enc, pAddInPlace, count: (t * d) / 4)

                encodeRMSBwd(enc, dy: bufDXn1, x: lb.x, gamma: lb.gammaAttn, invRms: lb.invRms1, dx: bufTmpD, dGamma: lb.dGammaAttn, t: t, d: d, accFlag: accFlag)

                enc.setBuffer(bufDX2, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(bufDY, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)
                enc.endEncoding()
            }
        }

        // 6. GPU-resident hardware blit zero + atomic float dEmbed scatter (eliminates 98 MB CPU memset + readback stall!)
        if scatterDEmbedOnGPU {
            if !accumulate, let blit = cb.makeBlitCommandEncoder() {
                blit.fill(buffer: bufDEmbed, range: 0..<(v * d * 4), value: 0)
                blit.endEncoding()
            }
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var dims = (UInt32(t), UInt32(d))
                enc.setBuffer(bufTokens, offset: 0, index: 0)
                enc.setBuffer(bufDY, offset: 0, index: 1)
                enc.setBuffer(bufDEmbed, offset: 0, index: 2)
                enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
                dispatch1D(enc, pEmbedScatter, count: t * d)
                enc.endEncoding()
            }
        }

        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw EngineError.invalidInput(detail: "Metal GPU execution failed: \(err.localizedDescription)")
        }

        let losses = readFP32(from: bufLosses, count: t)
        var meanLoss: Float = 0
        vDSP_sve(losses, 1, &meanLoss, vDSP_Length(t))
        meanLoss /= Float(t)
        guard meanLoss.isFinite else {
            throw EngineError.nonFiniteDetected(stage: "gpu.loss")
        }
        return meanLoss
    }

    /// Full Metal 4.1 Hardware FP8 E4M3 NAX Forward + Backward (32–38.6 TFLOPS on Apple M6, fp32 gradient accumulators!).
    private func encodeForwardBackwardFP8(
        cb: MTLCommandBuffer,
        f8: FP8State,
        accumulate: Bool,
        scatterDEmbedOnGPU: Bool,
        hasTeacherLogits: Bool,
        projectTeacherHidden: Bool,
        distillAlpha: Float,
        temperature: Float
    ) {
        let t = batchSize * config.seq
        let d = config.dim, h = config.hidden, v = config.vocabSize
        let accFlag: UInt32 = accumulate ? 1 : 0
        let aAmax = f8.bufActAmax, aSc = f8.bufActScales, wSc = f8.bufWeightScales
        let slotXNorm = config.numLayers * 4
        let slotDLogits = config.numLayers * 4 + 1
        let bwdSlotBase = config.numLayers * 4 + 2

        // Clear all activation/gradient amax slots ONCE in a single tiny blit!
        if let blit = cb.makeBlitCommandEncoder() {
            blit.fill(buffer: aAmax, range: 0..<(f8.actSlotCount * 4), value: 0)
            if scatterDEmbedOnGPU && !accumulate {
                blit.fill(buffer: bufDEmbed, range: 0..<(v * d * 4), value: 0)
            }
            blit.endEncoding()
        }

        // Keep ONE continuous compute encoder open across ALL layers when useFlashHD64 (zero encoder flushes!)
        var sharedEnc: MTLComputeCommandEncoder? = useFlashHD64 ? cb.makeComputeCommandEncoder()! : nil
        func withEnc(_ body: (MTLComputeCommandEncoder) -> Void) {
            if let e = sharedEnc {
                body(e)
            } else {
                let e = cb.makeComputeCommandEncoder()!
                body(e)
                e.endEncoding()
            }
        }

        let delayed = f8.hasDelayedActScales
        let s = config.seq, heads = config.heads, hd = 64

        // Helper for Direct-Device Metal 4.1 NAX FlashAttention-2 Forward from Fused QKV [T, 3*D] (1.83 ms for 12L!)
        func encodeNAXFlashFwd(_ enc: MTLComputeCommandEncoder, qkv: MTLBuffer, out: MTLBuffer, outFP8: MTLBuffer, lse: MTLBuffer, slot: Int, emitFP8: Bool) {
            var fp = (UInt32(batchSize), UInt32(heads), UInt32(s), UInt32(hd), Float(1.0 / sqrt(Float(hd))), UInt32(slot), UInt32(0), UInt32(emitFP8 ? 1 : 0))
            enc.setComputePipelineState(f8.pNAXFlashFwdHD64)
            enc.setBuffer(qkv, offset: 0, index: 0)
            enc.setBuffer(out, offset: 0, index: 1)
            enc.setBuffer(outFP8, offset: 0, index: 2)
            enc.setBuffer(lse, offset: 0, index: 3)
            enc.setBuffer(aSc, offset: 0, index: 4)
            enc.setBuffer(aAmax, offset: 0, index: 5)
            enc.setBytes(&fp, length: 32, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (s + 31) / 32, height: batchSize * heads, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        // Helper for Direct-Device Metal 4.1 NAX FlashAttention-2 Backward from Fused QKV [T, 3*D] (4.44 ms for 12L!)
        func encodeNAXFlashBwd(_ enc: MTLComputeCommandEncoder, qkv: MTLBuffer, out: MTLBuffer, dOut: MTLBuffer, lse: MTLBuffer, slotQKV: Int, emitFP8: Bool) {
            var prepP = (UInt32(batchSize), UInt32(heads), UInt32(s), UInt32(hd), Float(1.0 / sqrt(Float(hd))))
            enc.setComputePipelineState(pFlashBwdPrepHD64)
            enc.setBuffer(out, offset: 0, index: 0)
            enc.setBuffer(dOut, offset: 0, index: 1)
            enc.setBuffer(bufFlashD, offset: 0, index: 2)
            enc.setBuffer(bufFlashDQ32, offset: 0, index: 3)
            enc.setBytes(&prepP, length: 20, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (s + 3) / 4, height: batchSize * heads, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var bwdP = (UInt32(batchSize), UInt32(heads), UInt32(s), UInt32(hd), Float(1.0 / sqrt(Float(hd))), UInt32(slotQKV), UInt32(slotQKV), UInt32(emitFP8 ? 1 : 0))
            enc.setComputePipelineState(f8.pNAXFlashBwdHD64)
            enc.setBuffer(qkv, offset: 0, index: 0)
            enc.setBuffer(dOut, offset: 0, index: 1)
            enc.setBuffer(lse, offset: 0, index: 2)
            enc.setBuffer(bufFlashD, offset: 0, index: 3)
            enc.setBuffer(bufFlashDQ32, offset: 0, index: 4)
            enc.setBuffer(emitFP8 ? f8.bufGradQKV : bufDQKV, offset: 0, index: 5)
            enc.setBuffer(aSc, offset: 0, index: 6)
            enc.setBuffer(aAmax, offset: 0, index: 7)
            enc.setBytes(&bwdP, length: 32, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (s + 31) / 32, height: batchSize * heads, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            if emitFP8 {
                var qp = (UInt32((t * d) / 4), UInt32(d / 4), UInt32(slotQKV), UInt32(0))
                enc.setComputePipelineState(f8.pF32ToFP8QKVdQ)
                enc.setBuffer(bufFlashDQ32, offset: 0, index: 0)
                enc.setBuffer(f8.bufGradQKV, offset: 0, index: 1)
                enc.setBuffer(aSc, offset: 0, index: 2)
                enc.setBuffer(aAmax, offset: 0, index: 3)
                enc.setBytes(&qp, length: 16, index: 4)
                dispatch1D(enc, f8.pF32ToFP8QKVdQ, count: (t * d) / 4)
            } else {
                var qp = (UInt32((t * d) / 4), UInt32(d / 4))
                enc.setComputePipelineState(f8.pF32ToF16QKVdQ)
                enc.setBuffer(bufFlashDQ32, offset: 0, index: 0)
                enc.setBuffer(bufDQKV, offset: 0, index: 1)
                enc.setBytes(&qp, length: 8, index: 2)
                dispatch1D(enc, f8.pF32ToF16QKVdQ, count: (t * d) / 4)
            }
        }

        func encodeRMSFwdFP8(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, gamma: MTLBuffer, outFP8: MTLBuffer, invRms: MTLBuffer, slot: Int) {
            var rp = (UInt32(t), UInt32(d), config.rmsEps, UInt32(slot))
            enc.setComputePipelineState(f8.pRMSFwdFP8)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(gamma, offset: 0, index: 1)
            enc.setBuffer(outFP8, offset: 0, index: 2)
            enc.setBuffer(invRms, offset: 0, index: 3)
            enc.setBuffer(aSc, offset: 0, index: 4)
            enc.setBuffer(aAmax, offset: 0, index: 5)
            enc.setBytes(&rp, length: 16, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (t + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        // 1. Embedding gather
        withEnc { enc in
            var dims = (UInt32(t), UInt32(d))
            enc.setBuffer(bufTokens, offset: 0, index: 0)
            enc.setBuffer(wEmbed, offset: 0, index: 1)
            enc.setBuffer(layerBufs[0].x, offset: 0, index: 2)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
            dispatch1D(enc, pEmbedGather, count: t * d)
        }

        // 2. Transformer layers forward (100% fused Metal 4.1 Hardware FP8 E4M3 NAX + NAX FlashAttention-2!)
        for l in 0..<config.numLayers {
            let lb = layerBufs[l]
            let fl = f8.layers[l]
            let wb = l * 7
            let ab = l * 4
            let nextX = (l + 1 < config.numLayers) ? layerBufs[l + 1].x : bufXCur

            let qkvPlaneBytes = t * d * 2
            withEnc { enc in
                if delayed {
                    encodeRMSFwdFP8(enc, x: lb.x, gamma: lb.gammaAttn, outFP8: fl.xn1, invRms: lb.invRms1, slot: ab + 0)
                } else {
                    encodeRMSFwd(enc, x: lb.x, gamma: lb.gammaAttn, out: lb.xn1, invRms: lb.invRms1, t: t, d: d)
                    encodeFP8Quant(enc, f8: f8, srcF16: lb.xn1, dstFP8: fl.xn1, amaxBuf: aAmax, scaleBuf: aSc, slot: ab + 0, count: t * d)
                }
                if useFlashHD64 {
                    // Single Fused QKV FP8 GEMM (35.3 TF!) -> Direct-Device NAX FlashAttn Fwd (1.83 ms for 12L!)
                    encodeFP8NT(enc, f8: f8, a: fl.xn1, b: fl.wQKV, c: lb.qkv, sABuf: aSc, sASlot: ab + 0, sBBuf: wSc, sBSlot: wb + 0, m: t, n: 3 * d, k: d)
                    encodeNAXFlashFwd(enc, qkv: lb.qkv, out: lb.attnOut, outFP8: fl.attnOut, lse: lb.lse, slot: ab + 1, emitFP8: delayed)
                } else {
                    encodeFP8NT(enc, f8: f8, a: fl.xn1, b: fl.wQKV, bOff: 0, c: bufQBH, sABuf: aSc, sASlot: ab + 0, sBBuf: wSc, sBSlot: wb + 0, m: t, n: d, k: d)
                    encodeFP8NT(enc, f8: f8, a: fl.xn1, b: fl.wQKV, bOff: d * d, c: bufKBH, sABuf: aSc, sASlot: ab + 0, sBBuf: wSc, sBSlot: wb + 0, m: t, n: d, k: d)
                    encodeFP8NT(enc, f8: f8, a: fl.xn1, b: fl.wQKV, bOff: 2 * d * d, c: bufVBH, sABuf: aSc, sASlot: ab + 0, sBBuf: wSc, sBSlot: wb + 0, m: t, n: d, k: d)
                }
            }
            if !useFlashHD64 {
                encodeBatchedAttentionForward(cb: cb, qRaw: bufQBH, kRaw: bufKBH, vRaw: bufVBH, qBH: lb.qkv, qOff: 0, kBH: lb.qkv, kOff: qkvPlaneBytes, vBH: lb.qkv, vOff: 2 * qkvPlaneBytes, probs: lb.probs, out: lb.attnOut)
            }

            withEnc { enc in
                if !delayed || !useFlashHD64 {
                    encodeFP8Quant(enc, f8: f8, srcF16: lb.attnOut, dstFP8: fl.attnOut, amaxBuf: aAmax, scaleBuf: aSc, slot: ab + 1, count: t * d)
                }
                // Fused Wo_Fwd + residual add: lb.x2 = lb.x + fl.attnOut @ fl.wo^T!
                encodeFP8NTRes(enc, f8: f8, a: fl.attnOut, b: fl.wo, res: lb.x, c: lb.x2, sABuf: aSc, sASlot: ab + 1, sBBuf: wSc, sBSlot: wb + 3, m: t, n: d, k: d)

                if delayed {
                    encodeRMSFwdFP8(enc, x: lb.x2, gamma: lb.gammaFFN, outFP8: fl.xn2, invRms: lb.invRms2, slot: ab + 2)
                } else {
                    encodeRMSFwd(enc, x: lb.x2, gamma: lb.gammaFFN, out: lb.xn2, invRms: lb.invRms2, t: t, d: d)
                    encodeFP8Quant(enc, f8: f8, srcF16: lb.xn2, dstFP8: fl.xn2, amaxBuf: aAmax, scaleBuf: aSc, slot: ab + 2, count: t * d)
                }
                // Single Fused W13 FP8 GEMM (37.4 TF!) -> [T, 2*H] interleaved [h1, h3] -> Fused SwiGLU!
                encodeFP8NT(enc, f8: f8, a: fl.xn2, b: fl.w13, c: lb.h13, sABuf: aSc, sASlot: ab + 2, sBBuf: wSc, sBSlot: wb + 4, m: t, n: 2 * h, k: d)

                if delayed {
                    var sp = (UInt32((t * h) / 4), UInt32(h / 4), UInt32(ab + 3), UInt32(0))
                    enc.setComputePipelineState(f8.pSwiGLUFwdH13FP8)
                    enc.setBuffer(lb.h13, offset: 0, index: 0)
                    enc.setBuffer(fl.gate, offset: 0, index: 1)
                    enc.setBuffer(aSc, offset: 0, index: 2)
                    enc.setBuffer(aAmax, offset: 0, index: 3)
                    enc.setBytes(&sp, length: 16, index: 4)
                    dispatch1D(enc, f8.pSwiGLUFwdH13FP8, count: (t * h) / 4)
                } else {
                    var sp = (UInt32((t * h) / 4), UInt32(h / 4))
                    enc.setBuffer(lb.h13, offset: 0, index: 0)
                    enc.setBuffer(lb.gate, offset: 0, index: 1)
                    enc.setBytes(&sp, length: 8, index: 2)
                    dispatch1D(enc, f8.pSwiGLUFwdH13F16, count: (t * h) / 4)
                    encodeFP8Quant(enc, f8: f8, srcF16: lb.gate, dstFP8: fl.gate, amaxBuf: aAmax, scaleBuf: aSc, slot: ab + 3, count: t * h)
                }
                // Fused W2_Fwd + residual add: nextX = lb.x2 + fl.gate @ fl.w2^T!
                encodeFP8NTRes(enc, f8: f8, a: fl.gate, b: fl.w2, res: lb.x2, c: nextX, sABuf: aSc, sASlot: ab + 3, sBBuf: wSc, sBSlot: wb + 6, m: t, n: d, k: h)
            }
        }

        // 3 & 4. Final RMSNorm -> LM Head FP8 (38.6 TF!) -> Fused CE/Distill -> FP8 dLogits -> LM Head BwdW/BwdX -> Final RMSNorm Bwd
        withEnc { enc in
            let wSlotHead = config.numLayers * 7
            if delayed {
                encodeRMSFwdFP8(enc, x: bufXCur, gamma: wFinalGamma, outFP8: f8.bufXNorm, invRms: bufInvRmsFinal, slot: slotXNorm)
            } else {
                encodeRMSFwd(enc, x: bufXCur, gamma: wFinalGamma, out: bufXNorm, invRms: bufInvRmsFinal, t: t, d: d)
                encodeFP8Quant(enc, f8: f8, srcF16: bufXNorm, dstFP8: f8.bufXNorm, amaxBuf: aAmax, scaleBuf: aSc, slot: slotXNorm, count: t * d)
            }
            encodeFP8NT(enc, f8: f8, a: f8.bufXNorm, b: f8.wLMHead, c: bufLogits, sABuf: aSc, sASlot: slotXNorm, sBBuf: wSc, sBSlot: wSlotHead, m: t, n: v, k: d)
            if projectTeacherHidden, let bTH = bufTeacherHidden, let bTH8 = bufTeacherHiddenFP8, let wT8 = wTeacherLMHeadFP8, let tb = bufTeacherLogits {
                let slotTH = config.numLayers * 11 + 4
                let wSlotTHead = config.numLayers * 7 + 1
                encodeFP8Quant(enc, f8: f8, srcF16: bTH, dstFP8: bTH8, amaxBuf: aAmax, scaleBuf: aSc, slot: slotTH, count: t * d)
                encodeFP8NT(enc, f8: f8, a: bTH8, b: wT8, c: tb, sABuf: aSc, sASlot: slotTH, sBBuf: wSc, sBSlot: wSlotTHead, m: t, n: v, k: d)
            }

            if hasTeacherLogits, let tb = bufTeacherLogits {
                var params = (UInt32(t), UInt32(v), distillAlpha, temperature, UInt32(slotDLogits))
                enc.setComputePipelineState(f8.pDistillGradFP8)
                enc.setBuffer(bufLogits, offset: 0, index: 0)
                enc.setBuffer(tb, offset: 0, index: 1)
                enc.setBuffer(bufTargets, offset: 0, index: 2)
                enc.setBuffer(bufLosses, offset: 0, index: 3)
                enc.setBuffer(f8.bufDLogits, offset: 0, index: 4)
                enc.setBuffer(aSc, offset: 0, index: 5)
                enc.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 6)
                enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                var params = (UInt32(t), UInt32(v), UInt32(slotDLogits))
                enc.setComputePipelineState(f8.pCELossGradFP8)
                enc.setBuffer(bufLogits, offset: 0, index: 0)
                enc.setBuffer(bufTargets, offset: 0, index: 1)
                enc.setBuffer(bufLosses, offset: 0, index: 2)
                enc.setBuffer(f8.bufDLogits, offset: 0, index: 3)
                enc.setBuffer(aSc, offset: 0, index: 4)
                enc.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            encodeFP8TN(enc, f8: f8, a: f8.bufDLogits, b: f8.bufXNorm, c: bufDLMHead, sABuf: aSc, sASlot: slotDLogits, sBBuf: aSc, sBSlot: slotXNorm, m: v, n: d, k: t, accFlag: accFlag)
            // Coalesced NT Head BwdX using transposed wLMHeadT [D, V] (28.4 TF vs 21.7 TF NN!)
            encodeFP8NT(enc, f8: f8, a: f8.bufDLogits, b: f8.wLMHeadT, c: bufTmpD, sABuf: aSc, sASlot: slotDLogits, sBBuf: wSc, sBSlot: wSlotHead, m: t, n: d, k: v)
            if delayed && config.numLayers > 0 {
                let lastLayerDYSlot = bwdSlotBase + (config.numLayers - 1) * 7 + 0
                var bp = (UInt32(t), UInt32(d), UInt32(lastLayerDYSlot), UInt32(1))
                enc.setComputePipelineState(f8.pRMSBwdDXFP8)
                enc.setBuffer(bufTmpD, offset: 0, index: 0)
                enc.setBuffer(bufXCur, offset: 0, index: 1)
                enc.setBuffer(wFinalGamma, offset: 0, index: 2)
                enc.setBuffer(bufInvRmsFinal, offset: 0, index: 3)
                enc.setBuffer(bufDY, offset: 0, index: 4)
                enc.setBuffer(f8.bufGradD0, offset: 0, index: 5)
                enc.setBuffer(aSc, offset: 0, index: 6)
                enc.setBuffer(aAmax, offset: 0, index: 7)
                enc.setBytes(&bp, length: 16, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: (t + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                encodeRMSBwdDGOnly(enc, dy: bufTmpD, x: bufXCur, invRms: bufInvRmsFinal, dGamma: bufDFinalGamma, t: t, d: d, accFlag: accFlag)
            } else {
                encodeRMSBwd(enc, dy: bufTmpD, x: bufXCur, gamma: wFinalGamma, invRms: bufInvRmsFinal, dx: bufDY, dGamma: bufDFinalGamma, t: t, d: d, accFlag: accFlag)
            }
        }

        // 5. Transformer layers backward (100% fused Metal 4.1 Hardware FP8 E4M3 NAX + NAX FlashAttention-2!)
        for l in stride(from: config.numLayers - 1, through: 0, by: -1) {
            let lb = layerBufs[l]
            let fl = f8.layers[l]
            let wb = l * 7
            let ab = l * 4
            let gb = bwdSlotBase + l * 7 // 7 unique grad slots per layer: dY, dH1, dH3, dX2, dQ, dK, dV

            withEnc { enc in
                // When delayed == true, f8.bufGradD0 ALREADY holds FP8 dY packed by final/previous RMSNorm Bwd!
                if !delayed {
                    encodeFP8Quant(enc, f8: f8, srcF16: bufDY, dstFP8: f8.bufGradD0, amaxBuf: aAmax, scaleBuf: aSc, slot: gb + 0, count: t * d)
                }
                encodeFP8TN(enc, f8: f8, a: f8.bufGradD0, b: fl.gate, c: lb.dW2, sABuf: aSc, sASlot: gb + 0, sBBuf: aSc, sBSlot: ab + 3, m: d, n: h, k: t, accFlag: accFlag)
                encodeFP8NN(enc, f8: f8, a: f8.bufGradD0, b: fl.w2, c: bufDGate, sABuf: aSc, sASlot: gb + 0, sBBuf: wSc, sBSlot: wb + 6, m: t, n: h, k: d)

                // SwiGLU backward -> direct FP8 fused dH13 [T, 2*H] when delayed!
                if delayed {
                    var sp = (UInt32((t * h) / 4), UInt32(h / 4), UInt32(gb + 1), UInt32(0))
                    enc.setComputePipelineState(f8.pSwiGLUBwdH13FP8)
                    enc.setBuffer(bufDGate, offset: 0, index: 0)
                    enc.setBuffer(lb.h13, offset: 0, index: 1)
                    enc.setBuffer(f8.bufGradH13, offset: 0, index: 2)
                    enc.setBuffer(aSc, offset: 0, index: 3)
                    enc.setBuffer(aAmax, offset: 0, index: 4)
                    enc.setBytes(&sp, length: 16, index: 5)
                    dispatch1D(enc, f8.pSwiGLUBwdH13FP8, count: (t * h) / 4)
                } else {
                    var sp = (UInt32((t * h) / 4), UInt32(h / 4))
                    enc.setBuffer(bufDGate, offset: 0, index: 0)
                    enc.setBuffer(lb.h13, offset: 0, index: 1)
                    enc.setBuffer(bufDH13, offset: 0, index: 2)
                    enc.setBytes(&sp, length: 8, index: 3)
                    dispatch1D(enc, f8.pSwiGLUBwdH13F16, count: (t * h) / 4)
                    encodeFP8Quant(enc, f8: f8, srcF16: bufDH13, dstFP8: f8.bufGradH13, amaxBuf: aAmax, scaleBuf: aSc, slot: gb + 1, count: 2 * t * h)
                }

                // Single Fused W13 BwdW (34.3 TF!) & Single Fused W13 BwdX (35.0 TF, zero accFlag reload!)
                encodeFP8TN(enc, f8: f8, a: f8.bufGradH13, b: fl.xn2, c: lb.dW13, sABuf: aSc, sASlot: gb + 1, sBBuf: aSc, sBSlot: ab + 2, m: 2 * h, n: d, k: t, accFlag: accFlag)
                encodeFP8NN(enc, f8: f8, a: f8.bufGradH13, b: fl.w13, c: bufDXn2, sABuf: aSc, sASlot: gb + 1, sBBuf: wSc, sBSlot: wb + 4, m: t, n: d, k: 2 * h, accFlag: 0)

                // FFN RMSNorm Bwd + residual add (dX2 = dY + dRMS_FFN) + direct FP8 pack for Wo Bwd!
                if delayed {
                    var bp = (UInt32(t), UInt32(d), UInt32(gb + 3), UInt32(1))
                    enc.setComputePipelineState(f8.pRMSBwdDXResFP8)
                    enc.setBuffer(bufDXn2, offset: 0, index: 0)
                    enc.setBuffer(lb.x2, offset: 0, index: 1)
                    enc.setBuffer(lb.gammaFFN, offset: 0, index: 2)
                    enc.setBuffer(lb.invRms2, offset: 0, index: 3)
                    enc.setBuffer(bufDY, offset: 0, index: 4)
                    enc.setBuffer(bufDX2, offset: 0, index: 5)
                    enc.setBuffer(f8.bufGradD0, offset: 0, index: 6)
                    enc.setBuffer(aSc, offset: 0, index: 7)
                    enc.setBuffer(aAmax, offset: 0, index: 8)
                    enc.setBytes(&bp, length: 16, index: 9)
                    enc.dispatchThreadgroups(MTLSize(width: (t + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    encodeRMSBwdDGOnly(enc, dy: bufDXn2, x: lb.x2, invRms: lb.invRms2, dGamma: lb.dGammaFFN, t: t, d: d, accFlag: accFlag)
                } else {
                    encodeRMSBwd(enc, dy: bufDXn2, x: lb.x2, gamma: lb.gammaFFN, invRms: lb.invRms2, dx: bufTmpD, dGamma: lb.dGammaFFN, t: t, d: d, accFlag: accFlag)
                    var nD = UInt32(t * d)
                    enc.setBuffer(bufDY, offset: 0, index: 0)
                    enc.setBuffer(bufTmpD, offset: 0, index: 1)
                    enc.setBuffer(bufDX2, offset: 0, index: 2)
                    enc.setBytes(&nD, length: 4, index: 3)
                    dispatch1D(enc, pAdd2, count: (t * d) / 4)
                    encodeFP8Quant(enc, f8: f8, srcF16: bufDX2, dstFP8: f8.bufGradD0, amaxBuf: aAmax, scaleBuf: aSc, slot: gb + 3, count: t * d)
                }

                // Wo backward
                encodeFP8TN(enc, f8: f8, a: f8.bufGradD0, b: fl.attnOut, c: lb.dWo, sABuf: aSc, sASlot: gb + 3, sBBuf: aSc, sBSlot: ab + 1, m: d, n: d, k: t, accFlag: accFlag)
                encodeFP8NN(enc, f8: f8, a: f8.bufGradD0, b: fl.wo, c: bufDAttnOut, sABuf: aSc, sASlot: gb + 3, sBBuf: wSc, sBSlot: wb + 3, m: t, n: d, k: d)

                if useFlashHD64 {
                    encodeNAXFlashBwd(enc, qkv: lb.qkv, out: lb.attnOut, dOut: bufDAttnOut, lse: lb.lse, slotQKV: gb + 4, emitFP8: delayed)
                }
            }
            let qkvPlaneBytes = t * d * 2
            if !useFlashHD64 {
                encodeBatchedAttentionBackward(
                    cb: cb, dOut: bufDAttnOut, qBH: lb.qkv, qOff: 0, kBH: lb.qkv, kOff: qkvPlaneBytes, vBH: lb.qkv, vOff: 2 * qkvPlaneBytes, probs: lb.probs,
                    dQ: bufDQKV, dQOff: 0, dK: bufDQKV, dKOff: qkvPlaneBytes, dV: bufDQKV, dVOff: 2 * qkvPlaneBytes
                )
            }

            withEnc { enc in
                if useFlashHD64 {
                    if !delayed {
                        encodeFP8Quant(enc, f8: f8, srcF16: bufDQKV, dstFP8: f8.bufGradQKV, amaxBuf: aAmax, scaleBuf: aSc, slot: gb + 4, count: 3 * t * d)
                    }
                    // Single Fused QKV BwdW (34.0 TF!) & Single Fused QKV BwdX (33.2 TF, zero accFlag reload!)
                    encodeFP8TN(enc, f8: f8, a: f8.bufGradQKV, b: fl.xn1, c: lb.dWqkv, sABuf: aSc, sASlot: gb + 4, sBBuf: aSc, sBSlot: ab + 0, m: 3 * d, n: d, k: t, accFlag: accFlag)
                    encodeFP8NN(enc, f8: f8, a: f8.bufGradQKV, b: fl.wQKV, c: bufDXn1, sABuf: aSc, sASlot: gb + 4, sBBuf: wSc, sBSlot: wb + 0, m: t, n: d, k: 3 * d, accFlag: 0)
                } else {
                    encodeFP8Quant(enc, f8: f8, srcF16: bufDQKV, srcOff: 0, dstFP8: f8.bufGradQKV, dstOff: 0, amaxBuf: aAmax, scaleBuf: aSc, slot: gb + 4, count: t * d)
                    encodeFP8Quant(enc, f8: f8, srcF16: bufDQKV, srcOff: qkvPlaneBytes, dstFP8: f8.bufGradQKV, dstOff: t * d, amaxBuf: aAmax, scaleBuf: aSc, slot: gb + 5, count: t * d)
                    encodeFP8Quant(enc, f8: f8, srcF16: bufDQKV, srcOff: 2 * qkvPlaneBytes, dstFP8: f8.bufGradQKV, dstOff: 2 * t * d, amaxBuf: aAmax, scaleBuf: aSc, slot: gb + 6, count: t * d)
                    encodeFP8TN(enc, f8: f8, a: f8.bufGradQKV, aOff: 0, b: fl.xn1, c: lb.dWqkv, cOff: 0, sABuf: aSc, sASlot: gb + 4, sBBuf: aSc, sBSlot: ab + 0, m: d, n: d, k: t, accFlag: accFlag)
                    encodeFP8TN(enc, f8: f8, a: f8.bufGradQKV, aOff: t * d, b: fl.xn1, c: lb.dWqkv, cOff: d * d * 2, sABuf: aSc, sASlot: gb + 5, sBBuf: aSc, sBSlot: ab + 0, m: d, n: d, k: t, accFlag: accFlag)
                    encodeFP8TN(enc, f8: f8, a: f8.bufGradQKV, aOff: 2 * t * d, b: fl.xn1, c: lb.dWqkv, cOff: 2 * d * d * 2, sABuf: aSc, sASlot: gb + 6, sBBuf: aSc, sBSlot: ab + 0, m: d, n: d, k: t, accFlag: accFlag)
                    encodeFP8NN(enc, f8: f8, a: f8.bufGradQKV, aOff: 0, b: fl.wQKV, bOff: 0, c: bufDXn1, sABuf: aSc, sASlot: gb + 4, sBBuf: wSc, sBSlot: wb + 0, m: t, n: d, k: d, accFlag: 0)
                    encodeFP8NN(enc, f8: f8, a: f8.bufGradQKV, aOff: t * d, b: fl.wQKV, bOff: d * d, c: bufDXn1, sABuf: aSc, sASlot: gb + 5, sBBuf: wSc, sBSlot: wb + 0, m: t, n: d, k: d, accFlag: 1)
                    encodeFP8NN(enc, f8: f8, a: f8.bufGradQKV, aOff: 2 * t * d, b: fl.wQKV, bOff: 2 * d * d, c: bufDXn1, sABuf: aSc, sASlot: gb + 6, sBBuf: wSc, sBSlot: wb + 0, m: t, n: d, k: d, accFlag: 1)
                }

                // Attn RMSNorm Bwd + residual add (dY = dX2 + dRMS_Attn) + direct FP8 pack for layer l-1 W2 Bwd!
                if delayed {
                    let prevDYSlot = (l > 0) ? (bwdSlotBase + (l - 1) * 7 + 0) : 0
                    let emitPrev: UInt32 = (l > 0) ? 1 : 0
                    var bp = (UInt32(t), UInt32(d), UInt32(prevDYSlot), emitPrev)
                    enc.setComputePipelineState(f8.pRMSBwdDXResFP8)
                    enc.setBuffer(bufDXn1, offset: 0, index: 0)
                    enc.setBuffer(lb.x, offset: 0, index: 1)
                    enc.setBuffer(lb.gammaAttn, offset: 0, index: 2)
                    enc.setBuffer(lb.invRms1, offset: 0, index: 3)
                    enc.setBuffer(bufDX2, offset: 0, index: 4)
                    enc.setBuffer(bufDY, offset: 0, index: 5)
                    enc.setBuffer(f8.bufGradD0, offset: 0, index: 6)
                    enc.setBuffer(aSc, offset: 0, index: 7)
                    enc.setBuffer(aAmax, offset: 0, index: 8)
                    enc.setBytes(&bp, length: 16, index: 9)
                    enc.dispatchThreadgroups(MTLSize(width: (t + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    encodeRMSBwdDGOnly(enc, dy: bufDXn1, x: lb.x, invRms: lb.invRms1, dGamma: lb.dGammaAttn, t: t, d: d, accFlag: accFlag)
                } else {
                    encodeRMSBwd(enc, dy: bufDXn1, x: lb.x, gamma: lb.gammaAttn, invRms: lb.invRms1, dx: bufTmpD, dGamma: lb.dGammaAttn, t: t, d: d, accFlag: accFlag)
                    var nD = UInt32(t * d)
                    enc.setBuffer(bufDX2, offset: 0, index: 0)
                    enc.setBuffer(bufTmpD, offset: 0, index: 1)
                    enc.setBuffer(bufDY, offset: 0, index: 2)
                    enc.setBytes(&nD, length: 4, index: 3)
                    dispatch1D(enc, pAdd2, count: (t * d) / 4)
                }
            }
        }

        // 6. GPU-resident atomic float dEmbed scatter + finalize delayed activation/grad FP8 scales for next step!
        withEnc { enc in
            if scatterDEmbedOnGPU {
                var dims = (UInt32(t), UInt32(d))
                enc.setBuffer(bufTokens, offset: 0, index: 0)
                enc.setBuffer(bufDY, offset: 0, index: 1)
                enc.setBuffer(bufDEmbed, offset: 0, index: 2)
                enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
                dispatch1D(enc, pEmbedScatter, count: t * d)
            }
            let totalActSlots = bwdSlotBase + config.numLayers * 7
            var fap = (UInt32(totalActSlots), UInt32(slotDLogits))
            enc.setComputePipelineState(f8.pFinalizeActScales)
            enc.setBuffer(aAmax, offset: 0, index: 0)
            enc.setBuffer(aSc, offset: 0, index: 1)
            enc.setBytes(&fap, length: 8, index: 2)
            enc.dispatchThreads(MTLSize(width: totalActSlots, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(64, totalActSlots), height: 1, depth: 1))
        }
        sharedEnc?.endEncoding()
        sharedEnc = nil
    }

    /// Forward-only logits `[T, V]` on Metal GPU (used for validation, sampling, and speculative verification!).
    public func forwardLogits(inputs: [Int]) throws -> [Float] {
        ensureFP16WeightsSynced()
        let t = batchSize * config.seq
        let d = config.dim, h = config.hidden, v = config.vocabSize
        guard inputs.count == t else {
            throw EngineError.invalidInput(detail: "Expected \(t) tokens, got \(inputs.count)")
        }
        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: t)
        for i in 0..<t { tokPtr[i] = UInt32(inputs[i]) }

        guard let cb = queue.makeCommandBuffer() else {
            throw EngineError.invalidInput(detail: "Failed to create Metal command buffer")
        }
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var dims = (UInt32(t), UInt32(d))
            enc.setBuffer(bufTokens, offset: 0, index: 0)
            enc.setBuffer(wEmbed, offset: 0, index: 1)
            enc.setBuffer(layerBufs[0].x, offset: 0, index: 2)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
            dispatch1D(enc, pEmbedGather, count: t * d)
            enc.endEncoding()
        }
        for l in 0..<config.numLayers {
            let lb = layerBufs[l]
            let nextX = (l + 1 < config.numLayers) ? layerBufs[l + 1].x : bufXCur
            do {
                let enc = cb.makeComputeCommandEncoder()!
                encodeRMSFwd(enc, x: lb.x, gamma: lb.gammaAttn, out: lb.xn1, invRms: lb.invRms1, t: t, d: d)
                enc.endEncoding()
            }
            let mXn1 = mat(lb.xn1, rows: t, cols: d)
            let qkvPlaneBytes = t * d * 2
            let hPlaneBytes = t * h * 2
            if useFlashHD64 {
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: 0, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: qkvPlaneBytes, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: 2 * qkvPlaneBytes, rows: t, cols: d))
                let enc = cb.makeComputeCommandEncoder()!
                encodeFlashAttentionForward(enc, q: lb.qkv, qOff: 0, k: lb.qkv, kOff: qkvPlaneBytes, v: lb.qkv, vOff: 2 * qkvPlaneBytes, out: lb.attnOut, lse: lb.lse)
                enc.endEncoding()
            } else {
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(bufQBH, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(bufKBH, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(bufVBH, rows: t, cols: d))
                encodeBatchedAttentionForward(cb: cb, qRaw: bufQBH, kRaw: bufKBH, vRaw: bufVBH, qBH: lb.qkv, qOff: 0, kBH: lb.qkv, kOff: qkvPlaneBytes, vBH: lb.qkv, vOff: 2 * qkvPlaneBytes, probs: lb.probs, out: lb.attnOut)
            }
            mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mat(lb.attnOut, rows: t, cols: d), rightMatrix: mat(lb.wo, rows: d, cols: d), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(lb.x, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(lb.x2, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)

                encodeRMSFwd(enc, x: lb.x2, gamma: lb.gammaFFN, out: lb.xn2, invRms: lb.invRms2, t: t, d: d)
                enc.endEncoding()
            }
            let mXn2 = mat(lb.xn2, rows: t, cols: d)
            mmHD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn2, rightMatrix: mat(lb.w1, rows: h, cols: d), resultMatrix: mat(lb.h13, offset: 0, rows: t, cols: h))
            mmHD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn2, rightMatrix: mat(lb.w3, rows: h, cols: d), resultMatrix: mat(lb.h13, offset: hPlaneBytes, rows: t, cols: h))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * h)
                enc.setBuffer(lb.h13, offset: 0, index: 0)
                enc.setBuffer(lb.h13, offset: hPlaneBytes, index: 1)
                enc.setBuffer(lb.gate, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pSwiGLUFwd, count: (t * h) / 4)
                enc.endEncoding()
            }
            mmDH_Fwd.encode(commandBuffer: cb, leftMatrix: mat(lb.gate, rows: t, cols: h), rightMatrix: mat(lb.w2, rows: d, cols: h), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(lb.x2, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(nextX, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)
                enc.endEncoding()
            }
        }
        do {
            let enc = cb.makeComputeCommandEncoder()!
            encodeRMSFwd(enc, x: bufXCur, gamma: wFinalGamma, out: bufXNorm, invRms: bufInvRmsFinal, t: t, d: d)
            enc.endEncoding()
        }
        mmHead_Fwd.encode(commandBuffer: cb, leftMatrix: mat(bufXNorm, rows: t, cols: d), rightMatrix: mat(wLMHead, rows: v, cols: d), resultMatrix: mat(bufLogits, rows: t, cols: v))
        cb.commit()
        cb.waitUntilCompleted()

        var out = [Float](repeating: 0, count: t * v)
        out.withUnsafeMutableBufferPointer { dst in
            var sBuf = vImage_Buffer(data: bufLogits.contents(), height: 1, width: vImagePixelCount(t * v), rowBytes: t * v * 2)
            var dBuf = vImage_Buffer(data: dst.baseAddress!, height: 1, width: vImagePixelCount(t * v), rowBytes: t * v * 4)
            vImageConvert_Planar16FtoPlanarF(&sBuf, &dBuf, 0)
        }
        return out
    }

    /// Forward-only cross-entropy loss on Metal GPU (no backward pass, no weight updates, no logits CPU readback).
    public func forwardCrossEntropyLoss(inputs: [Int], targets: [Int]) throws -> Float {
        ensureFP16WeightsSynced()
        let t = batchSize * config.seq
        let d = config.dim, h = config.hidden, v = config.vocabSize
        guard inputs.count == t && targets.count == t else {
            throw EngineError.invalidInput(detail: "Expected \(t) tokens, got \(inputs.count)/\(targets.count)")
        }
        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: t)
        let tgtPtr = bufTargets.contents().bindMemory(to: UInt32.self, capacity: t)
        for i in 0..<t {
            tokPtr[i] = UInt32(inputs[i])
            tgtPtr[i] = UInt32(targets[i])
        }

        guard let cb = queue.makeCommandBuffer() else {
            throw EngineError.invalidInput(detail: "Failed to create Metal command buffer")
        }
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var dims = (UInt32(t), UInt32(d))
            enc.setBuffer(bufTokens, offset: 0, index: 0)
            enc.setBuffer(wEmbed, offset: 0, index: 1)
            enc.setBuffer(layerBufs[0].x, offset: 0, index: 2)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
            dispatch1D(enc, pEmbedGather, count: t * d)
            enc.endEncoding()
        }
        for l in 0..<config.numLayers {
            let lb = layerBufs[l]
            let nextX = (l + 1 < config.numLayers) ? layerBufs[l + 1].x : bufXCur
            do {
                let enc = cb.makeComputeCommandEncoder()!
                encodeRMSFwd(enc, x: lb.x, gamma: lb.gammaAttn, out: lb.xn1, invRms: lb.invRms1, t: t, d: d)
                enc.endEncoding()
            }
            let mXn1 = mat(lb.xn1, rows: t, cols: d)
            let qkvPlaneBytes = t * d * 2
            let hPlaneBytes = t * h * 2
            if useFlashHD64 {
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: 0, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: qkvPlaneBytes, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(lb.qkv, offset: 2 * qkvPlaneBytes, rows: t, cols: d))
                let enc = cb.makeComputeCommandEncoder()!
                encodeFlashAttentionForward(enc, q: lb.qkv, qOff: 0, k: lb.qkv, kOff: qkvPlaneBytes, v: lb.qkv, vOff: 2 * qkvPlaneBytes, out: lb.attnOut, lse: lb.lse)
                enc.endEncoding()
            } else {
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wq, rows: d, cols: d), resultMatrix: mat(bufQBH, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wk, rows: d, cols: d), resultMatrix: mat(bufKBH, rows: t, cols: d))
                mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn1, rightMatrix: mat(lb.wv, rows: d, cols: d), resultMatrix: mat(bufVBH, rows: t, cols: d))
                encodeBatchedAttentionForward(cb: cb, qRaw: bufQBH, kRaw: bufKBH, vRaw: bufVBH, qBH: lb.qkv, qOff: 0, kBH: lb.qkv, kOff: qkvPlaneBytes, vBH: lb.qkv, vOff: 2 * qkvPlaneBytes, probs: lb.probs, out: lb.attnOut)
            }
            mmDD_Fwd.encode(commandBuffer: cb, leftMatrix: mat(lb.attnOut, rows: t, cols: d), rightMatrix: mat(lb.wo, rows: d, cols: d), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(lb.x, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(lb.x2, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)
                encodeRMSFwd(enc, x: lb.x2, gamma: lb.gammaFFN, out: lb.xn2, invRms: lb.invRms2, t: t, d: d)
                enc.endEncoding()
            }
            let mXn2 = mat(lb.xn2, rows: t, cols: d)
            mmHD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn2, rightMatrix: mat(lb.w1, rows: h, cols: d), resultMatrix: mat(lb.h13, offset: 0, rows: t, cols: h))
            mmHD_Fwd.encode(commandBuffer: cb, leftMatrix: mXn2, rightMatrix: mat(lb.w3, rows: h, cols: d), resultMatrix: mat(lb.h13, offset: hPlaneBytes, rows: t, cols: h))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * h)
                enc.setBuffer(lb.h13, offset: 0, index: 0)
                enc.setBuffer(lb.h13, offset: hPlaneBytes, index: 1)
                enc.setBuffer(lb.gate, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pSwiGLUFwd, count: (t * h) / 4)
                enc.endEncoding()
            }
            mmDH_Fwd.encode(commandBuffer: cb, leftMatrix: mat(lb.gate, rows: t, cols: h), rightMatrix: mat(lb.w2, rows: d, cols: h), resultMatrix: mat(bufTmpD, rows: t, cols: d))
            do {
                let enc = cb.makeComputeCommandEncoder()!
                var n = UInt32(t * d)
                enc.setBuffer(lb.x2, offset: 0, index: 0)
                enc.setBuffer(bufTmpD, offset: 0, index: 1)
                enc.setBuffer(nextX, offset: 0, index: 2)
                enc.setBytes(&n, length: 4, index: 3)
                dispatch1D(enc, pAdd2, count: (t * d) / 4)
                enc.endEncoding()
            }
        }
        do {
            let enc = cb.makeComputeCommandEncoder()!
            encodeRMSFwd(enc, x: bufXCur, gamma: wFinalGamma, out: bufXNorm, invRms: bufInvRmsFinal, t: t, d: d)
            enc.endEncoding()
        }
        mmHead_Fwd.encode(commandBuffer: cb, leftMatrix: mat(bufXNorm, rows: t, cols: d), rightMatrix: mat(wLMHead, rows: v, cols: d), resultMatrix: mat(bufLogits, rows: t, cols: v))
        do {
            let enc = cb.makeComputeCommandEncoder()!
            var params = (UInt32(t), UInt32(v))
            enc.setComputePipelineState(pCELossGrad)
            enc.setBuffer(bufLogits, offset: 0, index: 0)
            enc.setBuffer(bufTargets, offset: 0, index: 1)
            enc.setBuffer(bufLosses, offset: 0, index: 2)
            enc.setBuffer(bufDLogits, offset: 0, index: 3)
            enc.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 4)
            enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw EngineError.invalidInput(detail: "Metal validation forward error: \(err.localizedDescription)")
        }
        let lossPtr = bufLosses.contents().bindMemory(to: Float.self, capacity: t)
        var sum: Double = 0
        for i in 0..<t { sum += Double(lossPtr[i]) }
        return Float(sum / Double(t))
    }

    // MARK: - Runtime-compiled MSL shaders (written from scratch)

    private static let mslSource = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    struct Dim2 { uint T; uint D; };
    struct RMSParams { uint T; uint D; float eps; };
    struct AttnParams { uint B; uint S; uint H; uint HD; float scale; };
    struct DistillParams { uint T; uint V; float alpha; float temp; };

    kernel void embed_gather_f16(
        device const uint* tokens [[buffer(0)]],
        device const half* embed [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant Dim2& p [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint total = p.T * p.D;
        if (gid >= total) return;
        uint t = gid / p.D;
        uint c = gid % p.D;
        uint tok = tokens[t];
        out[gid] = embed[tok * p.D + c];
    }

    kernel void embed_scatter_add_f32(
        device const uint* tokens [[buffer(0)]],
        device const half* dy [[buffer(1)]],
        device atomic<float>* dEmbed [[buffer(2)]],
        constant Dim2& p [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= p.T * p.D) return;
        uint t = gid / p.D;
        uint c = gid % p.D;
        atomic_fetch_add_explicit(&dEmbed[tokens[t] * p.D + c], float(dy[gid]), memory_order_relaxed);
    }

    // Simdgroup-parallel RMSNorm Forward (256 threads = 8 simdgroups per token row)
    // 1-simdgroup-per-row half4 RMSNorm Forward (4 rows/TG, ZERO barriers!)
    kernel void rmsnorm_fwd_f16(
        device const half4* x4 [[buffer(0)]],
        device const float4* gamma4 [[buffer(1)]],
        device half4* out4 [[buffer(2)]],
        device float* invRms [[buffer(3)]],
        constant RMSParams& p [[buffer(4)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint sg = tid >> 5, lane = tid & 31;
        uint t = tgid * 4 + sg;
        if (t >= p.T) return;
        uint d4 = p.D >> 2;
        uint base4 = t * d4;
        float ss = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            float4 v = float4(x4[base4 + c]);
            ss += dot(v, v);
        }
        float r = rsqrt(simd_sum(ss) / float(p.D) + p.eps);
        if (lane == 0) invRms[t] = r;
        for (uint c = lane; c < d4; c += 32) {
            out4[base4 + c] = half4(float4(x4[base4 + c]) * r * gamma4[c]);
        }
    }

    // 1-simdgroup-per-row half4 RMSNorm Backward dX (4 rows/TG, ZERO barriers!)
    kernel void rmsnorm_bwd_dx_f16(
        device const half4* dy4 [[buffer(0)]],
        device const half4* x4 [[buffer(1)]],
        device const float4* gamma4 [[buffer(2)]],
        device const float* invRms [[buffer(3)]],
        device half4* dx4 [[buffer(4)]],
        constant Dim2& p [[buffer(5)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint sg = tid >> 5, lane = tid & 31;
        uint t = tgid * 4 + sg;
        if (t >= p.T) return;
        uint d4 = p.D >> 2;
        uint base4 = t * d4;
        float r = invRms[t];
        float dProd = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            dProd += dot(float4(dy4[base4 + c]) * gamma4[c], float4(x4[base4 + c]));
        }
        float coeff = simd_sum(dProd) * r * r / float(p.D);
        for (uint c = lane; c < d4; c += 32) {
            dx4[base4 + c] = half4(r * (float4(dy4[base4 + c]) * gamma4[c] - float4(x4[base4 + c]) * coeff));
        }
    }

    // Coalesced half4 2D-tiled RMSNorm Backward dGamma (64 cols = 16 half4 cols x 16 row-workers = 256 threads/TG!)
    struct RMSDGParams { uint T; uint D; uint accumulate; };
    kernel void rmsnorm_bwd_dg_f32(
        device const half4* dy4 [[buffer(0)]],
        device const half4* x4 [[buffer(1)]],
        device const float* invRms [[buffer(2)]],
        device float4* dGamma4 [[buffer(3)]],
        constant RMSDGParams& p [[buffer(4)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint d4 = p.D >> 2;
        uint lc = tid & 15;
        uint rowGrp = tid >> 4;
        uint c4 = tgid * 16 + lc;
        float4 acc = float4(0.0f);
        if (c4 < d4) {
            for (uint t = rowGrp; t < p.T; t += 16) {
                uint idx = t * d4 + c4;
                acc += float4(dy4[idx]) * float4(x4[idx]) * invRms[t];
            }
        }
        threadgroup float4 partial[16][16];
        partial[rowGrp][lc] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16) {
            uint col4 = tgid * 16 + tid;
            if (col4 < d4) {
                float4 sum = float4(0.0f);
                for (uint r = 0; r < 16; r++) sum += partial[r][tid];
                if (p.accumulate != 0) dGamma4[col4] += sum; else dGamma4[col4] = sum;
            }
        }
    }

    kernel void attn_fwd_f16(
        device const half* Q [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device half* probs [[buffer(3)]],
        device half* out [[buffer(4)]],
        constant AttnParams& p [[buffer(5)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint total = p.B * p.H * p.S;
        if (gid >= total) return;
        uint i = gid % p.S;
        uint rem = gid / p.S;
        uint h = rem % p.H;
        uint b = rem / p.H;
        uint D = p.H * p.HD;
        uint qBase = (b * p.S + i) * D + h * p.HD;
        uint pBase = ((b * p.H + h) * p.S + i) * p.S;

        // Single-pass online softmax + attention value accumulation (halves Q.K recomputation)
        float m = -1e30f;
        float sumE = 0.0f;
        for (uint j = 0; j <= i; j++) {
            uint kBase = (b * p.S + j) * D + h * p.HD;
            float dot = 0.0f;
            for (uint u = 0; u < p.HD; u++) dot += float(Q[qBase + u]) * float(K[kBase + u]);
            float sc = dot * p.scale;
            probs[pBase + j] = half(sc);
            if (sc > m) m = sc;
        }
        for (uint j = 0; j <= i; j++) {
            float e = exp(float(probs[pBase + j]) - m);
            probs[pBase + j] = half(e);
            sumE += e;
        }
        float invSum = 1.0f / sumE;
        for (uint j = 0; j <= i; j++) probs[pBase + j] = half(float(probs[pBase + j]) * invSum);
        for (uint j = i + 1; j < p.S; j++) probs[pBase + j] = half(0.0f);

        for (uint u = 0; u < p.HD; u++) {
            float acc = 0.0f;
            for (uint j = 0; j <= i; j++) {
                uint vBase = (b * p.S + j) * D + h * p.HD;
                acc += float(probs[pBase + j]) * float(V[vBase + u]);
            }
            out[qBase + u] = half(acc);
        }
    }

    kernel void attn_bwd_dq_f16(
        device const half* dOut [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device const half* probs [[buffer(3)]],
        device half* dS [[buffer(4)]],
        device half* dQ [[buffer(5)]],
        constant AttnParams& p [[buffer(6)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint total = p.B * p.H * p.S;
        if (gid >= total) return;
        uint i = gid % p.S;
        uint rem = gid / p.S;
        uint h = rem % p.H;
        uint b = rem / p.H;
        uint D = p.H * p.HD;
        uint qBase = (b * p.S + i) * D + h * p.HD;
        uint pBase = ((b * p.H + h) * p.S + i) * p.S;

        float dotDP = 0.0f;
        for (uint j = 0; j <= i; j++) {
            uint vBase = (b * p.S + j) * D + h * p.HD;
            float dp = 0.0f;
            for (uint u = 0; u < p.HD; u++) dp += float(dOut[qBase + u]) * float(V[vBase + u]);
            dS[pBase + j] = half(dp);
            dotDP += dp * float(probs[pBase + j]);
        }
        for (uint j = 0; j <= i; j++) {
            float dp = float(dS[pBase + j]);
            dS[pBase + j] = half(float(probs[pBase + j]) * (dp - dotDP) * p.scale);
        }
        for (uint j = i + 1; j < p.S; j++) dS[pBase + j] = half(0.0f);

        for (uint u = 0; u < p.HD; u++) {
            float acc = 0.0f;
            for (uint j = 0; j <= i; j++) {
                uint kBase = (b * p.S + j) * D + h * p.HD;
                acc += float(dS[pBase + j]) * float(K[kBase + u]);
            }
            dQ[qBase + u] = half(acc);
        }
    }

    kernel void attn_bwd_dkv_f16(
        device const half* dOut [[buffer(0)]],
        device const half* Q [[buffer(1)]],
        device const half* probs [[buffer(2)]],
        device const half* dS [[buffer(3)]],
        device half* dK [[buffer(4)]],
        device half* dV [[buffer(5)]],
        constant AttnParams& p [[buffer(6)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint total = p.B * p.H * p.S;
        if (gid >= total) return;
        uint j = gid % p.S;
        uint rem = gid / p.S;
        uint h = rem % p.H;
        uint b = rem / p.H;
        uint D = p.H * p.HD;
        uint kvBase = (b * p.S + j) * D + h * p.HD;

        for (uint u = 0; u < p.HD; u++) {
            float accK = 0.0f;
            float accV = 0.0f;
            for (uint i = j; i < p.S; i++) {
                uint qBase = (b * p.S + i) * D + h * p.HD;
                uint pBase = ((b * p.H + h) * p.S + i) * p.S;
                accV += float(probs[pBase + j]) * float(dOut[qBase + u]);
                accK += float(dS[pBase + j]) * float(Q[qBase + u]);
            }
            dK[kvBase + u] = half(accK);
            dV[kvBase + u] = half(accV);
        }
    }

    kernel void swiglu_fwd_f16(
        device const half4* h1 [[buffer(0)]],
        device const half4* h3 [[buffer(1)]],
        device half4* gate [[buffer(2)]],
        constant uint& n [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= (n >> 2)) return;
        float4 v1 = float4(h1[i]);
        float4 sig = 1.0f / (1.0f + exp(-v1));
        gate[i] = half4(v1 * sig * float4(h3[i]));
    }

    kernel void swiglu_bwd_f16(
        device const half4* dGate [[buffer(0)]],
        device const half4* h1 [[buffer(1)]],
        device const half4* h3 [[buffer(2)]],
        device half4* dH1 [[buffer(3)]],
        device half4* dH3 [[buffer(4)]],
        constant uint& n [[buffer(5)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= (n >> 2)) return;
        float4 v1 = float4(h1[i]);
        float4 sig = 1.0f / (1.0f + exp(-v1));
        float4 silu = v1 * sig;
        float4 dSilu = sig * (1.0f + v1 * (1.0f - sig));
        float4 dg = float4(dGate[i]);
        dH3[i] = half4(dg * silu);
        dH1[i] = half4(dg * float4(h3[i]) * dSilu);
    }

    kernel void add_inplace_f16(
        device half4* a [[buffer(0)]],
        device const half4* b [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= (n >> 2)) return;
        a[i] = half4(float4(a[i]) + float4(b[i]));
    }

    kernel void add2_f16(
        device const half4* a [[buffer(0)]],
        device const half4* b [[buffer(1)]],
        device half4* out [[buffer(2)]],
        constant uint& n [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= (n >> 2)) return;
        out[i] = half4(float4(a[i]) + float4(b[i]));
    }

    kernel void ce_loss_grad_f16(
        device const half* logits [[buffer(0)]],
        device const uint* targets [[buffer(1)]],
        device float* losses [[buffer(2)]],
        device half* dLogits [[buffer(3)]],
        constant Dim2& p [[buffer(4)]],
        uint t [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (t >= p.T) return;
        threadgroup float sm[8];
        uint base = t * p.D;
        uint sg = tid >> 5;

        float localMax = -1e30f;
        for (uint v = tid; v < p.D; v += 256) {
            float x = float(logits[base + v]);
            if (x > localMax) localMax = x;
        }
        localMax = simd_max(localMax);
        if ((tid & 31) == 0) sm[sg] = localMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maxV = (tid < 8) ? sm[tid] : -1e30f;
        maxV = simd_max(maxV);
        if (tid == 0) sm[0] = maxV;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxV = sm[0];

        float localSum = 0.0f;
        for (uint v = tid; v < p.D; v += 256) {
            localSum += exp(float(logits[base + v]) - maxV);
        }
        localSum = simd_sum(localSum);
        if ((tid & 31) == 0) sm[sg] = localSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSum = (tid < 8) ? sm[tid] : 0.0f;
        totalSum = simd_sum(totalSum);
        if (tid == 0) sm[0] = 1.0f / totalSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invSum = sm[0];
        uint tgt = targets[t];
        if (tid == 0) {
            float pTgt = max(exp(float(logits[base + tgt]) - maxV) * invSum, 1e-12f);
            losses[t] = -log(pTgt);
        }
        // Store un-divided (prob - 1_tgt) to prevent fp16 subnormal underflow at large T*V; mmHead_Bwd applies alpha=1/T!
        for (uint v = tid; v < p.D; v += 256) {
            float prob = exp(float(logits[base + v]) - maxV) * invSum;
            dLogits[base + v] = half(prob - (v == tgt ? 1.0f : 0.0f));
        }
    }

    kernel void distill_grad_f16(
        device const half* studentLogits [[buffer(0)]],
        device const half* teacherLogits [[buffer(1)]],
        device const uint* targets [[buffer(2)]],
        device float* losses [[buffer(3)]],
        device half* dLogits [[buffer(4)]],
        constant DistillParams& p [[buffer(5)]],
        uint t [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (t >= p.T) return;
        threadgroup float sMaxS[256], sMaxST[256], sMaxTT[256];
        threadgroup float sSumS[256], sSumST[256], sSumTT[256], sKL[256];
        uint base = t * p.V;
        float invTemp = 1.0f / p.temp;

        float lMaxS = -1e30f, lMaxST = -1e30f, lMaxTT = -1e30f;
        for (uint v = tid; v < p.V; v += 256) {
            float s = float(studentLogits[base + v]);
            float tl = float(teacherLogits[base + v]);
            if (s > lMaxS) lMaxS = s;
            if (s * invTemp > lMaxST) lMaxST = s * invTemp;
            if (tl * invTemp > lMaxTT) lMaxTT = tl * invTemp;
        }
        sMaxS[tid] = lMaxS; sMaxST[tid] = lMaxST; sMaxTT[tid] = lMaxTT;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                sMaxS[tid] = max(sMaxS[tid], sMaxS[tid + st]);
                sMaxST[tid] = max(sMaxST[tid], sMaxST[tid + st]);
                sMaxTT[tid] = max(sMaxTT[tid], sMaxTT[tid + st]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float maxS = sMaxS[0], maxST = sMaxST[0], maxTT = sMaxTT[0];

        float lSumS = 0.0f, lSumST = 0.0f, lSumTT = 0.0f;
        for (uint v = tid; v < p.V; v += 256) {
            float s = float(studentLogits[base + v]);
            float tl = float(teacherLogits[base + v]);
            lSumS += exp(s - maxS);
            lSumST += exp(s * invTemp - maxST);
            lSumTT += exp(tl * invTemp - maxTT);
        }
        sSumS[tid] = lSumS; sSumST[tid] = lSumST; sSumTT[tid] = lSumTT;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                sSumS[tid] += sSumS[tid + st];
                sSumST[tid] += sSumST[tid + st];
                sSumTT[tid] += sSumTT[tid + st];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float invSumS = 1.0f / sSumS[0], invSumST = 1.0f / sSumST[0], invSumTT = 1.0f / sSumTT[0];
        float invT = 1.0f / float(p.T);
        uint tgt = targets[t];
        float lKL = 0.0f;
        for (uint v = tid; v < p.V; v += 256) {
            float s = float(studentLogits[base + v]);
            float tl = float(teacherLogits[base + v]);
            float pS = exp(s - maxS) * invSumS;
            float qS = max(exp(s * invTemp - maxST) * invSumST, 1e-12f);
            float qT = max(exp(tl * invTemp - maxTT) * invSumTT, 1e-12f);
            lKL += qT * (log(qT) - log(qS));
            float gCE = (pS - (v == tgt ? 1.0f : 0.0f));
            float gKL = (qS - qT) * p.temp;
            dLogits[base + v] = half((1.0f - p.alpha) * gCE + p.alpha * gKL);
        }
        sKL[tid] = lKL;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st) sKL[tid] += sKL[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            float pTgt = max(exp(float(studentLogits[base + tgt]) - maxS) * invSumS, 1e-12f);
            float ce = -log(pTgt);
            losses[t] = (1.0f - p.alpha) * ce + p.alpha * sKL[0] * p.temp * p.temp;
        }
    }

    kernel void f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
        if (i < n) dst[i] = half(src[i]);
    }
    kernel void f16_to_f32(device const half* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
        if (i < n) dst[i] = float(src[i]);
    }
    kernel void zero_f32(device float* dst [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
        if (i < n) dst[i] = 0.0f;
    }

    kernel void bshd_to_bhsd_f16(
        device const half4* src [[buffer(0)]],
        device half4* dst [[buffer(1)]],
        constant AttnParams& p [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint hd4 = p.HD >> 2;
        uint total4 = p.B * p.S * p.H * hd4;
        if (gid >= total4) return;
        uint u = gid % hd4;
        uint r1 = gid / hd4;
        uint h = r1 % p.H;
        uint r2 = r1 / p.H;
        uint s = r2 % p.S;
        uint b = r2 / p.S;
        uint dstIdx = (((b * p.H + h) * p.S + s) * hd4) + u;
        dst[dstIdx] = src[gid];
    }

    kernel void bhsd_to_bshd_f16(
        device const half4* src [[buffer(0)]],
        device half4* dst [[buffer(1)]],
        constant AttnParams& p [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint hd4 = p.HD >> 2;
        uint total4 = p.B * p.S * p.H * hd4;
        if (gid >= total4) return;
        uint u = gid % hd4;
        uint r1 = gid / hd4;
        uint s = r1 % p.S;
        uint r2 = r1 / p.S;
        uint h = r2 % p.H;
        uint b = r2 / p.H;
        uint dstIdx = (((b * p.S + s) * p.H + h) * hd4) + u;
        dst[dstIdx] = src[gid];
    }

    // Simdgroup-parallel causal softmax (1 simdgroup = 32 threads per row, 4 rows/TG, ZERO barriers!)
    kernel void causal_softmax_f16(
        device half* probs [[buffer(0)]],
        constant Dim2& p [[buffer(1)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint sg = tid >> 5;
        uint lane = tid & 31;
        uint row = tgid * 4 + sg;
        uint totalRows = p.T * p.D; // p.T = B*H, p.D = S
        if (row >= totalRows) return;
        uint i = row % p.D;
        uint base = row * p.D;

        float m = -1e30f;
        for (uint j = lane; j <= i; j += 32) {
            float v = float(probs[base + j]);
            if (v > m) m = v;
        }
        m = simd_max(m);

        float sumE = 0.0f;
        for (uint j = lane; j <= i; j += 32) {
            float e = exp(float(probs[base + j]) - m);
            probs[base + j] = half(e);
            sumE += e;
        }
        sumE = simd_sum(sumE);
        float inv = 1.0f / sumE;
        for (uint j = lane; j <= i; j += 32) {
            probs[base + j] = half(float(probs[base + j]) * inv);
        }
        for (uint j = i + 1 + lane; j < p.D; j += 32) {
            probs[base + j] = half(0.0f);
        }
    }

    // Simdgroup-parallel softmax backward dS (1 simdgroup = 32 threads per row, 4 rows/TG, ZERO barriers!)
    struct SoftBwdP { uint BH; uint S; float scale; };
    kernel void softmax_bwd_ds_f16(
        device const half* probs [[buffer(0)]],
        device const half* dP [[buffer(1)]],
        device half* dS [[buffer(2)]],
        constant SoftBwdP& p [[buffer(3)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint sg = tid >> 5;
        uint lane = tid & 31;
        uint row = tgid * 4 + sg;
        uint totalRows = p.BH * p.S;
        if (row >= totalRows) return;
        uint i = row % p.S;
        uint base = row * p.S;

        float dot = 0.0f;
        for (uint j = lane; j <= i; j += 32) {
            dot += float(probs[base + j]) * float(dP[base + j]);
        }
        dot = simd_sum(dot);
        for (uint j = lane; j <= i; j += 32) {
            dS[base + j] = half(float(probs[base + j]) * (float(dP[base + j]) - dot) * p.scale);
        }
        for (uint j = i + 1 + lane; j < p.S; j += 32) {
            dS[base + j] = half(0.0f);
        }
    }

    struct AdamWParams {
        uint n; float gradScale; float lr; float beta1;
        float beta2; float invBias1; float invBias2; float eps; float weightDecay; uint amaxSlot;
    };

    kernel void adamw_step_f32_to_f16(
        device float4* w32 [[buffer(0)]],
        device half4* w16 [[buffer(1)]],
        device const float4* grad [[buffer(2)]],
        device float4* mBuf [[buffer(3)]],
        device float4* vBuf [[buffer(4)]],
        device atomic_uint* nonFiniteFlag [[buffer(5)]],
        constant AdamWParams& p [[buffer(6)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= p.n) return;
        float4 g = grad[i] * p.gradScale;
        float4 w = w32[i];
        if (any(!isfinite(g)) || any(!isfinite(w))) {
            atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
            return;
        }
        float4 m = p.beta1 * mBuf[i] + (1.0f - p.beta1) * g;
        float4 v = p.beta2 * vBuf[i] + (1.0f - p.beta2) * g * g;
        float4 mHat = m * p.invBias1;
        float4 vHat = v * p.invBias2;
        float4 wNew = w * (1.0f - p.lr * p.weightDecay) - p.lr * mHat / (sqrt(vHat) + p.eps);
        if (any(!isfinite(wNew))) {
            atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
            return;
        }
        mBuf[i] = m;
        vBuf[i] = v;
        w32[i] = wNew;
        w16[i] = half4(wNew);
    }

    kernel void adamw_step_f32(
        device float* w32 [[buffer(0)]],
        device const float* grad [[buffer(1)]],
        device float* mBuf [[buffer(2)]],
        device float* vBuf [[buffer(3)]],
        device atomic_uint* nonFiniteFlag [[buffer(4)]],
        constant AdamWParams& p [[buffer(5)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= p.n) return;
        float g = grad[i] * p.gradScale;
        float w = w32[i];
        if (!isfinite(g) || !isfinite(w)) {
            atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
            return;
        }
        float m = p.beta1 * mBuf[i] + (1.0f - p.beta1) * g;
        float v = p.beta2 * vBuf[i] + (1.0f - p.beta2) * g * g;
        float mHat = m * p.invBias1;
        float vHat = v * p.invBias2;
        float wNew = w * (1.0f - p.lr * p.weightDecay) - p.lr * mHat / (sqrt(vHat) + p.eps);
        if (!isfinite(wNew)) {
            atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
            return;
        }
        mBuf[i] = m;
        vBuf[i] = v;
        w32[i] = wNew;
    }

    // 2x-Occupancy (14 KB SRAM) Fused Causal FlashAttention-2 Forward (BSHD direct, HD=64, ZERO permutes, ZERO probs DRAM!)
    struct FlashP { uint B; uint H; uint S; uint HD; float scale; };

    kernel void flash_attn_fwd_hd64(
        device const half* Q [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device half* O [[buffer(3)]],
        device float* LSE [[buffer(4)]],
        constant FlashP& p [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint qBlk = tgid.x, bh = tgid.y;
        uint b = bh / p.H, h = bh % p.H, D = p.H * 64;
        uint qBase = qBlk * 32;
        if (qBase >= p.S) return;
        uint sg = tid >> 5, lane = tid & 31;

        threadgroup half sKV0[32][64];
        threadgroup half sKV1[32][64];
        threadgroup float sS[32][32];
        threadgroup half sP[32][32];

        for (uint idx = tid; idx < 512; idx += 128) {
            uint r = idx >> 4, c4 = (idx & 15) << 2, row = qBase + r;
            *(threadgroup half4*)(&sKV0[r][c4]) = (row < p.S) ? *(device const half4*)(&Q[(b * p.S + row) * D + h * 64 + c4]) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 qMat[8];
        simdgroup_float8x8 oAcc[8];
        #pragma clang loop unroll(full)
        for (uint c8 = 0; c8 < 8; c8++) {
            simdgroup_load(qMat[c8], &sKV0[sg * 8][c8 * 8], 64);
            oAcc[c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rowM[8], rowL[8];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) { rowM[r] = -1e30f; rowL[r] = 0.0f; }

        uint numKBlks = min((qBase + 63) / 32, (p.S + 31) / 32);
        for (uint kb = 0; kb < numKBlks; kb++) {
            uint kBase = kb * 32;
            for (uint idx = tid; idx < 512; idx += 128) {
                uint r = idx >> 4, c4 = (idx & 15) << 2, row = kBase + r;
                if (row < p.S) {
                    uint off = (b * p.S + row) * D + h * 64 + c4;
                    *(threadgroup half4*)(&sKV0[r][c4]) = *(device const half4*)(&K[off]);
                    *(threadgroup half4*)(&sKV1[r][c4]) = *(device const half4*)(&V[off]);
                } else {
                    *(threadgroup half4*)(&sKV0[r][c4]) = half4(0.0h);
                    *(threadgroup half4*)(&sKV1[r][c4]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint n8 = 0; n8 < 4; n8++) {
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint k8 = 0; k8 < 8; k8++) {
                    simdgroup_half8x8 kMat;
                    simdgroup_load(kMat, &sKV0[n8 * 8][k8 * 8], 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, qMat[k8], kMat, acc);
                }
                simdgroup_store(acc, &sS[sg * 8][n8 * 8], 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alphaVec[8];
            bool needScale = false;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint gRow = qBase + sg * 8 + r, gCol = kBase + lane;
                float sc = (gCol <= gRow && gCol < p.S) ? (sS[sg * 8 + r][lane] * p.scale) : -1e30f;
                float mTile = simd_max(sc);
                float mNew = max(rowM[r], mTile);
                float alpha = exp(rowM[r] - mNew);
                if (alpha < 0.999999f) needScale = true;
                float pVal = (gCol <= gRow && gCol < p.S) ? exp(sc - mNew) : 0.0f;
                rowL[r] = rowL[r] * alpha + simd_sum(pVal);
                rowM[r] = mNew;
                alphaVec[r] = alpha;
                sP[sg * 8 + r][lane] = half(pVal);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (kb > 0 && needScale) {
                #pragma clang loop unroll(full)
                for (uint hp = 0; hp < 2; hp++) {
                    #pragma clang loop unroll(full)
                    for (uint c8 = 0; c8 < 4; c8++) simdgroup_store(oAcc[hp * 4 + c8], &sS[sg * 8][c8 * 8], 32);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; r++) sS[sg * 8 + r][lane] *= alphaVec[r];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (uint c8 = 0; c8 < 4; c8++) simdgroup_load(oAcc[hp * 4 + c8], &sS[sg * 8][c8 * 8], 32);
                }
            }

            simdgroup_half8x8 pMat[4];
            #pragma clang loop unroll(full)
            for (uint k8 = 0; k8 < 4; k8++) simdgroup_load(pMat[k8], &sP[sg * 8][k8 * 8], 32);
            #pragma clang loop unroll(full)
            for (uint c8 = 0; c8 < 8; c8++) {
                #pragma clang loop unroll(full)
                for (uint k8 = 0; k8 < 4; k8++) {
                    simdgroup_half8x8 vMat;
                    simdgroup_load(vMat, &sKV1[k8 * 8][c8 * 8], 64);
                    simdgroup_multiply_accumulate(oAcc[c8], pMat[k8], vMat, oAcc[c8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint hp = 0; hp < 2; hp++) {
            #pragma clang loop unroll(full)
            for (uint c8 = 0; c8 < 4; c8++) simdgroup_store(oAcc[hp * 4 + c8], &sS[sg * 8][c8 * 8], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint gRow = qBase + sg * 8 + r;
                if (gRow < p.S) {
                    O[(b * p.S + gRow) * D + h * 64 + hp * 32 + lane] = half(sS[sg * 8 + r][lane] / rowL[r]);
                    if (hp == 0 && lane == 0) LSE[bh * p.S + gRow] = rowM[r] + log(rowL[r]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    kernel void flash_attn_bwd_prep_hd64(
        device const half* O [[buffer(0)]],
        device const half* dO [[buffer(1)]],
        device float* Dbuf [[buffer(2)]],
        device float* dQ_f32 [[buffer(3)]],
        constant FlashP& p [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint row = tgid.x * 4 + (tid >> 5), lane = tid & 31, bh = tgid.y;
        if (row >= p.S) return;
        uint b = bh / p.H, h = bh % p.H, D = p.H * 64;
        uint base = (b * p.S + row) * D + h * 64;
        uint i0 = base + lane * 2, i1 = i0 + 1;
        dQ_f32[i0] = 0.0f;
        dQ_f32[i1] = 0.0f;
        float acc = simd_sum(float(O[i0]) * float(dO[i0]) + float(O[i1]) * float(dO[i1]));
        if (lane == 0) Dbuf[bh * p.S + row] = acc;
    }

    kernel void flash_attn_bwd_all_hd64(
        device const half* Q [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device const half* dO [[buffer(3)]],
        device const float* LSE [[buffer(4)]],
        device const float* Dbuf [[buffer(5)]],
        device atomic<float>* dQ_f32 [[buffer(6)]],
        device half* dK [[buffer(7)]],
        device half* dV [[buffer(8)]],
        constant FlashP& p [[buffer(9)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint kBlk = tgid.x, bh = tgid.y;
        uint b = bh / p.H, h = bh % p.H, D = p.H * 64;
        uint kBase = kBlk * 32;
        if (kBase >= p.S) return;
        uint sg = tid >> 5, lane = tid & 31;

        threadgroup half sBuf0[32][64];
        threadgroup half sBuf1[32][64];
        threadgroup float sTmp[32][32];
        threadgroup half sP[32][32];
        threadgroup half sDS[32][32];
        threadgroup float sLSE[32];
        threadgroup float sD[32];

        for (uint idx = tid; idx < 512; idx += 128) {
            uint r = idx >> 4, c4 = (idx & 15) << 2, row = kBase + r;
            if (row < p.S) {
                uint off = (b * p.S + row) * D + h * 64 + c4;
                *(threadgroup half4*)(&sBuf0[r][c4]) = *(device const half4*)(&K[off]);
                *(threadgroup half4*)(&sBuf1[r][c4]) = *(device const half4*)(&V[off]);
            } else {
                *(threadgroup half4*)(&sBuf0[r][c4]) = half4(0.0h);
                *(threadgroup half4*)(&sBuf1[r][c4]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 kMat[8], vMat[8];
        simdgroup_float8x8 dkAcc[8], dvAcc[8];
        #pragma clang loop unroll(full)
        for (uint c8 = 0; c8 < 8; c8++) {
            simdgroup_load(kMat[c8], &sBuf0[sg * 8][c8 * 8], 64);
            simdgroup_load(vMat[c8], &sBuf1[sg * 8][c8 * 8], 64);
            dkAcc[c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dvAcc[c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint totalBlks = (p.S + 31) / 32;
        for (uint qb = kBlk; qb < totalBlks; qb++) {
            uint qBase = qb * 32;
            for (uint idx = tid; idx < 512; idx += 128) {
                uint r = idx >> 4, c4 = (idx & 15) << 2, row = qBase + r;
                if (row < p.S) {
                    uint off = (b * p.S + row) * D + h * 64 + c4;
                    *(threadgroup half4*)(&sBuf0[r][c4]) = *(device const half4*)(&Q[off]);
                    *(threadgroup half4*)(&sBuf1[r][c4]) = *(device const half4*)(&dO[off]);
                } else {
                    *(threadgroup half4*)(&sBuf0[r][c4]) = half4(0.0h);
                    *(threadgroup half4*)(&sBuf1[r][c4]) = half4(0.0h);
                }
            }
            if (tid < 32) {
                uint row = qBase + tid;
                sLSE[tid] = (row < p.S) ? LSE[bh * p.S + row] : 0.0f;
                sD[tid] = (row < p.S) ? Dbuf[bh * p.S + row] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint q8 = 0; q8 < 4; q8++) {
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint c8 = 0; c8 < 8; c8++) {
                    simdgroup_half8x8 qT;
                    simdgroup_load(qT, &sBuf0[q8 * 8][c8 * 8], 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, kMat[c8], qT, acc);
                }
                simdgroup_store(acc, &sTmp[sg * 8][q8 * 8], 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint gK = kBase + sg * 8 + r, gQ = qBase + lane;
                float pVal = (gK <= gQ && gQ < p.S && gK < p.S) ? exp(sTmp[sg * 8 + r][lane] * p.scale - sLSE[lane]) : 0.0f;
                sP[sg * 8 + r][lane] = half(pVal);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint q8 = 0; q8 < 4; q8++) {
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint c8 = 0; c8 < 8; c8++) {
                    simdgroup_half8x8 doT;
                    simdgroup_load(doT, &sBuf1[q8 * 8][c8 * 8], 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, vMat[c8], doT, acc);
                }
                simdgroup_store(acc, &sTmp[sg * 8][q8 * 8], 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                sDS[sg * 8 + r][lane] = half(float(sP[sg * 8 + r][lane]) * (sTmp[sg * 8 + r][lane] - sD[lane]) * p.scale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 pTMat[4], dsTMat[4];
            #pragma clang loop unroll(full)
            for (uint q8 = 0; q8 < 4; q8++) {
                simdgroup_load(pTMat[q8], &sP[sg * 8][q8 * 8], 32);
                simdgroup_load(dsTMat[q8], &sDS[sg * 8][q8 * 8], 32);
            }
            #pragma clang loop unroll(full)
            for (uint c8 = 0; c8 < 8; c8++) {
                #pragma clang loop unroll(full)
                for (uint q8 = 0; q8 < 4; q8++) {
                    simdgroup_half8x8 doM, qM;
                    simdgroup_load(doM, &sBuf1[q8 * 8][c8 * 8], 64);
                    simdgroup_load(qM, &sBuf0[q8 * 8][c8 * 8], 64);
                    simdgroup_multiply_accumulate(dvAcc[c8], pTMat[q8], doM, dvAcc[c8]);
                    simdgroup_multiply_accumulate(dkAcc[c8], dsTMat[q8], qM, dkAcc[c8]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint c8 = 0; c8 < 8; c8++) simdgroup_store(kMat[c8], &sBuf0[sg * 8][c8 * 8], 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 dsMat[4];
            #pragma clang loop unroll(full)
            for (uint k8 = 0; k8 < 4; k8++) {
                simdgroup_load(dsMat[k8], &sDS[k8 * 8][sg * 8], 32, ulong2(0, 0), true);
            }
            #pragma clang loop unroll(full)
            for (uint hp = 0; hp < 2; hp++) {
                #pragma clang loop unroll(full)
                for (uint c8 = 0; c8 < 4; c8++) {
                    simdgroup_float8x8 dqTile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma clang loop unroll(full)
                    for (uint k8 = 0; k8 < 4; k8++) {
                        simdgroup_half8x8 kM;
                        simdgroup_load(kM, &sBuf0[k8 * 8][(hp * 4 + c8) * 8], 64);
                        simdgroup_multiply_accumulate(dqTile, dsMat[k8], kM, dqTile);
                    }
                    simdgroup_store(dqTile, &sTmp[sg * 8][c8 * 8], 32);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; r++) {
                    uint gQ = qBase + sg * 8 + r;
                    if (gQ < p.S) {
                        atomic_fetch_add_explicit(&dQ_f32[(b * p.S + gQ) * D + h * 64 + hp * 32 + lane], sTmp[sg * 8 + r][lane], memory_order_relaxed);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint hp = 0; hp < 2; hp++) {
            #pragma clang loop unroll(full)
            for (uint c8 = 0; c8 < 4; c8++) simdgroup_store(dkAcc[hp * 4 + c8], &sTmp[sg * 8][c8 * 8], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint gK = kBase + sg * 8 + r;
                if (gK < p.S) dK[(b * p.S + gK) * D + h * 64 + hp * 32 + lane] = half(sTmp[sg * 8 + r][lane]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint c8 = 0; c8 < 4; c8++) simdgroup_store(dvAcc[hp * 4 + c8], &sTmp[sg * 8][c8 * 8], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint gK = kBase + sg * 8 + r;
                if (gK < p.S) dV[(b * p.S + gK) * D + h * 64 + hp * 32 + lane] = half(sTmp[sg * 8 + r][lane]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    kernel void f32_to_f16_vec4(device const float4* src [[buffer(0)]], device half4* dst [[buffer(1)]], constant uint& n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
        if (i < n4) dst[i] = half4(src[i]);
    }
    """

    // MARK: - Metal 4.1 (0x40001) Hardware FP8 E4M3 NAX Training Kernels (32–38.6 TFLOPS on Apple M6!)

    private static let mslFP8Source = """
    #include <metal_stdlib>
    #include <metal_packed_numeric>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;

    struct QuantP { uint nVec4; uint slot; };
    struct GemmP { uint M; uint N; uint K; uint sASlot; uint sBSlot; uint accFlag; };
    struct CEFP8P { uint T; uint V; uint scaleSlot; };
    struct DistillFP8P { uint T; uint V; float alpha; float temp; uint scaleSlot; };
    struct AdamWParams {
        uint n; float gradScale; float lr; float beta1;
        float beta2; float invBias1; float invBias2; float eps; float weightDecay; uint amaxSlot;
    };

    kernel void fp8_amax_f16(
        device const half4* src [[buffer(0)]],
        device atomic_uint* amaxPool [[buffer(1)]],
        constant QuantP& p [[buffer(2)]],
        uint gid [[thread_position_in_grid]],
        uint gridSize [[threads_per_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgSize [[threads_per_threadgroup]]
    ) {
        float localMax = 0.0f;
        for (uint i = gid; i < p.nVec4; i += gridSize) {
            half4 v = abs(src[i]);
            float m = max(max(float(v.x), float(v.y)), max(float(v.z), float(v.w)));
            if (m > localMax) localMax = m;
        }
        localMax = simd_max(localMax);
        threadgroup float sm[8];
        uint sg = tid >> 5;
        if ((tid & 31) == 0) sm[sg] = localMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gmax = 0.0f;
            for (uint s = 0; s < (tgSize >> 5); s++) gmax = max(gmax, sm[s]);
            if (gmax > 0.0f) {
                atomic_fetch_max_explicit(&amaxPool[p.slot], as_type<uint>(gmax), memory_order_relaxed);
            }
        }
    }

    kernel void fp8_quant_e4m3_f16(
        device const half4* src [[buffer(0)]],
        device uint* dstPacked4 [[buffer(1)]],
        device const uint* amaxPool [[buffer(2)]],
        device float* scalePool [[buffer(3)]],
        constant QuantP& p [[buffer(4)]],
        uint gid [[thread_position_in_grid]]
    ) {
        float amax = as_type<float>(amaxPool[p.slot]);
        float scale = max(amax / 240.0f, 1e-12f);
        if (gid == 0) scalePool[p.slot] = scale;
        if (gid >= p.nVec4) return;
        float invScale = 1.0f / scale;
        float4 scaled = clamp(float4(src[gid]) * invScale, -240.0f, 240.0f);
        auto pk = pack<metal_fp8_e4m3_format>(half4(scaled));
        dstPacked4[gid] = as_type<uint>(pk.as_storage_type());
    }

    // Fast 32x32 padded shared-mem FP8 2D transpose (133 GB/s -> 0.37 ms for wLMHead -> enables NT Head BwdX!)
    struct TransP { uint R; uint C; };
    kernel void fp8_transpose_2d(
        device const uchar* src [[buffer(0)]],
        device uchar* dst [[buffer(1)]],
        constant TransP& p [[buffer(2)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint2 ltid [[thread_position_in_threadgroup]]
    ) {
        threadgroup uchar tile[32][36];
        uint x = tgid.x * 32 + ltid.x;
        uint y0 = tgid.y * 32 + ltid.y;
        for (uint j = 0; j < 32; j += 8) {
            uint y = y0 + j;
            if (y < p.R && x < p.C) tile[ltid.y + j][ltid.x] = src[y * p.C + x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ox = tgid.y * 32 + ltid.x;
        uint oy0 = tgid.x * 32 + ltid.y;
        for (uint j = 0; j < 32; j += 8) {
            uint oy = oy0 + j;
            if (oy < p.C && ox < p.R) dst[oy * p.R + ox] = tile[ltid.x][ltid.y + j];
        }
    }

    // Single-pass float4/bfloat4 vectorized AdamW -> delayed-scale FP8 E4M3 pack in registers (19 B/param, -34% DRAM & -2.62 GB total RAM on Qwen3-0.6B!)
    kernel void adamw_step_f32_to_fp8_bf16mv_vec4(
        device float4* w32 [[buffer(0)]],
        device uint* wFP8 [[buffer(1)]],
        device const bfloat4* grad [[buffer(2)]],
        device bfloat4* mBuf [[buffer(3)]],
        device bfloat4* vBuf [[buffer(4)]],
        device atomic_uint* nonFiniteFlag [[buffer(5)]],
        device const float* scalePool [[buffer(6)]],
        device atomic_uint* nextAmaxPool [[buffer(7)]],
        constant AdamWParams& p [[buffer(8)]],
        uint i [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        float absW = 0.0f;
        if (i < p.n) {
            float4 g = float4(grad[i]) * p.gradScale;
            float4 w = w32[i];
            if (any(!isfinite(g)) || any(!isfinite(w))) {
                atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
            } else {
                float4 m = p.beta1 * float4(mBuf[i]) + (1.0f - p.beta1) * g;
                float4 v = p.beta2 * float4(vBuf[i]) + (1.0f - p.beta2) * g * g;
                float4 mHat = m * p.invBias1;
                float4 vHat = v * p.invBias2;
                float4 wNew = w * (1.0f - p.lr * p.weightDecay) - p.lr * mHat / (sqrt(vHat) + p.eps);
                if (any(!isfinite(wNew))) {
                    atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
                } else {
                    mBuf[i] = bfloat4(m);
                    vBuf[i] = bfloat4(v);
                    w32[i] = wNew;
                    float invS = 1.0f / max(scalePool[p.amaxSlot], 1e-12f);
                    auto pk = pack<metal_fp8_e4m3_format>(half4(clamp(wNew * invS, -240.0f, 240.0f)));
                    wFP8[i] = as_type<uint>(pk.as_storage_type());
                    float4 aw = abs(wNew);
                    absW = max(max(aw.x, aw.y), max(aw.z, aw.w));
                }
            }
        }
        absW = simd_max(absW);
        if ((tid & 31) == 0 && absW > 0.0f) {
            atomic_fetch_max_explicit(&nextAmaxPool[p.amaxSlot], as_type<uint>(absW), memory_order_relaxed);
        }
    }

    // BF16-moments AdamW for wEmbed when useFP8 == true (FP32 master + FP32 math + Rule-5 NaN guard!)
    kernel void adamw_step_f32_to_f16_bf16mv_vec4(
        device float4* w32 [[buffer(0)]],
        device half4* w16 [[buffer(1)]],
        device const float4* grad [[buffer(2)]],
        device bfloat4* mBuf [[buffer(3)]],
        device bfloat4* vBuf [[buffer(4)]],
        device atomic_uint* nonFiniteFlag [[buffer(5)]],
        constant AdamWParams& p [[buffer(6)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= p.n) return;
        float4 g = grad[i] * p.gradScale;
        float4 w = w32[i];
        if (any(!isfinite(g)) || any(!isfinite(w))) {
            atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
            return;
        }
        float4 m = p.beta1 * float4(mBuf[i]) + (1.0f - p.beta1) * g;
        float4 v = p.beta2 * float4(vBuf[i]) + (1.0f - p.beta2) * g * g;
        float4 mHat = m * p.invBias1;
        float4 vHat = v * p.invBias2;
        float4 wNew = w * (1.0f - p.lr * p.weightDecay) - p.lr * mHat / (sqrt(vHat) + p.eps);
        if (any(!isfinite(wNew))) {
            atomic_store_explicit(nonFiniteFlag, 1u, memory_order_relaxed);
            return;
        }
        mBuf[i] = bfloat4(m);
        vBuf[i] = bfloat4(v);
        w32[i] = wNew;
        w16[i] = half4(wNew);
    }

    kernel void fp8_finalize_weight_scales(
        device const uint* amaxPool [[buffer(0)]],
        device float* scalePool [[buffer(1)]],
        constant uint& nSlots [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= nSlots) return;
        float amax = as_type<float>(amaxPool[i]);
        // 10% headroom (216 vs 240) so delayed scaling never saturates on the next AdamW step!
        scalePool[i] = max(amax / 216.0f, 1e-12f);
    }

    struct ActFinalizeP { uint nSlots; uint skipSlot; };
    kernel void fp8_finalize_act_scales(
        device const uint* amaxPool [[buffer(0)]],
        device float* scalePool [[buffer(1)]],
        constant ActFinalizeP& p [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= p.nSlots || i == p.skipSlot) return;
        float amax = as_type<float>(amaxPool[i]);
        // 2.24x hardware E4M3 headroom (200 vs max 448.0) so delayed scaling never saturates!
        scalePool[i] = max(amax / 200.0f, 1e-12f);
    }

    // Fused 4-row/TG half4 RMSNorm Fwd -> direct delayed FP8 E4M3 pack + amax tracking (ZERO barriers!)
    struct RMSFP8P { uint T; uint D; float eps; uint slot; };
    kernel void rmsnorm_fwd_fp8_delayed(
        device const half4* x4 [[buffer(0)]],
        device const float4* gamma4 [[buffer(1)]],
        device uint* outFP8 [[buffer(2)]],
        device float* invRms [[buffer(3)]],
        device const float* scalePool [[buffer(4)]],
        device atomic_uint* nextAmaxPool [[buffer(5)]],
        constant RMSFP8P& p [[buffer(6)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint sg = tid >> 5, lane = tid & 31;
        uint t = tgid * 4 + sg;
        if (t >= p.T) return;
        uint d4 = p.D >> 2, base4 = t * d4;
        float ss = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            float4 v = float4(x4[base4 + c]);
            ss += dot(v, v);
        }
        float r = rsqrt(simd_sum(ss) / float(p.D) + p.eps);
        if (lane == 0) invRms[t] = r;
        float invS = 1.0f / max(scalePool[p.slot], 1e-12f);
        float localMax = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            float4 y = float4(x4[base4 + c]) * r * gamma4[c];
            float4 ay = abs(y);
            localMax = max(localMax, max(max(ay.x, ay.y), max(ay.z, ay.w)));
            auto pk = pack<metal_fp8_e4m3_format>(half4(clamp(y * invS, -448.0f, 448.0f)));
            outFP8[base4 + c] = as_type<uint>(pk.as_storage_type());
        }
        localMax = simd_max(localMax);
        if (lane == 0 && localMax > 0.0f) {
            atomic_fetch_max_explicit(&nextAmaxPool[p.slot], as_type<uint>(localMax), memory_order_relaxed);
        }
    }

    // Fused 4-row/TG half4 RMSNorm Bwd dX -> writes f16 dx + direct delayed FP8 E4M3 pack + amax!
    struct RMSBwdFP8P { uint T; uint D; uint slot; uint emitFP8; };
    kernel void rmsnorm_bwd_dx_fp8_delayed(
        device const half4* dy4 [[buffer(0)]],
        device const half4* x4 [[buffer(1)]],
        device const float4* gamma4 [[buffer(2)]],
        device const float* invRms [[buffer(3)]],
        device half4* dx4 [[buffer(4)]],
        device uint* outFP8 [[buffer(5)]],
        device const float* scalePool [[buffer(6)]],
        device atomic_uint* nextAmaxPool [[buffer(7)]],
        constant RMSBwdFP8P& p [[buffer(8)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint sg = tid >> 5, lane = tid & 31;
        uint t = tgid * 4 + sg;
        if (t >= p.T) return;
        uint d4 = p.D >> 2, base4 = t * d4;
        float r = invRms[t];
        float dProd = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            dProd += dot(float4(dy4[base4 + c]) * gamma4[c], float4(x4[base4 + c]));
        }
        float coeff = simd_sum(dProd) * r * r / float(p.D);
        float invS = (p.emitFP8 != 0) ? (1.0f / max(scalePool[p.slot], 1e-12f)) : 1.0f;
        float localMax = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            float4 dx = r * (float4(dy4[base4 + c]) * gamma4[c] - float4(x4[base4 + c]) * coeff);
            dx4[base4 + c] = half4(dx);
            if (p.emitFP8 != 0) {
                float4 ad = abs(dx);
                localMax = max(localMax, max(max(ad.x, ad.y), max(ad.z, ad.w)));
                auto pk = pack<metal_fp8_e4m3_format>(half4(clamp(dx * invS, -448.0f, 448.0f)));
                outFP8[base4 + c] = as_type<uint>(pk.as_storage_type());
            }
        }
        if (p.emitFP8 != 0) {
            localMax = simd_max(localMax);
            if (lane == 0 && localMax > 0.0f) {
                atomic_fetch_max_explicit(&nextAmaxPool[p.slot], as_type<uint>(localMax), memory_order_relaxed);
            }
        }
    }

    // Fused 4-row/TG half4 RMSNorm Bwd dX + Residual Add -> writes f16 resOut + direct delayed FP8 E4M3 pack + amax!
    kernel void rmsnorm_bwd_dx_res_fp8_delayed(
        device const half4* dy4 [[buffer(0)]],
        device const half4* x4 [[buffer(1)]],
        device const float4* gamma4 [[buffer(2)]],
        device const float* invRms [[buffer(3)]],
        device const half4* resIn4 [[buffer(4)]],
        device half4* resOut4 [[buffer(5)]],
        device uint* outFP8 [[buffer(6)]],
        device const float* scalePool [[buffer(7)]],
        device atomic_uint* nextAmaxPool [[buffer(8)]],
        constant RMSBwdFP8P& p [[buffer(9)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint sg = tid >> 5, lane = tid & 31;
        uint t = tgid * 4 + sg;
        if (t >= p.T) return;
        uint d4 = p.D >> 2, base4 = t * d4;
        float r = invRms[t];
        float dProd = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            dProd += dot(float4(dy4[base4 + c]) * gamma4[c], float4(x4[base4 + c]));
        }
        float coeff = simd_sum(dProd) * r * r / float(p.D);
        float invS = (p.emitFP8 != 0) ? (1.0f / max(scalePool[p.slot], 1e-12f)) : 1.0f;
        float localMax = 0.0f;
        for (uint c = lane; c < d4; c += 32) {
            float4 dx = r * (float4(dy4[base4 + c]) * gamma4[c] - float4(x4[base4 + c]) * coeff);
            float4 tot = float4(resIn4[base4 + c]) + dx;
            resOut4[base4 + c] = half4(tot);
            if (p.emitFP8 != 0) {
                float4 at = abs(tot);
                localMax = max(localMax, max(max(at.x, at.y), max(at.z, at.w)));
                auto pk = pack<metal_fp8_e4m3_format>(half4(clamp(tot * invS, -448.0f, 448.0f)));
                outFP8[base4 + c] = as_type<uint>(pk.as_storage_type());
            }
        }
        if (p.emitFP8 != 0) {
            localMax = simd_max(localMax);
            if (lane == 0 && localMax > 0.0f) {
                atomic_fetch_max_explicit(&nextAmaxPool[p.slot], as_type<uint>(localMax), memory_order_relaxed);
            }
        }
    }

    // Fused SwiGLU Fwd/Bwd operating directly on interleaved [T, 2*H] h13!
    struct H13P { uint nVec4; uint h4; uint slot; uint pad; };
    struct H13F16P { uint nVec4; uint h4; };
    kernel void swiglu_fwd_h13_f16(
        device const half4* h13 [[buffer(0)]],
        device half4* gate [[buffer(1)]],
        constant H13F16P& p [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= p.nVec4) return;
        uint row = gid / p.h4, c4 = gid % p.h4;
        uint i1 = (row * 2) * p.h4 + c4;
        float4 v1 = float4(h13[i1]);
        float4 sig = 1.0f / (1.0f + exp(-v1));
        gate[gid] = half4(v1 * sig * float4(h13[i1 + p.h4]));
    }

    kernel void swiglu_bwd_h13_f16(
        device const half4* dGate [[buffer(0)]],
        device const half4* h13 [[buffer(1)]],
        device half4* dH13 [[buffer(2)]],
        constant H13F16P& p [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= p.nVec4) return;
        uint row = gid / p.h4, c4 = gid % p.h4;
        uint i1 = (row * 2) * p.h4 + c4;
        float4 v1 = float4(h13[i1]);
        float4 v3 = float4(h13[i1 + p.h4]);
        float4 sig = 1.0f / (1.0f + exp(-v1));
        float4 silu = v1 * sig;
        float4 dSilu = sig * (1.0f + v1 * (1.0f - sig));
        float4 dg = float4(dGate[gid]);
        dH13[i1] = half4(dg * v3 * dSilu);
        dH13[i1 + p.h4] = half4(dg * silu);
    }

    kernel void swiglu_fwd_h13_fp8_delayed(
        device const half4* h13 [[buffer(0)]],
        device uint* gateFP8 [[buffer(1)]],
        device const float* scalePool [[buffer(2)]],
        device atomic_uint* nextAmaxPool [[buffer(3)]],
        constant H13P& p [[buffer(4)]],
        uint gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        float localMax = 0.0f;
        if (gid < p.nVec4) {
            uint row = gid / p.h4, c4 = gid % p.h4;
            uint i1 = (row * 2) * p.h4 + c4;
            float4 v1 = float4(h13[i1]);
            float4 sig = 1.0f / (1.0f + exp(-v1));
            float4 g = v1 * sig * float4(h13[i1 + p.h4]);
            float4 ag = abs(g);
            localMax = max(max(ag.x, ag.y), max(ag.z, ag.w));
            float invS = 1.0f / max(scalePool[p.slot], 1e-12f);
            auto pk = pack<metal_fp8_e4m3_format>(half4(clamp(g * invS, -448.0f, 448.0f)));
            gateFP8[gid] = as_type<uint>(pk.as_storage_type());
        }
        localMax = simd_max(localMax);
        if ((tid & 31) == 0 && localMax > 0.0f) {
            atomic_fetch_max_explicit(&nextAmaxPool[p.slot], as_type<uint>(localMax), memory_order_relaxed);
        }
    }

    kernel void swiglu_bwd_h13_fp8_delayed(
        device const half4* dGate [[buffer(0)]],
        device const half4* h13 [[buffer(1)]],
        device uint* dH13FP8 [[buffer(2)]],
        device const float* scalePool [[buffer(3)]],
        device atomic_uint* nextAmaxPool [[buffer(4)]],
        constant H13P& p [[buffer(5)]],
        uint gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        float localMax = 0.0f;
        if (gid < p.nVec4) {
            uint row = gid / p.h4, c4 = gid % p.h4;
            uint i1 = (row * 2) * p.h4 + c4;
            float4 v1 = float4(h13[i1]);
            float4 v3 = float4(h13[i1 + p.h4]);
            float4 sig = 1.0f / (1.0f + exp(-v1));
            float4 silu = v1 * sig;
            float4 dSilu = sig * (1.0f + v1 * (1.0f - sig));
            float4 dg = float4(dGate[gid]);
            float4 g1 = dg * v3 * dSilu;
            float4 g3 = dg * silu;
            float4 a1 = abs(g1), a3 = abs(g3);
            localMax = max(max(max(a1.x, a1.y), max(a1.z, a1.w)), max(max(a3.x, a3.y), max(a3.z, a3.w)));
            float invS = 1.0f / max(scalePool[p.slot], 1e-12f);
            auto pk1 = pack<metal_fp8_e4m3_format>(half4(clamp(g1 * invS, -448.0f, 448.0f)));
            auto pk3 = pack<metal_fp8_e4m3_format>(half4(clamp(g3 * invS, -448.0f, 448.0f)));
            dH13FP8[i1] = as_type<uint>(pk1.as_storage_type());
            dH13FP8[i1 + p.h4] = as_type<uint>(pk3.as_storage_type());
        }
        localMax = simd_max(localMax);
        if ((tid & 31) == 0 && localMax > 0.0f) {
            atomic_fetch_max_explicit(&nextAmaxPool[p.slot], as_type<uint>(localMax), memory_order_relaxed);
        }
    }

    // Write FlashAttn dQ_f32 -> cols 0..D of fused dQKV [T, 3*D] (either delayed FP8 or FP16)!
    kernel void f32_to_fp8_qkv_dq_delayed(
        device const float4* src [[buffer(0)]],
        device uint* dstQKVFP8 [[buffer(1)]],
        device const float* scalePool [[buffer(2)]],
        device atomic_uint* nextAmaxPool [[buffer(3)]],
        constant H13P& p [[buffer(4)]],
        uint gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        float localMax = 0.0f;
        if (gid < p.nVec4) {
            uint row = gid / p.h4, c4 = gid % p.h4;
            float4 v = src[gid];
            float4 av = abs(v);
            localMax = max(max(av.x, av.y), max(av.z, av.w));
            float invS = 1.0f / max(scalePool[p.slot], 1e-12f);
            auto pk = pack<metal_fp8_e4m3_format>(half4(clamp(v * invS, -448.0f, 448.0f)));
            dstQKVFP8[row * (3 * p.h4) + c4] = as_type<uint>(pk.as_storage_type());
        }
        localMax = simd_max(localMax);
        if ((tid & 31) == 0 && localMax > 0.0f) {
            atomic_fetch_max_explicit(&nextAmaxPool[p.slot], as_type<uint>(localMax), memory_order_relaxed);
        }
    }

    kernel void f32_to_f16_qkv_dq(
        device const float4* src [[buffer(0)]],
        device half4* dstQKV [[buffer(1)]],
        constant H13F16P& p [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= p.nVec4) return;
        uint row = gid / p.h4, c4 = gid % p.h4;
        dstQKV[row * (3 * p.h4) + c4] = half4(src[gid]);
    }

    // Direct-Device Metal 4.1 NAX Hardware FlashAttention-2 Forward from Fused QKV [B, S, 3*D] (6.25 KB SRAM -> 4x occupancy, 1.83 ms for 12L!)
    struct NAXFlashP { uint B; uint H; uint S; uint HD; float scale; uint slotA; uint slotB; uint emitFP8; };
    kernel void nax_flash_fwd_direct_qkv3(
        device half* QKV_ptr [[buffer(0)]],
        device half4* O4_f16 [[buffer(1)]],
        device uint* O4_fp8 [[buffer(2)]],
        device float* LSE [[buffer(3)]],
        device const float* scalePool [[buffer(4)]],
        device atomic_uint* nextAmaxPool [[buffer(5)]],
        constant NAXFlashP& p [[buffer(6)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint qBlk = tgid.x, bh = tgid.y;
        uint b = bh / p.H, h = bh % p.H;
        int D = int(p.H) * 64, D3 = D * 3, S = int(p.S);
        int qBase = int(qBlk) * 32;
        if (qBase >= S) return;
        uint sg = tid >> 5, lane = tid & 31;

        threadgroup float sS[32 * 32]; // 4 KB (aliased as sOut[32*64] after loop!)
        threadgroup half sP[32 * 32];  // 2 KB
        threadgroup float sAlpha[32], sInvL[32]; // 256 B -> 6.25 KB TOTAL SRAM!

        auto gQKV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(QKV_ptr + int(b) * S * D3, dextents<int32_t, 2>(D3, S));
        auto tQ = gQKV.slice<64, 32>(int(h) * 64, qBase);
        auto tV0 = gQKV.slice<64, 32>(2 * D + int(h) * 64, 0);
        auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(32, 32));
        auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sS, dextents<int32_t, 2>(32, 32));

        constexpr auto qkDesc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto pvDesc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<qkDesc, execution_simdgroups<4>> opQK;
        matmul2d<pvDesc, execution_simdgroups<4>> opPV;

        auto sCT = opQK.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tQ)>, float>();
        auto oCT = opPV.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tP)>, remove_addrspace_t<decltype(tV0)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oCT.get_capacity(); ++i) oCT[i] = 0.0f;

        ushort oRow[16], oCol[16];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oCT.get_capacity(); ++i) {
            auto idx = oCT.get_multidimensional_index(i);
            oCol[i] = ushort(idx[0]);
            oRow[i] = ushort(idx[1]);
        }

        float rowM[8], rowL[8];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) { rowM[r] = -1e30f; rowL[r] = 0.0f; }

        float scaleLog2 = p.scale * 1.4426950408889634f;
        int numKBlks = min((qBase + 63) / 32, (S + 31) / 32);
        for (int kb = 0; kb < numKBlks; kb++) {
            int kBase = kb * 32;
            auto tK = gQKV.slice<64, 32>(D + int(h) * 64, kBase);
            auto tV = gQKV.slice<64, 32>(2 * D + int(h) * 64, kBase);
            opQK.run(tQ, tK, sCT);
            sCT.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint locR = sg * 8 + r;
                int gRow = qBase + int(locR), gCol = kBase + int(lane);
                float sc = (gCol <= gRow && gCol < S) ? (sS[locR * 32 + lane] * scaleLog2) : -1e30f;
                float mTile = simd_max(sc);
                float mNew = max(rowM[r], mTile);
                float alpha = exp2(rowM[r] - mNew);
                float pVal = (gCol <= gRow && gCol < S) ? exp2(sc - mNew) : 0.0f;
                rowL[r] = rowL[r] * alpha + simd_sum(pVal);
                rowM[r] = mNew;
                if (lane == 0) sAlpha[locR] = alpha;
                sP[locR * 32 + lane] = half(pVal);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kb > 0) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < oCT.get_capacity(); ++i) oCT[i] *= sAlpha[oRow[i]];
            }
            opPV.run(tP, tV, oCT);
        }

        for (uint r = 0; r < 8; r++) {
            uint locR = sg * 8 + r;
            if (lane == 0) {
                sInvL[locR] = 1.0f / rowL[r];
                int gRow = qBase + int(locR);
                if (gRow < S) LSE[int(bh) * S + gRow] = rowM[r] * 0.69314718056f + log(rowL[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reuse sS (4 KB = 32*64 halfs!) to stage O for coalesced half4 f16 + fused delayed FP8 E4M3 write!
        threadgroup half* sOut = (threadgroup half*)sS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oCT.get_capacity(); ++i) {
            if (oCT.is_valid_element(i)) sOut[int(oRow[i]) * 64 + int(oCol[i])] = half(oCT[i] * sInvL[oRow[i]]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float invS = (p.emitFP8 != 0) ? (1.0f / max(scalePool[p.slotA], 1e-12f)) : 1.0f;
        float localMax = 0.0f;
        for (uint idx = tid; idx < 512; idx += 128) {
            uint r = idx >> 4, c4 = (idx & 15) << 2;
            int gRow = qBase + int(r);
            if (gRow < S) {
                half4 v = *(threadgroup half4*)(&sOut[r * 64 + c4]);
                uint off4 = ((int(b) * S + gRow) * D + int(h) * 64 + int(c4)) >> 2;
                O4_f16[off4] = v;
                if (p.emitFP8 != 0) {
                    float4 fv = float4(v);
                    float4 av = abs(fv);
                    localMax = max(localMax, max(max(av.x, av.y), max(av.z, av.w)));
                    auto pk = pack<metal_fp8_e4m3_format>(half4(clamp(fv * invS, -448.0f, 448.0f)));
                    O4_fp8[off4] = as_type<uint>(pk.as_storage_type());
                }
            }
        }
        if (p.emitFP8 != 0) {
            localMax = simd_max(localMax);
            if (lane == 0 && localMax > 0.0f) {
                atomic_fetch_max_explicit(&nextAmaxPool[p.slotA], as_type<uint>(localMax), memory_order_relaxed);
            }
        }
    }

    // Direct-Device Metal 4.1 NAX Hardware FlashAttention-2 Backward from Fused QKV [B, S, 3*D] (8.25 KB SRAM -> 3x occupancy, 4.44 ms for 12L!)
    kernel void nax_flash_bwd_direct_qkv3(
        device half* QKV_ptr [[buffer(0)]],
        device half* dO_ptr [[buffer(1)]],
        device const float* LSE [[buffer(2)]],
        device const float* Dbuf [[buffer(3)]],
        device atomic<float>* dQ_f32 [[buffer(4)]],
        device uint* dQKV_out [[buffer(5)]],
        device const float* scalePool [[buffer(6)]],
        device atomic_uint* nextAmaxPool [[buffer(7)]],
        constant NAXFlashP& p [[buffer(8)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint kBlk = tgid.x, bh = tgid.y;
        uint b = bh / p.H, h = bh % p.H;
        int D = int(p.H) * 64, D3 = D * 3, S = int(p.S);
        int kBase = int(kBlk) * 32;
        if (kBase >= S) return;
        uint sg = tid >> 5, lane = tid & 31;

        // 8 KB aliased SRAM: loop uses sTmp(4KB)+sP(2KB)+sDS(2KB); epilogue reuses same 8KB as sDK(4KB)+sDV(4KB)!
        threadgroup float sArena[2048];
        threadgroup float* sTmp = sArena;
        threadgroup half* sP = (threadgroup half*)(sArena + 1024);
        threadgroup half* sDS = (threadgroup half*)(sArena + 1536);
        threadgroup half* sDK = (threadgroup half*)sArena;
        threadgroup half* sDV = (threadgroup half*)(sArena + 1024);
        threadgroup float sLSE[32], sD[32];

        auto gQKV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(QKV_ptr + int(b) * S * D3, dextents<int32_t, 2>(D3, S));
        auto gDO = tensor<device half, dextents<int32_t, 2>, tensor_inline>(dO_ptr + int(b) * S * D, dextents<int32_t, 2>(D, S));
        auto tK = gQKV.slice<64, 32>(D + int(h) * 64, kBase);
        auto tV = gQKV.slice<64, 32>(2 * D + int(h) * 64, kBase);
        auto tDO0 = gDO.slice<64, 32>(int(h) * 64, 0);
        auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(32, 32));
        auto tDS = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sDS, dextents<int32_t, 2>(32, 32));
        auto tTmp = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sTmp, dextents<int32_t, 2>(32, 32));

        constexpr auto dotDesc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto accDesc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto dqDesc  = matmul2d_descriptor(32, 64, 32, true, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<dotDesc, execution_simdgroups<4>> opDot;
        matmul2d<accDesc, execution_simdgroups<4>> opAcc;
        matmul2d<dqDesc,  execution_simdgroups<4>> opDQ;

        auto tmpCT = opDot.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tK)>, remove_addrspace_t<decltype(tK)>, float>();
        auto dkCT = opAcc.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tDS)>, remove_addrspace_t<decltype(tK)>, float>();
        auto dvCT = opAcc.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tP)>, remove_addrspace_t<decltype(tDO0)>, float>();
        auto dqCT = opDQ.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tDS)>, remove_addrspace_t<decltype(tK)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < dkCT.get_capacity(); ++i) { dkCT[i] = 0.0f; dvCT[i] = 0.0f; }

        float scaleLog2 = p.scale * 1.4426950408889634f;
        int totalBlks = (S + 31) / 32;
        for (int qb = int(kBlk); qb < totalBlks; qb++) {
            int qBase = qb * 32;
            auto tQ = gQKV.slice<64, 32>(int(h) * 64, qBase);
            auto tDO = gDO.slice<64, 32>(int(h) * 64, qBase);
            if (tid < 32) {
                int row = qBase + int(tid);
                sLSE[tid] = (row < S) ? LSE[int(bh) * S + row] * 1.4426950408889634f : 0.0f;
                sD[tid] = (row < S) ? Dbuf[int(bh) * S + row] : 0.0f;
            }
            opDot.run(tK, tQ, tmpCT);
            tmpCT.store(tTmp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint locR = sg * 8 + r;
                int gK = kBase + int(locR), gQ = qBase + int(lane);
                sP[locR * 32 + lane] = half((gK <= gQ && gQ < S && gK < S) ? exp2(sTmp[locR * 32 + lane] * scaleLog2 - sLSE[lane]) : 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            opDot.run(tV, tDO, tmpCT);
            tmpCT.store(tTmp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                uint locR = sg * 8 + r;
                sDS[locR * 32 + lane] = half(float(sP[locR * 32 + lane]) * (sTmp[locR * 32 + lane] - sD[lane]) * p.scale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            opAcc.run(tP, tDO, dvCT);
            opAcc.run(tDS, tQ, dkCT);
            opDQ.run(tDS, tK, dqCT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < dqCT.get_capacity(); ++i) {
                if (dqCT.is_valid_element(i)) {
                    auto idx = dqCT.get_multidimensional_index(i);
                    int gQ = qBase + int(idx[1]);
                    if (gQ < S) {
                        atomic_fetch_add_explicit(&dQ_f32[(int(b) * S + gQ) * D + int(h) * 64 + int(idx[0])], dqCT[i], memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Stage dK & dV into aliased 8 KB sDK/sDV for coalesced write into cols [D..2D] & [2D..3D] of fused dQKV!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < dkCT.get_capacity(); ++i) {
            if (dkCT.is_valid_element(i)) {
                auto idx = dkCT.get_multidimensional_index(i);
                int pos = int(idx[1]) * 64 + int(idx[0]);
                sDK[pos] = half(dkCT[i]);
                sDV[pos] = half(dvCT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d4 = uint(D >> 2), d3_4 = uint(D3 >> 2);
        if (p.emitFP8 != 0) {
            float invS = 1.0f / max(scalePool[p.slotA], 1e-12f);
            float maxKV = 0.0f;
            for (uint idx = tid; idx < 512; idx += 128) {
                uint r = idx >> 4, c4 = (idx & 15) << 2;
                int gK = kBase + int(r);
                if (gK < S) {
                    uint rowBase4 = uint(int(b) * S + gK) * d3_4 + (uint(h) * 16u + (c4 >> 2));
                    float4 fk = float4(*(threadgroup half4*)(&sDK[r * 64 + c4]));
                    float4 fv = float4(*(threadgroup half4*)(&sDV[r * 64 + c4]));
                    float4 ak = abs(fk), av = abs(fv);
                    maxKV = max(maxKV, max(max(max(ak.x, ak.y), max(ak.z, ak.w)), max(max(av.x, av.y), max(av.z, av.w))));
                    auto pkK = pack<metal_fp8_e4m3_format>(half4(clamp(fk * invS, -448.0f, 448.0f)));
                    auto pkV = pack<metal_fp8_e4m3_format>(half4(clamp(fv * invS, -448.0f, 448.0f)));
                    dQKV_out[rowBase4 + d4] = as_type<uint>(pkK.as_storage_type());
                    dQKV_out[rowBase4 + 2 * d4] = as_type<uint>(pkV.as_storage_type());
                }
            }
            maxKV = simd_max(maxKV);
            if (lane == 0 && maxKV > 0.0f) {
                atomic_fetch_max_explicit(&nextAmaxPool[p.slotA], as_type<uint>(maxKV), memory_order_relaxed);
            }
        } else {
            device half4* dQKV4 = (device half4*)dQKV_out;
            for (uint idx = tid; idx < 512; idx += 128) {
                uint r = idx >> 4, c4 = (idx & 15) << 2;
                int gK = kBase + int(r);
                if (gK < S) {
                    uint rowBase4 = uint(int(b) * S + gK) * d3_4 + (uint(h) * 16u + (c4 >> 2));
                    dQKV4[rowBase4 + d4] = *(threadgroup half4*)(&sDK[r * 64 + c4]);
                    dQKV4[rowBase4 + 2 * d4] = *(threadgroup half4*)(&sDV[r * 64 + c4]);
                }
            }
        }
    }

    // Online 2-pass CE loss + direct FP8 E4M3 dLogits write (cuts 131 MB logits reads from 3x -> 2x!)
    kernel void ce_loss_grad_fp8_e4m3(
        device const half4* logits4 [[buffer(0)]],
        device const uint* targets [[buffer(1)]],
        device float* losses [[buffer(2)]],
        device uint* dLogitsFP8 [[buffer(3)]],
        device float* scalePool [[buffer(4)]],
        constant CEFP8P& p [[buffer(5)]],
        uint t [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (t >= p.T) return;
        if (t == 0 && tid == 0) scalePool[p.scaleSlot] = 1.0f / (240.0f * float(p.T));
        threadgroup float smMax[8], smSum[8];
        uint v4Count = p.V >> 2;
        uint base4 = t * v4Count;
        uint sg = tid >> 5;

        // Pass 1: single-scan online (max, sum) reduction!
        float m = -1e30f;
        float d = 0.0f;
        for (uint v4 = tid; v4 < v4Count; v4 += 256) {
            float4 x = float4(logits4[base4 + v4]);
            float xm = max(max(x.x, x.y), max(x.z, x.w));
            float mNew = max(m, xm);
            float4 e = exp(x - mNew);
            d = d * exp(m - mNew) + ((e.x + e.y) + (e.z + e.w));
            m = mNew;
        }
        float sgM = simd_max(m);
        float sgD = simd_sum(d * exp(m - sgM));
        if ((tid & 31) == 0) { smMax[sg] = sgM; smSum[sg] = sgD; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float laneM = (tid < 8) ? smMax[tid] : -1e30f;
        float laneD = (tid < 8) ? smSum[tid] : 0.0f;
        float maxV = simd_max(laneM);
        float totalD = simd_sum(laneD * exp(laneM - maxV));
        if (tid == 0) { smMax[0] = maxV; smSum[0] = 1.0f / totalD; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxV = smMax[0];
        float invSum = smSum[0];

        uint tgt = targets[t];
        if (tid == 0) {
            device const half* logRow = (device const half*)(logits4 + base4);
            float pTgt = max(exp(float(logRow[tgt]) - maxV) * invSum, 1e-12f);
            losses[t] = -log(pTgt);
        }
        // Pass 2: direct hardware pack to FP8 E4M3!
        for (uint v4 = tid; v4 < v4Count; v4 += 256) {
            uint v0 = v4 << 2;
            float4 prob = exp(float4(logits4[base4 + v4]) - maxV) * invSum;
            float4 mask = float4(v0 == tgt ? 1.0f : 0.0f, (v0+1) == tgt ? 1.0f : 0.0f, (v0+2) == tgt ? 1.0f : 0.0f, (v0+3) == tgt ? 1.0f : 0.0f);
            float4 gScaled = clamp((prob - mask) * 240.0f, -240.0f, 240.0f);
            auto pk = pack<metal_fp8_e4m3_format>(half4(gScaled));
            dLogitsFP8[base4 + v4] = as_type<uint>(pk.as_storage_type());
        }
    }

    // Online 2-pass CE + KL Distillation loss + direct FP8 E4M3 dLogits write (saves 262 MB DRAM read per microbatch!)
    kernel void distill_grad_fp8_e4m3(
        device const half4* student4 [[buffer(0)]],
        device const half4* teacher4 [[buffer(1)]],
        device const uint* targets [[buffer(2)]],
        device float* losses [[buffer(3)]],
        device uint* dLogitsFP8 [[buffer(4)]],
        device float* scalePool [[buffer(5)]],
        constant DistillFP8P& p [[buffer(6)]],
        uint t [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (t >= p.T) return;
        float bound = (1.0f - p.alpha) + p.alpha * p.temp;
        if (t == 0 && tid == 0) scalePool[p.scaleSlot] = bound / (240.0f * float(p.T));
        float invBound240 = 240.0f / max(bound, 1e-6f);
        threadgroup float sMaxS[8], sMaxST[8], sMaxTT[8], sSumS[8], sSumST[8], sSumTT[8], sKL[8];
        uint v4Count = p.V >> 2;
        uint base4 = t * v4Count;
        uint sg = tid >> 5;
        float invTemp = 1.0f / p.temp;

        // Pass 1: single-scan online (max, sum) reduction for S, S/T, and Teacher/T!
        float mS = -1e30f, dS = 0.0f;
        float mST = -1e30f, dST = 0.0f;
        float mTT = -1e30f, dTT = 0.0f;
        for (uint v4 = tid; v4 < v4Count; v4 += 256) {
            float4 s = float4(student4[base4 + v4]);
            float4 tl = float4(teacher4[base4 + v4]);
            float4 st = s * invTemp;
            float4 tt = tl * invTemp;

            float xmS = max(max(s.x, s.y), max(s.z, s.w));
            float nMS = max(mS, xmS);
            float4 eS = exp(s - nMS);
            dS = dS * exp(mS - nMS) + ((eS.x + eS.y) + (eS.z + eS.w));
            mS = nMS;

            float xmST = max(max(st.x, st.y), max(st.z, st.w));
            float nMST = max(mST, xmST);
            float4 eST = exp(st - nMST);
            dST = dST * exp(mST - nMST) + ((eST.x + eST.y) + (eST.z + eST.w));
            mST = nMST;

            float xmTT = max(max(tt.x, tt.y), max(tt.z, tt.w));
            float nMTT = max(mTT, xmTT);
            float4 eTT = exp(tt - nMTT);
            dTT = dTT * exp(mTT - nMTT) + ((eTT.x + eTT.y) + (eTT.z + eTT.w));
            mTT = nMTT;
        }
        float sgMS = simd_max(mS), sgDS = simd_sum(dS * exp(mS - sgMS));
        float sgMST = simd_max(mST), sgDST = simd_sum(dST * exp(mST - sgMST));
        float sgMTT = simd_max(mTT), sgDTT = simd_sum(dTT * exp(mTT - sgMTT));
        if ((tid & 31) == 0) {
            sMaxS[sg] = sgMS; sSumS[sg] = sgDS;
            sMaxST[sg] = sgMST; sSumST[sg] = sgDST;
            sMaxTT[sg] = sgMTT; sSumTT[sg] = sgDTT;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lMS = (tid < 8) ? sMaxS[tid] : -1e30f, lDS = (tid < 8) ? sSumS[tid] : 0.0f;
        float lMST = (tid < 8) ? sMaxST[tid] : -1e30f, lDST = (tid < 8) ? sSumST[tid] : 0.0f;
        float lMTT = (tid < 8) ? sMaxTT[tid] : -1e30f, lDTT = (tid < 8) ? sSumTT[tid] : 0.0f;
        float maxS = simd_max(lMS), totDS = simd_sum(lDS * exp(lMS - maxS));
        float maxST = simd_max(lMST), totDST = simd_sum(lDST * exp(lMST - maxST));
        float maxTT = simd_max(lMTT), totDTT = simd_sum(lDTT * exp(lMTT - maxTT));
        if (tid == 0) {
            sMaxS[0] = maxS; sSumS[0] = 1.0f / totDS;
            sMaxST[0] = maxST; sSumST[0] = 1.0f / totDST;
            sMaxTT[0] = maxTT; sSumTT[0] = 1.0f / totDTT;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxS = sMaxS[0]; maxST = sMaxST[0]; maxTT = sMaxTT[0];
        float invSumS = sSumS[0], invSumST = sSumST[0], invSumTT = sSumTT[0];

        // Pass 2: compute KL + direct hardware pack to FP8 E4M3!
        uint tgt = targets[t];
        float lKL = 0.0f;
        for (uint v4 = tid; v4 < v4Count; v4 += 256) {
            uint v0 = v4 << 2;
            float4 s = float4(student4[base4 + v4]);
            float4 tl = float4(teacher4[base4 + v4]);
            float4 pS = exp(s - maxS) * invSumS;
            float4 qS = max(exp(s * invTemp - maxST) * invSumST, float4(1e-12f));
            float4 qT = max(exp(tl * invTemp - maxTT) * invSumTT, float4(1e-12f));
            float4 kl = qT * (log(qT) - log(qS));
            lKL += (kl.x + kl.y) + (kl.z + kl.w);
            float4 mask = float4(v0 == tgt ? 1.0f : 0.0f, (v0+1) == tgt ? 1.0f : 0.0f, (v0+2) == tgt ? 1.0f : 0.0f, (v0+3) == tgt ? 1.0f : 0.0f);
            float4 g = (1.0f - p.alpha) * (pS - mask) + p.alpha * (qS - qT) * p.temp;
            float4 gScaled = clamp(g * invBound240, -240.0f, 240.0f);
            auto pk = pack<metal_fp8_e4m3_format>(half4(gScaled));
            dLogitsFP8[base4 + v4] = as_type<uint>(pk.as_storage_type());
        }
        lKL = simd_sum(lKL);
        if ((tid & 31) == 0) sKL[sg] = lKL;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalKL = simd_sum((tid < 8) ? sKL[tid] : 0.0f);
        if (tid == 0) {
            device const half* logRow = (device const half*)(student4 + base4);
            float pTgt = max(exp(float(logRow[tgt]) - maxS) * invSumS, 1e-12f);
            float ce = -log(pTgt);
            losses[t] = (1.0f - p.alpha) * ce + p.alpha * totalKL * p.temp * p.temp;
        }
    }

    template<int BM, int BN, bool TL, bool TR>
    inline void run_fp8_f16_tile(
        device uchar* A_ptr, device uchar* B_ptr, device half* C_ptr,
        device const float* sA_pool, device const float* sB_pool,
        constant GemmP& p, uint2 tgid
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int mBase = int(tgid.y) * BM, nBase = int(tgid.x) * BN;
        auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(TL ? M : K, TL ? K : M));
        auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(TR ? K : N, TR ? N : K));
        auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), TL, TR, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = A.slice(TL ? mBase : 0, TL ? 0 : mBase);
        auto mB = B.slice(TR ? 0 : nBase, TR ? nBase : 0);
        auto mC = C.slice(nBase, mBase);
        auto cT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
        op.run(mA, mB, cT);
        auto outT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, half>();
        float s = sA_pool[p.sASlot] * sB_pool[p.sBSlot];
        if (p.accFlag != 0) {
            outT.load(mC);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) outT[i] = half(float(outT[i]) + cT[i] * s);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) outT[i] = half(cT[i] * s);
            }
        }
        outT.store(mC);
    }

    // Fused C = Res + (A @ B^T) * s (deletes 24 pAdd2 kernels + 144 MB DRAM R/W in Wo_Fwd and W2_Fwd!)
    template<int BM, int BN>
    inline void run_fp8_nt_res_f16_tile(
        device uchar* A_ptr, device uchar* B_ptr, device half* Res_ptr, device half* C_ptr,
        device const float* sA_pool, device const float* sB_pool,
        constant GemmP& p, uint2 tgid
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int mBase = int(tgid.y) * BM, nBase = int(tgid.x) * BN;
        auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
        auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
        auto R = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Res_ptr, dextents<int32_t, 2>(N, M));
        auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = A.slice(0, mBase);
        auto mB = B.slice(0, nBase);
        auto mR = R.slice(nBase, mBase);
        auto mC = C.slice(nBase, mBase);
        auto cT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
        op.run(mA, mB, cT);
        auto outT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, half>();
        outT.load(mR);
        float s = sA_pool[p.sASlot] * sB_pool[p.sBSlot];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) outT[i] = half(float(outT[i]) + cT[i] * s);
        }
        outT.store(mC);
    }

    // FP32-accumulated BwdW TN GEMM storing BF16 weight grads (halves accFlag=1 R/W DRAM traffic & saves 829 MB on Qwen3-0.6B!)
    template<int BM, int BN>
    inline void run_fp8_tn_bf16_tile(
        device uchar* A_ptr, device uchar* B_ptr, device bfloat* C_ptr,
        device const float* sA_pool, device const float* sB_pool,
        constant GemmP& p, uint2 tgid
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int mBase = int(tgid.y) * BM, nBase = int(tgid.x) * BN;
        auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(M, K));
        auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(N, K));
        auto C = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));
        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), true, false, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = A.slice(mBase, 0);
        auto mB = B.slice(nBase, 0);
        auto mC = C.slice(nBase, mBase);
        auto cT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
        op.run(mA, mB, cT);
        auto outT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, bfloat>();
        float s = sA_pool[p.sASlot] * sB_pool[p.sBSlot];
        if (p.accFlag != 0) {
            outT.load(mC);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) outT[i] = bfloat(float(outT[i]) + cT[i] * s);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) outT[i] = bfloat(cT[i] * s);
            }
        }
        outT.store(mC);
    }

    kernel void fp8_gemm_nt_64x128(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device half* C [[buffer(2)]], device const float* sA [[buffer(3)]], device const float* sB [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_f16_tile<64, 128, false, true>(A, B, C, sA, sB, p, tgid);
    }
    kernel void fp8_gemm_nt_64x64(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device half* C [[buffer(2)]], device const float* sA [[buffer(3)]], device const float* sB [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_f16_tile<64, 64, false, true>(A, B, C, sA, sB, p, tgid);
    }
    kernel void fp8_gemm_nt_res_64x128(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device half* R [[buffer(2)]], device half* C [[buffer(3)]], device const float* sA [[buffer(4)]], device const float* sB [[buffer(5)]], constant GemmP& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_nt_res_f16_tile<64, 128>(A, B, R, C, sA, sB, p, tgid);
    }
    kernel void fp8_gemm_nt_res_64x64(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device half* R [[buffer(2)]], device half* C [[buffer(3)]], device const float* sA [[buffer(4)]], device const float* sB [[buffer(5)]], constant GemmP& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_nt_res_f16_tile<64, 64>(A, B, R, C, sA, sB, p, tgid);
    }
    kernel void fp8_gemm_nn_64x128(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device half* C [[buffer(2)]], device const float* sA [[buffer(3)]], device const float* sB [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_f16_tile<64, 128, false, false>(A, B, C, sA, sB, p, tgid);
    }
    kernel void fp8_gemm_nn_64x64(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device half* C [[buffer(2)]], device const float* sA [[buffer(3)]], device const float* sB [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_f16_tile<64, 64, false, false>(A, B, C, sA, sB, p, tgid);
    }
    kernel void fp8_gemm_tn_64x128(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device bfloat* C [[buffer(2)]], device const float* sA [[buffer(3)]], device const float* sB [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_tn_bf16_tile<64, 128>(A, B, C, sA, sB, p, tgid);
    }
    kernel void fp8_gemm_tn_64x64(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device bfloat* C [[buffer(2)]], device const float* sA [[buffer(3)]], device const float* sB [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
        run_fp8_tn_bf16_tile<64, 64>(A, B, C, sA, sB, p, tgid);
    }
    """
}
