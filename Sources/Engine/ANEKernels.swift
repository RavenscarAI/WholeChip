// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import Foundation
import Reference

/// Compiled, reusable Door 1 dynamic MIL kernels for a given `TransformerBlockShape`.
/// All weights are passed dynamically via fp16 IOSurfaces — zero recompilation across layers or steps.
///
/// Includes fused multi-projection dynamic kernels (`qkvForward`, `ffnGateUpForward`, `linearHD2SumBwd`,
/// `linearDD3SumBwd`) cutting per-layer ANE dispatches from 16 -> 9 (forward 8 -> 4, backward 8 -> 5)
/// while remaining 100% compatible with existing per-weight `LayerWeightSurfaces`.
public final class ANEBlockKernels {
    private static let minSurfaceBytes = 49_152

    private static let milHeader = """
        program(1.3)
        [buildInfo = dict<string, string>({
            {"coremlc-component-MIL", "3520.4.1"},
            {"coremlc-version", "3520.5.1"}
        })]
        {
        """

    public let shape: TransformerBlockShape
    public let compileMs: Double

    // Shared dynamic linear kernels (fp16 I/O)
    private let linDDFwd: ANEModel       // [D, D] @ [D, S] -> [D, S]
    private let linDDBwd: ANEModel       // [D, D]^T @ [D, S] -> [D, S]
    private let linHDFwd: ANEModel       // [H, D] @ [D, S] -> [H, S]
    private let linHDBwd: ANEModel       // [H, D]^T @ [H, S] -> [D, S]
    private let linDHFwd: ANEModel       // [D, H] @ [H, S] -> [D, S]
    private let linDHBwd: ANEModel       // [D, H]^T @ [D, S] -> [H, S]

    // Fused multi-projection dynamic kernels (cutting per-layer ANE dispatches from 16 -> 9!)
    private let qkvFwd: ANEModel         // (Wq, Wk, Wv, x) -> (K, Q, V)
    private let ffnGateUpFwd: ANEModel   // (W1, W3, x) -> (gate, h1, h3, silu)
    private let hd2SumBwd: ANEModel      // (dH1, dH3, W1, W3) -> W1^T@dH1 + W3^T@dH3
    private let dd3SumBwd: ANEModel      // (dQ, dK, dV, Wq, Wk, Wv) -> Wq^T@dQ + Wk^T@dK + Wv^T@dV

    // Multi-head causal attention kernels (fp16 I/O)
    private let attnFwd: ANEModel
    private let attnBwd: ANEModel

    // Reusable IOSurface scratch buffers (uniform max size per multi-input/output kernel)
    private let ddInA: IOSurfaceBuffer
    private let ddInB: IOSurfaceBuffer
    private let ddInC: IOSurfaceBuffer
    private let ddInD: IOSurfaceBuffer
    private let ddInE: IOSurfaceBuffer
    private let ddInF: IOSurfaceBuffer
    private let ddOut: IOSurfaceBuffer
    private let qkvOutK: IOSurfaceBuffer
    private let qkvOutQ: IOSurfaceBuffer
    private let qkvOutV: IOSurfaceBuffer

    private let hdInA: IOSurfaceBuffer
    private let hdInB: IOSurfaceBuffer
    private let hdInC: IOSurfaceBuffer
    private let hdInD: IOSurfaceBuffer
    private let hdFwdOut: IOSurfaceBuffer
    private let hdBwdOut: IOSurfaceBuffer

    private let dhInA: IOSurfaceBuffer
    private let dhInB: IOSurfaceBuffer
    private let dhFwdOut: IOSurfaceBuffer
    private let dhBwdOut: IOSurfaceBuffer

    // FFN fused outputs sized to `dhSurfaceByteCount` so `ffnOutGate` feeds directly into `linDHFwd` with zero copy!
    private let ffnOutGate: IOSurfaceBuffer
    private let ffnOutH1: IOSurfaceBuffer
    private let ffnOutH3: IOSurfaceBuffer
    private let ffnOutSilu: IOSurfaceBuffer

    private let attnInK: IOSurfaceBuffer
    private let attnInMask: IOSurfaceBuffer
    private let attnInQ: IOSurfaceBuffer
    private let attnInV: IOSurfaceBuffer
    private let attnOutO: IOSurfaceBuffer
    private let attnOutP: IOSurfaceBuffer

    private let bwdInDO: IOSurfaceBuffer
    private let bwdInK: IOSurfaceBuffer
    private let bwdInP: IOSurfaceBuffer
    private let bwdInQ: IOSurfaceBuffer
    private let bwdInV: IOSurfaceBuffer
    private let bwdOutDK: IOSurfaceBuffer
    private let bwdOutDQ: IOSurfaceBuffer
    private let bwdOutDV: IOSurfaceBuffer

    public init(shape: TransformerBlockShape) throws {
        self.shape = shape
        let d = shape.dim, h = shape.hidden, s = shape.seq
        let heads = shape.heads, hd = shape.headDim
        let t0 = DispatchTime.now().uptimeNanoseconds

        linDDFwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: d, seq: s, transposeW: false))
        linDDBwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: d, seq: s, transposeW: true))
        linHDFwd = try ANEModel(milText: Self.linearMIL(outDim: h, inDim: d, seq: s, transposeW: false))
        linHDBwd = try ANEModel(milText: Self.linearMIL(outDim: h, inDim: d, seq: s, transposeW: true))
        linDHFwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: h, seq: s, transposeW: false))
        linDHBwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: h, seq: s, transposeW: true))
        qkvFwd = try ANEModel(milText: Self.qkvForwardMIL(dim: d, seq: s))
        ffnGateUpFwd = try ANEModel(milText: Self.ffnGateUpMIL(hidden: h, dim: d, seq: s))
        hd2SumBwd = try ANEModel(milText: Self.linear2SumBwdMIL(outDim: h, inDim: d, seq: s))
        dd3SumBwd = try ANEModel(milText: Self.linear3SumBwdMIL(dim: d, seq: s))
        attnFwd = try ANEModel(milText: Self.attentionForwardMIL(heads: heads, hd: hd, seq: s))
        attnBwd = try ANEModel(milText: Self.attentionBackwardMIL(heads: heads, hd: hd, seq: s))

        for m in [
            linDDFwd, linDDBwd, linHDFwd, linHDBwd, linDHFwd, linDHBwd,
            qkvFwd, ffnGateUpFwd, hd2SumBwd, dd3SumBwd, attnFwd, attnBwd,
        ] {
            try m.load()
        }
        compileMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

        // Allocate uniform-size fp16 surfaces for multi-input/output kernels (>= 49 KB)
        let ddInBytes = max(d * d * 2, d * s * 2, Self.minSurfaceBytes)
        ddInA = try IOSurfaceBuffer(byteCount: ddInBytes)
        ddInB = try IOSurfaceBuffer(byteCount: ddInBytes)
        ddInC = try IOSurfaceBuffer(byteCount: ddInBytes)
        ddInD = try IOSurfaceBuffer(byteCount: ddInBytes)
        ddInE = try IOSurfaceBuffer(byteCount: ddInBytes)
        ddInF = try IOSurfaceBuffer(byteCount: ddInBytes)
        let ddOutBytes = max(d * s * 2, Self.minSurfaceBytes)
        ddOut = try IOSurfaceBuffer(byteCount: ddOutBytes)

        let qkvBytes = heads * hd * s * 2
        let maskBytes = s * s * 2
        let probBytes = heads * s * s * 2
        let attnFwdInMax = max(qkvBytes, maskBytes, Self.minSurfaceBytes)
        let attnFwdOutMax = max(qkvBytes, probBytes, Self.minSurfaceBytes)
        // Size QKV outputs to `attnFwdInMax` so they can feed directly into `attnFwd` with zero copy!
        qkvOutK = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        qkvOutQ = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        qkvOutV = try IOSurfaceBuffer(byteCount: attnFwdInMax)

        let hdInBytes = max(h * d * 2, max(d * s * 2, h * s * 2), Self.minSurfaceBytes)
        hdInA = try IOSurfaceBuffer(byteCount: hdInBytes)
        hdInB = try IOSurfaceBuffer(byteCount: hdInBytes)
        hdInC = try IOSurfaceBuffer(byteCount: hdInBytes)
        hdInD = try IOSurfaceBuffer(byteCount: hdInBytes)
        hdFwdOut = try IOSurfaceBuffer(byteCount: max(h * s * 2, Self.minSurfaceBytes))
        hdBwdOut = try IOSurfaceBuffer(byteCount: max(d * s * 2, Self.minSurfaceBytes))

        let dhInBytes = max(d * h * 2, max(h * s * 2, d * s * 2), Self.minSurfaceBytes)
        dhInA = try IOSurfaceBuffer(byteCount: dhInBytes)
        dhInB = try IOSurfaceBuffer(byteCount: dhInBytes)
        dhFwdOut = try IOSurfaceBuffer(byteCount: max(d * s * 2, Self.minSurfaceBytes))
        dhBwdOut = try IOSurfaceBuffer(byteCount: max(h * s * 2, Self.minSurfaceBytes))

        ffnOutGate = try IOSurfaceBuffer(byteCount: dhInBytes)
        ffnOutH1 = try IOSurfaceBuffer(byteCount: dhInBytes)
        ffnOutH3 = try IOSurfaceBuffer(byteCount: dhInBytes)
        ffnOutSilu = try IOSurfaceBuffer(byteCount: dhInBytes)

        attnInK = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnInMask = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnInQ = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnInV = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnOutO = try IOSurfaceBuffer(byteCount: attnFwdOutMax)
        attnOutP = try IOSurfaceBuffer(byteCount: attnFwdOutMax)

        // Pre-populate causal mask once (0 for j <= i, -1e4 for j > i)
        var mask = [Float](repeating: 0, count: s * s)
        for i in 0..<s {
            for j in (i + 1)..<s {
                mask[i * s + j] = -1e4
            }
        }
        try attnInMask.writeFloat16(from: mask)

        let attnBwdInMax = max(qkvBytes, probBytes, Self.minSurfaceBytes)
        let attnBwdOutMax = max(qkvBytes, Self.minSurfaceBytes)
        bwdInDO = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInK = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInP = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInQ = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInV = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdOutDK = try IOSurfaceBuffer(byteCount: attnBwdOutMax)
        bwdOutDQ = try IOSurfaceBuffer(byteCount: attnBwdOutMax)
        bwdOutDV = try IOSurfaceBuffer(byteCount: attnBwdOutMax)
    }

    // MARK: - Fused multi-projection dynamic dispatches

    /// Fused Q, K, V projection in ONE ANE dispatch using persistent weight surfaces (3 dispatches -> 1!).
    public func qkvForward(
        wqSurface: IOSurfaceBuffer, wkSurface: IOSurfaceBuffer, wvSurface: IOSurfaceBuffer,
        input: [Float]
    ) throws -> (q: [Float], k: [Float], v: [Float]) {
        try ddInD.writeFloat16(from: input)
        // Alphabetical inputs: a_wq, b_wk, c_wv, d_x; outputs: o_k, o_q, o_v
        try qkvFwd.evaluate(inputs: [wqSurface, wkSurface, wvSurface, ddInD], outputs: [qkvOutK, qkvOutQ, qkvOutV])
        let n = shape.dim * shape.seq
        let q = try qkvOutQ.readFloat16AsFloat32(count: n)
        let k = try qkvOutK.readFloat16AsFloat32(count: n)
        let v = try qkvOutV.readFloat16AsFloat32(count: n)
        return (q, k, v)
    }

    /// Fused QKV + Multi-head Attention for inference: feeds Q/K/V IOSurfaces directly into `attnFwd`
    /// with ZERO CPU FP16<->FP32 round-trip for Q, K, V, or probs!
    public func qkvAndAttentionInference(
        wqSurface: IOSurfaceBuffer, wkSurface: IOSurfaceBuffer, wvSurface: IOSurfaceBuffer,
        input: [Float]
    ) throws -> [Float] {
        try ddInD.writeFloat16(from: input)
        try qkvFwd.evaluate(inputs: [wqSurface, wkSurface, wvSurface, ddInD], outputs: [qkvOutK, qkvOutQ, qkvOutV])
        try attnFwd.evaluate(inputs: [qkvOutK, attnInMask, qkvOutQ, qkvOutV], outputs: [attnOutO, attnOutP])
        return try attnOutO.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    /// Fused Q, K, V projection + Attention forward for training: runs QKV in 1 dispatch, passes Q/K/V
    /// directly via IOSurfaces into `attnFwd` (zero CPU upload of Q/K/V!), and reads back cache tensors.
    public func qkvAndAttentionForward(
        wqSurface: IOSurfaceBuffer, wkSurface: IOSurfaceBuffer, wvSurface: IOSurfaceBuffer,
        input: [Float]
    ) throws -> (q: [Float], k: [Float], v: [Float], attnOut: [Float], probs: [Float]) {
        try ddInD.writeFloat16(from: input)
        try qkvFwd.evaluate(inputs: [wqSurface, wkSurface, wvSurface, ddInD], outputs: [qkvOutK, qkvOutQ, qkvOutV])
        try attnFwd.evaluate(inputs: [qkvOutK, attnInMask, qkvOutQ, qkvOutV], outputs: [attnOutO, attnOutP])
        let n = shape.dim * shape.seq
        let q = try qkvOutQ.readFloat16AsFloat32(count: n)
        let k = try qkvOutK.readFloat16AsFloat32(count: n)
        let v = try qkvOutV.readFloat16AsFloat32(count: n)
        let attnOut = try attnOutO.readFloat16AsFloat32(count: n)
        let probs = try attnOutP.readFloat16AsFloat32(count: shape.heads * shape.seq * shape.seq)
        return (q, k, v, attnOut, probs)
    }

    /// Fused QKV + Attention forward from raw FP32 weight arrays (for `ANETransformerBlock`).
    public func qkvAndAttentionForward(
        wq: [Float], wk: [Float], wv: [Float], input: [Float]
    ) throws -> (q: [Float], k: [Float], v: [Float], attnOut: [Float], probs: [Float]) {
        try ddInA.writeFloat16(from: wq)
        try ddInB.writeFloat16(from: wk)
        try ddInC.writeFloat16(from: wv)
        return try qkvAndAttentionForward(wqSurface: ddInA, wkSurface: ddInB, wvSurface: ddInC, input: input)
    }

    /// Fused FFN SwiGLU (`h1 = W1@x`, `h3 = W3@x`, `silu = silu(h1)`, `gate = silu * h3`) + `W2 @ gate`
    /// with ZERO CPU SwiGLU and ZERO CPU upload of `gate`!
    public func ffnForward(
        w1Surface: IOSurfaceBuffer, w3Surface: IOSurfaceBuffer, w2Surface: IOSurfaceBuffer,
        input: [Float]
    ) throws -> (h1: [Float], h3: [Float], siluH1: [Float], gate: [Float], ffnOut: [Float]) {
        try hdInC.writeFloat16(from: input)
        // Alphabetical inputs: a_w1, b_w3, c_x; outputs: o_gate, o_h1, o_h3, o_silu
        try ffnGateUpFwd.evaluate(inputs: [w1Surface, w3Surface, hdInC], outputs: [ffnOutGate, ffnOutH1, ffnOutH3, ffnOutSilu])
        // Pass ffnOutGate directly into W2 without CPU round-trip!
        try linDHFwd.evaluate(inputs: [w2Surface, ffnOutGate], outputs: [dhFwdOut])
        let nHS = shape.hidden * shape.seq
        let h1 = try ffnOutH1.readFloat16AsFloat32(count: nHS)
        let h3 = try ffnOutH3.readFloat16AsFloat32(count: nHS)
        let siluH1 = try ffnOutSilu.readFloat16AsFloat32(count: nHS)
        let gate = try ffnOutGate.readFloat16AsFloat32(count: nHS)
        let ffnOut = try dhFwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        return (h1, h3, siluH1, gate, ffnOut)
    }

    /// Fused FFN forward from raw FP32 weights (for `ANETransformerBlock`).
    public func ffnForward(
        w1: [Float], w3: [Float], w2: [Float], input: [Float]
    ) throws -> (h1: [Float], h3: [Float], siluH1: [Float], gate: [Float], ffnOut: [Float]) {
        try hdInA.writeFloat16(from: w1)
        try hdInB.writeFloat16(from: w3)
        try dhInA.writeFloat16(from: w2)
        return try ffnForward(w1Surface: hdInA, w3Surface: hdInB, w2Surface: dhInA, input: input)
    }

    /// Fused inference-only FFN: runs `W1/W3/SwiGLU` -> `W2` entirely on ANE with ZERO CPU readback of `h1/h3/gate`!
    public func ffnInference(
        w1Surface: IOSurfaceBuffer, w3Surface: IOSurfaceBuffer, w2Surface: IOSurfaceBuffer,
        input: [Float]
    ) throws -> [Float] {
        try hdInC.writeFloat16(from: input)
        try ffnGateUpFwd.evaluate(inputs: [w1Surface, w3Surface, hdInC], outputs: [ffnOutGate, ffnOutH1, ffnOutH3, ffnOutSilu])
        try linDHFwd.evaluate(inputs: [w2Surface, ffnOutGate], outputs: [dhFwdOut])
        return try dhFwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    /// Fused FFN gate/up backward input grad: `W1^T @ dH1 + W3^T @ dH3` in ONE ANE dispatch!
    public func linearHD2SumBackward(
        w1Surface: IOSurfaceBuffer, w3Surface: IOSurfaceBuffer,
        dH1: [Float], dH3: [Float]
    ) throws -> [Float] {
        try hdInA.writeFloat16(from: dH1)
        try hdInB.writeFloat16(from: dH3)
        // Alphabetical inputs: a_dy1, b_dy3, c_w1, d_w3
        try hd2SumBwd.evaluate(inputs: [hdInA, hdInB, w1Surface, w3Surface], outputs: [hdBwdOut])
        return try hdBwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    public func linearHD2SumBackward(
        w1: [Float], w3: [Float], dH1: [Float], dH3: [Float]
    ) throws -> [Float] {
        try hdInC.writeFloat16(from: w1)
        try hdInD.writeFloat16(from: w3)
        return try linearHD2SumBackward(w1Surface: hdInC, w3Surface: hdInD, dH1: dH1, dH3: dH3)
    }

    /// Fused QKV backward input grad: `Wq^T @ dQ + Wk^T @ dK + Wv^T @ dV` in ONE ANE dispatch!
    public func linearDD3SumBackward(
        wqSurface: IOSurfaceBuffer, wkSurface: IOSurfaceBuffer, wvSurface: IOSurfaceBuffer,
        dQ: [Float], dK: [Float], dV: [Float]
    ) throws -> [Float] {
        try ddInA.writeFloat16(from: dQ)
        try ddInB.writeFloat16(from: dK)
        try ddInC.writeFloat16(from: dV)
        // Alphabetical inputs: a_dq, b_dk, c_dv, d_wq, e_wk, f_wv
        try dd3SumBwd.evaluate(inputs: [ddInA, ddInB, ddInC, wqSurface, wkSurface, wvSurface], outputs: [ddOut])
        return try ddOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    public func linearDD3SumBackward(
        wq: [Float], wk: [Float], wv: [Float], dQ: [Float], dK: [Float], dV: [Float]
    ) throws -> [Float] {
        try ddInD.writeFloat16(from: wq)
        try ddInE.writeFloat16(from: wk)
        try ddInF.writeFloat16(from: wv)
        return try linearDD3SumBackward(wqSurface: ddInD, wkSurface: ddInE, wvSurface: ddInF, dQ: dQ, dK: dK, dV: dV)
    }

    // MARK: - Single Linear dispatch (preserved for full API compatibility)

    public var ddSurfaceByteCount: Int { ddInA.byteCount }
    public var hdSurfaceByteCount: Int { hdInA.byteCount }
    public var dhSurfaceByteCount: Int { dhInA.byteCount }

    /// Evaluates `W @ X` or `W^T @ dY` using a caller-owned persistent fp16 weight IOSurface (zero weight upload).
    public func linearDD(weightSurface: IOSurfaceBuffer, input: [Float], transposeWeight: Bool) throws -> [Float] {
        try ddInB.writeFloat16(from: input)
        let model = transposeWeight ? linDDBwd : linDDFwd
        try model.evaluate(inputs: [weightSurface, ddInB], outputs: [ddOut])
        return try ddOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    public func linearHD(weightSurface: IOSurfaceBuffer, input: [Float], transposeWeight: Bool) throws -> [Float] {
        try hdInB.writeFloat16(from: input)
        if transposeWeight {
            try linHDBwd.evaluate(inputs: [weightSurface, hdInB], outputs: [hdBwdOut])
            return try hdBwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        } else {
            try linHDFwd.evaluate(inputs: [weightSurface, hdInB], outputs: [hdFwdOut])
            return try hdFwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        }
    }

    public func linearDH(weightSurface: IOSurfaceBuffer, input: [Float], transposeWeight: Bool) throws -> [Float] {
        try dhInB.writeFloat16(from: input)
        if transposeWeight {
            try linDHBwd.evaluate(inputs: [weightSurface, dhInB], outputs: [dhBwdOut])
            return try dhBwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        } else {
            try linDHFwd.evaluate(inputs: [weightSurface, dhInB], outputs: [dhFwdOut])
            return try dhFwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        }
    }

    public func linearDD(weight: [Float], input: [Float], transposeWeight: Bool) throws -> [Float] {
        try ddInA.writeFloat16(from: weight)
        try ddInB.writeFloat16(from: input)
        let model = transposeWeight ? linDDBwd : linDDFwd
        try model.evaluate(inputs: [ddInA, ddInB], outputs: [ddOut])
        return try ddOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    public func linearHD(weight: [Float], input: [Float], transposeWeight: Bool) throws -> [Float] {
        try hdInA.writeFloat16(from: weight)
        try hdInB.writeFloat16(from: input)
        if transposeWeight {
            try linHDBwd.evaluate(inputs: [hdInA, hdInB], outputs: [hdBwdOut])
            return try hdBwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        } else {
            try linHDFwd.evaluate(inputs: [hdInA, hdInB], outputs: [hdFwdOut])
            return try hdFwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        }
    }

    public func linearDH(weight: [Float], input: [Float], transposeWeight: Bool) throws -> [Float] {
        try dhInA.writeFloat16(from: weight)
        try dhInB.writeFloat16(from: input)
        if transposeWeight {
            try linDHBwd.evaluate(inputs: [dhInA, dhInB], outputs: [dhBwdOut])
            return try dhBwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        } else {
            try linDHFwd.evaluate(inputs: [dhInA, dhInB], outputs: [dhFwdOut])
            return try dhFwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        }
    }

    // MARK: - Attention dispatch

    public func attentionForward(q: [Float], k: [Float], v: [Float]) throws -> (out: [Float], probs: [Float]) {
        try attnInK.writeFloat16(from: k)
        try attnInQ.writeFloat16(from: q)
        try attnInV.writeFloat16(from: v)
        try attnFwd.evaluate(
            inputs: [attnInK, attnInMask, attnInQ, attnInV],
            outputs: [attnOutO, attnOutP]
        )
        let out = try attnOutO.readFloat16AsFloat32(count: shape.dim * shape.seq)
        let probs = try attnOutP.readFloat16AsFloat32(count: shape.heads * shape.seq * shape.seq)
        return (out, probs)
    }

    public func attentionBackward(
        dOut: [Float], q: [Float], k: [Float], v: [Float], probs: [Float]
    ) throws -> (dq: [Float], dk: [Float], dv: [Float]) {
        try bwdInDO.writeFloat16(from: dOut)
        try bwdInK.writeFloat16(from: k)
        try bwdInP.writeFloat16(from: probs)
        try bwdInQ.writeFloat16(from: q)
        try bwdInV.writeFloat16(from: v)
        try attnBwd.evaluate(
            inputs: [bwdInDO, bwdInK, bwdInP, bwdInQ, bwdInV],
            outputs: [bwdOutDK, bwdOutDQ, bwdOutDV]
        )
        let count = shape.dim * shape.seq
        let dk = try bwdOutDK.readFloat16AsFloat32(count: count)
        let dq = try bwdOutDQ.readFloat16AsFloat32(count: count)
        let dv = try bwdOutDV.readFloat16AsFloat32(count: count)
        return (dq, dk, dv)
    }

    // MARK: - MIL Program Generators (written from scratch)

    private static func linearMIL(outDim: Int, inDim: Int, seq: Int, transposeW: Bool) -> String {
        let bRows = transposeW ? outDim : inDim
        let yRows = transposeW ? inDim : outDim
        let tx = transposeW ? "true" : "false"
        return """
        \(milHeader)
            func main<ios18>(tensor<fp16, [1, 1, \(outDim), \(inDim)]> a, tensor<fp16, [1, 1, \(bRows), \(seq)]> b) {
                bool tx = const()[name = string("tx"), val = bool(\(tx))];
                bool ty = const()[name = string("ty"), val = bool(false)];
                tensor<fp16, [1, 1, \(yRows), \(seq)]> y = matmul(transpose_x = tx, transpose_y = ty, x = a, y = b)[name = string("y")];
            } -> (y);
        }
        """
    }

    /// Fused QKV forward: inputs (alphabetical) `a_wq, b_wk, c_wv, d_x`; outputs (alphabetical) `o_k, o_q, o_v`.
    private static func qkvForwardMIL(dim d: Int, seq s: Int) -> String {
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, 1, \(d), \(d)]> a_wq,
                tensor<fp16, [1, 1, \(d), \(d)]> b_wk,
                tensor<fp16, [1, 1, \(d), \(d)]> c_wv,
                tensor<fp16, [1, 1, \(d), \(s)]> d_x
            ) {
                bool f = const()[name = string("f"), val = bool(false)];
                tensor<fp16, [1, 1, \(d), \(s)]> o_q = matmul(transpose_x = f, transpose_y = f, x = a_wq, y = d_x)[name = string("o_q")];
                tensor<fp16, [1, 1, \(d), \(s)]> o_k = matmul(transpose_x = f, transpose_y = f, x = b_wk, y = d_x)[name = string("o_k")];
                tensor<fp16, [1, 1, \(d), \(s)]> o_v = matmul(transpose_x = f, transpose_y = f, x = c_wv, y = d_x)[name = string("o_v")];
            } -> (o_k, o_q, o_v);
        }
        """
    }

    /// Fused FFN gate/up + SwiGLU: inputs (alphabetical) `a_w1, b_w3, c_x`; outputs (alphabetical) `o_gate, o_h1, o_h3, o_silu`.
    private static func ffnGateUpMIL(hidden h: Int, dim d: Int, seq s: Int) -> String {
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, 1, \(h), \(d)]> a_w1,
                tensor<fp16, [1, 1, \(h), \(d)]> b_w3,
                tensor<fp16, [1, 1, \(d), \(s)]> c_x
            ) {
                bool f = const()[name = string("f"), val = bool(false)];
                tensor<fp16, [1, 1, \(h), \(s)]> o_h1 = matmul(transpose_x = f, transpose_y = f, x = a_w1, y = c_x)[name = string("o_h1")];
                tensor<fp16, [1, 1, \(h), \(s)]> o_h3 = matmul(transpose_x = f, transpose_y = f, x = b_w3, y = c_x)[name = string("o_h3")];
                tensor<fp16, [1, 1, \(h), \(s)]> sig = sigmoid(x = o_h1)[name = string("sig")];
                tensor<fp16, [1, 1, \(h), \(s)]> o_silu = mul(x = o_h1, y = sig)[name = string("o_silu")];
                tensor<fp16, [1, 1, \(h), \(s)]> o_gate = mul(x = o_silu, y = o_h3)[name = string("o_gate")];
            } -> (o_gate, o_h1, o_h3, o_silu);
        }
        """
    }

    /// Fused 2-way transposed matmul + sum: inputs (alphabetical) `a_dy1, b_dy3, c_w1, d_w3` -> `W1^T @ dy1 + W3^T @ dy3`.
    private static func linear2SumBwdMIL(outDim h: Int, inDim d: Int, seq s: Int) -> String {
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, 1, \(h), \(s)]> a_dy1,
                tensor<fp16, [1, 1, \(h), \(s)]> b_dy3,
                tensor<fp16, [1, 1, \(h), \(d)]> c_w1,
                tensor<fp16, [1, 1, \(h), \(d)]> d_w3
            ) {
                bool t = const()[name = string("t"), val = bool(true)];
                bool f = const()[name = string("f"), val = bool(false)];
                tensor<fp16, [1, 1, \(d), \(s)]> p1 = matmul(transpose_x = t, transpose_y = f, x = c_w1, y = a_dy1)[name = string("p1")];
                tensor<fp16, [1, 1, \(d), \(s)]> p3 = matmul(transpose_x = t, transpose_y = f, x = d_w3, y = b_dy3)[name = string("p3")];
                tensor<fp16, [1, 1, \(d), \(s)]> y = add(x = p1, y = p3)[name = string("y")];
            } -> (y);
        }
        """
    }

    /// Fused 3-way transposed matmul + sum: inputs (alphabetical) `a_dq, b_dk, c_dv, d_wq, e_wk, f_wv`.
    private static func linear3SumBwdMIL(dim d: Int, seq s: Int) -> String {
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, 1, \(d), \(s)]> a_dq,
                tensor<fp16, [1, 1, \(d), \(s)]> b_dk,
                tensor<fp16, [1, 1, \(d), \(s)]> c_dv,
                tensor<fp16, [1, 1, \(d), \(d)]> d_wq,
                tensor<fp16, [1, 1, \(d), \(d)]> e_wk,
                tensor<fp16, [1, 1, \(d), \(d)]> f_wv
            ) {
                bool t = const()[name = string("t"), val = bool(true)];
                bool f = const()[name = string("f"), val = bool(false)];
                tensor<fp16, [1, 1, \(d), \(s)]> pq = matmul(transpose_x = t, transpose_y = f, x = d_wq, y = a_dq)[name = string("pq")];
                tensor<fp16, [1, 1, \(d), \(s)]> pk = matmul(transpose_x = t, transpose_y = f, x = e_wk, y = b_dk)[name = string("pk")];
                tensor<fp16, [1, 1, \(d), \(s)]> pv = matmul(transpose_x = t, transpose_y = f, x = f_wv, y = c_dv)[name = string("pv")];
                tensor<fp16, [1, 1, \(d), \(s)]> pqk = add(x = pq, y = pk)[name = string("pqk")];
                tensor<fp16, [1, 1, \(d), \(s)]> y = add(x = pqk, y = pv)[name = string("y")];
            } -> (y);
        }
        """
    }

    private static func attentionForwardMIL(heads: Int, hd: Int, seq: Int) -> String {
        let scale = 1.0 / sqrt(Float(hd))
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> a_k,
                tensor<fp16, [1, 1, \(seq), \(seq)]> b_mask,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> c_q,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> d_v
            ) {
                tensor<int32, [4]> perm = const()[name = string("perm"), val = tensor<int32, [4]>([0, 1, 3, 2])];
                bool tx = const()[name = string("tx"), val = bool(false)];
                bool ty = const()[name = string("ty"), val = bool(false)];
                tensor<fp16, [1, \(heads), \(seq), \(hd)]> qt = transpose(perm = perm, x = c_q)[name = string("qt")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> raw = matmul(transpose_x = tx, transpose_y = ty, x = qt, y = a_k)[name = string("raw")];
                tensor<fp16, []> sc = const()[name = string("sc"), val = fp16(\(scale))];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> scaled = mul(x = raw, y = sc)[name = string("scaled")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> masked = add(x = scaled, y = b_mask)[name = string("masked")];
                tensor<int32, []> ax = const()[name = string("ax"), val = int32(-1)];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> p_probs = softmax(axis = ax, x = masked)[name = string("p_probs")];
                tensor<fp16, [1, \(heads), \(seq), \(hd)]> vt = transpose(perm = perm, x = d_v)[name = string("vt")];
                tensor<fp16, [1, \(heads), \(seq), \(hd)]> ot = matmul(transpose_x = tx, transpose_y = ty, x = p_probs, y = vt)[name = string("ot")];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> o_out = transpose(perm = perm, x = ot)[name = string("o_out")];
            } -> (o_out, p_probs);
        }
        """
    }

    private static func attentionBackwardMIL(heads: Int, hd: Int, seq: Int) -> String {
        let scale = 1.0 / sqrt(Float(hd))
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> a_do,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> b_k,
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> c_p,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> d_q,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> e_v
            ) {
                bool f = const()[name = string("f"), val = bool(false)];
                bool t = const()[name = string("t"), val = bool(true)];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> dv_out = matmul(transpose_x = f, transpose_y = f, x = a_do, y = c_p)[name = string("dv_out")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> dp = matmul(transpose_x = t, transpose_y = f, x = a_do, y = e_v)[name = string("dp")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> dp_p = mul(x = dp, y = c_p)[name = string("dp_p")];
                tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([-1])];
                bool kd = const()[name = string("kd"), val = bool(true)];
                tensor<fp16, [1, \(heads), \(seq), 1]> dot = reduce_sum(axes = ax, keep_dims = kd, x = dp_p)[name = string("dot")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> centered = sub(x = dp, y = dot)[name = string("centered")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> ds_raw = mul(x = c_p, y = centered)[name = string("ds_raw")];
                tensor<fp16, []> sc = const()[name = string("sc"), val = fp16(\(scale))];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> ds = mul(x = ds_raw, y = sc)[name = string("ds")];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> dq_out = matmul(transpose_x = f, transpose_y = t, x = b_k, y = ds)[name = string("dq_out")];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> dk_out = matmul(transpose_x = f, transpose_y = f, x = d_q, y = ds)[name = string("dk_out")];
            } -> (dk_out, dq_out, dv_out);
        }
        """
    }
}
