#!/usr/bin/env python3
# Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial
"""
WholeChip Fused Sushi STQ Trellis Metal Kernels (Metal 4.1 NAX V2 + Pure Metal 3.0 Non-NAX).

- Metal 3.0 (M1-M4): Multi-row register-direct `few_mr` (M=2..4) + Fused `simdgroup_half8x8`
  V2 (direct L1 A load, transposed half2 sW, exact MB=ceil(M/8), fused fwht128+svh epilogue,
  zero 265 MB temporary `dense()` allocation).
- Metal 4.1 NAX (M5/M6): Runtime-R `_IN` (zero dynamic-R shader recompiles), single live
  `cooperative_tensor` accumulator, 8-row epilogue fused fwht128+svh (zero rot_out).
- Model-level fusions: Fused Trellis MLP (gate + up + exact bfloat4 SwiGLU + down rot_in),
  Fused Gated Attention `o_proj`, and Pre-baked CenteredRMSNorm.
"""

from typing import Dict, List, Optional, Tuple
import mlx.core as mx
import mlx.nn as nn

_STQ_M3_CACHE = {}
_STQ_M3_V2_CACHE = {}
_STQ_FEW_V2_CACHE = {}
_STQ_FEW_MR_CACHE = {}
_STQ_NAX_ROTOUT_CACHE = {}
_STQ_NAX_ROTOUT_TM2_CACHE = {}
_STQ_NAX_1OP_CACHE = {}
_STQ_NAX_GU_CACHE = {}
_STQ_NAX_GU_TM2_CACHE = {}
_STQ_NAX_QKVG_CACHE = {}
_STQ_NAX_QKVG_TM2_CACHE = {}
_STQ_FEW_QKVG_CACHE = {}
_STQ_M3_QKVG_CACHE = {}
_STQ_M3_GU_CACHE = {}
_STQ_FEW_GU_CACHE = {}
_STQ_AUX_CACHE = {}
_R_BUF_CACHE = {}
_ROPE_INV_FREQ_CACHE = {}
_POS_IDS_CACHE = None
_FLOAT2_BUF_CACHE = {}


def _get_r_buf(r: int) -> mx.array:
    buf = _R_BUF_CACHE.get(r)
    if buf is None:
        buf = mx.array([r], dtype=mx.uint32)
        mx.eval(buf)
        _R_BUF_CACHE[r] = buf
    return buf


def _get_float2_buf(a: float, b: float) -> mx.array:
    key = (a, b)
    buf = _FLOAT2_BUF_CACHE.get(key)
    if buf is None:
        buf = mx.array([a, b], dtype=mx.float32)
        mx.eval(buf)
        _FLOAT2_BUF_CACHE[key] = buf
    return buf


def _get_rope_inv_freq(base: float, head_dim: int = 128) -> mx.array:
    key = (float(base), int(head_dim))
    arr = _ROPE_INV_FREQ_CACHE.get(key)
    if arr is None:
        half = head_dim // 2
        arr = mx.array([float(base) ** (-2.0 * i / float(head_dim)) for i in range(half)], dtype=mx.float32)
        mx.eval(arr)
        _ROPE_INV_FREQ_CACHE[key] = arr
    return arr


def _get_seq_pos_ids(length: int) -> mx.array:
    global _POS_IDS_CACHE
    if length <= 512:
        if _POS_IDS_CACHE is None:
            _POS_IDS_CACHE = mx.arange(512, dtype=mx.uint32)
            mx.eval(_POS_IDS_CACHE)
        return _POS_IDS_CACHE
    return mx.arange(length, dtype=mx.uint32)


_STQ_DEC_FAST = """
template <uint N> inline void stq_dec_fast(uint f, StqPos q, thread half2* v) {
    constexpr uint MULT = MULT_, M0 = M0_, M1 = M1_;
    if constexpr ((N & 7u) == 0u) {
        constexpr uint S0 = (6u * N) >> 4, S1 = (4u * N) >> 4, S2 = (2u * N) >> 4;
        const uint p0 = ((f >> S0) & 0xffffu) * MULT;
        const uint p1 = ((f >> S1) & 0xffffu) * MULT;
        const uint p2 = ((f >> S2) & 0xffffu) * MULT;
        const uint p3 = ( f        & 0xffffu) * MULT;
        const half2 a0 = as_type<half2>(p0 & M0), b0 = as_type<half2>(rotate(p0, uint(ROT_)) & M1); v[0] = half2(a0.x + a0.y, b0.x + b0.y);
        const half2 a1 = as_type<half2>(p1 & M0), b1 = as_type<half2>(rotate(p1, uint(ROT_)) & M1); v[1] = half2(a1.x + a1.y, b1.x + b1.y);
        const half2 a2 = as_type<half2>(p2 & M0), b2 = as_type<half2>(rotate(p2, uint(ROT_)) & M1); v[2] = half2(a2.x + a2.y, b2.x + b2.y);
        const half2 a3 = as_type<half2>(p3 & M0), b3 = as_type<half2>(rotate(p3, uint(ROT_)) & M1); v[3] = half2(a3.x + a3.y, b3.x + b3.y);
    } else {
        stq_dec<N>(f, q, v);
    }
}
"""


def _stq_header(gdict: dict, n: int, extra: str = "") -> str:
    m_c, rot_c, a_c, b_c = gdict["ROWS"][n]
    head = (
        gdict["_HEAD"] + _STQ_DEC_FAST
    )
    return (
        extra
        + gdict["_FWHT"]
        + head
        .replace("MULT_", f"{m_c}u")
        .replace("M0_", f"{a_c}u")
        .replace("M1_", f"{b_c}u")
        .replace("ROT_", str(rot_c))
    )


def _get_aux_kernel(gdict: dict, key: str):
    if key in _STQ_AUX_CACHE:
        return _STQ_AUX_CACHE[key]
    fwht = gdict["_FWHT"]
    if key == "rot_in_pad":
        k = mx.fast.metal_kernel(
            name="wc_stq_rot_in_pad",
            input_names=["x", "d", "r_buf"],
            output_names=["out"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 v = 0;
            if (r < R) {
                const device TI* xr = x + r * XW;
                const float4 s = *(const device float4*)(d + b);
                if (b + 3 < XW) {
                    vec<TI, 4> tmp = *(const device vec<TI, 4>*)(xr + b);
                    v = float4(tmp.x, tmp.y, tmp.z, tmp.w) * s;
                } else {
                    for (uint j = 0; j < 4; j++) if (b + j < XW) v[j] = float(xr[b + j]) * s[j];
                }
                fwht128(v, l);
            }
            *(device vec<TO, 4>*)(out + r * OW + b) = vec<TO, 4>(TO(v.x), TO(v.y), TO(v.z), TO(v.w));
            """,
        )
    elif key == "m3_in_pair":
        k = mx.fast.metal_kernel(
            name="wc_stq_m3_in_pair",
            input_names=["x", "dg", "du", "r_buf"],
            output_names=["og", "ou"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 vg = 0, vu = 0;
            if (r < R) {
                vec<TI, 4> tmp = *(const device vec<TI, 4>*)(x + r * XW + b);
                float4 xv = float4(tmp.x, tmp.y, tmp.z, tmp.w);
                vg = xv * (*(const device float4*)(dg + b)); fwht128(vg, l);
                vu = xv * (*(const device float4*)(du + b)); fwht128(vu, l);
            }
            *(device half4*)(og + r * OW + b) = half4(half(vg.x), half(vg.y), half(vg.z), half(vg.w));
            *(device half4*)(ou + r * OW + b) = half4(half(vu.x), half(vu.y), half(vu.z), half(vu.w));
            """,
        )
    elif key == "m3_in_gated":
        k = mx.fast.metal_kernel(
            name="wc_stq_m3_in_gated",
            input_names=["x", "gate", "d", "r_buf"],
            output_names=["out"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 v = 0;
            if (r < R) {
                vec<TI, 4> xt = *(const device vec<TI, 4>*)(x + r * XW + b);
                vec<TI, 4> gt = *(const device vec<TI, 4>*)(gate + r * XW + b);
                float4 xv = float4(xt.x, xt.y, xt.z, xt.w);
                float4 gv = float4(gt.x, gt.y, gt.z, gt.w);
                float4 sig = 1.0f / (1.0f + exp(-gv));
                v = float4(bfloat4(xv * sig)) * (*(const device float4*)(d + b));
                fwht128(v, l);
            }
            *(device vec<TO, 4>*)(out + r * OW + b) = vec<TO, 4>(TO(v.x), TO(v.y), TO(v.z), TO(v.w));
            """,
        )
    elif key == "few_in_pair":
        k = mx.fast.metal_kernel(
            name="wc_stq_few_in_pair",
            input_names=["x", "dg", "du"],
            output_names=["og", "ou"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            vec<TI, 4> tmp = *(const device vec<TI, 4>*)(x + r * XW + b);
            float4 xv = float4(tmp.x, tmp.y, tmp.z, tmp.w);
            float4 vg = xv * (*(const device float4*)(dg + b)); fwht128(vg, l);
            float4 vu = xv * (*(const device float4*)(du + b)); fwht128(vu, l);
            *(device float4*)(og + r * OW + b) = vg;
            *(device float4*)(ou + r * OW + b) = vu;
            """,
        )
    elif key == "nax_in_v2":
        k = mx.fast.metal_kernel(
            name="wc_stq_nax_in_v2",
            input_names=["x", "d", "r_buf"],
            output_names=["out"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 v = 0;
            if (r < R) {
                const device TI* xr = x + r * XW;
                const float4 s = *(const device float4*)(d + b);
                if (b + 3 < XW) {
                    vec<TI, 4> tmp = *(const device vec<TI, 4>*)(xr + b);
                    v = float4(tmp.x, tmp.y, tmp.z, tmp.w) * s;
                } else {
                    for (uint j = 0; j < 4; j++) if (b + j < XW) v[j] = float(xr[b + j]) * s[j];
                }
                fwht128(v, l);
            }
            const uint tile = b / 16, q = b % 16, fm = r % 8, hi = (r % 16) / 8, base = (r / 16 * IT + tile) * 256;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; h++) {
                const uint p = q + 2 * h, g = (p % 8) / 2;
                const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                device half* y = out + base + L * 8 + hi * 4 + (p / 8) * 2;
                *(device half2*)y = half2(half(v[2 * h]), half(v[2 * h + 1]));
            }
            """,
        )
    elif key == "nax_in_pair":
        k = mx.fast.metal_kernel(
            name="wc_stq_nax_in_pair",
            input_names=["x", "dg", "du", "r_buf"],
            output_names=["og", "ou"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 vg = 0, vu = 0;
            if (r < R) {
                vec<TI, 4> tmp = *(const device vec<TI, 4>*)(x + r * XW + b);
                float4 xv = float4(tmp.x, tmp.y, tmp.z, tmp.w);
                vg = xv * (*(const device float4*)(dg + b)); fwht128(vg, l);
                vu = xv * (*(const device float4*)(du + b)); fwht128(vu, l);
            }
            const uint tile = b / 16, q = b % 16, fm = r % 8, hi = (r % 16) / 8, base = (r / 16 * IT + tile) * 256;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; h++) {
                const uint p = q + 2 * h, g = (p % 8) / 2;
                const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                *(device half2*)(og + off) = half2(half(vg[2 * h]), half(vg[2 * h + 1]));
                *(device half2*)(ou + off) = half2(half(vu[2 * h]), half(vu[2 * h + 1]));
            }
            """,
        )
    elif key == "nax_in_gated":
        k = mx.fast.metal_kernel(
            name="wc_stq_nax_in_gated",
            input_names=["x", "gate", "d", "r_buf"],
            output_names=["out"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 v = 0;
            if (r < R) {
                vec<TI, 4> xt = *(const device vec<TI, 4>*)(x + r * XW + b);
                vec<TI, 4> gt = *(const device vec<TI, 4>*)(gate + r * XW + b);
                float4 xv = float4(xt.x, xt.y, xt.z, xt.w);
                float4 gv = float4(gt.x, gt.y, gt.z, gt.w);
                float4 sig = 1.0f / (1.0f + exp(-gv));
                v = float4(bfloat4(xv * sig)) * (*(const device float4*)(d + b));
                fwht128(v, l);
            }
            const uint tile = b / 16, q = b % 16, fm = r % 8, hi = (r % 16) / 8, base = (r / 16 * IT + tile) * 256;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; h++) {
                const uint p = q + 2 * h, g = (p % 8) / 2;
                const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                device half* y = out + base + L * 8 + hi * 4 + (p / 8) * 2;
                *(device half2*)y = half2(half(v[2 * h]), half(v[2 * h + 1]));
            }
            """,
        )
    elif key == "few_in4":
        k = mx.fast.metal_kernel(
            name="wc_stq_few_in4",
            input_names=["x", "sq", "sk", "sv", "sg"],
            output_names=["xq", "xk", "xv", "xg"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            vec<TI, 4> tmp = *(const device vec<TI, 4>*)(x + r * XW + b);
            float4 x0 = float4(tmp.x, tmp.y, tmp.z, tmp.w);
            float4 vq = x0 * (*(const device float4*)(sq + b)); fwht128(vq, l); *(device float4*)(xq + r * OW + b) = vq;
            float4 vk = x0 * (*(const device float4*)(sk + b)); fwht128(vk, l); *(device float4*)(xk + r * OW + b) = vk;
            float4 vv = x0 * (*(const device float4*)(sv + b)); fwht128(vv, l); *(device float4*)(xv + r * OW + b) = vv;
            float4 vg = x0 * (*(const device float4*)(sg + b)); fwht128(vg, l); *(device float4*)(xg + r * OW + b) = vg;
            """,
        )
    elif key == "m3_in4":
        k = mx.fast.metal_kernel(
            name="wc_stq_m3_in4",
            input_names=["x", "sq", "sk", "sv", "sg", "r_buf"],
            output_names=["xq", "xk", "xv", "xg"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 vq = 0, vk = 0, vv = 0, vg = 0;
            if (r < R) {
                vec<TI, 4> tmp = *(const device vec<TI, 4>*)(x + r * XW + b);
                float4 x0 = float4(tmp.x, tmp.y, tmp.z, tmp.w);
                vq = x0 * (*(const device float4*)(sq + b)); fwht128(vq, l);
                vk = x0 * (*(const device float4*)(sk + b)); fwht128(vk, l);
                vv = x0 * (*(const device float4*)(sv + b)); fwht128(vv, l);
                vg = x0 * (*(const device float4*)(sg + b)); fwht128(vg, l);
            }
            const uint off = r * OW + b;
            *(device half4*)(xq + off) = half4(half(vq.x), half(vq.y), half(vq.z), half(vq.w));
            *(device half4*)(xk + off) = half4(half(vk.x), half(vk.y), half(vk.z), half(vk.w));
            *(device half4*)(xv + off) = half4(half(vv.x), half(vv.y), half(vv.z), half(vv.w));
            *(device half4*)(xg + off) = half4(half(vg.x), half(vg.y), half(vg.z), half(vg.w));
            """,
        )
    elif key == "nax_in4":
        k = mx.fast.metal_kernel(
            name="wc_stq_nax_in4",
            input_names=["x", "sq", "sk", "sv", "sg", "r_buf"],
            output_names=["hq", "hk", "hv", "hg"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 vq = 0, vk = 0, vv = 0, vg = 0;
            if (r < R) {
                vec<TI, 4> tmp = *(const device vec<TI, 4>*)(x + r * XW + b);
                float4 x0 = float4(tmp.x, tmp.y, tmp.z, tmp.w);
                vq = x0 * (*(const device float4*)(sq + b)); fwht128(vq, l);
                vk = x0 * (*(const device float4*)(sk + b)); fwht128(vk, l);
                vv = x0 * (*(const device float4*)(sv + b)); fwht128(vv, l);
                vg = x0 * (*(const device float4*)(sg + b)); fwht128(vg, l);
            }
            const uint tile = b / 16, q = b % 16, fm = r % 8, hi = (r % 16) / 8, base = (r / 16 * IT + tile) * 256;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; h++) {
                const uint p = q + 2 * h, g = (p % 8) / 2;
                const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                *(device half2*)(hq + off) = half2(half(vq[2 * h]), half(vq[2 * h + 1]));
                *(device half2*)(hk + off) = half2(half(vk[2 * h]), half(vk[2 * h + 1]));
                *(device half2*)(hv + off) = half2(half(vv[2 * h]), half(vv[2 * h + 1]));
                *(device half2*)(hg + off) = half2(half(vg[2 * h]), half(vg[2 * h + 1]));
            }
            """,
        )
    elif key == "m3_in_gated_t":
        k = mx.fast.metal_kernel(
            name="wc_stq_m3_in_gated_t",
            input_names=["x", "gate", "d", "r_buf"],
            output_names=["out"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint h = threadgroup_position_in_grid.x;
            const uint b = h * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 v = 0;
            if (r < R) {
                vec<TI, 4> xt = *(const device vec<TI, 4>*)(x + (h * R + r) * 128 + l * 4);
                vec<TI, 4> gt = *(const device vec<TI, 4>*)(gate + r * XW + b);
                float4 xv = float4(xt.x, xt.y, xt.z, xt.w);
                float4 gv = float4(gt.x, gt.y, gt.z, gt.w);
                float4 sig = 1.0f / (1.0f + exp(-gv));
                v = float4(bfloat4(xv * sig)) * (*(const device float4*)(d + b));
                fwht128(v, l);
            }
            *(device vec<TO, 4>*)(out + r * OW + b) = vec<TO, 4>(TO(v.x), TO(v.y), TO(v.z), TO(v.w));
            """,
        )
    elif key == "nax_in_gated_t":
        k = mx.fast.metal_kernel(
            name="wc_stq_nax_in_gated_t",
            input_names=["x", "gate", "d", "r_buf"],
            output_names=["out"],
            header=fwht,
            source="""
            const uint l = thread_index_in_simdgroup;
            const uint h_idx = threadgroup_position_in_grid.x;
            const uint b = h_idx * 128 + l * 4;
            const uint r = threadgroup_position_in_grid.y;
            const uint R = r_buf[0];
            float4 v = 0;
            if (r < R) {
                vec<TI, 4> xt = *(const device vec<TI, 4>*)(x + (h_idx * R + r) * 128 + l * 4);
                vec<TI, 4> gt = *(const device vec<TI, 4>*)(gate + r * XW + b);
                float4 xv = float4(xt.x, xt.y, xt.z, xt.w);
                float4 gv = float4(gt.x, gt.y, gt.z, gt.w);
                float4 sig = 1.0f / (1.0f + exp(-gv));
                v = float4(bfloat4(xv * sig)) * (*(const device float4*)(d + b));
                fwht128(v, l);
            }
            const uint tile = b / 16, q = b % 16, fm = r % 8, hi = (r % 16) / 8, base = (r / 16 * IT + tile) * 256;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; h++) {
                const uint p = q + 2 * h, g = (p % 8) / 2;
                const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                device half* y = out + base + L * 8 + hi * 4 + (p / 8) * 2;
                *(device half2*)y = half2(half(v[2 * h]), half(v[2 * h + 1]));
            }
            """,
        )
    elif key == "qk_norm_rope_t":
        k = mx.fast.metal_kernel(
            name="wc_qk_norm_rope_t",
            input_names=["q_in", "k_in", "v_in", "inv_freq", "pos_ids", "meta", "params"],
            output_names=["q_out", "k_out", "v_out"],
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint h_all = threadgroup_position_in_grid.x;
            const uint r = threadgroup_position_in_grid.y;
            const uint L = meta[0];
            const uint offset = meta[1];
            const float qk_scale = float(bfloat(params[0]));
            const float eps = params[1];
            if (h_all < NH) {
                const uint h = h_all;
                float4 val = float4(*(const device bfloat4*)(q_in + (r * NH + h) * 128 + lane * 4));
                float ss = simd_sum(dot(val, val));
                float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
                val = float4(bfloat4(val * inv));
                val = float4(bfloat4(val * qk_scale));
                if (USE_ROPE) {
                    float4 partner = simd_shuffle_xor(val, 16);
                    float pos = float(offset + pos_ids[r]);
                    float4 invf = *(const device float4*)(inv_freq + ((lane & 15u) << 2));
                    float4 th = pos * invf;
                    float4 cv = cos(th), sv = sin(th);
                    val = (lane < 16u) ? (val * cv - partner * sv) : (val * cv + partner * sv);
                }
                *(device bfloat4*)(q_out + (h * L + r) * 128 + lane * 4) = bfloat4(val);
            } else if (h_all < NH + NKV) {
                const uint h = h_all - NH;
                float4 val = float4(*(const device bfloat4*)(k_in + (r * NKV + h) * 128 + lane * 4));
                float ss = simd_sum(dot(val, val));
                float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
                val = float4(bfloat4(val * inv));
                if (USE_ROPE) {
                    float4 partner = simd_shuffle_xor(val, 16);
                    float pos = float(offset + pos_ids[r]);
                    float4 invf = *(const device float4*)(inv_freq + ((lane & 15u) << 2));
                    float4 th = pos * invf;
                    float4 cv = cos(th), sv = sin(th);
                    val = (lane < 16u) ? (val * cv - partner * sv) : (val * cv + partner * sv);
                }
                *(device bfloat4*)(k_out + (h * L + r) * 128 + lane * 4) = bfloat4(val);
            } else {
                const uint h = h_all - (NH + NKV);
                *(device bfloat4*)(v_out + (h * L + r) * 128 + lane * 4) =
                    *(const device bfloat4*)(v_in + (r * NKV + h) * 128 + lane * 4);
            }
            """,
        )
    elif key == "norm_res_add":
        k = mx.fast.metal_kernel(
            name="wc_norm_res_add",
            input_names=["res_in", "h_in", "w_post", "eps_buf"],
            output_names=["res_out"],
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            constexpr uint NBLK = XW / 128;
            threadgroup float tg_ss[16];
            float4 h_reg[4];
            float ss = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 hv = float4(*(const device bfloat4*)(h_in + r * XW + b));
                h_reg[cnt] = hv;
                ss += dot(hv, hv);
            }
            ss = simd_sum(ss);
            if (lane == 0) tg_ss[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((lane < 16) ? tg_ss[lane] : 0.0f);
            float inv = metal::precise::rsqrt(tot * (1.0f / float(XW)) + eps_buf[0]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wp = float4(*(const device bfloat4*)(w_post + b));
                float4 hn = float4(bfloat4(h_reg[cnt] * inv * wp));
                float4 rv = float4(*(const device bfloat4*)(res_in + r * XW + b));
                *(device bfloat4*)(res_out + r * XW + b) = bfloat4(rv + hn);
            }
            """,
        )
    elif key == "norm_in4_few":
        k = mx.fast.metal_kernel(
            name="wc_norm_in4_few",
            input_names=["x_in", "w_in", "sq", "sk", "sv", "sg_d", "eps_buf"],
            output_names=["xq", "xk", "xv", "xg"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            constexpr uint NBLK = XW / 128;
            threadgroup float tg_ss[16];
            float4 x_reg[4];
            float ss = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 xv = float4(*(const device bfloat4*)(x_in + r * XW + b));
                x_reg[cnt] = xv;
                ss += dot(xv, xv);
            }
            ss = simd_sum(ss);
            if (lane == 0) tg_ss[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((lane < 16) ? tg_ss[lane] : 0.0f);
            float inv = metal::precise::rsqrt(tot * (1.0f / float(XW)) + eps_buf[0]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wv = float4(*(const device bfloat4*)(w_in + b));
                float4 x0 = float4(bfloat4(x_reg[cnt] * inv * wv));
                float4 vq = x0 * (*(const device float4*)(sq + b));   fwht128(vq, lane); *(device float4*)(xq + r * XW + b) = vq;
                float4 vk = x0 * (*(const device float4*)(sk + b));   fwht128(vk, lane); *(device float4*)(xk + r * XW + b) = vk;
                float4 vv = x0 * (*(const device float4*)(sv + b));   fwht128(vv, lane); *(device float4*)(xv + r * XW + b) = vv;
                float4 vg = x0 * (*(const device float4*)(sg_d + b)); fwht128(vg, lane); *(device float4*)(xg + r * XW + b) = vg;
            }
            """,
        )
    elif key == "norm_in4_nax":
        k = mx.fast.metal_kernel(
            name="wc_norm_in4_nax",
            input_names=["x_in", "w_in", "sq", "sk", "sv", "sg_d", "eps_buf", "r_buf"],
            output_names=["hq", "hk", "hv", "hg"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            const uint R    = r_buf[0];
            constexpr uint NBLK = XW / 128;
            const uint fm = r % 8, hi = (r % 16) / 8;
            if (r >= R) {
                for (uint blk = sg; blk < NBLK; blk += 16) {
                    const uint b = blk * 128 + lane * 4;
                    const uint tile = b / 16, q = b % 16, base = (r / 16 * IT + tile) * 256;
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; h++) {
                        const uint p = q + 2 * h, g = (p % 8) / 2;
                        const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                        const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                        *(device half2*)(hq + off) = half2(0.0h); *(device half2*)(hk + off) = half2(0.0h);
                        *(device half2*)(hv + off) = half2(0.0h); *(device half2*)(hg + off) = half2(0.0h);
                    }
                }
                return;
            }
            threadgroup float tg_ss[16];
            float4 x_reg[4];
            float ss = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 xv = float4(*(const device bfloat4*)(x_in + r * XW + b));
                x_reg[cnt] = xv;
                ss += dot(xv, xv);
            }
            ss = simd_sum(ss);
            if (lane == 0) tg_ss[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((lane < 16) ? tg_ss[lane] : 0.0f);
            float inv = metal::precise::rsqrt(tot * (1.0f / float(XW)) + eps_buf[0]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wv = float4(*(const device bfloat4*)(w_in + b));
                float4 x0 = float4(bfloat4(x_reg[cnt] * inv * wv));
                float4 vq = x0 * (*(const device float4*)(sq + b));   fwht128(vq, lane);
                float4 vk = x0 * (*(const device float4*)(sk + b));   fwht128(vk, lane);
                float4 vv = x0 * (*(const device float4*)(sv + b));   fwht128(vv, lane);
                float4 vg = x0 * (*(const device float4*)(sg_d + b)); fwht128(vg, lane);
                const uint tile = b / 16, q = b % 16, base = (r / 16 * IT + tile) * 256;
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2; h++) {
                    const uint p = q + 2 * h, g = (p % 8) / 2;
                    const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                    const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                    *(device half2*)(hq + off) = half2(half(vq[2 * h]), half(vq[2 * h + 1]));
                    *(device half2*)(hk + off) = half2(half(vk[2 * h]), half(vk[2 * h + 1]));
                    *(device half2*)(hv + off) = half2(half(vv[2 * h]), half(vv[2 * h + 1]));
                    *(device half2*)(hg + off) = half2(half(vg[2 * h]), half(vg[2 * h + 1]));
                }
            }
            """,
        )
    elif key == "norm_in4_m3":
        k = mx.fast.metal_kernel(
            name="wc_norm_in4_m3",
            input_names=["x_in", "w_in", "sq", "sk", "sv", "sg_d", "eps_buf", "r_buf"],
            output_names=["xq", "xk", "xv", "xg"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            const uint R    = r_buf[0];
            constexpr uint NBLK = XW / 128;
            if (r >= R) {
                for (uint blk = sg; blk < NBLK; blk += 16) {
                    const uint off = r * XW + blk * 128 + lane * 4;
                    *(device half4*)(xq + off) = half4(0.0h); *(device half4*)(xk + off) = half4(0.0h);
                    *(device half4*)(xv + off) = half4(0.0h); *(device half4*)(xg + off) = half4(0.0h);
                }
                return;
            }
            threadgroup float tg_ss[16];
            float4 x_reg[4];
            float ss = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 xv = float4(*(const device bfloat4*)(x_in + r * XW + b));
                x_reg[cnt] = xv;
                ss += dot(xv, xv);
            }
            ss = simd_sum(ss);
            if (lane == 0) tg_ss[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((lane < 16) ? tg_ss[lane] : 0.0f);
            float inv = metal::precise::rsqrt(tot * (1.0f / float(XW)) + eps_buf[0]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wv = float4(*(const device bfloat4*)(w_in + b));
                float4 x0 = float4(bfloat4(x_reg[cnt] * inv * wv));
                float4 vq = x0 * (*(const device float4*)(sq + b));   fwht128(vq, lane);
                float4 vk = x0 * (*(const device float4*)(sk + b));   fwht128(vk, lane);
                float4 vv = x0 * (*(const device float4*)(sv + b));   fwht128(vv, lane);
                float4 vg = x0 * (*(const device float4*)(sg_d + b)); fwht128(vg, lane);
                const uint off = r * XW + b;
                *(device half4*)(xq + off) = half4(half(vq.x), half(vq.y), half(vq.z), half(vq.w));
                *(device half4*)(xk + off) = half4(half(vk.x), half(vk.y), half(vk.z), half(vk.w));
                *(device half4*)(xv + off) = half4(half(vv.x), half(vv.y), half(vv.z), half(vv.w));
                *(device half4*)(xg + off) = half4(half(vg.x), half(vg.y), half(vg.z), half(vg.w));
            }
            """,
        )
    elif key == "nrn_pair_few":
        k = mx.fast.metal_kernel(
            name="wc_nrn_pair_few",
            input_names=["res_in", "h_in", "w_post", "w_pre", "dg", "du", "eps_buf"],
            output_names=["res_out", "xg", "xu"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            constexpr uint NBLK = XW / 128;
            threadgroup float tg_ss1[16], tg_ss2[16];
            float4 h_reg[4], res_reg[4];
            float ss1 = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 hv = float4(*(const device bfloat4*)(h_in + r * XW + b));
                h_reg[cnt] = hv;
                ss1 += dot(hv, hv);
            }
            ss1 = simd_sum(ss1);
            if (lane == 0) tg_ss1[sg] = ss1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv1 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss1[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[0]);
            float ss2 = 0.0f;
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wp = float4(*(const device bfloat4*)(w_post + b));
                float4 hn = float4(bfloat4(h_reg[cnt] * inv1 * wp));
                float4 rv = float4(*(const device bfloat4*)(res_in + r * XW + b));
                bfloat4 rout = bfloat4(rv + hn);
                *(device bfloat4*)(res_out + r * XW + b) = rout;
                float4 rf = float4(rout);
                res_reg[cnt] = rf;
                ss2 += dot(rf, rf);
            }
            ss2 = simd_sum(ss2);
            if (lane == 0) tg_ss2[sg] = ss2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv2 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss2[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[1]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 w2 = float4(*(const device bfloat4*)(w_pre + b));
                float4 xv = float4(bfloat4(res_reg[cnt] * inv2 * w2));
                float4 vg = xv * (*(const device float4*)(dg + b)); fwht128(vg, lane); *(device float4*)(xg + r * XW + b) = vg;
                float4 vu = xv * (*(const device float4*)(du + b)); fwht128(vu, lane); *(device float4*)(xu + r * XW + b) = vu;
            }
            """,
        )
    elif key == "nrn_pair_nax":
        k = mx.fast.metal_kernel(
            name="wc_nrn_pair_nax",
            input_names=["res_in", "h_in", "w_post", "w_pre", "dg", "du", "eps_buf", "r_buf"],
            output_names=["res_out", "hg", "hu"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            const uint R    = r_buf[0];
            constexpr uint NBLK = XW / 128;
            const uint fm = r % 8, hi = (r % 16) / 8;
            if (r >= R) {
                for (uint blk = sg; blk < NBLK; blk += 16) {
                    const uint b = blk * 128 + lane * 4;
                    const uint tile = b / 16, q = b % 16, base = (r / 16 * IT + tile) * 256;
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; h++) {
                        const uint p = q + 2 * h, g = (p % 8) / 2;
                        const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                        const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                        *(device half2*)(hg + off) = half2(0.0h);
                        *(device half2*)(hu + off) = half2(0.0h);
                    }
                }
                return;
            }
            threadgroup float tg_ss1[16], tg_ss2[16];
            float4 h_reg[4], res_reg[4];
            float ss1 = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 hv = float4(*(const device bfloat4*)(h_in + r * XW + b));
                h_reg[cnt] = hv;
                ss1 += dot(hv, hv);
            }
            ss1 = simd_sum(ss1);
            if (lane == 0) tg_ss1[sg] = ss1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv1 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss1[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[0]);
            float ss2 = 0.0f;
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wp = float4(*(const device bfloat4*)(w_post + b));
                float4 hn = float4(bfloat4(h_reg[cnt] * inv1 * wp));
                float4 rv = float4(*(const device bfloat4*)(res_in + r * XW + b));
                bfloat4 rout = bfloat4(rv + hn);
                *(device bfloat4*)(res_out + r * XW + b) = rout;
                float4 rf = float4(rout);
                res_reg[cnt] = rf;
                ss2 += dot(rf, rf);
            }
            ss2 = simd_sum(ss2);
            if (lane == 0) tg_ss2[sg] = ss2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv2 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss2[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[1]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 w2 = float4(*(const device bfloat4*)(w_pre + b));
                float4 xv = float4(bfloat4(res_reg[cnt] * inv2 * w2));
                float4 vg = xv * (*(const device float4*)(dg + b)); fwht128(vg, lane);
                float4 vu = xv * (*(const device float4*)(du + b)); fwht128(vu, lane);
                const uint tile = b / 16, q = b % 16, base = (r / 16 * IT + tile) * 256;
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2; h++) {
                    const uint p = q + 2 * h, g = (p % 8) / 2;
                    const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                    const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                    *(device half2*)(hg + off) = half2(half(vg[2 * h]), half(vg[2 * h + 1]));
                    *(device half2*)(hu + off) = half2(half(vu[2 * h]), half(vu[2 * h + 1]));
                }
            }
            """,
        )
    elif key == "nrn_pair_m3":
        k = mx.fast.metal_kernel(
            name="wc_nrn_pair_m3",
            input_names=["res_in", "h_in", "w_post", "w_pre", "dg", "du", "eps_buf", "r_buf"],
            output_names=["res_out", "xg", "xu"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            const uint R    = r_buf[0];
            constexpr uint NBLK = XW / 128;
            if (r >= R) {
                for (uint blk = sg; blk < NBLK; blk += 16) {
                    const uint off = r * XW + blk * 128 + lane * 4;
                    *(device half4*)(xg + off) = half4(0.0h);
                    *(device half4*)(xu + off) = half4(0.0h);
                }
                return;
            }
            threadgroup float tg_ss1[16], tg_ss2[16];
            float4 h_reg[4], res_reg[4];
            float ss1 = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 hv = float4(*(const device bfloat4*)(h_in + r * XW + b));
                h_reg[cnt] = hv;
                ss1 += dot(hv, hv);
            }
            ss1 = simd_sum(ss1);
            if (lane == 0) tg_ss1[sg] = ss1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv1 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss1[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[0]);
            float ss2 = 0.0f;
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wp = float4(*(const device bfloat4*)(w_post + b));
                float4 hn = float4(bfloat4(h_reg[cnt] * inv1 * wp));
                float4 rv = float4(*(const device bfloat4*)(res_in + r * XW + b));
                bfloat4 rout = bfloat4(rv + hn);
                *(device bfloat4*)(res_out + r * XW + b) = rout;
                float4 rf = float4(rout);
                res_reg[cnt] = rf;
                ss2 += dot(rf, rf);
            }
            ss2 = simd_sum(ss2);
            if (lane == 0) tg_ss2[sg] = ss2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv2 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss2[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[1]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 w2 = float4(*(const device bfloat4*)(w_pre + b));
                float4 xv = float4(bfloat4(res_reg[cnt] * inv2 * w2));
                float4 vg = xv * (*(const device float4*)(dg + b)); fwht128(vg, lane);
                float4 vu = xv * (*(const device float4*)(du + b)); fwht128(vu, lane);
                const uint off = r * XW + b;
                *(device half4*)(xg + off) = half4(half(vg.x), half(vg.y), half(vg.z), half(vg.w));
                *(device half4*)(xu + off) = half4(half(vu.x), half(vu.y), half(vu.z), half(vu.w));
            }
            """,
        )
    elif key == "nrn_in4_few":
        k = mx.fast.metal_kernel(
            name="wc_nrn_in4_few",
            input_names=["res_in", "h_in", "w_post", "w_pre", "sq", "sk", "sv", "sg_d", "eps_buf"],
            output_names=["res_out", "xq", "xk", "xv", "xg"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            constexpr uint NBLK = XW / 128;
            threadgroup float tg_ss1[16], tg_ss2[16];
            float4 h_reg[4], res_reg[4];
            float ss1 = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 hv = float4(*(const device bfloat4*)(h_in + r * XW + b));
                h_reg[cnt] = hv;
                ss1 += dot(hv, hv);
            }
            ss1 = simd_sum(ss1);
            if (lane == 0) tg_ss1[sg] = ss1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv1 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss1[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[0]);
            float ss2 = 0.0f;
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wp = float4(*(const device bfloat4*)(w_post + b));
                float4 hn = float4(bfloat4(h_reg[cnt] * inv1 * wp));
                float4 rv = float4(*(const device bfloat4*)(res_in + r * XW + b));
                bfloat4 rout = bfloat4(rv + hn);
                *(device bfloat4*)(res_out + r * XW + b) = rout;
                float4 rf = float4(rout);
                res_reg[cnt] = rf;
                ss2 += dot(rf, rf);
            }
            ss2 = simd_sum(ss2);
            if (lane == 0) tg_ss2[sg] = ss2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv2 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss2[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[1]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 w2 = float4(*(const device bfloat4*)(w_pre + b));
                float4 x0 = float4(bfloat4(res_reg[cnt] * inv2 * w2));
                float4 vq = x0 * (*(const device float4*)(sq + b));   fwht128(vq, lane); *(device float4*)(xq + r * XW + b) = vq;
                float4 vk = x0 * (*(const device float4*)(sk + b));   fwht128(vk, lane); *(device float4*)(xk + r * XW + b) = vk;
                float4 vv = x0 * (*(const device float4*)(sv + b));   fwht128(vv, lane); *(device float4*)(xv + r * XW + b) = vv;
                float4 vg = x0 * (*(const device float4*)(sg_d + b)); fwht128(vg, lane); *(device float4*)(xg + r * XW + b) = vg;
            }
            """,
        )
    elif key == "nrn_in4_nax":
        k = mx.fast.metal_kernel(
            name="wc_nrn_in4_nax",
            input_names=["res_in", "h_in", "w_post", "w_pre", "sq", "sk", "sv", "sg_d", "eps_buf", "r_buf"],
            output_names=["res_out", "hq", "hk", "hv", "hg"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            const uint R    = r_buf[0];
            constexpr uint NBLK = XW / 128;
            const uint fm = r % 8, hi = (r % 16) / 8;
            if (r >= R) {
                for (uint blk = sg; blk < NBLK; blk += 16) {
                    const uint b = blk * 128 + lane * 4;
                    const uint tile = b / 16, q = b % 16, base = (r / 16 * IT + tile) * 256;
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; h++) {
                        const uint p = q + 2 * h, g = (p % 8) / 2;
                        const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                        const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                        *(device half2*)(hq + off) = half2(0.0h); *(device half2*)(hk + off) = half2(0.0h);
                        *(device half2*)(hv + off) = half2(0.0h); *(device half2*)(hg + off) = half2(0.0h);
                    }
                }
                return;
            }
            threadgroup float tg_ss1[16], tg_ss2[16];
            float4 h_reg[4], res_reg[4];
            float ss1 = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 hv_v = float4(*(const device bfloat4*)(h_in + r * XW + b));
                h_reg[cnt] = hv_v;
                ss1 += dot(hv_v, hv_v);
            }
            ss1 = simd_sum(ss1);
            if (lane == 0) tg_ss1[sg] = ss1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv1 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss1[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[0]);
            float ss2 = 0.0f;
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wp = float4(*(const device bfloat4*)(w_post + b));
                float4 hn = float4(bfloat4(h_reg[cnt] * inv1 * wp));
                float4 rv = float4(*(const device bfloat4*)(res_in + r * XW + b));
                bfloat4 rout = bfloat4(rv + hn);
                *(device bfloat4*)(res_out + r * XW + b) = rout;
                float4 rf = float4(rout);
                res_reg[cnt] = rf;
                ss2 += dot(rf, rf);
            }
            ss2 = simd_sum(ss2);
            if (lane == 0) tg_ss2[sg] = ss2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv2 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss2[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[1]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 w2 = float4(*(const device bfloat4*)(w_pre + b));
                float4 x0 = float4(bfloat4(res_reg[cnt] * inv2 * w2));
                float4 vq = x0 * (*(const device float4*)(sq + b));   fwht128(vq, lane);
                float4 vk = x0 * (*(const device float4*)(sk + b));   fwht128(vk, lane);
                float4 vv = x0 * (*(const device float4*)(sv + b));   fwht128(vv, lane);
                float4 vg = x0 * (*(const device float4*)(sg_d + b)); fwht128(vg, lane);
                const uint tile = b / 16, q = b % 16, base = (r / 16 * IT + tile) * 256;
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2; h++) {
                    const uint p = q + 2 * h, g = (p % 8) / 2;
                    const uint L = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
                    const uint off = base + L * 8 + hi * 4 + (p / 8) * 2;
                    *(device half2*)(hq + off) = half2(half(vq[2 * h]), half(vq[2 * h + 1]));
                    *(device half2*)(hk + off) = half2(half(vk[2 * h]), half(vk[2 * h + 1]));
                    *(device half2*)(hv + off) = half2(half(vv[2 * h]), half(vv[2 * h + 1]));
                    *(device half2*)(hg + off) = half2(half(vg[2 * h]), half(vg[2 * h + 1]));
                }
            }
            """,
        )
    elif key == "nrn_in4_m3":
        k = mx.fast.metal_kernel(
            name="wc_nrn_in4_m3",
            input_names=["res_in", "h_in", "w_post", "w_pre", "sq", "sk", "sv", "sg_d", "eps_buf", "r_buf"],
            output_names=["res_out", "xq", "xk", "xv", "xg"],
            header=fwht,
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint r    = threadgroup_position_in_grid.y;
            const uint R    = r_buf[0];
            constexpr uint NBLK = XW / 128;
            if (r >= R) {
                for (uint blk = sg; blk < NBLK; blk += 16) {
                    const uint off = r * XW + blk * 128 + lane * 4;
                    *(device half4*)(xq + off) = half4(0.0h); *(device half4*)(xk + off) = half4(0.0h);
                    *(device half4*)(xv + off) = half4(0.0h); *(device half4*)(xg + off) = half4(0.0h);
                }
                return;
            }
            threadgroup float tg_ss1[16], tg_ss2[16];
            float4 h_reg[4], res_reg[4];
            float ss1 = 0.0f;
            uint cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 hv_v = float4(*(const device bfloat4*)(h_in + r * XW + b));
                h_reg[cnt] = hv_v;
                ss1 += dot(hv_v, hv_v);
            }
            ss1 = simd_sum(ss1);
            if (lane == 0) tg_ss1[sg] = ss1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv1 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss1[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[0]);
            float ss2 = 0.0f;
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 wp = float4(*(const device bfloat4*)(w_post + b));
                float4 hn = float4(bfloat4(h_reg[cnt] * inv1 * wp));
                float4 rv = float4(*(const device bfloat4*)(res_in + r * XW + b));
                bfloat4 rout = bfloat4(rv + hn);
                *(device bfloat4*)(res_out + r * XW + b) = rout;
                float4 rf = float4(rout);
                res_reg[cnt] = rf;
                ss2 += dot(rf, rf);
            }
            ss2 = simd_sum(ss2);
            if (lane == 0) tg_ss2[sg] = ss2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv2 = metal::precise::rsqrt(simd_sum((lane < 16) ? tg_ss2[lane] : 0.0f) * (1.0f / float(XW)) + eps_buf[1]);
            cnt = 0;
            for (uint blk = sg; blk < NBLK; blk += 16, cnt++) {
                const uint b = blk * 128 + lane * 4;
                float4 w2 = float4(*(const device bfloat4*)(w_pre + b));
                float4 x0 = float4(bfloat4(res_reg[cnt] * inv2 * w2));
                float4 vq = x0 * (*(const device float4*)(sq + b));   fwht128(vq, lane);
                float4 vk = x0 * (*(const device float4*)(sk + b));   fwht128(vk, lane);
                float4 vv = x0 * (*(const device float4*)(sv + b));   fwht128(vv, lane);
                float4 vg = x0 * (*(const device float4*)(sg_d + b)); fwht128(vg, lane);
                const uint off = r * XW + b;
                *(device half4*)(xq + off) = half4(half(vq.x), half(vq.y), half(vq.z), half(vq.w));
                *(device half4*)(xk + off) = half4(half(vk.x), half(vk.y), half(vk.z), half(vk.w));
                *(device half4*)(xv + off) = half4(half(vv.x), half(vv.y), half(vv.z), half(vv.w));
                *(device half4*)(xg + off) = half4(half(vg.x), half(vg.y), half(vg.z), half(vg.w));
            }
            """,
        )
    else:
        raise KeyError(key)
    _STQ_AUX_CACHE[key] = k
    return k


def _get_few_v2_kernel(gdict: dict, n: int):
    if n not in _STQ_FEW_V2_CACHE:
        header = _stq_header(gdict, n)
        src = """
        const uint l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint q = sg & 3u, sp = sg >> 2;
        const uint ob = threadgroup_position_in_grid.x, op = ob * 4 + q;
        const uint row = threadgroup_position_in_grid.y;
        threadgroup float buf[S * 128];
        const uint r = (l & 3u) * 2u;
        const uint i0 = sp * IT / S, i1 = (sp + 1) * IT / S;
        const device float* xr = x + row * IT * 16;
        const device uint* w = t + (op * IT + i0) * N;
        const StqPos ps = stq_pos<N>(l);
        float4 acc = 0;
        uint i = i0;
        for (; i + 4 <= i1; i += 4, w += 4 * N) {
            uint f[8]; float2 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint z = 0; z < 4; z++) {
                f[2 * z]     = stq_fetch(w + z * N, ps);
                f[2 * z + 1] = stq_fetch(w + z * N + N / 2, ps);
                const device float* xt = xr + (i + z) * 16 + r;
                a[z] = *(const device float2*)(xt);
                b[z] = *(const device float2*)(xt + 8);
            }
            #pragma clang loop unroll(full)
            for (uint z = 0; z < 4; z++) {
                half2 v[4];
                stq_dec_fast<N>(f[2 * z], ps, v);
                acc.x += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.y += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
                stq_dec_fast<N>(f[2 * z + 1], ps, v);
                acc.z += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.w += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
            }
        }
        for (; i < i1; i++, w += N) {
            const device float* xt = xr + i * 16 + r;
            const float2 a = *(const device float2*)(xt), b = *(const device float2*)(xt + 8);
            half2 v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, v);
            acc.x += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.y += dot(a, float2(v[2])) + dot(b, float2(v[3]));
            stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            acc.z += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.w += dot(a, float2(v[2])) + dot(b, float2(v[3]));
        }
        acc = quad_sum(acc) * 4096.0f;
        if ((l & 3u) == 0) {
            const uint c = l >> 2;
            threadgroup float* y = buf + sp * 128 + q * 32 + c;
            y[0] = acc.x; y[8] = acc.y; y[16] = acc.z; y[24] = acc.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float4 v = 0;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < S; s++) v += *(threadgroup float4*)(buf + s * 128 + l * 4);
            fwht128(v, l);
            const uint bCol = ob * 128 + l * 4;
            device TO* yOut = out + row * OW + bCol;
            if (bCol + 3 < OW) {
                v *= *(const device float4*)(d + bCol);
                *(device vec<TO, 4>*)yOut = vec<TO, 4>(TO(v.x), TO(v.y), TO(v.z), TO(v.w));
            } else {
                for (uint j = 0; j < 4; j++) if (bCol + j < OW) yOut[j] = TO(v[j] * float(d[bCol + j]));
            }
        }
        """
        _STQ_FEW_V2_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_few_v2_{n}",
            input_names=["x", "t", "d"],
            output_names=["out"],
            source=src,
            header=header,
        )
    return _STQ_FEW_V2_CACHE[n]


def _get_few_mr_kernel(gdict: dict, n: int):
    if n not in _STQ_FEW_MR_CACHE:
        header = _stq_header(gdict, n)
        src = """
        const uint l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint q = sg & 3u, sp = sg >> 2;
        const uint ob = threadgroup_position_in_grid.x, op = ob * 4 + q;
        threadgroup float buf[S * 128];
        const uint r = (l & 3u) * 2u;
        const uint i0 = sp * IT / S, i1 = (sp + 1) * IT / S;
        const uint K = IT * 16;
        const device uint* w = t + (op * IT + i0) * N;
        float4 acc[MR];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < MR; m++) acc[m] = 0;

        uint i = i0;
        const StqPos ps = stq_pos<N>(l);
        for (; i + 2 <= i1; i += 2, w += 2 * N) {
            uint f0 = stq_fetch(w, ps), f1 = stq_fetch(w + N / 2, ps);
            uint f2 = stq_fetch(w + N, ps), f3 = stq_fetch(w + N + N / 2, ps);
            half2 v0[4], v1[4];
            stq_dec_fast<N>(f0, ps, v0);
            stq_dec_fast<N>(f1, ps, v1);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < MR; m++) {
                const device float* xt = x + m * K + i * 16 + r;
                const float2 a = *(const device float2*)(xt), b = *(const device float2*)(xt + 8);
                acc[m].x += dot(a, float2(v0[0])) + dot(b, float2(v0[1]));
                acc[m].y += dot(a, float2(v0[2])) + dot(b, float2(v0[3]));
                acc[m].z += dot(a, float2(v1[0])) + dot(b, float2(v1[1]));
                acc[m].w += dot(a, float2(v1[2])) + dot(b, float2(v1[3]));
            }
            stq_dec_fast<N>(f2, ps, v0);
            stq_dec_fast<N>(f3, ps, v1);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < MR; m++) {
                const device float* xt = x + m * K + (i + 1) * 16 + r;
                const float2 a = *(const device float2*)(xt), b = *(const device float2*)(xt + 8);
                acc[m].x += dot(a, float2(v0[0])) + dot(b, float2(v0[1]));
                acc[m].y += dot(a, float2(v0[2])) + dot(b, float2(v0[3]));
                acc[m].z += dot(a, float2(v1[0])) + dot(b, float2(v1[1]));
                acc[m].w += dot(a, float2(v1[2])) + dot(b, float2(v1[3]));
            }
        }
        for (; i < i1; i++, w += N) {
            uint f0 = stq_fetch(w, ps), f1 = stq_fetch(w + N / 2, ps);
            half2 v0[4], v1[4];
            stq_dec_fast<N>(f0, ps, v0);
            stq_dec_fast<N>(f1, ps, v1);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < MR; m++) {
                const device float* xt = x + m * K + i * 16 + r;
                const float2 a = *(const device float2*)(xt), b = *(const device float2*)(xt + 8);
                acc[m].x += dot(a, float2(v0[0])) + dot(b, float2(v0[1]));
                acc[m].y += dot(a, float2(v0[2])) + dot(b, float2(v0[3]));
                acc[m].z += dot(a, float2(v1[0])) + dot(b, float2(v1[1]));
                acc[m].w += dot(a, float2(v1[2])) + dot(b, float2(v1[3]));
            }
        }

        const uint bCol = ob * 128 + l * 4;
        float4 sv = 0;
        if (sg == 0) {
            if (bCol + 3 < OW) sv = *(const device float4*)(d + bCol);
            else for (uint j = 0; j < 4; j++) if (bCol + j < OW) sv[j] = float(d[bCol + j]);
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < MR; m++) {
            float4 a = quad_sum(acc[m]) * 4096.0f;
            if ((l & 3u) == 0) {
                const uint c = l >> 2;
                threadgroup float* y = buf + sp * 128 + q * 32 + c;
                y[0] = a.x; y[8] = a.y; y[16] = a.z; y[24] = a.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float4 v = 0;
                for (uint s = 0; s < S; s++) v += *(threadgroup float4*)(buf + s * 128 + l * 4);
                fwht128(v, l);
                v *= sv;
                device TO* yOut = out + m * OW + bCol;
                if (bCol + 3 < OW) *(device vec<TO, 4>*)yOut = vec<TO, 4>(TO(v.x), TO(v.y), TO(v.z), TO(v.w));
                else for (uint j = 0; j < 4; j++) if (bCol + j < OW) yOut[j] = TO(v[j]);
            }
            if (m + 1 < MR) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
        _STQ_FEW_MR_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_few_mr_{n}",
            input_names=["x", "t", "d"],
            output_names=["out"],
            source=src,
            header=header,
        )
    return _STQ_FEW_MR_CACHE[n]


def _get_stq_m3_v2_kernel(gdict: dict, n: int):
    if n not in _STQ_M3_V2_CACHE:
        header = _stq_header(gdict, n, "#include <metal_simdgroup_matrix>\n")
        src = """
        constexpr uint SW_S = 18;
        constexpr uint SW_TILE = 32 * SW_S;
        const uint lane = thread_index_in_simdgroup;
        const uint sg   = simdgroup_index_in_threadgroup;
        const uint q    = sg & 3u;
        const uint sp   = sg >> 2;
        const uint ob   = threadgroup_position_in_grid.x;
        const uint op   = ob * 4 + q;
        const uint rBase = threadgroup_position_in_grid.y * (8 * MB);
        const uint R    = r_buf[0];

        union SharedMem {
            half w[4 * S * SW_TILE];
            float red[S * 8 * 128];
        };
        threadgroup SharedMem smem;
        threadgroup half* sW = smem.w + sg * SW_TILE;

        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const uint K  = IT * 16;
        const device uint* wPtr = t + (op * IT + i0) * N;
        const uint lr = (lane & 3u) * 2u;
        const uint lc = lane >> 2;

        simdgroup_float8x8 c0[MB], c1[MB], c2[MB], c3[MB];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < MB; m++) {
            c0[m] = simdgroup_float8x8(0.0f); c1[m] = simdgroup_float8x8(0.0f);
            c2[m] = simdgroup_float8x8(0.0f); c3[m] = simdgroup_float8x8(0.0f);
        }

        const StqPos ps = stq_pos<N>(lane);
        uint fu = (i0 < i1) ? stq_fetch(wPtr, ps) : 0;
        uint fv = (i0 < i1) ? stq_fetch(wPtr + N / 2, ps) : 0;
        for (uint i = i0; i < i1; i++, wPtr += N) {
            half2 u[4], v[4];
            stq_dec_fast<N>(fu, ps, u);
            stq_dec_fast<N>(fv, ps, v);
            if (i + 1 < i1) {
                fu = stq_fetch(wPtr + N, ps);
                fv = stq_fetch(wPtr + N + N / 2, ps);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                const uint row = lr + (j & 1u) * 8u;
                const uint col = lc + (j >> 1) * 8u;
                *(threadgroup half2*)(sW + col * SW_S + row)        = u[j];
                *(threadgroup half2*)(sW + (16 + col) * SW_S + row) = v[j];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 b00, b01, b02, b03, b10, b11, b12, b13;
            simdgroup_load(b00, sW +  0 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b01, sW +  8 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b02, sW + 16 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b03, sW + 24 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b10, sW +  0 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b11, sW +  8 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b12, sW + 16 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b13, sW + 24 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint m = 0; m < MB; m++) {
                const device half* xPtr = x + (rBase + m * 8) * K + i * 16;
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, xPtr,     K);
                simdgroup_load(a1, xPtr + 8, K);
                simdgroup_multiply_accumulate(c0[m], a0, b00, c0[m]);
                simdgroup_multiply_accumulate(c1[m], a0, b01, c1[m]);
                simdgroup_multiply_accumulate(c2[m], a0, b02, c2[m]);
                simdgroup_multiply_accumulate(c3[m], a0, b03, c3[m]);
                simdgroup_multiply_accumulate(c0[m], a1, b10, c0[m]);
                simdgroup_multiply_accumulate(c1[m], a1, b11, c1[m]);
                simdgroup_multiply_accumulate(c2[m], a1, b12, c2[m]);
                simdgroup_multiply_accumulate(c3[m], a1, b13, c3[m]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bCol = ob * 128 + lane * 4;
        float4 sv = 0;
        if (bCol + 3 < OW) {
            sv = *(const device float4*)(svh + bCol);
        } else {
            for (uint j = 0; j < 4; j++) if (bCol + j < OW) sv[j] = float(svh[bCol + j]);
        }
        sv *= 4096.0f;

        #pragma clang loop unroll(full)
        for (uint m = 0; m < MB; m++) {
            threadgroup float* sOut = smem.red + sp * 1024 + q * 32;
            simdgroup_store(c0[m], sOut +  0, 128);
            simdgroup_store(c1[m], sOut +  8, 128);
            simdgroup_store(c2[m], sOut + 16, 128);
            simdgroup_store(c3[m], sOut + 24, 128);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r8 = sg; r8 < 8; r8 += 4 * S) {
                const uint rGlobal = rBase + m * 8 + r8;
                if (rGlobal < R) {
                    float4 acc = *(threadgroup float4*)(smem.red + r8 * 128 + lane * 4);
                    #pragma clang loop unroll(full)
                    for (uint s = 1; s < S; s++) {
                        acc += *(threadgroup float4*)(smem.red + s * 1024 + r8 * 128 + lane * 4);
                    }
                    fwht128(acc, lane);
                    acc *= sv;
                    device TO* yOut = out + rGlobal * OW + bCol;
                    if (bCol + 3 < OW) {
                        *(device vec<TO, 4>*)yOut = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                    } else {
                        for (uint j = 0; j < 4; j++) if (bCol + j < OW) yOut[j] = TO(acc[j]);
                    }
                }
            }
            if (m + 1 < MB) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
        _STQ_M3_V2_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_stq_m3_v2_{n}",
            input_names=["x", "t", "svh", "r_buf"],
            output_names=["out"],
            source=src,
            header=header,
        )
    return _STQ_M3_V2_CACHE[n]


def _get_stq_m3_gu_kernel(gdict: dict, n: int):
    if n not in _STQ_M3_GU_CACHE:
        header = _stq_header(gdict, n, "#include <metal_simdgroup_matrix>\n")
        src = """
        constexpr uint SW_S = 18;
        constexpr uint SW_TILE = 32 * SW_S;
        const uint lane = thread_index_in_simdgroup;
        const uint sg   = simdgroup_index_in_threadgroup;
        const uint is_up = sg >> 2;
        const uint q    = sg & 3u;
        const uint ob   = threadgroup_position_in_grid.x;
        const uint op   = ob * 4 + q;
        const uint rBase = threadgroup_position_in_grid.y * (8 * MB);
        const uint R    = r_buf[0];

        union SharedMem {
            half w[8 * SW_TILE];
            float red[2 * 8 * 128];
        };
        threadgroup SharedMem smem;
        threadgroup half* sW = smem.w + sg * SW_TILE;

        const uint K = IT * 16;
        const device half* x_in = is_up ? xu : xg;
        const device uint* wPtr = (is_up ? tu : tg) + (op * IT) * N;
        const uint lr = (lane & 3u) * 2u;
        const uint lc = lane >> 2;

        simdgroup_float8x8 c0[MB], c1[MB], c2[MB], c3[MB];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < MB; m++) {
            c0[m] = simdgroup_float8x8(0.0f); c1[m] = simdgroup_float8x8(0.0f);
            c2[m] = simdgroup_float8x8(0.0f); c3[m] = simdgroup_float8x8(0.0f);
        }

        const StqPos ps = stq_pos<N>(lane);
        uint fu = stq_fetch(wPtr, ps);
        uint fv = stq_fetch(wPtr + N / 2, ps);
        for (uint i = 0; i < IT; i++, wPtr += N) {
            half2 u[4], v[4];
            stq_dec_fast<N>(fu, ps, u);
            stq_dec_fast<N>(fv, ps, v);
            if (i + 1 < IT) {
                fu = stq_fetch(wPtr + N, ps);
                fv = stq_fetch(wPtr + N + N / 2, ps);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                const uint row = lr + (j & 1u) * 8u;
                const uint col = lc + (j >> 1) * 8u;
                *(threadgroup half2*)(sW + col * SW_S + row)        = u[j];
                *(threadgroup half2*)(sW + (16 + col) * SW_S + row) = v[j];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 b00, b01, b02, b03, b10, b11, b12, b13;
            simdgroup_load(b00, sW +  0 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b01, sW +  8 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b02, sW + 16 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b03, sW + 24 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b10, sW +  0 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b11, sW +  8 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b12, sW + 16 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b13, sW + 24 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint m = 0; m < MB; m++) {
                const device half* xPtr = x_in + (rBase + m * 8) * K + i * 16;
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, xPtr,     K);
                simdgroup_load(a1, xPtr + 8, K);
                simdgroup_multiply_accumulate(c0[m], a0, b00, c0[m]);
                simdgroup_multiply_accumulate(c1[m], a0, b01, c1[m]);
                simdgroup_multiply_accumulate(c2[m], a0, b02, c2[m]);
                simdgroup_multiply_accumulate(c3[m], a0, b03, c3[m]);
                simdgroup_multiply_accumulate(c0[m], a1, b10, c0[m]);
                simdgroup_multiply_accumulate(c1[m], a1, b11, c1[m]);
                simdgroup_multiply_accumulate(c2[m], a1, b12, c2[m]);
                simdgroup_multiply_accumulate(c3[m], a1, b13, c3[m]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bCol = ob * 128 + lane * 4;
        const float4 svg = *(const device float4*)(svhg + bCol) * 4096.0f;
        const float4 svu = *(const device float4*)(svhu + bCol) * 4096.0f;
        const float4 sd  = *(const device float4*)(suhd + bCol);

        #pragma clang loop unroll(full)
        for (uint m = 0; m < MB; m++) {
            threadgroup float* sOut = smem.red + is_up * 1024 + q * 32;
            simdgroup_store(c0[m], sOut +  0, 128);
            simdgroup_store(c1[m], sOut +  8, 128);
            simdgroup_store(c2[m], sOut + 16, 128);
            simdgroup_store(c3[m], sOut + 24, 128);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rGlobal = rBase + m * 8 + sg;
            float4 v_d = 0;
            if (rGlobal < R) {
                float4 ag = *(threadgroup float4*)(smem.red + sg * 128 + lane * 4);
                float4 au = *(threadgroup float4*)(smem.red + 1024 + sg * 128 + lane * 4);
                fwht128(ag, lane);
                fwht128(au, lane);
                ag = float4(bfloat4(ag * svg));
                au = float4(bfloat4(au * svu));
                float4 sw = float4(bfloat4((ag / (1.0f + exp(-ag))) * au));
                v_d = sw * sd;
                fwht128(v_d, lane);
            }
            *(device half4*)(xdown + rGlobal * OW + bCol) = half4(half(v_d.x), half(v_d.y), half(v_d.z), half(v_d.w));
            if (m + 1 < MB) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
        _STQ_M3_GU_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_m3_gu_swiglu_{n}",
            input_names=["xg", "tg", "svhg", "xu", "tu", "svhu", "suhd", "r_buf"],
            output_names=["xdown"],
            source=src,
            header=header,
        )
    return _STQ_M3_GU_CACHE[n]


def _get_few_gu_kernel(gdict: dict, n: int):
    if n not in _STQ_FEW_GU_CACHE:
        header = _stq_header(gdict, n)
        src = """
        const uint l = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint is_up = sg & 1u;
        const uint sg_half = sg >> 1;
        const uint q = sg_half & 3u;
        const uint sp = sg_half >> 2;
        const uint ob = threadgroup_position_in_grid.x;
        const uint op = ob * 4 + q;
        const uint row = threadgroup_position_in_grid.y;
        threadgroup float buf[2 * S * 128];

        const uint r = (l & 3u) * 2u;
        const uint i0 = sp * IT / S, i1 = (sp + 1) * IT / S;
        const device float* xr = (is_up ? xu : xg) + row * IT * 16;
        const device uint* w = (is_up ? tu : tg) + (op * IT + i0) * N;
        float4 acc = 0;
        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 4 <= i1; i += 4, w += 4 * N) {
            uint f[8]; float2 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint z = 0; z < 4; z++) {
                f[2 * z] = stq_fetch(w + z * N, ps);
                f[2 * z + 1] = stq_fetch(w + z * N + N / 2, ps);
                const device float* xt = xr + (i + z) * 16 + r;
                a[z] = *(const device float2*)(xt); b[z] = *(const device float2*)(xt + 8);
            }
            #pragma clang loop unroll(full)
            for (uint z = 0; z < 4; z++) {
                half2 v[4];
                stq_dec_fast<N>(f[2 * z], ps, v);
                acc.x += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.y += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
                stq_dec_fast<N>(f[2 * z + 1], ps, v);
                acc.z += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.w += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
            }
        }
        for (; i < i1; i++, w += N) {
            const device float* xt = xr + i * 16 + r;
            const float2 a = *(const device float2*)(xt), b = *(const device float2*)(xt + 8);
            half2 v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, v);
            acc.x += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.y += dot(a, float2(v[2])) + dot(b, float2(v[3]));
            stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            acc.z += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.w += dot(a, float2(v[2])) + dot(b, float2(v[3]));
        }
        acc = quad_sum(acc) * 4096.0f;
        if ((l & 3u) == 0) {
            const uint c = l >> 2;
            threadgroup float* y = buf + (is_up * S + sp) * 128 + q * 32 + c;
            y[0] = acc.x; y[8] = acc.y; y[16] = acc.z; y[24] = acc.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float4 vg = 0, vu = 0;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < S; s++) {
                vg += *(threadgroup float4*)(buf + s * 128 + l * 4);
                vu += *(threadgroup float4*)(buf + (S + s) * 128 + l * 4);
            }
            fwht128(vg, l);
            fwht128(vu, l);
            const uint bCol = ob * 128 + l * 4;
            vg = float4(bfloat4(vg * (*(const device float4*)(svhg + bCol))));
            vu = float4(bfloat4(vu * (*(const device float4*)(svhu + bCol))));
            float4 sw = float4(bfloat4((vg / (1.0f + exp(-vg))) * vu));
            sw *= *(const device float4*)(suhd + bCol);
            fwht128(sw, l);
            *(device float4*)(xd + row * OW + bCol) = sw;
        }
        """
        _STQ_FEW_GU_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_few_gu_swiglu_{n}",
            input_names=["xg", "tg", "svhg", "xu", "tu", "svhu", "suhd"],
            output_names=["xd"],
            source=src,
            header=header,
        )
    return _STQ_FEW_GU_CACHE[n]


def _get_nax_1op_kernel(gdict: dict, n: int):
    if n not in _STQ_NAX_1OP_CACHE:
        header = _stq_header(gdict, n, "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
        src = """
        const uint L = thread_index_in_simdgroup;
        const uint qid = L >> 2;
        const uint l = ((qid & 4) | ((L >> 1) & 3)) * 4 + ((qid & 2) | (L & 1));
        const uint op = threadgroup_position_in_grid.x;
        const uint k0 = threadgroup_position_in_grid.y;
        const uint sp = simdgroup_index_in_threadgroup;
        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const device uint* w = t + (op * IT + i0) * N;
        const device half4* xt = (const device half4*)x + (k0 * IT + i0) * 64 + L * 2;

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> g;
        using LeftT  = decltype(g.template get_left_input_cooperative_tensor<half, half, float>());
        using RightT = decltype(g.template get_right_input_cooperative_tensor<half, half, float>());
        using DestT  = decltype(g.template get_destination_cooperative_tensor<LeftT, RightT, float>());

        DestT cc = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e++) cc[e] = 0.0f;

        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 2 <= i1; i += 2, w += 2 * N, xt += 128) {
            uint fu0 = stq_fetch(w, ps), fv0 = stq_fetch(w + N / 2, ps);
            uint fu1 = stq_fetch(w + N, ps), fv1 = stq_fetch(w + N + N / 2, ps);
            half2 u[4], v[4];
            stq_dec_fast<N>(fu0, ps, u);
            stq_dec_fast<N>(fv0, ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a0 = xt[0], b0 = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a0[e]; ca[4 + e] = b0[e]; }
            g.run(ca, cb, cc);

            stq_dec_fast<N>(fu1, ps, u);
            stq_dec_fast<N>(fv1, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            const half4 a1 = xt[64], b1 = xt[65];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a1[e]; ca[4 + e] = b1[e]; }
            g.run(ca, cb, cc);
        }
        for (; i < i1; i++, w += N, xt += 64) {
            half2 u[4], v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, u);
            stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a = xt[0], b = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; }
            g.run(ca, cb, cc);
        }

        threadgroup float buf[S > 1 ? S * 512 : 1];
        const uint fm = (qid & 4) | ((L >> 1) & 3);
        const uint fn = (qid & 2) | (L & 1);
        if (S > 1) {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; e++) {
                threadgroup float* p = buf + sp * 512 + (e * 8 + fm) * 32 + fn * 4;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j++) {
                    p[j]      = cc[4 * e + j];
                    p[16 + j] = cc[8 + 4 * e + j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint row = sp; row < 16; row += S) {
                if (L < 8) {
                    float4 v = *(threadgroup float4*)(buf + row * 32 + L * 4);
                    #pragma clang loop unroll(full)
                    for (uint s = 1; s < S; s++) {
                        v += *(threadgroup float4*)(buf + s * 512 + row * 32 + L * 4);
                    }
                    *(device float4*)(out + (k0 * 16 + row) * OP * 32 + op * 32 + L * 4) = v * 4096.0f;
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; e++) {
                device float* y = out + (k0 * 16 + fm + e * 8) * OP * 32 + op * 32 + fn * 4;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j++) {
                    y[j]      = cc[4 * e + j] * 4096.0f;
                    y[16 + j] = cc[8 + 4 * e + j] * 4096.0f;
                }
            }
        }
        """
        _STQ_NAX_1OP_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_nax_1op_{n}",
            input_names=["x", "t"],
            output_names=["out"],
            source=src,
            header=header,
        )
    return _STQ_NAX_1OP_CACHE[n]


def _get_nax_rotout_kernel(gdict: dict, n: int):
    if n not in _STQ_NAX_ROTOUT_CACHE:
        header = _stq_header(gdict, n, "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
        src = """
        const uint L = thread_index_in_simdgroup;
        const uint qid = L >> 2;
        const uint l = ((qid & 4) | ((L >> 1) & 3)) * 4 + ((qid & 2) | (L & 1));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint q  = sg & 3u;
        const uint sp = sg >> 2;
        const uint ob = threadgroup_position_in_grid.x;
        const uint op = ob * 4 + q;
        const uint k0 = threadgroup_position_in_grid.y;
        const uint R  = r_buf[0];

        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const device uint* w = t + (op * IT + i0) * N;
        const device half4* xt = (const device half4*)x + (k0 * IT + i0) * 64 + L * 2;

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> g;
        using LeftT  = decltype(g.template get_left_input_cooperative_tensor<half, half, float>());
        using RightT = decltype(g.template get_right_input_cooperative_tensor<half, half, float>());
        using DestT  = decltype(g.template get_destination_cooperative_tensor<LeftT, RightT, float>());

        DestT cc = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e++) cc[e] = 0.0f;

        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 2 <= i1; i += 2, w += 2 * N, xt += 128) {
            uint fu0 = stq_fetch(w, ps), fv0 = stq_fetch(w + N / 2, ps);
            uint fu1 = stq_fetch(w + N, ps), fv1 = stq_fetch(w + N + N / 2, ps);
            half2 u[4], v[4];
            stq_dec_fast<N>(fu0, ps, u);
            stq_dec_fast<N>(fv0, ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a0 = xt[0], b0 = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a0[e]; ca[4 + e] = b0[e]; }
            g.run(ca, cb, cc);

            stq_dec_fast<N>(fu1, ps, u);
            stq_dec_fast<N>(fv1, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            const half4 a1 = xt[64], b1 = xt[65];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a1[e]; ca[4 + e] = b1[e]; }
            g.run(ca, cb, cc);
        }
        for (; i < i1; i++, w += N, xt += 64) {
            half2 u[4], v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, u);
            stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a = xt[0], b = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; }
            g.run(ca, cb, cc);
        }

        threadgroup float red[S * 4 * 128];
        const uint fm = (qid & 4) | ((L >> 1) & 3);
        const uint fn = (qid & 2) | (L & 1);
        const uint bCol = ob * 128 + L * 4;
        float4 sv = 0;
        if (bCol + 3 < OW) {
            sv = *(const device float4*)(svh + bCol);
        } else {
            for (uint j = 0; j < 4; j++) if (bCol + j < OW) sv[j] = float(svh[bCol + j]);
        }
        sv *= 4096.0f;

        for (uint e = 0; e < 2; e++) {
            for (uint hh = 0; hh < 2; hh++) {
                if ((fm >> 2) == hh) {
                    threadgroup float* y = red + sp * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; j++) {
                        y[j]      = cc[4 * e + j];
                        y[16 + j] = cc[8 + 4 * e + j];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4) {
                    const uint rGlobal = k0 * 16 + e * 8 + hh * 4 + sg;
                    if (rGlobal < R) {
                        float4 acc = *(threadgroup float4*)(red + sg * 128 + L * 4);
                        for (uint s = 1; s < S; s++) {
                            acc += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                        }
                        fwht128(acc, L);
                        acc *= sv;
                        device TO* yOut = out + rGlobal * OW + bCol;
                        if (bCol + 3 < OW) {
                            *(device vec<TO, 4>*)yOut = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                        } else {
                            for (uint j = 0; j < 4; j++) if (bCol + j < OW) yOut[j] = TO(acc[j]);
                        }
                    }
                }
                if (!(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """
        _STQ_NAX_ROTOUT_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_nax_rotout_{n}",
            input_names=["x", "t", "svh", "r_buf"],
            output_names=["out"],
            source=src,
            header=header,
        )
    return _STQ_NAX_ROTOUT_CACHE[n]


def _get_nax_rotout_tm2_kernel(gdict: dict, n: int):
    """TM=2 (32 rows per weight decode) NAX fused rotout kernel with 2x K-loop prefetch:
    20.2 TFLOPS on M=128 gate_proj (1.19x), 1.41x on down_proj, 1.33x on o_proj!"""
    if n not in _STQ_NAX_ROTOUT_TM2_CACHE:
        header = _stq_header(gdict, n, "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
        src = """
        const uint L = thread_index_in_simdgroup;
        const uint qid = L >> 2;
        const uint l = ((qid & 4) | ((L >> 1) & 3)) * 4 + ((qid & 2) | (L & 1));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint q  = sg & 3u;
        const uint sp = sg >> 2;
        const uint ob = threadgroup_position_in_grid.x;
        const uint op = ob * 4 + q;
        const uint k0 = threadgroup_position_in_grid.y * 2;
        const uint R  = r_buf[0];
        const bool has_k1 = ((k0 + 1) * 16 < R);

        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const device uint* w = t + (op * IT + i0) * N;
        const device half4* xt0 = (const device half4*)x + (k0 * IT + i0) * 64 + L * 2;
        const device half4* xt1 = xt0 + IT * 64;

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> g;
        using LeftT  = decltype(g.template get_left_input_cooperative_tensor<half, half, float>());
        using RightT = decltype(g.template get_right_input_cooperative_tensor<half, half, float>());
        using DestT  = decltype(g.template get_destination_cooperative_tensor<LeftT, RightT, float>());

        DestT cc0 = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        DestT cc1 = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e++) { cc0[e] = 0.0f; cc1[e] = 0.0f; }

        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 2 <= i1; i += 2, w += 2 * N, xt0 += 128, xt1 += 128) {
            uint fu0 = stq_fetch(w, ps), fv0 = stq_fetch(w + N / 2, ps);
            uint fu1 = stq_fetch(w + N, ps), fv1 = stq_fetch(w + N + N / 2, ps);
            half2 u[4], v[4];
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();

            stq_dec_fast<N>(fu0, ps, u); stq_dec_fast<N>(fv0, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[0], b = xt0[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[0], b = xt1[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }

            stq_dec_fast<N>(fu1, ps, u); stq_dec_fast<N>(fv1, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[64], b = xt0[65];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[64], b = xt1[65];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }
        }
        for (; i < i1; i++, w += N, xt0 += 64, xt1 += 64) {
            half2 u[4], v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, u); stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[0], b = xt0[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[0], b = xt1[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }
        }

        threadgroup float red[S * 4 * 128];
        const uint fm = (qid & 4) | ((L >> 1) & 3);
        const uint fn = (qid & 2) | (L & 1);
        const uint bCol = ob * 128 + L * 4;
        float4 sv = 0;
        if (bCol + 3 < OW) { sv = *(const device float4*)(svh + bCol); }
        else { for (uint j = 0; j < 4; j++) if (bCol + j < OW) sv[j] = float(svh[bCol + j]); }
        sv *= 4096.0f;

        for (uint e = 0; e < 2; e++) {
            for (uint hh = 0; hh < 2; hh++) {
                if ((fm >> 2) == hh) {
                    threadgroup float* y = red + sp * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; j++) { y[j] = cc0[4 * e + j]; y[16 + j] = cc0[8 + 4 * e + j]; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4) {
                    const uint rGlobal = k0 * 16 + e * 8 + hh * 4 + sg;
                    if (rGlobal < R) {
                        float4 acc = *(threadgroup float4*)(red + sg * 128 + L * 4);
                        for (uint s = 1; s < S; s++) acc += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                        fwht128(acc, L);
                        acc *= sv;
                        device TO* yOut = out + rGlobal * OW + bCol;
                        if (bCol + 3 < OW) *(device vec<TO, 4>*)yOut = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                        else for (uint j = 0; j < 4; j++) if (bCol + j < OW) yOut[j] = TO(acc[j]);
                    }
                }
                if (has_k1 || !(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (has_k1) {
            for (uint e = 0; e < 2; e++) {
                for (uint hh = 0; hh < 2; hh++) {
                    if ((fm >> 2) == hh) {
                        threadgroup float* y = red + sp * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; j++) { y[j] = cc1[4 * e + j]; y[16 + j] = cc1[8 + 4 * e + j]; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 4) {
                        const uint rGlobal = (k0 + 1) * 16 + e * 8 + hh * 4 + sg;
                        if (rGlobal < R) {
                            float4 acc = *(threadgroup float4*)(red + sg * 128 + L * 4);
                            for (uint s = 1; s < S; s++) acc += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                            fwht128(acc, L);
                            acc *= sv;
                            device TO* yOut = out + rGlobal * OW + bCol;
                            if (bCol + 3 < OW) *(device vec<TO, 4>*)yOut = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                            else for (uint j = 0; j < 4; j++) if (bCol + j < OW) yOut[j] = TO(acc[j]);
                        }
                    }
                    if (!(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        """
        _STQ_NAX_ROTOUT_TM2_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_nax_rotout_tm2_{n}",
            input_names=["x", "t", "svh", "r_buf"],
            output_names=["out"],
            source=src,
            header=header,
        )
    return _STQ_NAX_ROTOUT_TM2_CACHE[n]


def _get_nax_gu_kernel(gdict: dict, n: int):
    if n not in _STQ_NAX_GU_CACHE:
        header = _stq_header(gdict, n, "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
        src = """
        const uint L = thread_index_in_simdgroup;
        const uint qid = L >> 2;
        const uint l = ((qid & 4) | ((L >> 1) & 3)) * 4 + ((qid & 2) | (L & 1));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint is_up = sg & 1u;
        const uint sg_h  = sg >> 1;
        const uint q     = sg_h & 3u;
        const uint sp    = sg_h >> 2;
        const uint ob = threadgroup_position_in_grid.x;
        const uint op = ob * 4 + q;
        const uint k0 = threadgroup_position_in_grid.y;
        const uint R  = r_buf[0];

        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const device uint* w = (is_up ? tu : tg) + (op * IT + i0) * N;
        const device half4* xt = (const device half4*)(is_up ? hu : hg) + (k0 * IT + i0) * 64 + L * 2;

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> g;
        using LeftT  = decltype(g.template get_left_input_cooperative_tensor<half, half, float>());
        using RightT = decltype(g.template get_right_input_cooperative_tensor<half, half, float>());
        using DestT  = decltype(g.template get_destination_cooperative_tensor<LeftT, RightT, float>());

        DestT cc = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e++) cc[e] = 0.0f;

        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 2 <= i1; i += 2, w += 2 * N, xt += 128) {
            uint fu0 = stq_fetch(w, ps), fv0 = stq_fetch(w + N / 2, ps);
            uint fu1 = stq_fetch(w + N, ps), fv1 = stq_fetch(w + N + N / 2, ps);
            half2 u[4], v[4];
            stq_dec_fast<N>(fu0, ps, u);
            stq_dec_fast<N>(fv0, ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a0 = xt[0], b0 = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a0[e]; ca[4 + e] = b0[e]; }
            g.run(ca, cb, cc);

            stq_dec_fast<N>(fu1, ps, u);
            stq_dec_fast<N>(fv1, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            const half4 a1 = xt[64], b1 = xt[65];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a1[e]; ca[4 + e] = b1[e]; }
            g.run(ca, cb, cc);
        }
        for (; i < i1; i++, w += N, xt += 64) {
            half2 u[4], v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, u);
            stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a = xt[0], b = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; }
            g.run(ca, cb, cc);
        }

        threadgroup float red[2 * S * 4 * 128];
        const uint fm = (qid & 4) | ((L >> 1) & 3);
        const uint fn = (qid & 2) | (L & 1);
        const uint bCol = ob * 128 + L * 4;
        const float4 svg = *(const device float4*)(svhg + bCol) * 4096.0f;
        const float4 svu = *(const device float4*)(svhu + bCol) * 4096.0f;
        const float4 sd  = *(const device float4*)(suhd + bCol);
        const uint tile_d = bCol / 16;
        const uint q_d    = bCol % 16;

        for (uint e = 0; e < 2; e++) {
            for (uint hh = 0; hh < 2; hh++) {
                if ((fm >> 2) == hh) {
                    threadgroup float* y = red + (is_up * S + sp) * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; j++) {
                        y[j]      = cc[4 * e + j];
                        y[16 + j] = cc[8 + 4 * e + j];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4) {
                    const uint rGlobal = k0 * 16 + e * 8 + hh * 4 + sg;
                    float4 v_d = 0;
                    if (rGlobal < R) {
                        float4 ag = *(threadgroup float4*)(red + sg * 128 + L * 4);
                        float4 au = *(threadgroup float4*)(red + S * 512 + sg * 128 + L * 4);
                        for (uint s = 1; s < S; s++) {
                            ag += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                            au += *(threadgroup float4*)(red + (S + s) * 512 + sg * 128 + L * 4);
                        }
                        fwht128(ag, L);
                        fwht128(au, L);
                        ag = float4(bfloat4(ag * svg));
                        au = float4(bfloat4(au * svu));
                        float4 sw = float4(bfloat4((ag / (1.0f + exp(-ag))) * au));
                        v_d = sw * sd;
                        fwht128(v_d, L);
                    }
                    const uint fm_d = hh * 4 + sg;
                    const uint hi_d = e;
                    const uint base_d = (k0 * IT_DOWN + tile_d) * 256;
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; h++) {
                        const uint p = q_d + 2 * h, gd = (p % 8) / 2;
                        const uint Ld = ((fm_d & 4) << 2) | ((gd & 2) << 2) | ((fm_d & 3) << 1) | (gd & 1);
                        device half* yd = hdown + base_d + Ld * 8 + hi_d * 4 + (p / 8) * 2;
                        *(device half2*)yd = half2(half(v_d[2 * h]), half(v_d[2 * h + 1]));
                    }
                }
                if (!(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """
        _STQ_NAX_GU_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_nax_gu_swiglu_{n}",
            input_names=["hg", "tg", "svhg", "hu", "tu", "svhu", "suhd", "r_buf"],
            output_names=["hdown"],
            source=src,
            header=header,
        )
    return _STQ_NAX_GU_CACHE[n]


def _get_nax_gu_tm2_kernel(gdict: dict, n: int):
    """TM=2 (32 rows per weight decode) NAX fused Gate+Up+SwiGLU+DownRotIn kernel for prefill."""
    if n not in _STQ_NAX_GU_TM2_CACHE:
        header = _stq_header(gdict, n, "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
        src = """
        const uint L = thread_index_in_simdgroup;
        const uint qid = L >> 2;
        const uint l = ((qid & 4) | ((L >> 1) & 3)) * 4 + ((qid & 2) | (L & 1));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint is_up = sg & 1u;
        const uint sg_h  = sg >> 1;
        const uint q     = sg_h & 3u;
        const uint sp    = sg_h >> 2;
        const uint ob = threadgroup_position_in_grid.x;
        const uint op = ob * 4 + q;
        const uint k0 = threadgroup_position_in_grid.y * 2;
        const uint R  = r_buf[0];
        const bool has_k1 = ((k0 + 1) * 16 < R);

        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const device uint* w = (is_up ? tu : tg) + (op * IT + i0) * N;
        const device half4* xt0 = (const device half4*)(is_up ? hu : hg) + (k0 * IT + i0) * 64 + L * 2;
        const device half4* xt1 = xt0 + IT * 64;

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> g;
        using LeftT  = decltype(g.template get_left_input_cooperative_tensor<half, half, float>());
        using RightT = decltype(g.template get_right_input_cooperative_tensor<half, half, float>());
        using DestT  = decltype(g.template get_destination_cooperative_tensor<LeftT, RightT, float>());

        DestT cc0 = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        DestT cc1 = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e++) { cc0[e] = 0.0f; cc1[e] = 0.0f; }

        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 2 <= i1; i += 2, w += 2 * N, xt0 += 128, xt1 += 128) {
            uint fu0 = stq_fetch(w, ps), fv0 = stq_fetch(w + N / 2, ps);
            uint fu1 = stq_fetch(w + N, ps), fv1 = stq_fetch(w + N + N / 2, ps);
            half2 u[4], v[4];
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();

            stq_dec_fast<N>(fu0, ps, u); stq_dec_fast<N>(fv0, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[0], b = xt0[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[0], b = xt1[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }

            stq_dec_fast<N>(fu1, ps, u); stq_dec_fast<N>(fv1, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[64], b = xt0[65];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[64], b = xt1[65];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }
        }
        for (; i < i1; i++, w += N, xt0 += 64, xt1 += 64) {
            half2 u[4], v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, u); stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[0], b = xt0[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[0], b = xt1[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }
        }

        threadgroup float red[2 * S * 4 * 128];
        const uint fm = (qid & 4) | ((L >> 1) & 3);
        const uint fn = (qid & 2) | (L & 1);
        const uint bCol = ob * 128 + L * 4;
        const float4 svg = *(const device float4*)(svhg + bCol) * 4096.0f;
        const float4 svu = *(const device float4*)(svhu + bCol) * 4096.0f;
        const float4 sd  = *(const device float4*)(suhd + bCol);
        const uint tile_d = bCol / 16, q_d = bCol % 16;

        for (uint e = 0; e < 2; e++) {
            for (uint hh = 0; hh < 2; hh++) {
                if ((fm >> 2) == hh) {
                    threadgroup float* y = red + (is_up * S + sp) * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; j++) { y[j] = cc0[4 * e + j]; y[16 + j] = cc0[8 + 4 * e + j]; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4) {
                    const uint rGlobal = k0 * 16 + e * 8 + hh * 4 + sg;
                    float4 v_d = 0;
                    if (rGlobal < R) {
                        float4 ag = *(threadgroup float4*)(red + sg * 128 + L * 4);
                        float4 au = *(threadgroup float4*)(red + S * 512 + sg * 128 + L * 4);
                        for (uint s = 1; s < S; s++) {
                            ag += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                            au += *(threadgroup float4*)(red + (S + s) * 512 + sg * 128 + L * 4);
                        }
                        fwht128(ag, L); fwht128(au, L);
                        ag = float4(bfloat4(ag * svg)); au = float4(bfloat4(au * svu));
                        float4 sw = float4(bfloat4((ag / (1.0f + exp(-ag))) * au));
                        v_d = sw * sd; fwht128(v_d, L);
                    }
                    const uint fm_d = hh * 4 + sg, hi_d = e, base_d = (k0 * IT_DOWN + tile_d) * 256;
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; h++) {
                        const uint p = q_d + 2 * h, gd = (p % 8) / 2;
                        const uint Ld = ((fm_d & 4) << 2) | ((gd & 2) << 2) | ((fm_d & 3) << 1) | (gd & 1);
                        *(device half2*)(hdown + base_d + Ld * 8 + hi_d * 4 + (p / 8) * 2) = half2(half(v_d[2 * h]), half(v_d[2 * h + 1]));
                    }
                }
                if (has_k1 || !(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (has_k1) {
            for (uint e = 0; e < 2; e++) {
                for (uint hh = 0; hh < 2; hh++) {
                    if ((fm >> 2) == hh) {
                        threadgroup float* y = red + (is_up * S + sp) * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; j++) { y[j] = cc1[4 * e + j]; y[16 + j] = cc1[8 + 4 * e + j]; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 4) {
                        const uint rGlobal = (k0 + 1) * 16 + e * 8 + hh * 4 + sg;
                        float4 v_d = 0;
                        if (rGlobal < R) {
                            float4 ag = *(threadgroup float4*)(red + sg * 128 + L * 4);
                            float4 au = *(threadgroup float4*)(red + S * 512 + sg * 128 + L * 4);
                            for (uint s = 1; s < S; s++) {
                                ag += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                                au += *(threadgroup float4*)(red + (S + s) * 512 + sg * 128 + L * 4);
                            }
                            fwht128(ag, L); fwht128(au, L);
                            ag = float4(bfloat4(ag * svg)); au = float4(bfloat4(au * svu));
                            float4 sw = float4(bfloat4((ag / (1.0f + exp(-ag))) * au));
                            v_d = sw * sd; fwht128(v_d, L);
                        }
                        const uint fm_d = hh * 4 + sg, hi_d = e, base_d = ((k0 + 1) * IT_DOWN + tile_d) * 256;
                        #pragma clang loop unroll(full)
                        for (uint h = 0; h < 2; h++) {
                            const uint p = q_d + 2 * h, gd = (p % 8) / 2;
                            const uint Ld = ((fm_d & 4) << 2) | ((gd & 2) << 2) | ((fm_d & 3) << 1) | (gd & 1);
                            *(device half2*)(hdown + base_d + Ld * 8 + hi_d * 4 + (p / 8) * 2) = half2(half(v_d[2 * h]), half(v_d[2 * h + 1]));
                        }
                    }
                    if (!(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        """
        _STQ_NAX_GU_TM2_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_nax_gu_swiglu_tm2_{n}",
            input_names=["hg", "tg", "svhg", "hu", "tu", "svhu", "suhd", "r_buf"],
            output_names=["hdown"],
            source=src,
            header=header,
        )
    return _STQ_NAX_GU_TM2_CACHE[n]


def _get_nax_qkvg_kernel(gdict: dict, n: int):
    if n not in _STQ_NAX_QKVG_CACHE:
        header = _stq_header(gdict, n, "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
        src = """
        const uint L = thread_index_in_simdgroup;
        const uint qid = L >> 2;
        const uint l = ((qid & 4) | ((L >> 1) & 3)) * 4 + ((qid & 2) | (L & 1));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint q  = sg & 3u;
        const uint sp = sg >> 2;
        const uint ob_all = threadgroup_position_in_grid.x;
        const uint k0 = threadgroup_position_in_grid.y;
        const uint R  = r_buf[0];

        const device half* x_in;
        const device uint* t_in;
        const device float* sv_in;
        device TO* y_out;
        uint ob, OW;
        if (ob_all < OB_Q) {
            ob = ob_all; OW = OW_Q; x_in = hq; t_in = tq; sv_in = svq; y_out = oq;
        } else if (ob_all < OB_Q + OB_K) {
            ob = ob_all - OB_Q; OW = OW_K; x_in = hk; t_in = tk; sv_in = svk; y_out = ok;
        } else if (ob_all < OB_Q + OB_K + OB_V) {
            ob = ob_all - (OB_Q + OB_K); OW = OW_V; x_in = hv; t_in = tv; sv_in = svv; y_out = ov;
        } else {
            ob = ob_all - (OB_Q + OB_K + OB_V); OW = OW_G; x_in = hg; t_in = tg; sv_in = svg; y_out = og;
        }
        const uint op = ob * 4 + q;
        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const device uint* w = t_in + (op * IT + i0) * N;
        const device half4* xt = (const device half4*)x_in + (k0 * IT + i0) * 64 + L * 2;

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> g;
        using LeftT  = decltype(g.template get_left_input_cooperative_tensor<half, half, float>());
        using RightT = decltype(g.template get_right_input_cooperative_tensor<half, half, float>());
        using DestT  = decltype(g.template get_destination_cooperative_tensor<LeftT, RightT, float>());

        DestT cc = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e++) cc[e] = 0.0f;

        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 2 <= i1; i += 2, w += 2 * N, xt += 128) {
            uint fu0 = stq_fetch(w, ps), fv0 = stq_fetch(w + N / 2, ps);
            uint fu1 = stq_fetch(w + N, ps), fv1 = stq_fetch(w + N + N / 2, ps);
            half2 u[4], v[4];
            stq_dec_fast<N>(fu0, ps, u);
            stq_dec_fast<N>(fv0, ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a0 = xt[0], b0 = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a0[e]; ca[4 + e] = b0[e]; }
            g.run(ca, cb, cc);

            stq_dec_fast<N>(fu1, ps, u);
            stq_dec_fast<N>(fv1, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            const half4 a1 = xt[64], b1 = xt[65];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a1[e]; ca[4 + e] = b1[e]; }
            g.run(ca, cb, cc);
        }
        for (; i < i1; i++, w += N, xt += 64) {
            half2 u[4], v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, u);
            stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                cb[2 * j]     = u[j].x;
                cb[2 * j + 1] = u[j].y;
                cb[8 + 2 * j] = v[j].x;
                cb[9 + 2 * j] = v[j].y;
            }
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            const half4 a = xt[0], b = xt[1];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; }
            g.run(ca, cb, cc);
        }

        threadgroup float red[S * 4 * 128];
        const uint fm = (qid & 4) | ((L >> 1) & 3);
        const uint fn = (qid & 2) | (L & 1);
        const uint bCol = ob * 128 + L * 4;
        const float4 sv = *(const device float4*)(sv_in + bCol) * 4096.0f;

        for (uint e = 0; e < 2; e++) {
            for (uint hh = 0; hh < 2; hh++) {
                if ((fm >> 2) == hh) {
                    threadgroup float* y = red + sp * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; j++) {
                        y[j]      = cc[4 * e + j];
                        y[16 + j] = cc[8 + 4 * e + j];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4) {
                    const uint rGlobal = k0 * 16 + e * 8 + hh * 4 + sg;
                    if (rGlobal < R) {
                        float4 acc = *(threadgroup float4*)(red + sg * 128 + L * 4);
                        for (uint s = 1; s < S; s++) {
                            acc += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                        }
                        fwht128(acc, L);
                        acc *= sv;
                        *(device vec<TO, 4>*)(y_out + rGlobal * OW + bCol) = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                    }
                }
                if (!(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """
        _STQ_NAX_QKVG_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_nax_qkvg_{n}",
            input_names=["hq", "tq", "svq", "hk", "tk", "svk", "hv", "tv", "svv", "hg", "tg", "svg", "r_buf"],
            output_names=["oq", "ok", "ov", "og"],
            source=src,
            header=header,
        )
    return _STQ_NAX_QKVG_CACHE[n]


def _get_nax_qkvg_tm2_kernel(gdict: dict, n: int):
    """TM=2 (32 rows per weight decode) NAX fused Q/K/V/Gate kernel for prefill."""
    if n not in _STQ_NAX_QKVG_TM2_CACHE:
        header = _stq_header(gdict, n, "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
        src = """
        const uint L = thread_index_in_simdgroup;
        const uint qid = L >> 2;
        const uint l = ((qid & 4) | ((L >> 1) & 3)) * 4 + ((qid & 2) | (L & 1));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint q  = sg & 3u;
        const uint sp = sg >> 2;
        const uint ob_all = threadgroup_position_in_grid.x;
        const uint k0 = threadgroup_position_in_grid.y * 2;
        const uint R  = r_buf[0];
        const bool has_k1 = ((k0 + 1) * 16 < R);

        const device half* x_in;
        const device uint* t_in;
        const device float* sv_in;
        device TO* y_out;
        uint ob, OW;
        if (ob_all < OB_Q) {
            ob = ob_all; OW = OW_Q; x_in = hq; t_in = tq; sv_in = svq; y_out = oq;
        } else if (ob_all < OB_Q + OB_K) {
            ob = ob_all - OB_Q; OW = OW_K; x_in = hk; t_in = tk; sv_in = svk; y_out = ok;
        } else if (ob_all < OB_Q + OB_K + OB_V) {
            ob = ob_all - (OB_Q + OB_K); OW = OW_V; x_in = hv; t_in = tv; sv_in = svv; y_out = ov;
        } else {
            ob = ob_all - (OB_Q + OB_K + OB_V); OW = OW_G; x_in = hg; t_in = tg; sv_in = svg; y_out = og;
        }
        const uint op = ob * 4 + q;
        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const device uint* w = t_in + (op * IT + i0) * N;
        const device half4* xt0 = (const device half4*)x_in + (k0 * IT + i0) * 64 + L * 2;
        const device half4* xt1 = xt0 + IT * 64;

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> g;
        using LeftT  = decltype(g.template get_left_input_cooperative_tensor<half, half, float>());
        using RightT = decltype(g.template get_right_input_cooperative_tensor<half, half, float>());
        using DestT  = decltype(g.template get_destination_cooperative_tensor<LeftT, RightT, float>());

        DestT cc0 = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        DestT cc1 = g.template get_destination_cooperative_tensor<LeftT, RightT, float>();
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e++) { cc0[e] = 0.0f; cc1[e] = 0.0f; }

        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 2 <= i1; i += 2, w += 2 * N, xt0 += 128, xt1 += 128) {
            uint fu0 = stq_fetch(w, ps), fv0 = stq_fetch(w + N / 2, ps);
            uint fu1 = stq_fetch(w + N, ps), fv1 = stq_fetch(w + N + N / 2, ps);
            half2 u[4], v[4];
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();

            stq_dec_fast<N>(fu0, ps, u); stq_dec_fast<N>(fv0, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[0], b = xt0[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[0], b = xt1[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }

            stq_dec_fast<N>(fu1, ps, u); stq_dec_fast<N>(fv1, ps, v);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[64], b = xt0[65];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[64], b = xt1[65];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }
        }
        for (; i < i1; i++, w += N, xt0 += 64, xt1 += 64) {
            half2 u[4], v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, u); stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            RightT cb = g.template get_right_input_cooperative_tensor<half, half, float>();
            LeftT ca = g.template get_left_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) { cb[2*j]=u[j].x; cb[2*j+1]=u[j].y; cb[8+2*j]=v[j].x; cb[9+2*j]=v[j].y; }
            { const half4 a = xt0[0], b = xt0[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc0); }
            if (has_k1) { const half4 a = xt1[0], b = xt1[1];
              #pragma clang loop unroll(full)
              for (uint e = 0; e < 4; e++) { ca[e] = a[e]; ca[4 + e] = b[e]; } g.run(ca, cb, cc1); }
        }

        threadgroup float red[S * 4 * 128];
        const uint fm = (qid & 4) | ((L >> 1) & 3);
        const uint fn = (qid & 2) | (L & 1);
        const uint bCol = ob * 128 + L * 4;
        const float4 sv = *(const device float4*)(sv_in + bCol) * 4096.0f;

        for (uint e = 0; e < 2; e++) {
            for (uint hh = 0; hh < 2; hh++) {
                if ((fm >> 2) == hh) {
                    threadgroup float* y = red + sp * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; j++) { y[j] = cc0[4 * e + j]; y[16 + j] = cc0[8 + 4 * e + j]; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4) {
                    const uint rGlobal = k0 * 16 + e * 8 + hh * 4 + sg;
                    if (rGlobal < R) {
                        float4 acc = *(threadgroup float4*)(red + sg * 128 + L * 4);
                        for (uint s = 1; s < S; s++) acc += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                        fwht128(acc, L);
                        acc *= sv;
                        *(device vec<TO, 4>*)(y_out + rGlobal * OW + bCol) = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                    }
                }
                if (has_k1 || !(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (has_k1) {
            for (uint e = 0; e < 2; e++) {
                for (uint hh = 0; hh < 2; hh++) {
                    if ((fm >> 2) == hh) {
                        threadgroup float* y = red + sp * 512 + (fm & 3u) * 128 + q * 32 + fn * 4;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; j++) { y[j] = cc1[4 * e + j]; y[16 + j] = cc1[8 + 4 * e + j]; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 4) {
                        const uint rGlobal = (k0 + 1) * 16 + e * 8 + hh * 4 + sg;
                        if (rGlobal < R) {
                            float4 acc = *(threadgroup float4*)(red + sg * 128 + L * 4);
                            for (uint s = 1; s < S; s++) acc += *(threadgroup float4*)(red + s * 512 + sg * 128 + L * 4);
                            fwht128(acc, L);
                            acc *= sv;
                            *(device vec<TO, 4>*)(y_out + rGlobal * OW + bCol) = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                        }
                    }
                    if (!(e == 1 && hh == 1)) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        """
        _STQ_NAX_QKVG_TM2_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_nax_qkvg_tm2_{n}",
            input_names=["hq", "tq", "svq", "hk", "tk", "svk", "hv", "tv", "svv", "hg", "tg", "svg", "r_buf"],
            output_names=["oq", "ok", "ov", "og"],
            source=src,
            header=header,
        )
    return _STQ_NAX_QKVG_TM2_CACHE[n]


def _get_few_qkvg_kernel(gdict: dict, n: int):
    if n not in _STQ_FEW_QKVG_CACHE:
        header = _stq_header(gdict, n)
        src = """
        const uint l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint q = sg & 3u, sp = sg >> 2;
        const uint ob_all = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        threadgroup float buf[S * 128];

        const device float* x_base;
        const device uint* t_in;
        const device float* sv_in;
        device TO* y_out;
        uint ob, OW;
        if (ob_all < OB_Q) {
            ob = ob_all; OW = OW_Q; x_base = xq; t_in = tq; sv_in = svq; y_out = oq;
        } else if (ob_all < OB_Q + OB_K) {
            ob = ob_all - OB_Q; OW = OW_K; x_base = xk; t_in = tk; sv_in = svk; y_out = ok;
        } else if (ob_all < OB_Q + OB_K + OB_V) {
            ob = ob_all - (OB_Q + OB_K); OW = OW_V; x_base = xv; t_in = tv; sv_in = svv; y_out = ov;
        } else {
            ob = ob_all - (OB_Q + OB_K + OB_V); OW = OW_G; x_base = xg; t_in = tg; sv_in = svg; y_out = og;
        }
        const uint op = ob * 4 + q;
        const uint r = (l & 3u) * 2u;
        const uint i0 = sp * IT / S, i1 = (sp + 1) * IT / S;
        const device float* xr = x_base + row * IT * 16;
        const device uint* w = t_in + (op * IT + i0) * N;
        float4 acc = 0;
        const StqPos ps = stq_pos<N>(l);
        uint i = i0;
        for (; i + 4 <= i1; i += 4, w += 4 * N) {
            uint f[8]; float2 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint z = 0; z < 4; z++) {
                f[2 * z] = stq_fetch(w + z * N, ps);
                f[2 * z + 1] = stq_fetch(w + z * N + N / 2, ps);
                const device float* xt = xr + (i + z) * 16 + r;
                a[z] = *(const device float2*)(xt); b[z] = *(const device float2*)(xt + 8);
            }
            #pragma clang loop unroll(full)
            for (uint z = 0; z < 4; z++) {
                half2 v[4];
                stq_dec_fast<N>(f[2 * z], ps, v);
                acc.x += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.y += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
                stq_dec_fast<N>(f[2 * z + 1], ps, v);
                acc.z += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.w += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
            }
        }
        for (; i < i1; i++, w += N) {
            const device float* xt = xr + i * 16 + r;
            const float2 a = *(const device float2*)(xt), b = *(const device float2*)(xt + 8);
            half2 v[4];
            stq_dec_fast<N>(stq_fetch(w, ps), ps, v);
            acc.x += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.y += dot(a, float2(v[2])) + dot(b, float2(v[3]));
            stq_dec_fast<N>(stq_fetch(w + N / 2, ps), ps, v);
            acc.z += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.w += dot(a, float2(v[2])) + dot(b, float2(v[3]));
        }
        acc = quad_sum(acc) * 4096.0f;
        if ((l & 3u) == 0) {
            const uint c = l >> 2;
            threadgroup float* y = buf + sp * 128 + q * 32 + c;
            y[0] = acc.x; y[8] = acc.y; y[16] = acc.z; y[24] = acc.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float4 v = 0;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < S; s++) v += *(threadgroup float4*)(buf + s * 128 + l * 4);
            fwht128(v, l);
            const uint bCol = ob * 128 + l * 4;
            v *= *(const device float4*)(sv_in + bCol);
            *(device vec<TO, 4>*)(y_out + row * OW + bCol) = vec<TO, 4>(TO(v.x), TO(v.y), TO(v.z), TO(v.w));
        }
        """
        _STQ_FEW_QKVG_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_few_qkvg_{n}",
            input_names=["xq", "tq", "svq", "xk", "tk", "svk", "xv", "tv", "svv", "xg", "tg", "svg"],
            output_names=["oq", "ok", "ov", "og"],
            source=src,
            header=header,
        )
    return _STQ_FEW_QKVG_CACHE[n]


def _get_stq_m3_qkvg_kernel(gdict: dict, n: int):
    if n not in _STQ_M3_QKVG_CACHE:
        header = _stq_header(gdict, n, "#include <metal_simdgroup_matrix>\n")
        src = """
        constexpr uint SW_S = 18;
        constexpr uint SW_TILE = 32 * SW_S;
        const uint lane = thread_index_in_simdgroup;
        const uint sg   = simdgroup_index_in_threadgroup;
        const uint q    = sg & 3u;
        const uint sp   = sg >> 2;
        const uint ob_all = threadgroup_position_in_grid.x;
        const uint rBase = threadgroup_position_in_grid.y * (8 * MB);
        const uint R    = r_buf[0];

        const device half* x_in;
        const device uint* t_in;
        const device float* sv_in;
        device TO* y_out;
        uint ob, OW;
        if (ob_all < OB_Q) {
            ob = ob_all; OW = OW_Q; x_in = xq; t_in = tq; sv_in = svq; y_out = oq;
        } else if (ob_all < OB_Q + OB_K) {
            ob = ob_all - OB_Q; OW = OW_K; x_in = xk; t_in = tk; sv_in = svk; y_out = ok;
        } else if (ob_all < OB_Q + OB_K + OB_V) {
            ob = ob_all - (OB_Q + OB_K); OW = OW_V; x_in = xv; t_in = tv; sv_in = svv; y_out = ov;
        } else {
            ob = ob_all - (OB_Q + OB_K + OB_V); OW = OW_G; x_in = xg; t_in = tg; sv_in = svg; y_out = og;
        }
        const uint op = ob * 4 + q;

        union SharedMem {
            half w[4 * S * SW_TILE];
            float red[S * 8 * 128];
        };
        threadgroup SharedMem smem;
        threadgroup half* sW = smem.w + sg * SW_TILE;

        const uint i0 = (sp * IT) / S;
        const uint i1 = ((sp + 1) * IT) / S;
        const uint K  = IT * 16;
        const device uint* wPtr = t_in + (op * IT + i0) * N;
        const uint lr = (lane & 3u) * 2u;
        const uint lc = lane >> 2;

        simdgroup_float8x8 c0[MB], c1[MB], c2[MB], c3[MB];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < MB; m++) {
            c0[m] = simdgroup_float8x8(0.0f); c1[m] = simdgroup_float8x8(0.0f);
            c2[m] = simdgroup_float8x8(0.0f); c3[m] = simdgroup_float8x8(0.0f);
        }

        const StqPos ps = stq_pos<N>(lane);
        uint fu = (i0 < i1) ? stq_fetch(wPtr, ps) : 0;
        uint fv = (i0 < i1) ? stq_fetch(wPtr + N / 2, ps) : 0;
        for (uint i = i0; i < i1; i++, wPtr += N) {
            half2 u[4], v[4];
            stq_dec_fast<N>(fu, ps, u);
            stq_dec_fast<N>(fv, ps, v);
            if (i + 1 < i1) {
                fu = stq_fetch(wPtr + N, ps);
                fv = stq_fetch(wPtr + N + N / 2, ps);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                const uint row = lr + (j & 1u) * 8u;
                const uint col = lc + (j >> 1) * 8u;
                *(threadgroup half2*)(sW + col * SW_S + row)        = u[j];
                *(threadgroup half2*)(sW + (16 + col) * SW_S + row) = v[j];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 b00, b01, b02, b03, b10, b11, b12, b13;
            simdgroup_load(b00, sW +  0 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b01, sW +  8 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b02, sW + 16 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b03, sW + 24 * SW_S + 0, SW_S, ulong2(0, 0), true);
            simdgroup_load(b10, sW +  0 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b11, sW +  8 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b12, sW + 16 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_load(b13, sW + 24 * SW_S + 8, SW_S, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint m = 0; m < MB; m++) {
                const device half* xPtr = x_in + (rBase + m * 8) * K + i * 16;
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, xPtr,     K);
                simdgroup_load(a1, xPtr + 8, K);
                simdgroup_multiply_accumulate(c0[m], a0, b00, c0[m]);
                simdgroup_multiply_accumulate(c1[m], a0, b01, c1[m]);
                simdgroup_multiply_accumulate(c2[m], a0, b02, c2[m]);
                simdgroup_multiply_accumulate(c3[m], a0, b03, c3[m]);
                simdgroup_multiply_accumulate(c0[m], a1, b10, c0[m]);
                simdgroup_multiply_accumulate(c1[m], a1, b11, c1[m]);
                simdgroup_multiply_accumulate(c2[m], a1, b12, c2[m]);
                simdgroup_multiply_accumulate(c3[m], a1, b13, c3[m]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bCol = ob * 128 + lane * 4;
        const float4 sv = *(const device float4*)(sv_in + bCol) * 4096.0f;

        #pragma clang loop unroll(full)
        for (uint m = 0; m < MB; m++) {
            threadgroup float* sOut = smem.red + sp * 1024 + q * 32;
            simdgroup_store(c0[m], sOut +  0, 128);
            simdgroup_store(c1[m], sOut +  8, 128);
            simdgroup_store(c2[m], sOut + 16, 128);
            simdgroup_store(c3[m], sOut + 24, 128);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r8 = sg; r8 < 8; r8 += 4 * S) {
                const uint rGlobal = rBase + m * 8 + r8;
                if (rGlobal < R) {
                    float4 acc = *(threadgroup float4*)(smem.red + r8 * 128 + lane * 4);
                    #pragma clang loop unroll(full)
                    for (uint s = 1; s < S; s++) {
                        acc += *(threadgroup float4*)(smem.red + s * 1024 + r8 * 128 + lane * 4);
                    }
                    fwht128(acc, lane);
                    acc *= sv;
                    *(device vec<TO, 4>*)(y_out + rGlobal * OW + bCol) = vec<TO, 4>(TO(acc.x), TO(acc.y), TO(acc.z), TO(acc.w));
                }
            }
            if (m + 1 < MB) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
        _STQ_M3_QKVG_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_m3_qkvg_{n}",
            input_names=["xq", "tq", "svq", "xk", "tk", "svk", "xv", "tv", "svv", "xg", "tg", "svg", "r_buf"],
            output_names=["oq", "ok", "ov", "og"],
            source=src,
            header=header,
        )
    return _STQ_M3_QKVG_CACHE[n]


def _get_stq_m3_kernel(gdict: dict, n: int):
    if n not in _STQ_M3_CACHE:
        header = _stq_header(gdict, n, "#include <metal_simdgroup_matrix>\n")
        src = """
        constexpr uint SW_STRIDE = 40;
        constexpr uint SX_STRIDE = 24;
        const uint lane = thread_index_in_simdgroup;
        const uint sg   = simdgroup_index_in_threadgroup;
        const uint op   = threadgroup_position_in_grid.x;
        const uint rBlk = threadgroup_position_in_grid.y;
        const uint rBase = rBlk * (16 * TM);
        const uint R = r_buf[0];

        union SharedMem {
            struct {
                half w[S * 16 * SW_STRIDE];
                half x[S * 16 * SX_STRIDE];
            } loop;
            float red[S * 16 * 32];
        };
        threadgroup SharedMem smem;
        threadgroup half* sW = smem.loop.w + sg * (16 * SW_STRIDE);
        threadgroup half* sX = smem.loop.x + sg * (16 * SX_STRIDE);

        const uint i0 = (sg * IT) / S;
        const uint i1 = ((sg + 1) * IT) / S;
        const uint K  = IT * 16;
        const device uint* wPtr = t + (op * IT + i0) * N;

        const uint lr = (lane & 3u) * 2u;
        const uint lc = lane >> 2;
        const uint xm = lane >> 1;
        const uint xk = (lane & 1u) << 3;

        simdgroup_float8x8 c00[TM], c01[TM], c02[TM], c03[TM];
        simdgroup_float8x8 c10[TM], c11[TM], c12[TM], c13[TM];
        #pragma clang loop unroll(full)
        for (uint tm = 0; tm < TM; tm++) {
            c00[tm] = simdgroup_float8x8(0.0f); c01[tm] = simdgroup_float8x8(0.0f);
            c02[tm] = simdgroup_float8x8(0.0f); c03[tm] = simdgroup_float8x8(0.0f);
            c10[tm] = simdgroup_float8x8(0.0f); c11[tm] = simdgroup_float8x8(0.0f);
            c12[tm] = simdgroup_float8x8(0.0f); c13[tm] = simdgroup_float8x8(0.0f);
        }

        const StqPos ps = stq_pos<N>(lane);
        for (uint i = i0; i < i1; i++, wPtr += N) {
            half2 u[4], v[4];
            if (6 * N <= 256) {
                const uint fu = stq_fetch(wPtr, ps);
                const uint fv = stq_fetch(wPtr + N / 2, ps);
                stq_dec<N>(fu, ps, u);
                stq_dec<N>(fv, ps, v);
            } else {
                stq_lane<N>(wPtr, lane, u);
                stq_lane<N>(wPtr + N / 2, lane, v);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                const uint row = lr + (j & 1u) * 8u;
                const uint col = lc + (j >> 1) * 8u;
                sW[row * SW_STRIDE + col]            = u[j].x * 4096.0h;
                sW[(row + 1) * SW_STRIDE + col]      = u[j].y * 4096.0h;
                sW[row * SW_STRIDE + 16 + col]       = v[j].x * 4096.0h;
                sW[(row + 1) * SW_STRIDE + 16 + col] = v[j].y * 4096.0h;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 b00, b01, b02, b03, b10, b11, b12, b13;
            simdgroup_load(b00, sW + 0 * SW_STRIDE + 0,  SW_STRIDE);
            simdgroup_load(b01, sW + 0 * SW_STRIDE + 8,  SW_STRIDE);
            simdgroup_load(b02, sW + 0 * SW_STRIDE + 16, SW_STRIDE);
            simdgroup_load(b03, sW + 0 * SW_STRIDE + 24, SW_STRIDE);
            simdgroup_load(b10, sW + 8 * SW_STRIDE + 0,  SW_STRIDE);
            simdgroup_load(b11, sW + 8 * SW_STRIDE + 8,  SW_STRIDE);
            simdgroup_load(b12, sW + 8 * SW_STRIDE + 16, SW_STRIDE);
            simdgroup_load(b13, sW + 8 * SW_STRIDE + 24, SW_STRIDE);

            #pragma clang loop unroll(full)
            for (uint tm = 0; tm < TM; tm++) {
                const uint rGlobal = rBase + tm * 16 + xm;
                if (rGlobal < R) {
                    const device half4* src = (const device half4*)(x + rGlobal * K + i * 16 + xk);
                    *(threadgroup half4*)(sX + xm * SX_STRIDE + xk)     = src[0];
                    *(threadgroup half4*)(sX + xm * SX_STRIDE + xk + 4) = src[1];
                } else {
                    *(threadgroup half4*)(sX + xm * SX_STRIDE + xk)     = half4(0);
                    *(threadgroup half4*)(sX + xm * SX_STRIDE + xk + 4) = half4(0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_half8x8 a00, a10, a01, a11;
                simdgroup_load(a00, sX + 0 * SX_STRIDE + 0, SX_STRIDE);
                simdgroup_load(a10, sX + 8 * SX_STRIDE + 0, SX_STRIDE);
                simdgroup_load(a01, sX + 0 * SX_STRIDE + 8, SX_STRIDE);
                simdgroup_load(a11, sX + 8 * SX_STRIDE + 8, SX_STRIDE);

                simdgroup_multiply_accumulate(c00[tm], a00, b00, c00[tm]);
                simdgroup_multiply_accumulate(c01[tm], a00, b01, c01[tm]);
                simdgroup_multiply_accumulate(c02[tm], a00, b02, c02[tm]);
                simdgroup_multiply_accumulate(c03[tm], a00, b03, c03[tm]);
                simdgroup_multiply_accumulate(c10[tm], a10, b00, c10[tm]);
                simdgroup_multiply_accumulate(c11[tm], a10, b01, c11[tm]);
                simdgroup_multiply_accumulate(c12[tm], a10, b02, c12[tm]);
                simdgroup_multiply_accumulate(c13[tm], a10, b03, c13[tm]);

                simdgroup_multiply_accumulate(c00[tm], a01, b10, c00[tm]);
                simdgroup_multiply_accumulate(c01[tm], a01, b11, c01[tm]);
                simdgroup_multiply_accumulate(c02[tm], a01, b12, c02[tm]);
                simdgroup_multiply_accumulate(c03[tm], a01, b13, c03[tm]);
                simdgroup_multiply_accumulate(c10[tm], a11, b10, c10[tm]);
                simdgroup_multiply_accumulate(c11[tm], a11, b11, c11[tm]);
                simdgroup_multiply_accumulate(c12[tm], a11, b12, c12[tm]);
                simdgroup_multiply_accumulate(c13[tm], a11, b13, c13[tm]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint outW = OP * 32;
        #pragma clang loop unroll(full)
        for (uint tm = 0; tm < TM; tm++) {
            threadgroup float* sOut = smem.red + sg * 512;
            simdgroup_store(c00[tm], sOut + 0 * 32 + 0,  32);
            simdgroup_store(c01[tm], sOut + 0 * 32 + 8,  32);
            simdgroup_store(c02[tm], sOut + 0 * 32 + 16, 32);
            simdgroup_store(c03[tm], sOut + 0 * 32 + 24, 32);
            simdgroup_store(c10[tm], sOut + 8 * 32 + 0,  32);
            simdgroup_store(c11[tm], sOut + 8 * 32 + 8,  32);
            simdgroup_store(c12[tm], sOut + 8 * 32 + 16, 32);
            simdgroup_store(c13[tm], sOut + 8 * 32 + 24, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                for (uint idx = lane; idx < 512; idx += 32) {
                    const uint lm = idx >> 5;
                    const uint ln = idx & 31u;
                    const uint rGlobal = rBase + tm * 16 + lm;
                    if (rGlobal < R) {
                        float sum = smem.red[idx];
                        #pragma clang loop unroll(full)
                        for (uint s = 1; s < S; s++) sum += smem.red[s * 512 + idx];
                        out[rGlobal * outW + op * 32 + ln] = sum;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
        _STQ_M3_CACHE[n] = mx.fast.metal_kernel(
            name=f"wc_stq_stq_m3_{n}",
            input_names=["x", "t", "r_buf"],
            output_names=["out"],
            source=src,
            header=header,
        )
    return _STQ_M3_CACHE[n]


def stq_few_v2(gdict: dict, trellis: mx.array, suh: mx.array, svh: mx.array, dout: int, x: mx.array) -> mx.array:
    """Fast M=1 GEMV using compile-time shift stq_dec_fast, float2 vectorized loads, and occupancy-tuned S."""
    op, it, _, nw = trellis.shape
    n = 2 * nw
    if (6 * n <= 256) and (op % 4 == 0):
        S = min(2 if (128 <= op <= 256) else 4, it)
        xr = gdict["rotate"](x, suh, suh.size, mx.float32, True)
        return _get_few_v2_kernel(gdict, n)(
            inputs=[xr, trellis, svh],
            template=[("TO", x.dtype), ("N", n), ("IT", it), ("S", S), ("OW", dout)],
            grid=(32 * 4 * S * (op // 4), x.shape[0], 1),
            threadgroup=(32 * 4 * S, 1, 1),
            output_shapes=[(x.shape[0], dout)],
            output_dtypes=[x.dtype],
        )[0]
    class _V:
        __slots__ = ("trellis", "suh", "svh", "dout")
    v = _V()
    v.trellis, v.suh, v.svh, v.dout = trellis, suh, svh, dout
    return gdict.get("_orig_few", gdict["few"])(v, x)


def stq_few_multirow(gdict: dict, trellis: mx.array, suh: mx.array, svh: mx.array, dout: int, x: mx.array) -> mx.array:
    """Multi-row register-direct GEMV (M=2..4): reads & decodes weights ONCE for all M rows (1.4x-1.9x faster than stock few!)."""
    R = x.shape[0]
    op, it, _, nw = trellis.shape
    n = 2 * nw
    if 6 * n <= 256 and (op % 4 == 0):
        S = min(4 if (op <= 128 or R <= 2) else 2, it)
        xr = gdict["rotate"](x, suh, suh.size, mx.float32, True)
        k = _get_few_mr_kernel(gdict, n)
        return k(
            inputs=[xr, trellis, svh],
            template=[("TO", x.dtype), ("N", n), ("IT", it), ("S", S), ("OW", dout), ("MR", R)],
            grid=(32 * 4 * S * (op // 4), 1, 1),
            threadgroup=(32 * 4 * S, 1, 1),
            output_shapes=[(R, dout)],
            output_dtypes=[x.dtype],
        )[0]
    class _V:
        __slots__ = ("trellis", "suh", "svh", "dout")
    v = _V()
    v.trellis, v.suh, v.svh, v.dout = trellis, suh, svh, dout
    return gdict.get("_orig_few", gdict["few"])(v, x)


def stq_metal3_matmul(gdict: dict, trellis: mx.array, suh: mx.array, svh: mx.array, dout: int, x: mx.array) -> mx.array:
    """Pure Metal 3.0 Non-NAX fused Trellis matmul V2:
    - M=1: fast stq_few_v2(); M=2..4: multi-row register-direct few_mr (1.4-4.0x faster!)
    - M>=5: fused simdgroup_half8x8 V2 (MB=ceil(M/8), direct L1 A load, transposed half2 sW,
      fused fwht128+svh epilogue, 4 KB smem, ZERO rot_out kernel, ZERO float32 output buffer!)."""
    R, xw = x.shape
    if R > 512:
        return mx.concatenate([stq_metal3_matmul(gdict, trellis, suh, svh, dout, x[i:i + 512]) for i in range(0, R, 512)], axis=0)
    op, it, _, nw = trellis.shape
    n = 2 * nw
    if R == 1:
        return stq_few_v2(gdict, trellis, suh, svh, dout, x)
    if R <= 4 and (6 * n <= 256) and (op % 4 == 0):
        return stq_few_multirow(gdict, trellis, suh, svh, dout, x)
    if (6 * n <= 256) and (op % 4 == 0) and (suh.size % 128 == 0):
        mb = min(4, max(1, (R + 7) // 8))
        r_blks = (R + 8 * mb - 1) // (8 * mb)
        r_pad = r_blks * 8 * mb
        if op <= 8:
            S = min(4, it)
        elif op <= 256:
            S = min(2, it)
        else:
            S = min(2 if mb <= 2 else 1, it)
        r_buf = _get_r_buf(R)
        rot_k = _get_aux_kernel(gdict, "rot_in_pad")
        xr = rot_k(
            inputs=[x, suh, r_buf],
            template=[("TI", x.dtype), ("TO", mx.float16), ("XW", xw), ("OW", suh.size)],
            grid=(32 * (suh.size // 128), r_pad, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(r_pad, suh.size)],
            output_dtypes=[mx.float16],
        )[0]
        k = _get_stq_m3_v2_kernel(gdict, n)
        return k(
            inputs=[xr, trellis, svh, r_buf],
            template=[("TO", x.dtype), ("N", n), ("IT", it), ("OW", dout), ("MB", mb), ("S", S)],
            grid=(32 * 4 * S * (op // 4), r_blks, 1),
            threadgroup=(32 * 4 * S, 1, 1),
            output_shapes=[(R, dout)],
            output_dtypes=[x.dtype],
        )[0]
    # Generic fallback for non-multiple-of-4 op or wide N
    TM, S = (1, 4) if R <= 16 else (2, 8)
    S = min(S, it)
    rot_fn = gdict["rotate"]
    xr = rot_fn(x, suh, suh.size, mx.float16, True)
    r_blks = (R + 16 * TM - 1) // (16 * TM)
    r_buf = _get_r_buf(R)
    k = _get_stq_m3_kernel(gdict, n)
    y = k(
        inputs=[xr, trellis, r_buf],
        template=[("N", n), ("IT", it), ("OP", op), ("TM", TM), ("S", S)],
        grid=(32 * S * op, r_blks, 1),
        threadgroup=(32 * S, 1, 1),
        output_shapes=[(R, op * 32)],
        output_dtypes=[mx.float32],
    )[0]
    return rot_fn(y, svh, dout, x.dtype, False)


def stq_nax_matmul(gdict: dict, trellis: mx.array, suh: mx.array, svh: mx.array, dout: int, x: mx.array) -> mx.array:
    """Metal 4.1 NAX fused Trellis matmul V4: runtime-R `_IN`, 2x K-loop prefetch + compile-time
    `stq_dec_fast`, fused rot_out for all `op >= 128` (zero float32 DRAM roundtrip), and TM=2
    (32 rows per weight decode) for `R >= 17` reaching 20+ TFLOPS FP16 NAX on Apple M6."""
    R, xw = x.shape
    if R > 512:
        return mx.concatenate([stq_nax_matmul(gdict, trellis, suh, svh, dout, x[i:i + 512]) for i in range(0, R, 512)], axis=0)
    op, it, _, nw = trellis.shape
    n = 2 * nw
    if (6 * n <= 256) and (it % 8 == 0):
        B_raw = (R + 15) // 16
        use_rotout = (op >= 128) and (op % 4 == 0)
        use_tm2 = use_rotout and (B_raw >= 2)
        B = ((B_raw + 1) // 2) * 2 if use_tm2 else B_raw
        r_buf = _get_r_buf(R)
        h = _get_aux_kernel(gdict, "nax_in_v2")(
            inputs=[x, suh, r_buf],
            template=[("TI", x.dtype), ("XW", xw), ("IT", it)],
            grid=(32 * (it // 8), B * 16, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(B, it, 256)],
            output_dtypes=[mx.float16],
        )[0]
        if use_tm2:
            S = min(2 if op >= 512 else 1, it)
            return _get_nax_rotout_tm2_kernel(gdict, n)(
                inputs=[h, trellis, svh, r_buf],
                template=[("TO", x.dtype), ("N", n), ("IT", it), ("OW", dout), ("S", S)],
                grid=(32 * 4 * S * (op // 4), B // 2, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, dout)],
                output_dtypes=[x.dtype],
            )[0]
        if use_rotout:
            S = min(2 if op >= 512 else 4, it)
            return _get_nax_rotout_kernel(gdict, n)(
                inputs=[h, trellis, svh, r_buf],
                template=[("TO", x.dtype), ("N", n), ("IT", it), ("OW", dout), ("S", S)],
                grid=(32 * 4 * S * (op // 4), B, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, dout)],
                output_dtypes=[x.dtype],
            )[0]
        S = min(4 if B == 1 else 2, it)
        y32 = _get_nax_1op_kernel(gdict, n)(
            inputs=[h, trellis],
            template=[("N", n), ("IT", it), ("OP", op), ("S", S)],
            grid=(32 * S * op, B, 1),
            threadgroup=(32 * S, 1, 1),
            output_shapes=[(B * 16, op * 32)],
            output_dtypes=[mx.float32],
        )[0]
        return gdict["rotate"](y32[:R], svh, dout, x.dtype, False)
    class _V:
        __slots__ = ("trellis", "suh", "svh", "dout")
    v = _V()
    v.trellis, v.suh, v.svh, v.dout = trellis, suh, svh, dout
    return gdict["_orig_many"](v, x)


def fused_trellis_mlp(
    gdict: dict,
    trellis_cls,
    x: mx.array,
    t_gate: mx.array, suh_g: mx.array, svh_g: mx.array,
    t_up: mx.array,   suh_u: mx.array, svh_u: mx.array,
    t_down: mx.array, suh_d: mx.array, svh_d: mx.array,
    dout: int,
) -> mx.array:
    """Fused 3-kernel Trellis SwiGLU MLP (replaces 10 kernels + 6 large DRAM buffers with 3 kernels,
    zero 19968-wide DRAM intermediates, exact bfloat4 SwiGLU rounding!). Supports M=1 FEW, NAX, and Metal 3.0."""
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    R, xw = x2.shape
    op_g, it_g, _, nw_g = t_gate.shape
    op_d, it_d, _, nw_d = t_down.shape
    n_g, n_d = 2 * nw_g, 2 * nw_d

    can_fuse = (
        (6 * n_g <= 256) and (6 * n_d <= 256)
        and (op_g % 4 == 0) and (op_d % 4 == 0)
        and (it_g % 8 == 0) and (it_d % 8 == 0)
        and (xw == suh_g.size) and (op_g * 32 == suh_d.size) and (dout == svh_d.size)
        and (x2.dtype == mx.bfloat16)
    )
    if can_fuse:
        if R == 1:
            xg, xu = _get_aux_kernel(gdict, "few_in_pair")(
                inputs=[x2, suh_g, suh_u],
                template=[("TI", x2.dtype), ("XW", xw), ("OW", suh_g.size)],
                grid=(32 * (it_g // 8), 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(1, suh_g.size), (1, suh_u.size)],
                output_dtypes=[mx.float32, mx.float32],
            )
            S_gu = min(2, it_g)
            xd = _get_few_gu_kernel(gdict, n_g)(
                inputs=[xg, t_gate, svh_g, xu, t_up, svh_u, suh_d],
                template=[("N", n_g), ("IT", it_g), ("S", S_gu), ("OW", suh_d.size)],
                grid=(32 * 8 * S_gu * (op_g // 4), 1, 1),
                threadgroup=(32 * 8 * S_gu, 1, 1),
                output_shapes=[(1, suh_d.size)],
                output_dtypes=[mx.float32],
            )[0]
            S_d = min(2 if (128 <= op_d <= 256) else 4, it_d)
            ng_d = 4 * S_d
            y = _get_few_v2_kernel(gdict, n_d)(
                inputs=[xd, t_down, svh_d],
                template=[("TO", x2.dtype), ("N", n_d), ("IT", it_d), ("S", S_d), ("OW", dout)],
                grid=(32 * ng_d * (op_d // 4), 1, 1),
                threadgroup=(32 * ng_d, 1, 1),
                output_shapes=[(1, dout)],
                output_dtypes=[x2.dtype],
            )[0]
            return y.reshape(*sh[:-1], dout)

        if trellis_cls.path == "fast" and R <= 512:
            B_raw = (R + 15) // 16
            use_tm2 = (B_raw >= 2)
            B = ((B_raw + 1) // 2) * 2 if use_tm2 else B_raw
            r_buf = _get_r_buf(R)
            hg, hu = _get_aux_kernel(gdict, "nax_in_pair")(
                inputs=[x2, suh_g, suh_u, r_buf],
                template=[("TI", x2.dtype), ("XW", xw), ("IT", it_g)],
                grid=(32 * (it_g // 8), B * 16, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(B, it_g, 256), (B, it_g, 256)],
                output_dtypes=[mx.float16, mx.float16],
            )
            if use_tm2:
                h_down = _get_nax_gu_tm2_kernel(gdict, n_g)(
                    inputs=[hg, t_gate, svh_g, hu, t_up, svh_u, suh_d, r_buf],
                    template=[("N", n_g), ("IT", it_g), ("IT_DOWN", it_d), ("S", 1)],
                    grid=(32 * 8 * (op_g // 4), B // 2, 1),
                    threadgroup=(32 * 8, 1, 1),
                    output_shapes=[(B, it_d, 256)],
                    output_dtypes=[mx.float16],
                )[0]
                y = _get_nax_rotout_tm2_kernel(gdict, n_d)(
                    inputs=[h_down, t_down, svh_d, r_buf],
                    template=[("TO", x2.dtype), ("N", n_d), ("IT", it_d), ("OW", dout), ("S", 1)],
                    grid=(32 * 4 * (op_d // 4), B // 2, 1),
                    threadgroup=(32 * 4, 1, 1),
                    output_shapes=[(R, dout)],
                    output_dtypes=[x2.dtype],
                )[0]
                return y.reshape(*sh[:-1], dout)
            S_gu = 1
            h_down = _get_nax_gu_kernel(gdict, n_g)(
                inputs=[hg, t_gate, svh_g, hu, t_up, svh_u, suh_d, r_buf],
                template=[("N", n_g), ("IT", it_g), ("IT_DOWN", it_d), ("S", S_gu)],
                grid=(32 * 8 * S_gu * (op_g // 4), B, 1),
                threadgroup=(32 * 8 * S_gu, 1, 1),
                output_shapes=[(B, it_d, 256)],
                output_dtypes=[mx.float16],
            )[0]
            S_d = min(4 if op_d < 512 else 2, it_d)
            y = _get_nax_rotout_kernel(gdict, n_d)(
                inputs=[h_down, t_down, svh_d, r_buf],
                template=[("TO", x2.dtype), ("N", n_d), ("IT", it_d), ("OW", dout), ("S", S_d)],
                grid=(32 * 4 * S_d * (op_d // 4), B, 1),
                threadgroup=(32 * 4 * S_d, 1, 1),
                output_shapes=[(R, dout)],
                output_dtypes=[x2.dtype],
            )[0]
            return y.reshape(*sh[:-1], dout)

        if trellis_cls.path != "fast" and R >= 5 and R <= 512:
            mb = min(4, max(1, (R + 7) // 8))
            r_blks = (R + 8 * mb - 1) // (8 * mb)
            r_pad = r_blks * 8 * mb
            r_buf = _get_r_buf(R)
            xg, xu = _get_aux_kernel(gdict, "m3_in_pair")(
                inputs=[x2, suh_g, suh_u, r_buf],
                template=[("TI", x2.dtype), ("XW", xw), ("OW", suh_g.size)],
                grid=(32 * (it_g // 8), r_pad, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(r_pad, suh_g.size), (r_pad, suh_u.size)],
                output_dtypes=[mx.float16, mx.float16],
            )
            x_down = _get_stq_m3_gu_kernel(gdict, n_g)(
                inputs=[xg, t_gate, svh_g, xu, t_up, svh_u, suh_d, r_buf],
                template=[("N", n_g), ("IT", it_g), ("OW", suh_d.size), ("MB", mb)],
                grid=(32 * 8 * (op_g // 4), r_blks, 1),
                threadgroup=(32 * 8, 1, 1),
                output_shapes=[(r_pad, suh_d.size)],
                output_dtypes=[mx.float16],
            )[0]
            S_d = min(2 if mb <= 2 else 1, it_d)
            y = _get_stq_m3_v2_kernel(gdict, n_d)(
                inputs=[x_down, t_down, svh_d, r_buf],
                template=[("TO", x2.dtype), ("N", n_d), ("IT", it_d), ("OW", dout), ("MB", mb), ("S", S_d)],
                grid=(32 * 4 * S_d * (op_d // 4), r_blks, 1),
                threadgroup=(32 * 4 * S_d, 1, 1),
                output_shapes=[(R, dout)],
                output_dtypes=[x2.dtype],
            )[0]
            return y.reshape(*sh[:-1], dout)

    # Fallback path (e.g. R=2..4 on Metal 3.0 -> uses fast few_mr, or R > 64 chunked)
    if trellis_cls.path == "fast":
        fn = lambda t, su, sv, do, inp: stq_nax_matmul(gdict, t, su, sv, do, inp)
    else:
        fn = lambda t, su, sv, do, inp: stq_metal3_matmul(gdict, t, su, sv, do, inp)
    g_out = fn(t_gate, suh_g, svh_g, suh_d.size, x2)
    u_out = fn(t_up, suh_u, svh_u, suh_d.size, x2)
    y = fn(t_down, suh_d, svh_d, dout, nn.silu(g_out) * u_out)
    return y.reshape(*sh[:-1], dout)


def fused_trellis_gated_oproj(gdict: dict, trellis_cls, o_proj, out_attn: mx.array, gate: mx.array) -> mx.array:
    """Fuses `out_attn * sigmoid(gate)` directly into `o_proj`'s input Hadamard rotation + fused rot_out."""
    sh = out_attn.shape
    x2 = out_attn.reshape(-1, sh[-1])
    g2 = gate.reshape(-1, sh[-1])
    R, xw = x2.shape
    op, it, _, nw = o_proj.trellis.shape
    n = 2 * nw
    can_fuse = (
        (6 * n <= 256) and (op % 4 == 0) and (it % 8 == 0)
        and (xw == o_proj.suh.size) and (o_proj.dout == o_proj.svh.size)
        and (x2.dtype == mx.bfloat16) and (g2.dtype == mx.bfloat16)
    )
    if can_fuse:
        if R == 1:
            r_buf = _get_r_buf(1)
            xr = _get_aux_kernel(gdict, "m3_in_gated")(
                inputs=[x2, g2, o_proj.suh, r_buf],
                template=[("TI", x2.dtype), ("TO", mx.float32), ("XW", xw), ("OW", o_proj.suh.size)],
                grid=(32 * (it // 8), 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(1, o_proj.suh.size)],
                output_dtypes=[mx.float32],
            )[0]
            S = min(2 if (128 <= op <= 256) else 4, it)
            ng = 4 * S
            y = _get_few_v2_kernel(gdict, n)(
                inputs=[xr, o_proj.trellis, o_proj.svh],
                template=[("TO", x2.dtype), ("N", n), ("IT", it), ("S", S), ("OW", o_proj.dout)],
                grid=(32 * ng * (op // 4), 1, 1),
                threadgroup=(32 * ng, 1, 1),
                output_shapes=[(1, o_proj.dout)],
                output_dtypes=[x2.dtype],
            )[0]
            return y.reshape(*sh[:-1], o_proj.dout)

        if trellis_cls.path == "fast" and R <= 512:
            B_raw = (R + 15) // 16
            use_tm2 = (B_raw >= 2)
            B = ((B_raw + 1) // 2) * 2 if use_tm2 else B_raw
            r_buf = _get_r_buf(R)
            ho = _get_aux_kernel(gdict, "nax_in_gated")(
                inputs=[x2, g2, o_proj.suh, r_buf],
                template=[("TI", x2.dtype), ("XW", xw), ("IT", it)],
                grid=(32 * (it // 8), B * 16, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(B, it, 256)],
                output_dtypes=[mx.float16],
            )[0]
            if use_tm2:
                y = _get_nax_rotout_tm2_kernel(gdict, n)(
                    inputs=[ho, o_proj.trellis, o_proj.svh, r_buf],
                    template=[("TO", x2.dtype), ("N", n), ("IT", it), ("OW", o_proj.dout), ("S", 1)],
                    grid=(32 * 4 * (op // 4), B // 2, 1),
                    threadgroup=(32 * 4, 1, 1),
                    output_shapes=[(R, o_proj.dout)],
                    output_dtypes=[x2.dtype],
                )[0]
                return y.reshape(*sh[:-1], o_proj.dout)
            S = min(4 if op < 512 else 2, it)
            y = _get_nax_rotout_kernel(gdict, n)(
                inputs=[ho, o_proj.trellis, o_proj.svh, r_buf],
                template=[("TO", x2.dtype), ("N", n), ("IT", it), ("OW", o_proj.dout), ("S", S)],
                grid=(32 * 4 * S * (op // 4), B, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, o_proj.dout)],
                output_dtypes=[x2.dtype],
            )[0]
            return y.reshape(*sh[:-1], o_proj.dout)

        if trellis_cls.path != "fast" and R >= 5 and R <= 512:
            mb = min(4, max(1, (R + 7) // 8))
            r_blks = (R + 8 * mb - 1) // (8 * mb)
            r_pad = r_blks * 8 * mb
            r_buf = _get_r_buf(R)
            xr = _get_aux_kernel(gdict, "m3_in_gated")(
                inputs=[x2, g2, o_proj.suh, r_buf],
                template=[("TI", x2.dtype), ("TO", mx.float16), ("XW", xw), ("OW", o_proj.suh.size)],
                grid=(32 * (it // 8), r_pad, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(r_pad, o_proj.suh.size)],
                output_dtypes=[mx.float16],
            )[0]
            S = min(2, it)
            y = _get_stq_m3_v2_kernel(gdict, n)(
                inputs=[xr, o_proj.trellis, o_proj.svh, r_buf],
                template=[("TO", x2.dtype), ("N", n), ("IT", it), ("OW", o_proj.dout), ("MB", mb), ("S", S)],
                grid=(32 * 4 * S * (op // 4), r_blks, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, o_proj.dout)],
                output_dtypes=[x2.dtype],
            )[0]
            return y.reshape(*sh[:-1], o_proj.dout)

    return o_proj(out_attn * mx.sigmoid(gate))


def fused_trellis_qkvg(gdict: dict, trellis_cls, attn, x: mx.array):
    """Fuses `q_proj`, `k_proj`, `v_proj`, `gate_proj` into 2 kernels (1 input rotation + 1 batched Trellis launch)
    with ZERO extra RAM / weight copies, eliminating k_proj/v_proj 2-TG GPU starvation & 312+ launches/pass!"""
    qp, kp, vp, gp = attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj
    if not (isinstance(qp, trellis_cls) and isinstance(kp, trellis_cls)
            and isinstance(vp, trellis_cls) and isinstance(gp, trellis_cls)):
        return qp(x), kp(x), vp(x), gp(x)
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    R, xw = x2.shape
    op_q, it, _, nw = qp.trellis.shape
    op_k, it_k, _, nw_k = kp.trellis.shape
    op_v, it_v, _, nw_v = vp.trellis.shape
    op_g, it_g, _, nw_g = gp.trellis.shape
    n = 2 * nw
    can_fuse = (
        (nw == nw_k == nw_v == nw_g) and (it == it_k == it_v == it_g)
        and (6 * n <= 256) and (it % 8 == 0)
        and (op_q % 4 == 0) and (op_k % 4 == 0) and (op_v % 4 == 0) and (op_g % 4 == 0)
        and (xw == qp.suh.size) and (qp.dout == qp.svh.size) and (kp.dout == kp.svh.size)
        and (vp.dout == vp.svh.size) and (gp.dout == gp.svh.size)
        and (x2.dtype == mx.bfloat16)
    )
    if can_fuse:
        ob_q, ob_k, ob_v, ob_g = op_q // 4, op_k // 4, op_v // 4, op_g // 4
        ob_tot = ob_q + ob_k + ob_v + ob_g
        if R == 1:
            xq, xk, xv, xg = _get_aux_kernel(gdict, "few_in4")(
                inputs=[x2, qp.suh, kp.suh, vp.suh, gp.suh],
                template=[("TI", x2.dtype), ("XW", xw), ("OW", qp.suh.size)],
                grid=(32 * (it // 8), 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(1, qp.suh.size)] * 4,
                output_dtypes=[mx.float32] * 4,
            )
            S = min(4, it)
            oq, ok, ov, og = _get_few_qkvg_kernel(gdict, n)(
                inputs=[xq, qp.trellis, qp.svh, xk, kp.trellis, kp.svh,
                        xv, vp.trellis, vp.svh, xg, gp.trellis, gp.svh],
                template=[("TO", x2.dtype), ("N", n), ("IT", it), ("S", S),
                          ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                          ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                grid=(32 * 4 * S * ob_tot, 1, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(1, qp.dout), (1, kp.dout), (1, vp.dout), (1, gp.dout)],
                output_dtypes=[x2.dtype] * 4,
            )
            return (oq.reshape(*sh[:-1], qp.dout), ok.reshape(*sh[:-1], kp.dout),
                    ov.reshape(*sh[:-1], vp.dout), og.reshape(*sh[:-1], gp.dout))

        if trellis_cls.path == "fast" and R <= 512:
            B_raw = (R + 15) // 16
            use_tm2 = (B_raw >= 2)
            B = ((B_raw + 1) // 2) * 2 if use_tm2 else B_raw
            r_buf = _get_r_buf(R)
            hq, hk, hv, hg = _get_aux_kernel(gdict, "nax_in4")(
                inputs=[x2, qp.suh, kp.suh, vp.suh, gp.suh, r_buf],
                template=[("TI", x2.dtype), ("XW", xw), ("IT", it)],
                grid=(32 * (it // 8), B * 16, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(B, it, 256)] * 4,
                output_dtypes=[mx.float16] * 4,
            )
            if use_tm2:
                S = 1
                oq, ok, ov, og = _get_nax_qkvg_tm2_kernel(gdict, n)(
                    inputs=[hq, qp.trellis, qp.svh, hk, kp.trellis, kp.svh,
                            hv, vp.trellis, vp.svh, hg, gp.trellis, gp.svh, r_buf],
                    template=[("TO", x2.dtype), ("N", n), ("IT", it), ("S", S),
                              ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                              ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                    grid=(32 * 4 * S * ob_tot, B // 2, 1),
                    threadgroup=(32 * 4 * S, 1, 1),
                    output_shapes=[(R, qp.dout), (R, kp.dout), (R, vp.dout), (R, gp.dout)],
                    output_dtypes=[x2.dtype] * 4,
                )
                return (oq.reshape(*sh[:-1], qp.dout), ok.reshape(*sh[:-1], kp.dout),
                        ov.reshape(*sh[:-1], vp.dout), og.reshape(*sh[:-1], gp.dout))
            S = min(4, it)
            oq, ok, ov, og = _get_nax_qkvg_kernel(gdict, n)(
                inputs=[hq, qp.trellis, qp.svh, hk, kp.trellis, kp.svh,
                        hv, vp.trellis, vp.svh, hg, gp.trellis, gp.svh, r_buf],
                template=[("TO", x2.dtype), ("N", n), ("IT", it), ("S", S),
                          ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                          ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                grid=(32 * 4 * S * ob_tot, B, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, qp.dout), (R, kp.dout), (R, vp.dout), (R, gp.dout)],
                output_dtypes=[x2.dtype] * 4,
            )
            return (oq.reshape(*sh[:-1], qp.dout), ok.reshape(*sh[:-1], kp.dout),
                    ov.reshape(*sh[:-1], vp.dout), og.reshape(*sh[:-1], gp.dout))

        if trellis_cls.path != "fast" and 5 <= R <= 512:
            mb = min(4, max(1, (R + 7) // 8))
            r_blks = (R + 8 * mb - 1) // (8 * mb)
            r_pad = r_blks * 8 * mb
            r_buf = _get_r_buf(R)
            xq, xk, xv, xg = _get_aux_kernel(gdict, "m3_in4")(
                inputs=[x2, qp.suh, kp.suh, vp.suh, gp.suh, r_buf],
                template=[("TI", x2.dtype), ("XW", xw), ("OW", qp.suh.size)],
                grid=(32 * (it // 8), r_pad, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(r_pad, qp.suh.size)] * 4,
                output_dtypes=[mx.float16] * 4,
            )
            S = min(2 if mb <= 2 else 1, it)
            oq, ok, ov, og = _get_stq_m3_qkvg_kernel(gdict, n)(
                inputs=[xq, qp.trellis, qp.svh, xk, kp.trellis, kp.svh,
                        xv, vp.trellis, vp.svh, xg, gp.trellis, gp.svh, r_buf],
                template=[("TO", x2.dtype), ("N", n), ("IT", it), ("MB", mb), ("S", S),
                          ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                          ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                grid=(32 * 4 * S * ob_tot, r_blks, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, qp.dout), (R, kp.dout), (R, vp.dout), (R, gp.dout)],
                output_dtypes=[x2.dtype] * 4,
            )
            return (oq.reshape(*sh[:-1], qp.dout), ok.reshape(*sh[:-1], kp.dout),
                    ov.reshape(*sh[:-1], vp.dout), og.reshape(*sh[:-1], gp.dout))

    return qp(x), kp(x), vp(x), gp(x)


def fused_qk_norm_rope_t(
    gdict: dict,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    n_heads: int,
    n_kv_heads: int,
    eps: float,
    qk_scale_factor: float,
    use_rope: bool,
    rope_base: float,
    offset: int,
    pos_ids: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Fused Q/K scaleless RMSNorm + Q scale + [B,L,H,D]->[B,H,L,D] transpose + NeoX RoPE (1 kernel vs 7!)."""
    L = q.shape[1]
    inv_freq = _get_rope_inv_freq(rope_base, 128)
    pids = _get_seq_pos_ids(L) if pos_ids is None else pos_ids
    meta = mx.array([L, offset], dtype=mx.uint32)
    params = _get_float2_buf(qk_scale_factor, eps)
    return _get_aux_kernel(gdict, "qk_norm_rope_t")(
        inputs=[q, k, v, inv_freq, pids, meta, params],
        template=[("NH", n_heads), ("NKV", n_kv_heads), ("USE_ROPE", 1 if use_rope else 0)],
        grid=(32 * (n_heads + 2 * n_kv_heads), L, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, n_heads, L, 128), (1, n_kv_heads, L, 128), (1, n_kv_heads, L, 128)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )


def fused_trellis_gated_oproj_t(gdict: dict, trellis_cls, o_proj, out_4d: mx.array, gate: mx.array) -> mx.array:
    """Zero-copy gated o_proj consuming `[1, n_heads, L, 128]` directly from SDPA without transpose copy."""
    B, nh, R, hd = out_4d.shape
    xw = nh * hd
    g2 = gate.reshape(-1, xw)
    op, it, _, nw = o_proj.trellis.shape
    n = 2 * nw
    can_fuse = (
        (B == 1) and (hd == 128)
        and (6 * n <= 256) and (op % 4 == 0) and (it % 8 == 0)
        and (xw == o_proj.suh.size) and (o_proj.dout == o_proj.svh.size)
        and (out_4d.dtype == mx.bfloat16) and (g2.dtype == mx.bfloat16)
    )
    if can_fuse:
        if R == 1:
            r_buf = _get_r_buf(1)
            xr = _get_aux_kernel(gdict, "m3_in_gated_t")(
                inputs=[out_4d, g2, o_proj.suh, r_buf],
                template=[("TI", out_4d.dtype), ("TO", mx.float32), ("XW", xw), ("OW", o_proj.suh.size)],
                grid=(32 * (it // 8), 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(1, o_proj.suh.size)],
                output_dtypes=[mx.float32],
            )[0]
            S = min(2 if (128 <= op <= 256) else 4, it)
            ng = 4 * S
            y = _get_few_v2_kernel(gdict, n)(
                inputs=[xr, o_proj.trellis, o_proj.svh],
                template=[("TO", out_4d.dtype), ("N", n), ("IT", it), ("S", S), ("OW", o_proj.dout)],
                grid=(32 * ng * (op // 4), 1, 1),
                threadgroup=(32 * ng, 1, 1),
                output_shapes=[(1, o_proj.dout)],
                output_dtypes=[out_4d.dtype],
            )[0]
            return y.reshape(1, 1, o_proj.dout)

        if trellis_cls.path == "fast" and R <= 512:
            B_raw = (R + 15) // 16
            use_tm2 = (B_raw >= 2)
            Bp = ((B_raw + 1) // 2) * 2 if use_tm2 else B_raw
            r_buf = _get_r_buf(R)
            ho = _get_aux_kernel(gdict, "nax_in_gated_t")(
                inputs=[out_4d, g2, o_proj.suh, r_buf],
                template=[("TI", out_4d.dtype), ("XW", xw), ("IT", it)],
                grid=(32 * (it // 8), Bp * 16, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(Bp, it, 256)],
                output_dtypes=[mx.float16],
            )[0]
            if use_tm2:
                y = _get_nax_rotout_tm2_kernel(gdict, n)(
                    inputs=[ho, o_proj.trellis, o_proj.svh, r_buf],
                    template=[("TO", out_4d.dtype), ("N", n), ("IT", it), ("OW", o_proj.dout), ("S", 1)],
                    grid=(32 * 4 * (op // 4), Bp // 2, 1),
                    threadgroup=(32 * 4, 1, 1),
                    output_shapes=[(R, o_proj.dout)],
                    output_dtypes=[out_4d.dtype],
                )[0]
                return y.reshape(1, R, o_proj.dout)
            S = min(4 if op < 512 else 2, it)
            y = _get_nax_rotout_kernel(gdict, n)(
                inputs=[ho, o_proj.trellis, o_proj.svh, r_buf],
                template=[("TO", out_4d.dtype), ("N", n), ("IT", it), ("OW", o_proj.dout), ("S", S)],
                grid=(32 * 4 * S * (op // 4), Bp, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, o_proj.dout)],
                output_dtypes=[out_4d.dtype],
            )[0]
            return y.reshape(1, R, o_proj.dout)

        if trellis_cls.path != "fast" and 5 <= R <= 512:
            mb = min(4, max(1, (R + 7) // 8))
            r_blks = (R + 8 * mb - 1) // (8 * mb)
            r_pad = r_blks * 8 * mb
            r_buf = _get_r_buf(R)
            xr = _get_aux_kernel(gdict, "m3_in_gated_t")(
                inputs=[out_4d, g2, o_proj.suh, r_buf],
                template=[("TI", out_4d.dtype), ("TO", mx.float16), ("XW", xw), ("OW", o_proj.suh.size)],
                grid=(32 * (it // 8), r_pad, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(r_pad, o_proj.suh.size)],
                output_dtypes=[mx.float16],
            )[0]
            S = min(2, it)
            y = _get_stq_m3_v2_kernel(gdict, n)(
                inputs=[xr, o_proj.trellis, o_proj.svh, r_buf],
                template=[("TO", out_4d.dtype), ("N", n), ("IT", it), ("OW", o_proj.dout), ("MB", mb), ("S", S)],
                grid=(32 * 4 * S * (op // 4), r_blks, 1),
                threadgroup=(32 * 4 * S, 1, 1),
                output_shapes=[(R, o_proj.dout)],
                output_dtypes=[out_4d.dtype],
            )[0]
            return y.reshape(1, R, o_proj.dout)

    out_flat = out_4d.transpose(0, 2, 1, 3).reshape(B, R, xw)
    return fused_trellis_gated_oproj(gdict, trellis_cls, o_proj, out_flat, gate)


def _can_fuse_layer_ultra(layer, trellis_cls, xw: int) -> bool:
    attn = layer.self_attn
    mlp = layer.mlp
    if not (
        isinstance(attn.q_proj, trellis_cls) and isinstance(attn.k_proj, trellis_cls)
        and isinstance(attn.v_proj, trellis_cls) and isinstance(attn.gate_proj, trellis_cls)
        and isinstance(attn.o_proj, trellis_cls)
        and isinstance(mlp.gate_proj, trellis_cls) and isinstance(mlp.up_proj, trellis_cls)
        and isinstance(mlp.down_proj, trellis_cls)
    ):
        return False
    if attn.head_dim != 128 or (xw % 128 != 0) or (xw // 128 > 64):
        return False
    nw_q = attn.q_proj.trellis.shape[3]
    nw_m = mlp.gate_proj.trellis.shape[3]
    nw_d = mlp.down_proj.trellis.shape[3]
    if not (nw_q == attn.k_proj.trellis.shape[3] == attn.v_proj.trellis.shape[3] == attn.gate_proj.trellis.shape[3]):
        return False
    return (12 * nw_q <= 256) and (12 * nw_m <= 256) and (12 * nw_d <= 256)


def forward_muse_fused_layers(
    model,
    h: mx.array,
    cache,
    masks,
    tap_set: set,
    pos_ids: Optional[mx.array] = None,
) -> Tuple[mx.array, List[mx.array]]:
    """Ultra-fused 10-kernel/layer Muse Glimmer 1.5 forward pass:
    Fuses inter-layer post_ffn_norm + residual + next input_layernorm + in4,
    intra-layer post_attn_norm + residual + pre_ffn_norm + in_pair,
    QK-norm + scale + transpose + NeoX RoPE, and zero-copy SDPA -> gated o_proj!"""
    from mlx_lm.models.muse_glimmer import scaled_dot_product_attention as _mlx_sdpa

    m = model.model
    layers = m.layers
    trellis_cls = getattr(m, "_wc_trellis_cls", None)
    if trellis_cls is None or h.shape[0] != 1 or h.dtype != mx.bfloat16:
        tapped = []
        for idx, (layer, c, mask) in enumerate(zip(layers, cache, masks)):
            h = layer(h, mask, c)
            if idx in tap_set:
                tapped.append(h)
        return h, tapped

    R, xw = h.shape[1], h.shape[2]
    is_nax = (trellis_cls.path == "fast")
    if R == 1:
        mode = "few"
    elif is_nax and R <= 512:
        mode = "nax"
    elif (not is_nax) and (5 <= R <= 512):
        mode = "m3"
    else:
        tapped = []
        for idx, (layer, c, mask) in enumerate(zip(layers, cache, masks)):
            h = layer(h, mask, c)
            if idx in tap_set:
                tapped.append(h)
        return h, tapped

    gdict = trellis_cls.__call__.__globals__
    can_flags = getattr(m, "_wc_layer_can_fuse", None)
    if can_flags is None:
        can_flags = [_can_fuse_layer_ultra(lay, trellis_cls, xw) for lay in layers]
        m._wc_layer_can_fuse = can_flags

    if not all(can_flags):
        tapped = []
        for idx, (layer, c, mask) in enumerate(zip(layers, cache, masks)):
            h = layer(h, mask, c)
            if idx in tap_set:
                tapped.append(h)
        return h, tapped

    r_buf = _get_r_buf(R)
    it_h = xw // 16
    if mode == "nax":
        B_raw = (R + 15) // 16
        use_tm2 = (B_raw >= 2)
        Bp = ((B_raw + 1) // 2) * 2 if use_tm2 else B_raw
    elif mode == "m3":
        mb = min(4, max(1, (R + 7) // 8))
        r_blks = (R + 8 * mb - 1) // (8 * mb)
        r_pad = r_blks * 8 * mb

    # Layer 0 entry: fuse input_layernorm_0 + in4_0 into 1 kernel!
    lay0 = layers[0]
    a0 = lay0.self_attn
    eps_in0 = _get_float2_buf(lay0.input_layernorm.eps, 0.0)
    if mode == "few":
        qkvg_in = _get_aux_kernel(gdict, "norm_in4_few")(
            inputs=[h, lay0.input_layernorm.weight, a0.q_proj.suh, a0.k_proj.suh, a0.v_proj.suh, a0.gate_proj.suh, eps_in0],
            template=[("XW", xw)],
            grid=(512, 1, 1), threadgroup=(512, 1, 1),
            output_shapes=[(1, xw)] * 4, output_dtypes=[mx.float32] * 4,
        )
    elif mode == "nax":
        qkvg_in = _get_aux_kernel(gdict, "norm_in4_nax")(
            inputs=[h, lay0.input_layernorm.weight, a0.q_proj.suh, a0.k_proj.suh, a0.v_proj.suh, a0.gate_proj.suh, eps_in0, r_buf],
            template=[("XW", xw), ("IT", it_h)],
            grid=(512, Bp * 16, 1), threadgroup=(512, 1, 1),
            output_shapes=[(Bp, it_h, 256)] * 4, output_dtypes=[mx.float16] * 4,
        )
    else:
        qkvg_in = _get_aux_kernel(gdict, "norm_in4_m3")(
            inputs=[h, lay0.input_layernorm.weight, a0.q_proj.suh, a0.k_proj.suh, a0.v_proj.suh, a0.gate_proj.suh, eps_in0, r_buf],
            template=[("XW", xw)],
            grid=(512, r_pad, 1), threadgroup=(512, 1, 1),
            output_shapes=[(r_pad, xw)] * 4, output_dtypes=[mx.float16] * 4,
        )

    tapped: List[mx.array] = []
    n_layers = len(layers)
    for idx in range(n_layers):
        layer = layers[idx]
        c = cache[idx]
        mask = masks[idx]
        attn = layer.self_attn
        mlp = layer.mlp
        qp, kp, vp, gp = attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj
        mg, mu, md = mlp.gate_proj, mlp.up_proj, mlp.down_proj

        # 1. QKVG projection from pre-rotated qkvg_in
        op_q, it_q, _, nw_q = qp.trellis.shape
        n_q = 2 * nw_q
        ob_q, ob_k, ob_v, ob_g = op_q // 4, kp.trellis.shape[0] // 4, vp.trellis.shape[0] // 4, gp.trellis.shape[0] // 4
        ob_tot = ob_q + ob_k + ob_v + ob_g
        xq, xk, xv, xg = qkvg_in
        if mode == "few":
            S_q = min(4, it_q)
            oq, ok, ov, og = _get_few_qkvg_kernel(gdict, n_q)(
                inputs=[xq, qp.trellis, qp.svh, xk, kp.trellis, kp.svh,
                        xv, vp.trellis, vp.svh, xg, gp.trellis, gp.svh],
                template=[("TO", mx.bfloat16), ("N", n_q), ("IT", it_q), ("S", S_q),
                          ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                          ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                grid=(32 * 4 * S_q * ob_tot, 1, 1), threadgroup=(32 * 4 * S_q, 1, 1),
                output_shapes=[(1, 1, qp.dout), (1, 1, kp.dout), (1, 1, vp.dout), (1, 1, gp.dout)],
                output_dtypes=[mx.bfloat16] * 4,
            )
        elif mode == "nax":
            if use_tm2:
                oq, ok, ov, og = _get_nax_qkvg_tm2_kernel(gdict, n_q)(
                    inputs=[xq, qp.trellis, qp.svh, xk, kp.trellis, kp.svh,
                            xv, vp.trellis, vp.svh, xg, gp.trellis, gp.svh, r_buf],
                    template=[("TO", mx.bfloat16), ("N", n_q), ("IT", it_q), ("S", 1),
                              ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                              ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                    grid=(32 * 4 * ob_tot, Bp // 2, 1), threadgroup=(32 * 4, 1, 1),
                    output_shapes=[(1, R, qp.dout), (1, R, kp.dout), (1, R, vp.dout), (1, R, gp.dout)],
                    output_dtypes=[mx.bfloat16] * 4,
                )
            else:
                S_q = min(4, it_q)
                oq, ok, ov, og = _get_nax_qkvg_kernel(gdict, n_q)(
                    inputs=[xq, qp.trellis, qp.svh, xk, kp.trellis, kp.svh,
                            xv, vp.trellis, vp.svh, xg, gp.trellis, gp.svh, r_buf],
                    template=[("TO", mx.bfloat16), ("N", n_q), ("IT", it_q), ("S", S_q),
                              ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                              ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                    grid=(32 * 4 * S_q * ob_tot, Bp, 1), threadgroup=(32 * 4 * S_q, 1, 1),
                    output_shapes=[(1, R, qp.dout), (1, R, kp.dout), (1, R, vp.dout), (1, R, gp.dout)],
                    output_dtypes=[mx.bfloat16] * 4,
                )
        else:
            S_q = min(2 if mb <= 2 else 1, it_q)
            oq, ok, ov, og = _get_stq_m3_qkvg_kernel(gdict, n_q)(
                inputs=[xq, qp.trellis, qp.svh, xk, kp.trellis, kp.svh,
                        xv, vp.trellis, vp.svh, xg, gp.trellis, gp.svh, r_buf],
                template=[("TO", mx.bfloat16), ("N", n_q), ("IT", it_q), ("MB", mb), ("S", S_q),
                          ("OB_Q", ob_q), ("OB_K", ob_k), ("OB_V", ob_v), ("OB_G", ob_g),
                          ("OW_Q", qp.dout), ("OW_K", kp.dout), ("OW_V", vp.dout), ("OW_G", gp.dout)],
                grid=(32 * 4 * S_q * ob_tot, r_blks, 1), threadgroup=(32 * 4 * S_q, 1, 1),
                output_shapes=[(1, R, qp.dout), (1, R, kp.dout), (1, R, vp.dout), (1, R, gp.dout)],
                output_dtypes=[mx.bfloat16] * 4,
            )

        # 2. Fused QK-norm + qk_scale + transpose + NeoX RoPE (1 kernel vs 7!)
        offset = c.offset if c is not None else 0
        rope_base = getattr(attn.rope, "base", 500000.0) if attn.use_rope else 500000.0
        q_t, k_t, v_t = fused_qk_norm_rope_t(
            gdict, oq, ok, ov, attn.n_heads, attn.n_kv_heads,
            attn.eps, attn.qk_scale_factor, attn.use_rope, rope_base, offset, pos_ids=pos_ids,
        )

        # 3. KV Cache + SDPA
        if c is not None:
            k_t, v_t = c.update_and_fetch(k_t, v_t)
        attn_out_4d = _mlx_sdpa(q_t, k_t, v_t, cache=c, scale=attn.scale, mask=mask)

        # 4. Zero-copy gated o_proj directly from [1, 32, R, 128]
        h_attn = fused_trellis_gated_oproj_t(gdict, trellis_cls, attn.o_proj, attn_out_4d, og)

        # 5. Fused post_attention_layernorm + residual + pre_feedforward_layernorm + in_pair (4 kernels -> 1!)
        eps_mid = _get_float2_buf(layer.post_attention_layernorm.eps, layer.pre_feedforward_layernorm.eps)
        op_g, it_g, _, nw_g = mg.trellis.shape
        op_d, it_d, _, nw_d = md.trellis.shape
        n_g, n_d = 2 * nw_g, 2 * nw_d
        if mode == "few":
            res_mid, mg_in, mu_in = _get_aux_kernel(gdict, "nrn_pair_few")(
                inputs=[h, h_attn, layer.post_attention_layernorm.weight, layer.pre_feedforward_layernorm.weight, mg.suh, mu.suh, eps_mid],
                template=[("XW", xw)],
                grid=(512, 1, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, 1, xw), (1, xw), (1, xw)],
                output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
            )
            S_gu = min(2, it_g)
            xd = _get_few_gu_kernel(gdict, n_g)(
                inputs=[mg_in, mg.trellis, mg.svh, mu_in, mu.trellis, mu.svh, md.suh],
                template=[("N", n_g), ("IT", it_g), ("S", S_gu), ("OW", md.suh.size)],
                grid=(32 * 8 * S_gu * (op_g // 4), 1, 1), threadgroup=(32 * 8 * S_gu, 1, 1),
                output_shapes=[(1, md.suh.size)], output_dtypes=[mx.float32],
            )[0]
            S_d = min(2 if (128 <= op_d <= 256) else 4, it_d)
            h_mlp = _get_few_v2_kernel(gdict, n_d)(
                inputs=[xd, md.trellis, md.svh],
                template=[("TO", mx.bfloat16), ("N", n_d), ("IT", it_d), ("S", S_d), ("OW", md.dout)],
                grid=(32 * 4 * S_d * (op_d // 4), 1, 1), threadgroup=(32 * 4 * S_d, 1, 1),
                output_shapes=[(1, 1, md.dout)], output_dtypes=[mx.bfloat16],
            )[0]
        elif mode == "nax":
            res_mid, mg_in, mu_in = _get_aux_kernel(gdict, "nrn_pair_nax")(
                inputs=[h, h_attn, layer.post_attention_layernorm.weight, layer.pre_feedforward_layernorm.weight, mg.suh, mu.suh, eps_mid, r_buf],
                template=[("XW", xw), ("IT", it_g)],
                grid=(512, Bp * 16, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, R, xw), (Bp, it_g, 256), (Bp, it_g, 256)],
                output_dtypes=[mx.bfloat16, mx.float16, mx.float16],
            )
            if use_tm2:
                h_down = _get_nax_gu_tm2_kernel(gdict, n_g)(
                    inputs=[mg_in, mg.trellis, mg.svh, mu_in, mu.trellis, mu.svh, md.suh, r_buf],
                    template=[("N", n_g), ("IT", it_g), ("IT_DOWN", it_d), ("S", 1)],
                    grid=(32 * 8 * (op_g // 4), Bp // 2, 1), threadgroup=(32 * 8, 1, 1),
                    output_shapes=[(Bp, it_d, 256)], output_dtypes=[mx.float16],
                )[0]
                h_mlp = _get_nax_rotout_tm2_kernel(gdict, n_d)(
                    inputs=[h_down, md.trellis, md.svh, r_buf],
                    template=[("TO", mx.bfloat16), ("N", n_d), ("IT", it_d), ("OW", md.dout), ("S", 1)],
                    grid=(32 * 4 * (op_d // 4), Bp // 2, 1), threadgroup=(32 * 4, 1, 1),
                    output_shapes=[(1, R, md.dout)], output_dtypes=[mx.bfloat16],
                )[0]
            else:
                h_down = _get_nax_gu_kernel(gdict, n_g)(
                    inputs=[mg_in, mg.trellis, mg.svh, mu_in, mu.trellis, mu.svh, md.suh, r_buf],
                    template=[("N", n_g), ("IT", it_g), ("IT_DOWN", it_d), ("S", 1)],
                    grid=(32 * 8 * (op_g // 4), Bp, 1), threadgroup=(32 * 8, 1, 1),
                    output_shapes=[(Bp, it_d, 256)], output_dtypes=[mx.float16],
                )[0]
                S_d = min(4 if op_d < 512 else 2, it_d)
                h_mlp = _get_nax_rotout_kernel(gdict, n_d)(
                    inputs=[h_down, md.trellis, md.svh, r_buf],
                    template=[("TO", mx.bfloat16), ("N", n_d), ("IT", it_d), ("OW", md.dout), ("S", S_d)],
                    grid=(32 * 4 * S_d * (op_d // 4), Bp, 1), threadgroup=(32 * 4 * S_d, 1, 1),
                    output_shapes=[(1, R, md.dout)], output_dtypes=[mx.bfloat16],
                )[0]
        else:
            res_mid, mg_in, mu_in = _get_aux_kernel(gdict, "nrn_pair_m3")(
                inputs=[h, h_attn, layer.post_attention_layernorm.weight, layer.pre_feedforward_layernorm.weight, mg.suh, mu.suh, eps_mid, r_buf],
                template=[("XW", xw)],
                grid=(512, r_pad, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, R, xw), (r_pad, xw), (r_pad, xw)],
                output_dtypes=[mx.bfloat16, mx.float16, mx.float16],
            )
            x_down = _get_stq_m3_gu_kernel(gdict, n_g)(
                inputs=[mg_in, mg.trellis, mg.svh, mu_in, mu.trellis, mu.svh, md.suh, r_buf],
                template=[("N", n_g), ("IT", it_g), ("OW", md.suh.size), ("MB", mb)],
                grid=(32 * 8 * (op_g // 4), r_blks, 1), threadgroup=(32 * 8, 1, 1),
                output_shapes=[(r_pad, md.suh.size)], output_dtypes=[mx.float16],
            )[0]
            S_d = min(2 if mb <= 2 else 1, it_d)
            h_mlp = _get_stq_m3_v2_kernel(gdict, n_d)(
                inputs=[x_down, md.trellis, md.svh, r_buf],
                template=[("TO", mx.bfloat16), ("N", n_d), ("IT", it_d), ("OW", md.dout), ("MB", mb), ("S", S_d)],
                grid=(32 * 4 * S_d * (op_d // 4), r_blks, 1), threadgroup=(32 * 4 * S_d, 1, 1),
                output_shapes=[(1, R, md.dout)], output_dtypes=[mx.bfloat16],
            )[0]

        # 6. Fused post_feedforward_layernorm + residual (+ next layer input_layernorm + in4!)
        if idx + 1 < n_layers:
            nlay = layers[idx + 1]
            na = nlay.self_attn
            eps_end = _get_float2_buf(layer.post_feedforward_layernorm.eps, nlay.input_layernorm.eps)
            if mode == "few":
                h, nq, nk, nv, ng = _get_aux_kernel(gdict, "nrn_in4_few")(
                    inputs=[res_mid, h_mlp, layer.post_feedforward_layernorm.weight, nlay.input_layernorm.weight,
                            na.q_proj.suh, na.k_proj.suh, na.v_proj.suh, na.gate_proj.suh, eps_end],
                    template=[("XW", xw)],
                    grid=(512, 1, 1), threadgroup=(512, 1, 1),
                    output_shapes=[(1, 1, xw), (1, xw), (1, xw), (1, xw), (1, xw)],
                    output_dtypes=[mx.bfloat16, mx.float32, mx.float32, mx.float32, mx.float32],
                )
            elif mode == "nax":
                h, nq, nk, nv, ng = _get_aux_kernel(gdict, "nrn_in4_nax")(
                    inputs=[res_mid, h_mlp, layer.post_feedforward_layernorm.weight, nlay.input_layernorm.weight,
                            na.q_proj.suh, na.k_proj.suh, na.v_proj.suh, na.gate_proj.suh, eps_end, r_buf],
                    template=[("XW", xw), ("IT", it_h)],
                    grid=(512, Bp * 16, 1), threadgroup=(512, 1, 1),
                    output_shapes=[(1, R, xw), (Bp, it_h, 256), (Bp, it_h, 256), (Bp, it_h, 256), (Bp, it_h, 256)],
                    output_dtypes=[mx.bfloat16, mx.float16, mx.float16, mx.float16, mx.float16],
                )
            else:
                h, nq, nk, nv, ng = _get_aux_kernel(gdict, "nrn_in4_m3")(
                    inputs=[res_mid, h_mlp, layer.post_feedforward_layernorm.weight, nlay.input_layernorm.weight,
                            na.q_proj.suh, na.k_proj.suh, na.v_proj.suh, na.gate_proj.suh, eps_end, r_buf],
                    template=[("XW", xw)],
                    grid=(512, r_pad, 1), threadgroup=(512, 1, 1),
                    output_shapes=[(1, R, xw), (r_pad, xw), (r_pad, xw), (r_pad, xw), (r_pad, xw)],
                    output_dtypes=[mx.bfloat16, mx.float16, mx.float16, mx.float16, mx.float16],
                )
            qkvg_in = (nq, nk, nv, ng)
        else:
            eps_last = _get_float2_buf(layer.post_feedforward_layernorm.eps, 0.0)
            h = _get_aux_kernel(gdict, "norm_res_add")(
                inputs=[res_mid, h_mlp, layer.post_feedforward_layernorm.weight, eps_last],
                template=[("XW", xw)],
                grid=(512, R, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, R, xw)], output_dtypes=[mx.bfloat16],
            )[0]

        if idx in tap_set:
            tapped.append(h)

    return h, tapped


class _PrebakedRMSNorm(nn.Module):
    """Drop-in replacement for CenteredRMSNorm with `1.0 + weight` pre-baked once at load time (0 extra RAM, bit-exact!)."""

    def __init__(self, weight_plus_one: mx.array, eps: float):
        super().__init__()
        self.weight = weight_plus_one
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


def install_muse_model_fusions(model, trellis_cls):
    """Installs zero-extra-RAM model-level fusions on Muse Glimmer 1.5 (30B):
    1. Pre-bakes all 208 CenteredRMSNorm `1.0 + weight` scales in-place (eliminates 208 kernels/pass, 100% bit-exact!).
    2. Fuses pinned MLP (`gate_proj` + `up_proj` + SwiGLU + `down_proj` rot_in -> 3 kernels instead of 10!).
    3. Fuses Attention output gating (`out * sigmoid(gate)` into `o_proj` rot_in -> eliminates 104 kernels/pass!)."""
    gdict = trellis_cls.__call__.__globals__
    m = getattr(model, "model", model)
    layers = getattr(m, "layers", None)
    if not layers:
        return

    # 1. Pre-bake all CenteredRMSNorm weights in-place
    baked = []
    for layer in layers:
        for n_attr in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            norm = getattr(layer, n_attr, None)
            if norm is not None and type(norm).__name__ == "CenteredRMSNorm":
                w1 = 1.0 + norm.weight
                setattr(layer, n_attr, _PrebakedRMSNorm(w1, norm.eps))
                baked.append(w1)
    if baked:
        mx.eval(*baked)
    m._wc_trellis_cls = trellis_cls
    m._wc_fused_layers = True

    # 2. Patch pinned MLP.__call__ to use fused_trellis_mlp
    from mlx_lm.models.muse_glimmer import MLP as _MuseMLP, Attention as _MuseAttn, scaled_dot_product_attention as _mlx_sdpa

    if not getattr(_MuseMLP, "_wc_fused_installed", False):
        _orig_mlp_call = _MuseMLP.__call__

        def _fused_mlp_call(self, x: mx.array) -> mx.array:
            gp, up, dp = self.gate_proj, self.up_proj, self.down_proj
            if isinstance(gp, trellis_cls) and isinstance(up, trellis_cls) and isinstance(dp, trellis_cls):
                return fused_trellis_mlp(
                    gdict, trellis_cls, x,
                    gp.trellis, gp.suh, gp.svh,
                    up.trellis, up.suh, up.svh,
                    dp.trellis, dp.suh, dp.svh,
                    dp.dout,
                )
            return _orig_mlp_call(self, x)

        _MuseMLP.__call__ = _fused_mlp_call
        _MuseMLP._wc_fused_installed = True

    # 3. Patch Attention.__call__ to fuse QK-norm+RoPE+transpose & zero-copy SDPA -> gated o_proj
    if not getattr(_MuseAttn, "_wc_fused_installed", False):
        _orig_attn_call = _MuseAttn.__call__

        def _fused_attn_call(self, x: mx.array, mask=None, cache=None) -> mx.array:
            if not isinstance(self.o_proj, trellis_cls):
                return _orig_attn_call(self, x, mask, cache)
            B, L, _ = x.shape
            q, k, v, gate = fused_trellis_qkvg(gdict, trellis_cls, self, x)
            if B == 1 and self.head_dim == 128 and q.dtype == mx.bfloat16:
                offset = cache.offset if cache is not None else 0
                rope_base = getattr(self.rope, "base", 500000.0) if self.use_rope else 500000.0
                q, k, v = fused_qk_norm_rope_t(
                    gdict, q, k, v, self.n_heads, self.n_kv_heads,
                    self.eps, self.qk_scale_factor, self.use_rope, rope_base, offset,
                )
                if cache is not None:
                    k, v = cache.update_and_fetch(k, v)
                out = _mlx_sdpa(q, k, v, cache=cache, scale=self.scale, mask=mask)
                return fused_trellis_gated_oproj_t(gdict, trellis_cls, self.o_proj, out, gate)
            q = q.reshape(B, L, self.n_heads, self.head_dim)
            k = k.reshape(B, L, self.n_kv_heads, self.head_dim)
            v = v.reshape(B, L, self.n_kv_heads, self.head_dim)
            q = mx.fast.rms_norm(q, None, self.eps) * self.qk_scale_factor
            k = mx.fast.rms_norm(k, None, self.eps)
            q = q.transpose(0, 2, 1, 3)
            k = k.transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            if self.use_rope:
                offset = cache.offset if cache is not None else 0
                q = self.rope(q, offset=offset)
                k = self.rope(k, offset=offset)
            if cache is not None:
                k, v = cache.update_and_fetch(k, v)
            out = _mlx_sdpa(q, k, v, cache=cache, scale=self.scale, mask=mask)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return fused_trellis_gated_oproj(gdict, trellis_cls, self.o_proj, out, gate)

        _MuseAttn.__call__ = _fused_attn_call
        _MuseAttn._wc_fused_installed = True


def warmup_muse_trellis_shaders(model, trellis_cls, warmup_rows=(1, 16, 32)):
    """Pre-compiles all WholeChip fused Metal shaders ONCE during load using Layer 0 (~0.3s, zero extra peak RAM),
    eliminating cold Metal JIT compilation stalls from prefill and the first decode cycle!"""
    gdict = trellis_cls.__call__.__globals__
    m = getattr(model, "model", model)
    layers = getattr(m, "layers", None)
    if not layers:
        return
    lay0 = layers[0]
    attn0 = lay0.self_attn
    mlp0 = None
    for lay in layers:
        if hasattr(lay.mlp, "gate_proj") and isinstance(lay.mlp.gate_proj, trellis_cls):
            mlp0 = lay.mlp
            break
    if mlp0 is None:
        return
    din = attn0.q_proj.din
    odin = attn0.o_proj.din
    gp, up, dp = mlp0.gate_proj, mlp0.up_proj, mlp0.down_proj
    w0 = lay0.input_layernorm.weight
    eps0 = _get_float2_buf(1e-8, 1e-5)
    for r in warmup_rows:
        xr = mx.zeros((1, r, din), dtype=mx.bfloat16)
        xo = mx.zeros((1, r, odin), dtype=mx.bfloat16)
        xo4 = mx.zeros((1, attn0.n_heads, r, attn0.head_dim), dtype=mx.bfloat16)
        q, k, v, g = fused_trellis_qkvg(gdict, trellis_cls, attn0, xr)
        qt, kt, vt = fused_qk_norm_rope_t(gdict, q, k, v, attn0.n_heads, attn0.n_kv_heads, attn0.eps, attn0.qk_scale_factor, True, 500000.0, 0)
        qt0, _, _ = fused_qk_norm_rope_t(gdict, q, k, v, attn0.n_heads, attn0.n_kv_heads, attn0.eps, attn0.qk_scale_factor, False, 500000.0, 0)
        o = fused_trellis_gated_oproj_t(gdict, trellis_cls, attn0.o_proj, xo4, xo)
        y = fused_trellis_mlp(
            gdict, trellis_cls, xr,
            gp.trellis, gp.suh, gp.svh,
            up.trellis, up.suh, up.svh,
            dp.trellis, dp.suh, dp.svh,
            dp.dout,
        )
        nra = _get_aux_kernel(gdict, "norm_res_add")(
            inputs=[xr, xr, w0, eps0], template=[("XW", din)],
            grid=(512, r, 1), threadgroup=(512, 1, 1),
            output_shapes=[(1, r, din)], output_dtypes=[mx.bfloat16],
        )[0]
        if r == 1:
            e1 = _get_aux_kernel(gdict, "norm_in4_few")(inputs=[xr, w0, attn0.q_proj.suh, attn0.k_proj.suh, attn0.v_proj.suh, attn0.gate_proj.suh, eps0], template=[("XW", din)], grid=(512, 1, 1), threadgroup=(512, 1, 1), output_shapes=[(1, din)]*4, output_dtypes=[mx.float32]*4)
            e2 = _get_aux_kernel(gdict, "nrn_pair_few")(inputs=[xr, xr, w0, w0, gp.suh, up.suh, eps0], template=[("XW", din)], grid=(512, 1, 1), threadgroup=(512, 1, 1), output_shapes=[(1, 1, din), (1, din), (1, din)], output_dtypes=[mx.bfloat16, mx.float32, mx.float32])
            e3 = _get_aux_kernel(gdict, "nrn_in4_few")(inputs=[xr, xr, w0, w0, attn0.q_proj.suh, attn0.k_proj.suh, attn0.v_proj.suh, attn0.gate_proj.suh, eps0], template=[("XW", din)], grid=(512, 1, 1), threadgroup=(512, 1, 1), output_shapes=[(1, 1, din), (1, din), (1, din), (1, din), (1, din)], output_dtypes=[mx.bfloat16, mx.float32, mx.float32, mx.float32, mx.float32])
        elif trellis_cls.path == "fast":
            Bp = ((r + 15) // 16 + 1) // 2 * 2 if r > 16 else 1
            it_h = din // 16
            rb = _get_r_buf(r)
            e1 = _get_aux_kernel(gdict, "norm_in4_nax")(inputs=[xr, w0, attn0.q_proj.suh, attn0.k_proj.suh, attn0.v_proj.suh, attn0.gate_proj.suh, eps0, rb], template=[("XW", din), ("IT", it_h)], grid=(512, Bp*16, 1), threadgroup=(512, 1, 1), output_shapes=[(Bp, it_h, 256)]*4, output_dtypes=[mx.float16]*4)
            e2 = _get_aux_kernel(gdict, "nrn_pair_nax")(inputs=[xr, xr, w0, w0, gp.suh, up.suh, eps0, rb], template=[("XW", din), ("IT", it_h)], grid=(512, Bp*16, 1), threadgroup=(512, 1, 1), output_shapes=[(1, r, din), (Bp, it_h, 256), (Bp, it_h, 256)], output_dtypes=[mx.bfloat16, mx.float16, mx.float16])
            e3 = _get_aux_kernel(gdict, "nrn_in4_nax")(inputs=[xr, xr, w0, w0, attn0.q_proj.suh, attn0.k_proj.suh, attn0.v_proj.suh, attn0.gate_proj.suh, eps0, rb], template=[("XW", din), ("IT", it_h)], grid=(512, Bp*16, 1), threadgroup=(512, 1, 1), output_shapes=[(1, r, din), (Bp, it_h, 256), (Bp, it_h, 256), (Bp, it_h, 256), (Bp, it_h, 256)], output_dtypes=[mx.bfloat16, mx.float16, mx.float16, mx.float16, mx.float16])
        else:
            mb = min(4, max(1, (r + 7) // 8))
            rp = ((r + 8 * mb - 1) // (8 * mb)) * 8 * mb
            rb = _get_r_buf(r)
            e1 = _get_aux_kernel(gdict, "norm_in4_m3")(inputs=[xr, w0, attn0.q_proj.suh, attn0.k_proj.suh, attn0.v_proj.suh, attn0.gate_proj.suh, eps0, rb], template=[("XW", din)], grid=(512, rp, 1), threadgroup=(512, 1, 1), output_shapes=[(rp, din)]*4, output_dtypes=[mx.float16]*4)
            e2 = _get_aux_kernel(gdict, "nrn_pair_m3")(inputs=[xr, xr, w0, w0, gp.suh, up.suh, eps0, rb], template=[("XW", din)], grid=(512, rp, 1), threadgroup=(512, 1, 1), output_shapes=[(1, r, din), (rp, din), (rp, din)], output_dtypes=[mx.bfloat16, mx.float16, mx.float16])
            e3 = _get_aux_kernel(gdict, "nrn_in4_m3")(inputs=[xr, xr, w0, w0, attn0.q_proj.suh, attn0.k_proj.suh, attn0.v_proj.suh, attn0.gate_proj.suh, eps0, rb], template=[("XW", din)], grid=(512, rp, 1), threadgroup=(512, 1, 1), output_shapes=[(1, r, din), (rp, din), (rp, din), (rp, din), (rp, din)], output_dtypes=[mx.bfloat16, mx.float16, mx.float16, mx.float16, mx.float16])
        mx.eval(q, k, v, g, qt, kt, vt, qt0, o, y, nra, *e1, *e2, *e3)
    mx.clear_cache()


def install_trellis_kernels(trellis_cls, force_metal3: bool = False):
    """Patches TrellisLinear with WholeChip's fused Metal 4.1 NAX V2 + Pure Metal 3.0 Non-NAX Fused V2 kernels."""
    gdict = trellis_cls.__call__.__globals__
    # Preserve original few() and many() references before replacing
    if "_orig_few" not in gdict and "few" in gdict:
        gdict["_orig_few"] = gdict["few"]
    if "_orig_many" not in gdict and "many" in gdict:
        gdict["_orig_many"] = gdict["many"]

    # Apply macOS 27.2 M6 NAX cooperative_tensor fix in stock _MANY (for any fallback shapes)
    if "_MANY" in gdict:
        old_expr = "get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>()"
        new_expr = (
            "get_destination_cooperative_tensor<"
            "decltype(g.template get_left_input_cooperative_tensor<half, half, float>()), "
            "decltype(g.template get_right_input_cooperative_tensor<half, half, float>()), "
            "float>()"
        )
        if old_expr in gdict["_MANY"]:
            gdict["_MANY"] = gdict["_MANY"].replace(old_expr, new_expr)
            if "_K" in gdict and isinstance(gdict["_K"], dict):
                gdict["_K"].clear()

    # Replace `few(l, x)` with our fast stq_dec_fast + float2 vectorized M=1 kernel
    def _fused_few_v2(l, x):
        return stq_few_v2(gdict, l.trellis, l.suh, l.svh, l.dout, x)

    # Replace `plain(l, x)` with our Pure Metal 3.0 V2 fused kernel (few_mr M=2..4 + M3_v2 M>=5, zero rot_out!)
    def _fused_m3_plain(l, x):
        return stq_metal3_matmul(gdict, l.trellis, l.suh, l.svh, l.dout, x)

    # Replace `many(l, x)` with our runtime-R, TM=2 prefill + U2 prefetch fused-rotout Metal 4.1 NAX V4 kernel!
    def _fused_nax_many(l, x):
        return stq_nax_matmul(gdict, l.trellis, l.suh, l.svh, l.dout, x)

    gdict["few"] = _fused_few_v2
    gdict["plain"] = _fused_m3_plain
    if gdict.get("NAX", False):
        gdict["many"] = _fused_nax_many

    if force_metal3 or not gdict.get("NAX", False):
        trellis_cls.path = "plain"
        trellis_cls.few_rows = 1  # M=2..4 now route into our 1.4x-1.9x faster multi-row few_mr inside stq_metal3_matmul!
        return "metal3_fused_simdgroup_v2"
    else:
        trellis_cls.path = "fast"
        trellis_cls.few_rows = 1
        return "metal41_nax_fused_v2"
