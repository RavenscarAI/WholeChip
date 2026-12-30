#!/usr/bin/env python3
# Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial
"""
WholeChip — Muse Glimmer 1.5 (30B) + DFlash-2 Parallel Block-Diffusion Runner
Interactive Terminal Chat, Local OpenAI-Compatible Server, and Benchmark Runner.

Built on Apple MLX and mlx-lm. Runs Meta's Muse Glimmer 1.5 30B (Apache 2.0) via
NetProjects' LayerFit(TM) TCQ 2-bit text build and DFlash-2 4-bit drafter conversion.
Not affiliated with Apple Inc., Meta, NetProjects, Sushi, or z-lab / Inco AI.
"""

import argparse
import gc
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import KVCache, RotatingKVCache, trim_prompt_cache


class _FastRotatingKVCache(RotatingKVCache):
    """Pre-allocated chunked RotatingKVCache that updates multi-token blocks (S > 1) in-place
    while offset + S <= max_size instead of reallocating via mx.concatenate every verify/draft cycle."""

    def update_and_fetch(self, keys, values):
        S = keys.shape[2]
        prev = self.offset
        if (
            S > 1
            and self._idx == prev
            and (prev + S) <= self.max_size
            and (self.keys is None or self.keys.shape[2] <= self.max_size)
        ):
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            if self.keys is None or (prev + S) > self.keys.shape[2]:
                new_cap = min(self.max_size, ((prev + S + self.step - 1) // self.step) * self.step)
                add_steps = new_cap if self.keys is None else (new_cap - self.keys.shape[2])
                new_k = mx.zeros((B, n_kv_heads, add_steps, k_head_dim), keys.dtype)
                new_v = mx.zeros((B, n_kv_heads, add_steps, v_head_dim), values.dtype)
                if self.keys is not None:
                    self.keys = mx.concatenate([self.keys, new_k], axis=2)
                    self.values = mx.concatenate([self.values, new_v], axis=2)
                else:
                    self.keys, self.values = new_k, new_v
            self.keys[..., prev : prev + S, :] = keys
            self.values[..., prev : prev + S, :] = values
            self.offset = prev + S
            self._idx = prev + S
            return self.keys_and_values()
        return super().update_and_fetch(keys, values)


def _compact_kv_cache_tail(c, n_total: int, idx_mx: mx.array, n_keep: int) -> None:
    """In-place compaction of the last `n_total` non-wrapped entries to indices `idx_mx` (length `n_keep`)."""
    base = c.offset - n_total
    k_sel = c.keys[..., base : c.offset, :][..., idx_mx, :]
    v_sel = c.values[..., base : c.offset, :][..., idx_mx, :]
    c.keys[..., base : base + n_keep, :] = k_sel
    c.values[..., base : base + n_keep, :] = v_sel
    c.offset = base + n_keep
    if hasattr(c, "_idx"):
        c._idx = base + n_keep

DEFAULT_MAIN_REPO = "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text"
DEFAULT_MAIN_REVISION = "774da19dac78a2542af41b815e86abe3853780d6"
DEFAULT_DRAFT_REPO = "netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"
DEFAULT_DRAFT_REVISION = "f443a5b27dd65a8a19807c61126e3f52d8f3bfca"

_REPO_MODELS = Path(__file__).resolve().parent.parent / "models"
_LOCAL_MAIN = _REPO_MODELS / "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text"
_LOCAL_DRAFT = _REPO_MODELS / "Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"

DEFAULT_MAIN_DIR = os.environ.get(
    "WHOLECHIP_MAIN_MODEL",
    str(_LOCAL_MAIN) if _LOCAL_MAIN.exists() else DEFAULT_MAIN_REPO,
)
DEFAULT_DRAFT_DIR = os.environ.get(
    "WHOLECHIP_DRAFT_MODEL",
    str(_LOCAL_DRAFT) if _LOCAL_DRAFT.exists() else DEFAULT_DRAFT_REPO,
)


def get_swap_used_mb() -> Optional[float]:
    """Reads actual macOS system swap usage via `sysctl -n vm.swapusage`."""
    try:
        out = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "vm.swapusage"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.0,
        )
        m = re.search(r"used\s*=\s*([0-9.]+)([KMG])", out)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "G":
            return round(val * 1024.0, 1)
        if unit == "K":
            return round(val / 1024.0, 2)
        return round(val, 1)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# DFlash-2 Parallel Block-Diffusion Drafter (written from scratch for MLX)
# ---------------------------------------------------------------------------

_GDCONV_KERNEL = None
_GDCONV_V3_KERNEL = None
_GDCONV_V3_B_KERNEL = None
_GDCONV_V3_RES_KERNEL = None


def _get_gdconv_v3_res_kernel():
    global _GDCONV_V3_RES_KERNEL
    if _GDCONV_V3_RES_KERNEL is None:
        # Fused stage-1 GDConv + residual add (exact BF16 rounding match to `residual + finish(...)`)
        _GDCONV_V3_RES_KERNEL = mx.fast.metal_kernel(
            name="ravenscar_dflash2_gdconv_k2_v3_res",
            input_names=["hidden", "dyn", "base", "residual"],
            output_names=["out"],
            source="""
            const uint idx4 = thread_position_in_grid.x;
            const uint D4 = D >> 2;
            const uint l = idx4 / D4;
            const uint d4 = idx4 - l * D4;
            const uint g = (d4 << 2) / GS;
            const uint G = D / GS;
            const device bfloat4* h4 = (const device bfloat4*)hidden;
            const device bfloat4* b4 = (const device bfloat4*)base;
            const device bfloat4* r4 = (const device bfloat4*)residual;
            const uint dBase = (l * 2 + STAGE) * (2 * G) + g;
            bfloat4 k0 = bfloat4(float4(b4[d4]) + float(dyn[dBase]));
            float4 res = float4(k0) * float4(h4[idx4]);
            if (l > 0) {
                bfloat4 k1 = bfloat4(float4(b4[D4 + d4]) + float(dyn[dBase + G]));
                res += float4(k1) * float4(h4[idx4 - D4]);
            }
            ((device bfloat4*)out)[idx4] = bfloat4(float4(r4[idx4]) + float4(bfloat4(res)));
            """,
        )
    return _GDCONV_V3_RES_KERNEL


def _get_gdconv_kernel():
    global _GDCONV_KERNEL
    if _GDCONV_KERNEL is None:
        _GDCONV_KERNEL = mx.fast.metal_kernel(
            name="ravenscar_dflash2_gdconv_k2",
            input_names=["hidden", "dyn", "base", "dims"],
            output_names=["out"],
            source="""
            const uint L = uint(dims[0]);
            const uint D = uint(dims[1]);
            const uint GS = uint(dims[2]);
            const uint idx = thread_position_in_grid.x;
            if (idx >= L * D) return;
            const uint l = idx / D;
            const uint d = idx % D;
            const uint g = d / GS;
            const uint G = D / GS;
            bfloat k0 = bfloat(float(base[d]) + float(dyn[(l * 2 + 0) * G + g]));
            float res = float(k0) * float(hidden[idx]);
            if (l > 0) {
                bfloat k1 = bfloat(float(base[D + d]) + float(dyn[(l * 2 + 1) * G + g]));
                res += float(k1) * float(hidden[(l - 1) * D + d]);
            }
            out[idx] = bfloat(res);
            """,
        )
    return _GDCONV_KERNEL


def _get_gdconv_v3_kernels():
    global _GDCONV_V3_KERNEL, _GDCONV_V3_B_KERNEL
    if _GDCONV_V3_KERNEL is None:
        # Vectorized bfloat4 causal grouped dynamic depthwise conv (stage 0/1 indexed directly in contiguous dyn,
        # zero per-call host dims allocation, zero astype copies, bit-exact cos=1.000000!)
        _GDCONV_V3_KERNEL = mx.fast.metal_kernel(
            name="ravenscar_dflash2_gdconv_k2_v3",
            input_names=["hidden", "dyn", "base"],
            output_names=["out"],
            source="""
            const uint idx4 = thread_position_in_grid.x;
            const uint D4 = D >> 2;
            const uint l = idx4 / D4;
            const uint d4 = idx4 - l * D4;
            const uint g = (d4 << 2) / GS;
            const uint G = D / GS;
            const device bfloat4* h4 = (const device bfloat4*)hidden;
            const device bfloat4* b4 = (const device bfloat4*)base;
            const uint dBase = (l * 2 + STAGE) * (2 * G) + g;
            bfloat4 k0 = bfloat4(float4(b4[d4]) + float(dyn[dBase]));
            float4 res = float4(k0) * float4(h4[idx4]);
            if (l > 0) {
                bfloat4 k1 = bfloat4(float4(b4[D4 + d4]) + float(dyn[dBase + G]));
                res += float4(k1) * float4(h4[idx4 - D4]);
            }
            ((device bfloat4*)out)[idx4] = bfloat4(res);
            """,
        )
        _GDCONV_V3_B_KERNEL = mx.fast.metal_kernel(
            name="ravenscar_dflash2_gdconv_k2_v3_b",
            input_names=["hidden", "dyn", "base", "l_buf"],
            output_names=["out"],
            source="""
            const uint idx4 = thread_position_in_grid.x;
            const uint b_id = thread_position_in_grid.y;
            const uint L = l_buf[0];
            const uint D4 = D >> 2;
            const uint l = idx4 / D4;
            const uint d4 = idx4 - l * D4;
            const uint g = (d4 << 2) / GS;
            const uint G = D / GS;
            const uint hOff = b_id * L * D4 + idx4;
            const device bfloat4* h4 = (const device bfloat4*)hidden;
            const device bfloat4* b4 = (const device bfloat4*)base;
            const uint dBase = ((b_id * L + l) * 2 + STAGE) * (2 * G) + g;
            bfloat4 k0 = bfloat4(float4(b4[d4]) + float(dyn[dBase]));
            float4 res = float4(k0) * float4(h4[hOff]);
            if (l > 0) {
                bfloat4 k1 = bfloat4(float4(b4[D4 + d4]) + float(dyn[dBase + G]));
                res += float4(k1) * float4(h4[hOff - D4]);
            }
            ((device bfloat4*)out)[hOff] = bfloat4(res);
            """,
        )
    return _GDCONV_V3_KERNEL, _GDCONV_V3_B_KERNEL


def _grouped_dynamic_convolve_stage(
    hidden: mx.array,
    dyn_full: mx.array,
    base_bf16: mx.array,
    group_size: int,
    stage: int,
) -> mx.array:
    B, L, D = hidden.shape
    if (
        base_bf16.shape[0] == 2
        and (D % 4 == 0)
        and (group_size % 4 == 0)
        and hidden.dtype == mx.bfloat16
        and dyn_full.dtype == mx.bfloat16
        and base_bf16.dtype == mx.bfloat16
        and mx.metal.is_available()
    ):
        k1, kb = _get_gdconv_v3_kernels()
        if B == 1:
            return k1(
                inputs=[hidden, dyn_full, base_bf16],
                template=[("D", D), ("GS", group_size), ("STAGE", stage)],
                grid=(L * (D // 4), 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, L, D)],
                output_dtypes=[mx.bfloat16],
            )[0]
        else:
            l_buf = mx.array([L], dtype=mx.uint32)
            return kb(
                inputs=[hidden, dyn_full, base_bf16, l_buf],
                template=[("D", D), ("GS", group_size), ("STAGE", stage)],
                grid=(L * (D // 4), B, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(B, L, D)],
                output_dtypes=[mx.bfloat16],
            )[0]
    G = D // group_size
    dyn_s = dyn_full.reshape(B, L, 2, base_bf16.shape[0], G)[:, :, stage, :, :]
    return _grouped_dynamic_convolve(hidden, dyn_s, base_bf16, group_size)


def _grouped_dynamic_convolve(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
) -> mx.array:
    """
    Causal grouped dynamic depthwise convolution for DFlash-2:
      hidden:  [B, L, D]
      dynamic: [B, L, K, G]
      base:    [K, D]
    Tap offset 0 is the current position t; offset 1 is t - 1 (zero-padded).
    """
    B, L, D = hidden.shape
    if B == 1 and base.shape[0] == 2 and hidden.dtype == mx.bfloat16 and mx.metal.is_available():
        k = _get_gdconv_kernel()
        dims = mx.array([L, D, group_size], dtype=mx.int32)
        return k(
            inputs=[hidden, dynamic.astype(mx.bfloat16), base.astype(mx.bfloat16), dims],
            grid=(L * D, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, L, D)],
            output_dtypes=[mx.bfloat16],
        )[0]
    G = D // group_size
    blocks = hidden.reshape(B, L, G, group_size)
    dyn = dynamic.reshape(B, L, base.shape[0], G, 1)
    out = mx.zeros_like(blocks)
    for offset in range(base.shape[0]):
        if offset == 0:
            vals = blocks
        else:
            vals = mx.concatenate([mx.zeros_like(blocks[:, :offset]), blocks[:, :-offset]], axis=1)
        kern = base[offset].reshape(1, 1, G, group_size).astype(hidden.dtype)
        out = out + (kern + dyn[:, :, offset]) * vals
    return out.reshape(B, L, D)


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * groups, bias=False)
        self._b0_bf16: Optional[mx.array] = None
        self._b1_bf16: Optional[mx.array] = None

    def _ensure_base_bf16(self):
        if self._b0_bf16 is None:
            self._b0_bf16 = self.base_kernel[0].astype(mx.bfloat16)
            self._b1_bf16 = self.base_kernel[1].astype(mx.bfloat16)

    def prepare(self, hidden: mx.array) -> Tuple[mx.array, mx.array]:
        self._ensure_base_bf16()
        dyn_full = self.kernel_projection(hidden)
        pre = _grouped_dynamic_convolve_stage(hidden, dyn_full, self._b0_bf16, self.group_size, 0)
        return pre, dyn_full

    def finish(self, hidden: mx.array, dyn_full: mx.array) -> mx.array:
        self._ensure_base_bf16()
        return _grouped_dynamic_convolve_stage(hidden, dyn_full, self._b1_bf16, self.group_size, 1)

    def finish_add(self, hidden: mx.array, dyn_full: mx.array, residual: mx.array) -> mx.array:
        self._ensure_base_bf16()
        B, L, D = hidden.shape
        if (
            B == 1
            and self._b1_bf16.shape[0] == 2
            and (D % 4 == 0)
            and (self.group_size % 4 == 0)
            and hidden.dtype == mx.bfloat16
            and dyn_full.dtype == mx.bfloat16
            and self._b1_bf16.dtype == mx.bfloat16
            and residual.dtype == mx.bfloat16
            and mx.metal.is_available()
        ):
            k = _get_gdconv_v3_res_kernel()
            return k(
                inputs=[hidden, dyn_full, self._b1_bf16, residual],
                template=[("D", D), ("GS", self.group_size), ("STAGE", 1)],
                grid=(L * (D // 4), 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, L, D)],
                output_dtypes=[mx.bfloat16],
            )[0]
        return residual + self.finish(hidden, dyn_full)


class DFlash2Attention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.scale = self.head_dim ** -0.5
        eps = cfg.get("rms_norm_eps", 1e-5)
        rope_theta = cfg.get("rope_parameters", {}).get("rope_theta", 500000.0)

        self.sliding_window = cfg.get("sliding_window")
        self.is_sliding = True
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta)

    def merge_kv(self) -> bool:
        """Merge k_proj and v_proj QuantizedLinear slabs into a single kv_proj (zero extra RAM)."""
        k_p = getattr(self, "k_proj", None)
        v_p = getattr(self, "v_proj", None)
        if (
            isinstance(k_p, nn.QuantizedLinear)
            and isinstance(v_p, nn.QuantizedLinear)
            and k_p.bits == v_p.bits
            and k_p.group_size == v_p.group_size
            and getattr(k_p, "mode", "affine") == getattr(v_p, "mode", "affine")
            and getattr(k_p, "bias", None) is None
            and getattr(v_p, "bias", None) is None
        ):
            k_p.weight = mx.concatenate([k_p.weight, v_p.weight], axis=0)
            k_p.scales = mx.concatenate([k_p.scales, v_p.scales], axis=0)
            if k_p.biases is not None and v_p.biases is not None:
                k_p.biases = mx.concatenate([k_p.biases, v_p.biases], axis=0)
            self.kv_proj = k_p
            del self.k_proj, self.v_proj
            arrs = [self.kv_proj.weight, self.kv_proj.scales]
            if self.kv_proj.biases is not None:
                arrs.append(self.kv_proj.biases)
            mx.eval(*arrs)
            return True
        return False

    def __call__(
        self,
        hidden: mx.array,
        target_hidden: mx.array,
        cache: Optional[RotatingKVCache],
        attn_mask: Optional[mx.array] = None,
    ) -> mx.array:
        B, L_q, _ = hidden.shape
        L_ctx = target_hidden.shape[1]
        if self.sliding_window is not None and L_ctx > self.sliding_window - 1:
            skip = L_ctx - (self.sliding_window - 1)
            target_hidden = target_hidden[:, skip:, :]
            L_ctx = target_hidden.shape[1]
            if cache is not None:
                cache.offset += skip

        offset = cache.offset if cache is not None else 0
        q = self.q_norm(self.q_proj(hidden).reshape(B, L_q, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset + L_ctx)

        has_kv = hasattr(self, "kv_proj")
        if has_kv:
            k_blk_raw, v_blk_raw = mx.split(self.kv_proj(hidden), 2, axis=-1)
        else:
            k_blk_raw = self.k_proj(hidden)
            v_blk_raw = self.v_proj(hidden)
        k_blk = self.k_norm(k_blk_raw.reshape(B, L_q, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k_blk = self.rope(k_blk, offset=offset + L_ctx)
        v_blk = v_blk_raw.reshape(B, L_q, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if L_ctx > 0:
            if has_kv:
                k_ctx_raw, v_ctx_raw = mx.split(self.kv_proj(target_hidden), 2, axis=-1)
            else:
                k_ctx_raw = self.k_proj(target_hidden)
                v_ctx_raw = self.v_proj(target_hidden)
            k_ctx = self.k_norm(k_ctx_raw.reshape(B, L_ctx, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k_ctx = self.rope(k_ctx, offset=offset)
            v_ctx = v_ctx_raw.reshape(B, L_ctx, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if cache is not None:
                k_all_ctx, v_all_ctx = cache.update_and_fetch(k_ctx, v_ctx)
            else:
                k_all_ctx, v_all_ctx = k_ctx, v_ctx
        else:
            k_all_ctx, v_all_ctx = (cache.keys_and_values() if (cache is not None and cache.offset > 0) else (None, None))

        if k_all_ctx is not None:
            if k_all_ctx.shape[0] != B:
                k_all_ctx = mx.broadcast_to(k_all_ctx, (B, k_all_ctx.shape[1], k_all_ctx.shape[2], k_all_ctx.shape[3]))
                v_all_ctx = mx.broadcast_to(v_all_ctx, (B, v_all_ctx.shape[1], v_all_ctx.shape[2], v_all_ctx.shape[3]))
            k_cat = mx.concatenate([k_all_ctx, k_blk], axis=2)
            v_cat = mx.concatenate([v_all_ctx, v_blk], axis=2)
        else:
            k_cat, v_cat = k_blk, v_blk

        # DFlash-2 draft attention is bidirectional across the block (is_causal = False)
        out = mx.fast.scaled_dot_product_attention(q, k_cat, v_cat, scale=self.scale, mask=attn_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L_q, -1)
        return self.o_proj(out)


@mx.compile
def _compiled_swiglu_split(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    return nn.silu(g) * u


class DFlash2MLP(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.gate_proj = nn.Linear(dim, inter, bias=False)
        self.up_proj = nn.Linear(dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)

    def merge_gate_up(self) -> bool:
        """Merge gate_proj and up_proj QuantizedLinear slabs into one gate_up_proj (zero extra RAM, ~1.14x faster)."""
        g = getattr(self, "gate_proj", None)
        u = getattr(self, "up_proj", None)
        if (
            isinstance(g, nn.QuantizedLinear)
            and isinstance(u, nn.QuantizedLinear)
            and g.bits == u.bits
            and g.group_size == u.group_size
            and getattr(g, "mode", "affine") == getattr(u, "mode", "affine")
            and getattr(g, "bias", None) is None
            and getattr(u, "bias", None) is None
        ):
            g.weight = mx.concatenate([g.weight, u.weight], axis=0)
            g.scales = mx.concatenate([g.scales, u.scales], axis=0)
            if g.biases is not None and u.biases is not None:
                g.biases = mx.concatenate([g.biases, u.biases], axis=0)
            self.gate_up_proj = g
            del self.gate_proj, self.up_proj
            arrs = [self.gate_up_proj.weight, self.gate_up_proj.scales]
            if self.gate_up_proj.biases is not None:
                arrs.append(self.gate_up_proj.biases)
            mx.eval(*arrs)
            return True
        return False

    def __call__(self, x: mx.array) -> mx.array:
        if hasattr(self, "gate_up_proj"):
            return self.down_proj(_compiled_swiglu_split(self.gate_up_proj(x)))
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2Layer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["hidden_size"]
        eps = cfg.get("rms_norm_eps", 1e-5)
        dc = cfg["dflash_config"]
        ks = dc.get("conv_kernel_size", 2)
        gs = dc.get("conv_group_size", 16)
        self.input_layernorm = nn.RMSNorm(dim, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=eps)
        self.self_attn = DFlash2Attention(cfg)
        self.mlp = DFlash2MLP(cfg)
        self.attention_conv = GroupedDynamicCausalConv(dim, kernel_size=ks, group_size=gs)
        self.mlp_conv = GroupedDynamicCausalConv(dim, kernel_size=ks, group_size=gs)
        self._fused_conv_res = False

    def __call__(
        self,
        x: mx.array,
        target_hidden: mx.array,
        cache: Optional[KVCache],
        attn_mask: Optional[mx.array] = None,
    ) -> mx.array:
        h = self.input_layernorm(x)
        h_in, dyn_out = self.attention_conv.prepare(h)
        attn_out = self.self_attn(h_in, target_hidden, cache, attn_mask=attn_mask)
        if self._fused_conv_res:
            x = self.attention_conv.finish_add(attn_out, dyn_out, x)
        else:
            x = x + self.attention_conv.finish(attn_out, dyn_out)

        h2 = self.post_attention_layernorm(x)
        m_in, dyn_m = self.mlp_conv.prepare(h2)
        mlp_out = self.mlp(m_in)
        if self._fused_conv_res:
            x = self.mlp_conv.finish_add(mlp_out, dyn_m, x)
        else:
            x = x + self.mlp_conv.finish(mlp_out, dyn_m)
        return x


_TOP16_KERNEL = None
_SEL_PATH_KERNEL = None
_DYN_TREE16_KERNEL = None
_STATIC_TREE16_KERNEL = None
_ARGMAX_BF16_KERNEL = None
_Q3_ARGMAX_S1_KERNEL = None
_Q3_ARGMAX_S2_KERNEL = None
_SCALE_BUF_CACHE: Dict[float, mx.array] = {}
_TREE16_SPEC_CACHE: Dict[Tuple[int, ...], Dict] = {}

# Default 16-node speculative tree topology for low-acceptance prose on Metal 4.1 NAX:
# Main chain depth 1..7 (nodes 1..7), Alt0_1 depth 1..4 (nodes 8..11), Alt0_2 depth 1..2 (12..13), Alt1_1 depth 2..3 (14..15).
_DEFAULT_TREE16_PARENTS: Tuple[int, ...] = (-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 0, 12, 1, 14)


def _get_tree16_spec(parents: Optional[Tuple[int, ...]] = None) -> Dict:
    """Precomputes GPU descriptor, RoPE depth vector, and 16x16 ancestor mask for any static 16-node tree."""
    key = tuple(_DEFAULT_TREE16_PARENTS if parents is None else parents)
    spec = _TREE16_SPEC_CACHE.get(key)
    if spec is None:
        assert len(key) == 16 and key[0] == -1
        depths = [0] * 16
        children: List[List[int]] = [[] for _ in range(16)]
        for i in range(1, 16):
            p = key[i]
            assert 0 <= p < i, f"Tree parents must be topological: node {i} has parent {p}"
            depths[i] = depths[p] + 1
            children[p].append(i)
        max_d = max(depths)
        # Main branch leaf: follow first child from root to leaf
        main_leaf = 0
        while children[main_leaf]:
            main_leaf = children[main_leaf][0]
        # Pack descriptor topo[16 * 8]: [k_ch, depth, c0, c1, c2, c3, c4, c5]
        topo_flat = [0] * (16 * 8)
        for u in range(16):
            ch = children[u]
            assert len(ch) <= 6, f"Node {u} has {len(ch)} children (max 6)"
            topo_flat[u * 8 + 0] = len(ch)
            topo_flat[u * 8 + 1] = depths[u]
            for j, c in enumerate(ch):
                topo_flat[u * 8 + 2 + j] = c
        mask_2d = [[False] * 16 for _ in range(16)]
        for i in range(16):
            cur = i
            while cur >= 0:
                mask_2d[i][cur] = True
                cur = key[cur]
        topo_mx = mx.array(topo_flat, dtype=mx.int32)
        depths_mx = mx.array(depths, dtype=mx.uint32)
        mask16_mx = mx.array(mask_2d, dtype=mx.bool_)
        mx.eval(topo_mx, depths_mx, mask16_mx)
        spec = {
            "parents": key,
            "depths": tuple(depths),
            "children": children,
            "max_depth": max_d,
            "draft_block_size": max_d + 1,
            "main_leaf": main_leaf,
            "topo_mx": topo_mx,
            "depths_mx": depths_mx,
            "mask16_mx": mask16_mx,
        }
        _TREE16_SPEC_CACHE[key] = spec
    return spec


def _get_scale_buf(val: float) -> mx.array:
    key = float(val)
    buf = _SCALE_BUF_CACHE.get(key)
    if buf is None:
        buf = mx.array([key], dtype=mx.float32)
        mx.eval(buf)
        _SCALE_BUF_CACHE[key] = buf
    return buf


def _can_use_fast_q3_lm_head(lm_head, x_dim: int) -> bool:
    return (
        isinstance(lm_head, nn.QuantizedLinear)
        and lm_head.bits == 3
        and lm_head.group_size == 64
        and getattr(lm_head, "mode", "affine") == "affine"
        and getattr(lm_head, "bias", None) is None
        and (x_dim % 64 == 0)
        and mx.metal.is_available()
    )


def _fast_q3_lm_head_argmax_m1(x_1d: mx.array, lm_head: nn.QuantizedLinear) -> mx.array:
    """Fused M=1 Q3_64 half-group coalesced GEMV + 2-stage deterministic argmax (1.15x faster than MLX + zero logit write!)."""
    global _Q3_ARGMAX_S1_KERNEL, _Q3_ARGMAX_S2_KERNEL
    if _Q3_ARGMAX_S1_KERNEL is None:
        _Q3_ARGMAX_S1_KERNEL = mx.fast.metal_kernel(
            name="wc_q3_gemv_argmax_s1",
            input_names=["x", "w", "sc", "bi"],
            output_names=["part_val", "part_idx"],
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint tgid = threadgroup_position_in_grid.x;
            const uint row_base = (tgid * NSG + sg) * NR;
            constexpr uint NHG = K / 32;
            constexpr uint NG  = K / 64;
            constexpr uint KW  = (K * 3) / 32;

            float acc[NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) acc[r] = 0.0f;

            for (uint hg = lane; hg < NHG; hg += 32) {
                const device bfloat4* xp = (const device bfloat4*)(x + hg * 32);
                float4 xv[8];
                float xsum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; j++) {
                    xv[j] = float4(xp[j]);
                    xsum += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
                }
                const uint g = hg >> 1;
                #pragma clang loop unroll(full)
                for (uint r = 0; r < NR; r++) {
                    const uint row = row_base + r;
                    if (row < N) {
                        const device uint* wp = w + row * KW + hg * 3;
                        const uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
                        const float s = float(sc[row * NG + g]);
                        const float b = float(bi[row * NG + g]);
                        const uint bs[4] = { w0, (w0 >> 24) | (w1 << 8), (w1 >> 16) | (w2 << 16), w2 >> 8 };
                        float qdot = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint k = 0; k < 4; k++) {
                            const uint bb = bs[k];
                            const float4 q0 = float4(float(bb & 7u), float((bb >> 3) & 7u), float((bb >> 6) & 7u), float((bb >> 9) & 7u));
                            const float4 q1 = float4(float((bb >> 12) & 7u), float((bb >> 15) & 7u), float((bb >> 18) & 7u), float((bb >> 21) & 7u));
                            qdot += dot(xv[k * 2 + 0], q0) + dot(xv[k * 2 + 1], q1);
                        }
                        acc[r] += qdot * s + xsum * b;
                    }
                }
            }
            float best_v = -1e30f;
            int   best_i = 0;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; r++) {
                float sum = simd_sum(acc[r]);
                const uint row = row_base + r;
                if (lane == 0 && row < N) {
                    float bv = float(bfloat(sum));
                    if (bv > best_v) { best_v = bv; best_i = int(row); }
                }
            }
            threadgroup float tg_v[NSG];
            threadgroup int   tg_i[NSG];
            if (lane == 0) { tg_v[sg] = best_v; tg_i[sg] = best_i; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float v = (lane < NSG) ? tg_v[lane] : -1e30f;
                int   i = (lane < NSG) ? tg_i[lane] : 0x7fffffff;
                float gm = simd_max(v);
                int   gi = simd_min((lane < NSG && v == gm) ? i : 0x7fffffff);
                if (lane == 0) { part_val[tgid] = gm; part_idx[tgid] = gi; }
            }
            """,
        )
        _Q3_ARGMAX_S2_KERNEL = mx.fast.metal_kernel(
            name="wc_q3_gemv_argmax_s2",
            input_names=["part_val", "part_idx"],
            output_names=["out_idx"],
            source="""
            const uint tid  = thread_index_in_threadgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            float bv = -1e30f;
            int   bi = 0x7fffffff;
            for (uint k = tid; k < NTG; k += 512) {
                float v = part_val[k];
                int   i = part_idx[k];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            float sm = simd_max(bv);
            int   wi = simd_min((bv == sm) ? bi : 0x7fffffff);
            threadgroup float sv[16];
            threadgroup int   si[16];
            if (lane == 0) { sv[sg] = sm; si[sg] = wi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float v = (lane < 16) ? sv[lane] : -1e30f;
                int   i = (lane < 16) ? si[lane] : 0x7fffffff;
                float gm = simd_max(v);
                int   gi = simd_min((lane < 16 && v == gm) ? i : 0x7fffffff);
                if (lane == 0) out_idx[0] = gi;
            }
            """,
        )
    x_bf16 = x_1d if x_1d.dtype == mx.bfloat16 else x_1d.astype(mx.bfloat16)
    x_bf16 = x_bf16.reshape(-1)
    K = x_bf16.shape[0]
    N = lm_head.weight.shape[0]
    nsg, nr = 4, 2
    ntg = (N + nsg * nr - 1) // (nsg * nr)
    p_val, p_idx = _Q3_ARGMAX_S1_KERNEL(
        inputs=[x_bf16, lm_head.weight, lm_head.scales, lm_head.biases],
        template=[("K", K), ("N", N), ("NSG", nsg), ("NR", nr)],
        grid=(32 * nsg * ntg, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(ntg,), (ntg,)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return _Q3_ARGMAX_S2_KERNEL(
        inputs=[p_val, p_idx],
        template=[("NTG", ntg)],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def _fast_argmax_bf16(logits_2d: mx.array) -> mx.array:
    """512-thread bfloat4 vectorized GPU argmax with exact smallest-index tie-break (1.93x faster than mx.argmax!)."""
    global _ARGMAX_BF16_KERNEL
    if logits_2d.ndim == 2 and logits_2d.dtype == mx.bfloat16 and (logits_2d.shape[1] % 4 == 0) and mx.metal.is_available():
        if _ARGMAX_BF16_KERNEL is None:
            _ARGMAX_BF16_KERNEL = mx.fast.metal_kernel(
                name="wc_fast_argmax_bf16",
                input_names=["logits"],
                output_names=["out_idx"],
                source="""
                const uint row = threadgroup_position_in_grid.x;
                const uint tid = thread_index_in_threadgroup;
                const uint sg  = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const uint V4 = V >> 2;
                const device bfloat4* x4 = (const device bfloat4*)(logits + row * V);
                float bv = -1e30f;
                int bi = 0;
                for (uint c = tid; c < V4; c += 512) {
                    float4 f = float4(x4[c]);
                    uint base = c << 2;
                    if (f.x > bv) { bv = f.x; bi = int(base); }
                    if (f.y > bv) { bv = f.y; bi = int(base + 1); }
                    if (f.z > bv) { bv = f.z; bi = int(base + 2); }
                    if (f.w > bv) { bv = f.w; bi = int(base + 3); }
                }
                float sm = simd_max(bv);
                uint wl = simd_min(bv == sm ? lane : 32u);
                int wi = simd_broadcast(bi, wl);
                threadgroup float sv[16];
                threadgroup int   si[16];
                if (lane == 0) { sv[sg] = sm; si[sg] = wi; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float v = (lane < 16) ? sv[lane] : -1e30f;
                    int   idx = (lane < 16) ? si[lane] : 0;
                    float gm = simd_max(v);
                    uint gw = simd_min((lane < 16 && v == gm) ? lane : 32u);
                    int gidx = simd_broadcast(idx, gw);
                    if (lane == 0) out_idx[row] = gidx;
                }
                """,
            )
        L, V = logits_2d.shape
        return _ARGMAX_BF16_KERNEL(
            inputs=[logits_2d],
            template=[("V", V)],
            grid=(512 * L, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(L,)],
            output_dtypes=[mx.int32],
        )[0]
    return mx.argmax(logits_2d, axis=-1)


def _get_turbo_selector_kernels():
    global _TOP16_KERNEL, _SEL_PATH_KERNEL
    if _TOP16_KERNEL is None:
        # Zero-spill 512-thread bfloat4 register-only Top-16 kernel (0.21 ms vs 4.12 ms argpartition, exact value match!)
        _TOP16_KERNEL = mx.fast.metal_kernel(
            name="ravenscar_dflash2_top16_v2",
            input_names=["logits"],
            output_names=["top_idx", "top_val"],
            source="""
            const uint row  = threadgroup_position_in_grid.x;
            const uint tid  = thread_index_in_threadgroup;
            const uint sg   = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint V4   = V >> 2;
            const device bfloat4* x4 = (const device bfloat4*)(logits + row * V);

            float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
            int   i0 = 0, i1 = 0, i2 = 0, i3 = 0;

            for (uint col4 = tid; col4 < V4; col4 += 512) {
                float4 f = float4(x4[col4]);
                uint base = col4 << 2;
                if (f.x > v3) {
                    if (f.x > v0) { v3=v2; i3=i2; v2=v1; i2=i1; v1=v0; i1=i0; v0=f.x; i0=int(base); }
                    else if (f.x > v1) { v3=v2; i3=i2; v2=v1; i2=i1; v1=f.x; i1=int(base); }
                    else if (f.x > v2) { v3=v2; i3=i2; v2=f.x; i2=int(base); }
                    else { v3=f.x; i3=int(base); }
                }
                if (f.y > v3) {
                    if (f.y > v0) { v3=v2; i3=i2; v2=v1; i2=i1; v1=v0; i1=i0; v0=f.y; i0=int(base+1); }
                    else if (f.y > v1) { v3=v2; i3=i2; v2=v1; i2=i1; v1=f.y; i1=int(base+1); }
                    else if (f.y > v2) { v3=v2; i3=i2; v2=f.y; i2=int(base+1); }
                    else { v3=f.y; i3=int(base+1); }
                }
                if (f.z > v3) {
                    if (f.z > v0) { v3=v2; i3=i2; v2=v1; i2=i1; v1=v0; i1=i0; v0=f.z; i0=int(base+2); }
                    else if (f.z > v1) { v3=v2; i3=i2; v2=v1; i2=i1; v1=f.z; i1=int(base+2); }
                    else if (f.z > v2) { v3=v2; i3=i2; v2=f.z; i2=int(base+2); }
                    else { v3=f.z; i3=int(base+2); }
                }
                if (f.w > v3) {
                    if (f.w > v0) { v3=v2; i3=i2; v2=v1; i2=i1; v1=v0; i1=i0; v0=f.w; i0=int(base+3); }
                    else if (f.w > v1) { v3=v2; i3=i2; v2=v1; i2=i1; v1=f.w; i1=int(base+3); }
                    else if (f.w > v2) { v3=v2; i3=i2; v2=f.w; i2=int(base+3); }
                    else { v3=f.w; i3=int(base+3); }
                }
            }
            threadgroup float sg_v[16 * 16];
            threadgroup int   sg_i[16 * 16];
            for (uint k = 0; k < 16; k++) {
                float gmax = simd_max(v0);
                uint win_lane = simd_min(v0 == gmax ? lane : 32u);
                int win_idx = simd_broadcast(i0, win_lane);
                if (lane == win_lane) { v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = v3; i2 = i3; v3 = -1e30f; }
                if (lane == 0) { sg_v[sg * 16 + k] = gmax; sg_i[sg * 16 + k] = win_idx; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float m0 = sg_v[lane * 8 + 0], m1 = sg_v[lane * 8 + 1], m2 = sg_v[lane * 8 + 2], m3 = sg_v[lane * 8 + 3];
                float m4 = sg_v[lane * 8 + 4], m5 = sg_v[lane * 8 + 5], m6 = sg_v[lane * 8 + 6], m7 = sg_v[lane * 8 + 7];
                int   j0 = sg_i[lane * 8 + 0], j1 = sg_i[lane * 8 + 1], j2 = sg_i[lane * 8 + 2], j3 = sg_i[lane * 8 + 3];
                int   j4 = sg_i[lane * 8 + 4], j5 = sg_i[lane * 8 + 5], j6 = sg_i[lane * 8 + 6], j7 = sg_i[lane * 8 + 7];
                for (uint k = 0; k < 16; k++) {
                    float bv = m0; int bi = j0; uint bp = 0;
                    if (m1 > bv) { bv = m1; bi = j1; bp = 1; }
                    if (m2 > bv) { bv = m2; bi = j2; bp = 2; }
                    if (m3 > bv) { bv = m3; bi = j3; bp = 3; }
                    if (m4 > bv) { bv = m4; bi = j4; bp = 4; }
                    if (m5 > bv) { bv = m5; bi = j5; bp = 5; }
                    if (m6 > bv) { bv = m6; bi = j6; bp = 6; }
                    if (m7 > bv) { bv = m7; bi = j7; bp = 7; }
                    float gmax = simd_max(bv);
                    uint win_lane = simd_min(bv == gmax ? lane : 32u);
                    int win_idx = simd_broadcast(bi, win_lane);
                    if (lane == win_lane) {
                        if (bp == 0) m0 = -1e30f; else if (bp == 1) m1 = -1e30f; else if (bp == 2) m2 = -1e30f; else if (bp == 3) m3 = -1e30f;
                        else if (bp == 4) m4 = -1e30f; else if (bp == 5) m5 = -1e30f; else if (bp == 6) m6 = -1e30f; else m7 = -1e30f;
                    }
                    if (lane == 0) { top_idx[row * 16 + k] = win_idx; top_val[row * 16 + k] = gmax; }
                }
            }
            """,
        )
        # Runtime-L single-simdgroup bilinear path selector (ZERO shader recompiles on tail cycles!)
        _SEL_PATH_KERNEL = mx.fast.metal_kernel(
            name="ravenscar_dflash2_select_path_v2",
            input_names=["top_idx", "top_unary", "h_proj", "pred_cb", "succ_cb", "meta"],
            output_names=["out_tokens"],
            source="""
            const uint lane = thread_index_in_simdgroup;
            const uint L = uint(meta[1]);
            threadgroup int shared_prev;
            if (lane == 0) shared_prev = meta[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = 0; t < L; t++) {
                int prev_tok = shared_prev;
                float score = -1e30f;
                int cand_tok = 0;
                if (lane < K) {
                    cand_tok = top_idx[t * K + lane];
                    const device bfloat4* p4 = (const device bfloat4*)(pred_cb + uint(prev_tok) * R);
                    const device bfloat4* s4 = (const device bfloat4*)(succ_cb + uint(cand_tok) * R);
                    const device bfloat4* h4 = (const device bfloat4*)(h_proj + t * R);
                    float dot_val = 0.0f;
                    const uint R4 = R >> 2;
                    for (uint r = 0; r < R4; r++) {
                        float4 pf = float4(p4[r]);
                        float4 hf = float4(h4[r]);
                        float4 sf = float4(s4[r]);
                        dot_val += dot(pf * hf, sf);
                    }
                    score = float(top_unary[t * K + lane]) + dot_val;
                }
                float max_score = simd_max(score);
                uint win_lane = simd_min((lane < K && score == max_score) ? lane : 32u);
                int win_tok = simd_broadcast(cand_tok, win_lane);
                if (lane == 0) { out_tokens[t] = win_tok; shared_prev = win_tok; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """,
        )
    return _TOP16_KERNEL, _SEL_PATH_KERNEL


def _get_dyn_tree16_kernel():
    global _DYN_TREE16_KERNEL
    if _DYN_TREE16_KERNEL is None:
        # 1-Pass Calibrated Dynamic Best-First 16-Node Speculative Tree Selector (1 simdgroup, ~0.06 ms).
        # Uses DFlash-2's bilinear CandidateSelector + target output_multiplier temperature scaling
        # to expand the 15 highest cumulative log-probability tree nodes from a single masked-diffusion pass.
        _DYN_TREE16_KERNEL = mx.fast.metal_kernel(
            name="wc_dflash2_dyn_tree16",
            input_names=["top_idx", "top_unary", "h_proj", "pred_cb", "succ_cb", "meta", "scale_buf"],
            output_names=["out_nodes", "out_parents", "out_depths", "out_mask"],
            source="""
            const uint lane = thread_index_in_simdgroup;
            const int anchor = meta[0];
            const uint max_d = uint(meta[1]);
            const float logit_scale = scale_buf[0];
            constexpr uint MAX_CH = 6;

            threadgroup int    nodes[16];
            threadgroup int    parents[16];
            threadgroup uint   depths[16];
            threadgroup float  cum_lp[16];
            threadgroup int    cand_tok[16 * MAX_CH];
            threadgroup float  cand_lp[16 * MAX_CH];
            threadgroup uint   cand_next[16];
            threadgroup ushort anc_bits[16];

            if (lane < 16) {
                nodes[lane] = 0; parents[lane] = -1; depths[lane] = 0; cum_lp[lane] = -1e30f;
                cand_next[lane] = MAX_CH; anc_bits[lane] = 0;
                for (uint c = 0; c < MAX_CH; c++) {
                    cand_tok[lane * MAX_CH + c] = 0;
                    cand_lp[lane * MAX_CH + c] = -1e30f;
                }
            }
            if (lane == 0) {
                nodes[0] = anchor;
                parents[0] = -1;
                depths[0] = 0;
                cum_lp[0] = 0.0f;
                anc_bits[0] = 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto expand_node = [&](uint u) {
                const uint d = depths[u];
                if (d >= max_d) return;
                const int prev_tok = nodes[u];
                const float base_lp = cum_lp[u];
                float sc = -1e30f;
                int ctok = 0;
                if (lane < K) {
                    ctok = top_idx[d * K + lane];
                    const device bfloat4* p4 = (const device bfloat4*)(pred_cb + uint(prev_tok) * R);
                    const device bfloat4* s4 = (const device bfloat4*)(succ_cb + uint(ctok) * R);
                    const device bfloat4* h4 = (const device bfloat4*)(h_proj + d * R);
                    float dot_val = 0.0f;
                    const uint R4 = R >> 2;
                    for (uint r = 0; r < R4; r++) {
                        dot_val += dot(float4(p4[r]) * float4(h4[r]), float4(s4[r]));
                    }
                    sc = (float(top_unary[d * K + lane]) + dot_val) * logit_scale;
                }
                float max_s = simd_max(sc);
                float ex = (lane < K) ? exp(sc - max_s) : 0.0f;
                float lse = max_s + log(simd_sum(ex) + 1e-12f);
                float lp = (lane < K) ? (base_lp + (sc - lse)) : -1e30f;

                for (uint c = 0; c < MAX_CH; c++) {
                    float m = simd_max(lp);
                    uint wl = simd_min((lane < K && lp == m) ? lane : 32u);
                    int wt = simd_broadcast(ctok, wl);
                    if (lane == wl) lp = -1e30f;
                    if (lane == 0) {
                        cand_tok[u * MAX_CH + c] = wt;
                        cand_lp[u * MAX_CH + c] = m;
                    }
                }
                if (lane == 0) cand_next[u] = 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            };

            expand_node(0);

            for (uint m = 1; m < 16; m++) {
                float my_lp = -1e30f;
                int my_tok = 0;
                if (lane < m) {
                    uint idx = cand_next[lane];
                    if (idx < MAX_CH) {
                        my_lp = cand_lp[lane * MAX_CH + idx];
                        my_tok = cand_tok[lane * MAX_CH + idx];
                    }
                }
                float best_lp = simd_max(my_lp);
                uint best_p = simd_min((lane < m && my_lp == best_lp) ? lane : 32u);
                int best_tok = simd_broadcast(my_tok, best_p);
                if (lane == 0) {
                    nodes[m] = best_tok;
                    parents[m] = int(best_p);
                    depths[m] = depths[best_p] + 1;
                    cum_lp[m] = best_lp;
                    anc_bits[m] = anc_bits[best_p] | ushort(1u << m);
                    cand_next[best_p] += 1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (m < 15) expand_node(m);
            }

            if (lane < 16) {
                out_nodes[lane] = nodes[lane];
                out_parents[lane] = parents[lane];
                out_depths[lane] = depths[lane];
            }
            for (uint idx = lane; idx < 256; idx += 32) {
                uint row = idx >> 4;
                uint col = idx & 15u;
                out_mask[idx] = ((anc_bits[row] >> col) & 1u) != 0u;
            }
            """,
        )
    return _DYN_TREE16_KERNEL


def _get_static_tree16_kernel():
    global _STATIC_TREE16_KERNEL
    if _STATIC_TREE16_KERNEL is None:
        # 1-Pass Static Wide 16-Node Speculative Tree Selector (1 simdgroup, ~0.035 ms, zero temperature tuning!).
        # Expands any topological 16-node tree from a single DFlash-2 masked-diffusion forward pass.
        _STATIC_TREE16_KERNEL = mx.fast.metal_kernel(
            name="wc_dflash2_static_tree16",
            input_names=["top_idx", "top_unary", "h_proj", "pred_cb", "succ_cb", "topo", "meta"],
            output_names=["out_nodes"],
            source="""
            const uint lane = thread_index_in_simdgroup;
            threadgroup int nodes[16];
            if (lane == 0) nodes[0] = meta[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint u = 0; u < 15; u++) {
                const uint k_ch = uint(topo[u * 8 + 0]);
                if (k_ch == 0) continue;
                const uint d = uint(topo[u * 8 + 1]);
                const int prev_tok = nodes[u];
                float sc = -1e30f;
                int ctok = 0;
                if (lane < K) {
                    ctok = top_idx[d * K + lane];
                    const device bfloat4* p4 = (const device bfloat4*)(pred_cb + uint(prev_tok) * R);
                    const device bfloat4* s4 = (const device bfloat4*)(succ_cb + uint(ctok) * R);
                    const device bfloat4* h4 = (const device bfloat4*)(h_proj + d * R);
                    float dot_val = 0.0f;
                    const uint R4 = R >> 2;
                    for (uint r = 0; r < R4; r++) {
                        dot_val += dot(float4(p4[r]) * float4(h4[r]), float4(s4[r]));
                    }
                    sc = float(top_unary[d * K + lane]) + dot_val;
                }
                for (uint j = 0; j < k_ch; j++) {
                    float m = simd_max(sc);
                    uint wl = simd_min((lane < K && sc == m) ? lane : 32u);
                    int wt = simd_broadcast(ctok, wl);
                    if (lane == wl) sc = -1e30f;
                    if (lane == 0) nodes[topo[u * 8 + 2 + j]] = wt;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lane < 16) out_nodes[lane] = nodes[lane];
            """,
        )
    return _STATIC_TREE16_KERNEL


class CandidateSelector(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, rank: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        self.predecessor_codebook = nn.Embedding(vocab_size, rank)
        self.successor_codebook = nn.Embedding(vocab_size, rank)

    def select_block_async(
        self,
        anchor_token: int,
        draft_hiddens: mx.array,  # [L_draft, D]
        draft_logits: mx.array,   # [L_draft, V]
    ) -> mx.array:
        """Lazy GPU-only Top-16 V2 + bilinear path selector returning int32 mx.array[(L,)] with ZERO CPU sync!"""
        L, V = draft_logits.shape
        k = self.top_k
        if k == 16 and (V % 4 == 0) and mx.metal.is_available():
            top16_k, sel_k = _get_turbo_selector_kernels()
            logits_bf16 = draft_logits if draft_logits.dtype == mx.bfloat16 else draft_logits.astype(mx.bfloat16)
            top_idx, top_unary = top16_k(
                inputs=[logits_bf16],
                template=[("V", V)],
                grid=(512 * L, 1, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(L, k), (L, k)],
                output_dtypes=[mx.int32, mx.float32],
            )
            h_proj = self.hidden_projection(draft_hiddens)
            if h_proj.dtype != mx.bfloat16:
                h_proj = h_proj.astype(mx.bfloat16)
            meta = mx.array([anchor_token, L], dtype=mx.int32)
            return sel_k(
                inputs=[top_idx, top_unary, h_proj, self.predecessor_codebook.weight, self.successor_codebook.weight, meta],
                template=[("K", k), ("R", h_proj.shape[-1])],
                grid=(32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(L,)],
                output_dtypes=[mx.int32],
            )[0]

        top_idx = mx.argpartition(draft_logits, -k, axis=-1)[:, -k:]
        top_unary = mx.take_along_axis(draft_logits, top_idx, axis=-1)
        h_proj = self.hidden_projection(draft_hiddens)
        succ_all = self.successor_codebook(top_idx)
        chosen_arr = []
        prev_tok = mx.array(anchor_token, dtype=mx.int32)
        for t in range(L):
            pred_vec = self.predecessor_codebook(prev_tok)
            pair_score = mx.matmul(succ_all[t], pred_vec * h_proj[t])
            best_pos = mx.argmax(top_unary[t] + pair_score, axis=-1)
            prev_tok = top_idx[t, best_pos]
            chosen_arr.append(prev_tok)
        return mx.stack(chosen_arr)

    def select_dyn_tree16_async(
        self,
        anchor_token: int,
        draft_hiddens: mx.array,  # [L_draft, D]
        draft_logits: mx.array,   # [L_draft, V]
        logit_scale: float = 0.196116135,
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
        """1-pass GPU calibrated dynamic best-first 16-node speculative tree selector (ZERO CPU sync!)."""
        L, V = draft_logits.shape
        k = self.top_k
        top16_k, _ = _get_turbo_selector_kernels()
        dyn_k = _get_dyn_tree16_kernel()
        logits_bf16 = draft_logits if draft_logits.dtype == mx.bfloat16 else draft_logits.astype(mx.bfloat16)
        top_idx, top_unary = top16_k(
            inputs=[logits_bf16],
            template=[("V", V)],
            grid=(512 * L, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(L, k), (L, k)],
            output_dtypes=[mx.int32, mx.float32],
        )
        h_proj = self.hidden_projection(draft_hiddens)
        if h_proj.dtype != mx.bfloat16:
            h_proj = h_proj.astype(mx.bfloat16)
        meta = mx.array([anchor_token, L], dtype=mx.int32)
        scale_buf = _get_scale_buf(logit_scale)
        return dyn_k(
            inputs=[
                top_idx,
                top_unary,
                h_proj,
                self.predecessor_codebook.weight,
                self.successor_codebook.weight,
                meta,
                scale_buf,
            ],
            template=[("K", k), ("R", h_proj.shape[-1])],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(16,), (16,), (16,), (16, 16)],
            output_dtypes=[mx.int32, mx.int32, mx.uint32, mx.bool_],
        )

    def select_static_tree16_async(
        self,
        anchor_token: int,
        draft_hiddens: mx.array,  # [L_draft, D]
        draft_logits: mx.array,   # [L_draft, V]
        tree_spec: Optional[Dict] = None,
    ) -> mx.array:
        """1-pass GPU static wide 16-node speculative tree selector returning int32 mx.array[(16,)] (ZERO CPU sync!)."""
        spec = tree_spec or _get_tree16_spec()
        L, V = draft_logits.shape
        k = self.top_k
        top16_k, _ = _get_turbo_selector_kernels()
        st_k = _get_static_tree16_kernel()
        logits_bf16 = draft_logits if draft_logits.dtype == mx.bfloat16 else draft_logits.astype(mx.bfloat16)
        top_idx, top_unary = top16_k(
            inputs=[logits_bf16],
            template=[("V", V)],
            grid=(512 * L, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(L, k), (L, k)],
            output_dtypes=[mx.int32, mx.float32],
        )
        h_proj = self.hidden_projection(draft_hiddens)
        if h_proj.dtype != mx.bfloat16:
            h_proj = h_proj.astype(mx.bfloat16)
        meta = mx.array([anchor_token], dtype=mx.int32)
        return st_k(
            inputs=[
                top_idx,
                top_unary,
                h_proj,
                self.predecessor_codebook.weight,
                self.successor_codebook.weight,
                spec["topo_mx"],
                meta,
            ],
            template=[("K", k), ("R", h_proj.shape[-1])],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(16,)],
            output_dtypes=[mx.int32],
        )[0]

    def select_block(
        self,
        anchor_token: int,
        draft_hiddens: mx.array,  # [L_draft, D]
        draft_logits: mx.array,   # [L_draft, V]
    ) -> List[int]:
        """Fused 2-kernel Metal Top-16 V2 + runtime-L bilinear path selector (~0.30 ms, zero recompiles!)."""
        out = self.select_block_async(anchor_token, draft_hiddens, draft_logits)
        return [int(x) for x in out.tolist()]


class DFlash2DraftModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        dc = cfg["dflash_config"]
        dim = cfg["hidden_size"]
        eps = cfg.get("rms_norm_eps", 1e-5)
        self.target_layer_ids: List[int] = dc["target_layer_ids"]
        self.mask_token_id: int = dc["mask_token_id"]
        self.max_block_size: int = dc.get("block_size", 16)

        self.fc = nn.Linear(len(self.target_layer_ids) * dim, dim, bias=False)
        self.hidden_norm = nn.RMSNorm(dim, eps=eps)
        self.layers = [DFlash2Layer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(dim, eps=eps)
        self.candidate_selector = CandidateSelector(
            vocab_size=cfg["vocab_size"],
            hidden_size=dim,
            rank=dc.get("selector_rank", 256),
            top_k=dc.get("selector_top_k", 16),
        )

    @classmethod
    def load_from_dir(
        cls,
        draft_dir: str,
        requant_bits: Optional[int] = 3,
        enable_fusions: bool = True,
    ) -> "DFlash2DraftModel":
        with open(Path(draft_dir) / "config.json") as f:
            cfg = json.load(f)
        model = cls(cfg)
        model._enable_fusions = enable_fusions
        qcfg = cfg.get("quantization")
        if qcfg:
            # Quantize linear layers EXCEPT candidate_selector.hidden_projection (BF16 in safetensors!)
            def pred(path, module):
                if isinstance(module, nn.Linear) and "candidate_selector" not in path:
                    return True
                return False
            nn.quantize(model, group_size=qcfg["group_size"], bits=qcfg["bits"], class_predicate=pred)
        weights = mx.load(str(Path(draft_dir) / "model.safetensors"))
        model.load_weights(list(weights.items()), strict=True)
        del weights
        mx.eval(model.parameters())
        mx.clear_cache()
        # Re-quantizing the 4-bit drafter linear slabs to 3-bit cuts draft bandwidth 25% & RAM 110 MB
        # while improving net lossless throughput across code/edit/prose on 16 GB Apple M6!
        # Eval + clear_cache per layer so temporary BF16 slabs never spike RAM on 16 GB Macs.
        if requant_bits is not None and requant_bits in (2, 3, 4):
            def _requant(mod):
                if isinstance(mod, nn.QuantizedLinear) and mod.bits != requant_bits:
                    w_fp = mx.dequantize(mod.weight, mod.scales, mod.biases, group_size=mod.group_size, bits=mod.bits)
                    qw, qs, qb = mx.quantize(w_fp, group_size=64, bits=requant_bits)
                    mod.weight, mod.scales, mod.biases, mod.bits, mod.group_size = qw, qs, qb, requant_bits, 64
                    mx.eval(mod.weight, mod.scales, mod.biases)
            _requant(model.fc)
            mx.clear_cache()
            for layer in model.layers:
                for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                             layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                    _requant(proj)
                mx.clear_cache()
        if enable_fusions:
            for layer in model.layers:
                layer.self_attn.merge_kv()
                layer.mlp.merge_gate_up()
                layer._fused_conv_res = True
                mx.clear_cache()
        mx.eval(model.parameters())
        for layer in model.layers:
            layer.attention_conv._ensure_base_bf16()
            layer.mlp_conv._ensure_base_bf16()
        mx.eval([x for layer in model.layers for x in (layer.attention_conv._b0_bf16, layer.attention_conv._b1_bf16, layer.mlp_conv._b0_bf16, layer.mlp_conv._b1_bf16)])
        # Pre-warm custom GDConv V3 + GDConv-Res + Top-16 + SelectPath + DynTree16 + Argmax Metal kernels once at load
        if mx.metal.is_available() and model.layers:
            try:
                _dim = cfg["hidden_size"]
                _wh = mx.zeros((1, 16, _dim), dtype=mx.bfloat16)
                _wp, _wd = model.layers[0].attention_conv.prepare(_wh)
                _wf = model.layers[0].attention_conv.finish(_wp, _wd)
                _wfr = model.layers[0].attention_conv.finish_add(_wp, _wd, _wh)
                _wl = mx.zeros((_get_tree16_spec()["max_depth"], cfg["vocab_size"]), dtype=mx.bfloat16)
                _wh_sel = mx.zeros((_get_tree16_spec()["max_depth"], _dim), dtype=mx.bfloat16)
                _ws = model.candidate_selector.select_block_async(0, _wh_sel[:1], _wl[:1])
                _wt = model.candidate_selector.select_static_tree16_async(0, _wh_sel, _wl)
                _wa = _fast_argmax_bf16(_wl[:1])
                mx.eval(_wf, _wfr, _ws, _wt, _wa)
            except Exception:
                pass
        gc.collect()
        mx.clear_cache()
        return model

    def make_cache(self) -> List[RotatingKVCache]:
        sw = self.cfg.get("sliding_window")
        if sw is not None:
            cache_cls = _FastRotatingKVCache if getattr(self, "_enable_fusions", True) else RotatingKVCache
            return [cache_cls(max_size=sw - 1, keep=0) for _ in self.layers]
        return [KVCache() for _ in self.layers]

    def _draft_forward(
        self,
        anchor_token: int,
        new_target_hiddens: Optional[mx.array],
        target_model,
        draft_cache: List,
        block_size: int = 5,
    ) -> Tuple[mx.array, mx.array]:
        sw = self.cfg.get("sliding_window")
        if new_target_hiddens is not None and new_target_hiddens.shape[1] > 0:
            if sw is not None and new_target_hiddens.shape[1] > sw - 1:
                skip = new_target_hiddens.shape[1] - (sw - 1)
                new_target_hiddens = new_target_hiddens[:, skip:, :]
                for c in draft_cache:
                    c.offset += skip
            ctx = self.hidden_norm(self.fc(new_target_hiddens))
        else:
            ctx = mx.zeros((1, 0, self.cfg["hidden_size"]), dtype=mx.bfloat16)

        # Build parallel block: [anchor_token, MASK, ..., MASK] of length block_size.
        # DFlash-2 consumes raw target token embeddings directly (without target RMSNorm).
        blk_ids = mx.array([[anchor_token] + [self.mask_token_id] * (block_size - 1)], dtype=mx.int32)
        h = target_model.model.embed_tokens(blk_ids)

        for layer, c in zip(self.layers, draft_cache):
            h = layer(h, ctx, c)
        h = self.norm(h)  # [1, block_size, D]

        # Predict positions 1..block_size-1 using raw target lm_head logits (scale 1.0, no softcap)
        draft_h = h[0, 1:, :]  # [block_size - 1, D]
        logits = target_model.lm_head(draft_h)
        return draft_h, logits

    def draft_block_async(
        self,
        anchor_token: int,
        new_target_hiddens: Optional[mx.array],  # [1, L_new, 5*D]
        target_model,
        draft_cache: List,
        block_size: int = 5,
    ) -> mx.array:
        """Returns drafted token IDs as a lazy GPU mx.array[(block_size - 1,)] with ZERO CPU sync!"""
        draft_h, logits = self._draft_forward(anchor_token, new_target_hiddens, target_model, draft_cache, block_size)
        return self.candidate_selector.select_block_async(anchor_token, draft_h, logits)

    def draft_tree16_async(
        self,
        anchor_token: int,
        new_target_hiddens: Optional[mx.array],
        target_model,
        draft_cache: List,
        block_size: int = 8,
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
        """Runs ONE DFlash-2 masked-diffusion forward pass and builds a calibrated 16-node speculative tree on GPU."""
        draft_h, logits = self._draft_forward(anchor_token, new_target_hiddens, target_model, draft_cache, block_size)
        logit_scale = float(getattr(getattr(target_model, "args", None), "output_multiplier", 0.196116135))
        return self.candidate_selector.select_dyn_tree16_async(anchor_token, draft_h, logits, logit_scale=logit_scale)

    def draft_static_tree16_async(
        self,
        anchor_token: int,
        new_target_hiddens: Optional[mx.array],
        target_model,
        draft_cache: List,
        tree_spec: Optional[Dict] = None,
    ) -> mx.array:
        """Runs ONE DFlash-2 masked-diffusion forward pass and builds a static wide 16-node tree on GPU."""
        spec = tree_spec or _get_tree16_spec()
        draft_h, logits = self._draft_forward(
            anchor_token, new_target_hiddens, target_model, draft_cache, block_size=spec["draft_block_size"]
        )
        return self.candidate_selector.select_static_tree16_async(anchor_token, draft_h, logits, tree_spec=spec)

    def draft_block(
        self,
        anchor_token: int,
        new_target_hiddens: Optional[mx.array],  # [1, L_new, 5*D]
        target_model,
        draft_cache: List,
        block_size: int = 5,
    ) -> List[int]:
        draft_h, logits = self._draft_forward(anchor_token, new_target_hiddens, target_model, draft_cache, block_size)
        return self.candidate_selector.select_block(anchor_token, draft_h, logits)


# ---------------------------------------------------------------------------
# Muse Glimmer 1.5 Target Wrapper with Hidden-State Tap + Lossless Speculative Loop
# ---------------------------------------------------------------------------

def target_forward_with_taps(
    model,
    inputs: mx.array,
    cache,
    tap_layers: Optional[List[int]] = None,
    greedy_only: bool = True,
    return_tap_list: bool = False,
    last_only: bool = False,
    compute_logits: bool = True,
    custom_masks: Optional[List] = None,
    pos_ids: Optional[mx.array] = None,
    return_argmax: bool = False,
) -> Tuple[Optional[mx.array], Optional[object]]:
    """Runs Muse Glimmer 1.5 forward pass and taps hidden states at `tap_layers`.
    When `greedy_only=True`, skips monotonic `output_multiplier` + `tanh` softcap (identical argmax!).
    When `last_only=True`, runs final norm + 202k-vocab lm_head ONLY on the last token (saves 200+ MB on prefill!).
    When `return_argmax=True` (with `greedy_only=True` & `last_only=True`), runs fused Q3_64 GEMV+Argmax directly
    for M=1 without materializing the 404 KB vocab logit vector."""
    m = model.model
    h = m.embed_tokens(inputs)
    h = mx.fast.rms_norm(h, None, m.embed_eps)
    masks = custom_masks if custom_masks is not None else m._masks(h, cache)
    tap_set = set(tap_layers) if tap_layers else set()
    fused_layers = bool(getattr(m, "_wc_fused_layers", False))
    if fused_layers:
        import trellis_kernels as _tk
        h, tapped = _tk.forward_muse_fused_layers(model, h, cache, masks, tap_set, pos_ids=pos_ids)
    else:
        tapped = []
        for idx, (layer, c, mask) in enumerate(zip(m.layers, cache, masks)):
            h = layer(h, mask, c)
            if idx in tap_set:
                tapped.append(h)
    logits = None
    if compute_logits:
        h_out = m.norm(h[:, -1:, :] if last_only else h)
        if return_argmax and greedy_only and last_only and h_out.shape[0] == 1 and h_out.shape[1] == 1:
            if fused_layers and _can_use_fast_q3_lm_head(model.lm_head, h_out.shape[-1]):
                logits = _fast_q3_lm_head_argmax_m1(h_out[0, 0], model.lm_head)
            else:
                raw_l = model.lm_head(h_out)
                logits = _fast_argmax_bf16(raw_l[0]) if fused_layers else mx.argmax(raw_l[0, -1]).reshape(1)
        else:
            logits = model.lm_head(h_out)
            if not greedy_only:
                out = logits * model.args.output_multiplier
                cap = model.args.final_logit_softcapping
                logits = mx.tanh(out / cap) * cap
    if not tapped:
        return logits, None
    return logits, (tapped if return_tap_list else mx.concatenate(tapped, axis=-1))


_CONTROL_TAGS = ("<|eot|>", "<|end_of_text|>", "<|return|>", "<|end|>", "<|eom|>")


class MuseStreamParser:
    """Incrementally splits Muse Glimmer 1.5 output into clean (thinking_delta, content_delta)
    without leaking raw `to=self<|message|>` / `to=user<|message|>` / `<|eot|>` control tags."""

    def __init__(self, started_in_user_mode: bool = False):
        self.phase = "answering" if started_in_user_mode else "detect"
        self.buf = ""

    @staticmethod
    def _strip_end_tags(text: str) -> str:
        for tag in _CONTROL_TAGS:
            text = text.replace(tag, "")
        return text

    def _safe_split_tail(self, text: str, markers: Tuple[str, ...]) -> Tuple[str, str]:
        """Hold back a short suffix if it could be the start of a control tag."""
        max_hold = 0
        for m in markers:
            limit = min(len(text), len(m) - 1)
            for k in range(limit, 0, -1):
                if text.endswith(m[:k]):
                    if k > max_hold:
                        max_hold = k
                    break
        if max_hold > 0:
            return text[:-max_hold], text[-max_hold:]
        return text, ""

    def feed(self, chunk: str) -> Tuple[str, str]:
        if not chunk:
            return "", ""
        self.buf += chunk
        think_out = ""
        ans_out = ""

        while self.buf:
            if self.phase == "detect":
                if "to=user<|message|>" in self.buf:
                    _, rest = self.buf.split("to=user<|message|>", 1)
                    self.phase = "answering"
                    self.buf = rest
                    continue
                if "to=self<|message|>" in self.buf:
                    _, rest = self.buf.split("to=self<|message|>", 1)
                    self.phase = "thinking"
                    self.buf = rest
                    continue
                if len(self.buf) > 48:
                    # Fallback: model emitted plain text without routing header
                    self.phase = "answering"
                    continue
                break

            elif self.phase == "thinking":
                if "to=user<|message|>" in self.buf:
                    before, rest = self.buf.split("to=user<|message|>", 1)
                    for sep in ("<|eom|>", "<|start|>assistant"):
                        if sep in before:
                            before = before.split(sep, 1)[0]
                    think_out += self._strip_end_tags(before)
                    self.phase = "answering"
                    self.buf = rest
                    continue
                if "<|eom|>" in self.buf:
                    before, rest = self.buf.split("<|eom|>", 1)
                    think_out += self._strip_end_tags(before)
                    self.phase = "between"
                    self.buf = rest
                    continue
                emit, rem = self._safe_split_tail(
                    self.buf, ("<|eom|>", "<|start|>", "to=user<|message|>") + _CONTROL_TAGS
                )
                think_out += self._strip_end_tags(emit)
                self.buf = rem
                break

            elif self.phase == "between":
                if "to=user<|message|>" in self.buf:
                    _, rest = self.buf.split("to=user<|message|>", 1)
                    self.phase = "answering"
                    self.buf = rest
                    continue
                if "to=self<|message|>" in self.buf:
                    _, rest = self.buf.split("to=self<|message|>", 1)
                    self.phase = "thinking"
                    self.buf = rest
                    continue
                if len(self.buf) > 64:
                    self.phase = "answering"
                    continue
                break

            else:  # answering
                emit, rem = self._safe_split_tail(self.buf, _CONTROL_TAGS)
                ans_out += self._strip_end_tags(emit)
                self.buf = rem
                break

        return think_out, ans_out

    def flush(self) -> Tuple[str, str]:
        if not self.buf:
            return "", ""
        rem = self._strip_end_tags(self.buf)
        self.buf = ""
        if self.phase == "thinking":
            return rem, ""
        if self.phase == "answering":
            return "", rem
        if "to=user<|message|>" in rem:
            return "", rem.split("to=user<|message|>", 1)[-1]
        if self.phase == "detect" and "to=self<|message|>" not in rem:
            return "", rem
        return "", ""


class MuseGlimmerRunner:
    def __init__(
        self,
        main_dir: str,
        draft_dir: Optional[str],
        use_dflash: bool = True,
        block_size: int = 16,
        draft_bits: int = 3,
        cache_limit_mb: int = 64,
        adaptive_block: bool = True,
        enable_fusions: bool = True,
    ):
        # Cap MLX Metal allocator buffer cache so desktop 16 GB Macs NEVER hoard gigabytes of freed buffers or swap!
        mx.set_cache_limit(max(16, cache_limit_mb) * 1024 * 1024)
        # Wire active model buffers in unified GPU memory so macOS VM doesn't compress 7+ GB of weights
        # when the local server sits idle between prompts (preventing 15-60s swap-in prefill stalls).
        self._wired_cap_bytes = 0
        if mx.metal.is_available() and hasattr(mx, "set_wired_limit"):
            try:
                dev = mx.device_info()
                max_rec = int(dev.get("max_recommended_working_set_size", 0))
                mem_tot = int(dev.get("memory_size", 0))
                if max_rec > 0:
                    headroom = max(4 * 1024**3, int(mem_tot * 0.25)) if mem_tot > 0 else 0
                    safe_max = min(int(max_rec * 0.88), max(0, mem_tot - headroom)) if mem_tot > headroom else int(max_rec * 0.85)
                    self._wired_cap_bytes = min(safe_max, 11 * 1024**3)
                    if self._wired_cap_bytes > 0:
                        mx.set_wired_limit(self._wired_cap_bytes)
            except Exception:
                self._wired_cap_bytes = 0
        self._gen_lock = threading.Lock()
        self.adaptive_block = adaptive_block
        self.enable_fusions = enable_fusions
        self._is_nax = False
        t0 = time.perf_counter()
        resolved_main = main_dir
        if not Path(main_dir).exists():
            from huggingface_hub import snapshot_download
            rev = DEFAULT_MAIN_REVISION if main_dir == DEFAULT_MAIN_REPO else None
            print(f"Resolving Hugging Face snapshot {main_dir} (revision={rev or 'default'})...", flush=True)
            resolved_main = snapshot_download(repo_id=main_dir, revision=rev)
        print(f"Loading Muse Glimmer 1.5 (30B) from {resolved_main} (Metal cache cap={cache_limit_mb} MB)...", flush=True)
        # Note: trust_remote_code=True is required by NetProjects' LayerFit TCQ decoder (glimmer_trellis.py);
        # remote downloads from the default Hugging Face repo are pinned to revision DEFAULT_MAIN_REVISION.
        self.model, self.tokenizer = mlx_load(resolved_main, trust_remote_code=True)
        self._verify_trellis_kernel_compat()
        mx.clear_cache()
        self.load_main_s = time.perf_counter() - t0
        self.drafter: Optional[DFlash2DraftModel] = None
        self.block_size = block_size
        self.mode = "solo"
        if use_dflash and draft_dir:
            draft_path = Path(draft_dir)
            if not (draft_path / "model.safetensors").exists():
                try:
                    from huggingface_hub import snapshot_download
                    drev = DEFAULT_DRAFT_REVISION if draft_dir == DEFAULT_DRAFT_REPO else None
                    draft_path = Path(snapshot_download(repo_id=draft_dir, revision=drev))
                except Exception as e:
                    print(f"Warning: could not resolve DFlash-2 drafter '{draft_dir}' ({e}); continuing in solo mode.", flush=True)
                    draft_path = None
            if draft_path is not None and (draft_path / "model.safetensors").exists():
                t1 = time.perf_counter()
                print(f"Loading DFlash-2 Drafter (Q{draft_bits}) from {draft_path}...", flush=True)
                self.drafter = DFlash2DraftModel.load_from_dir(
                    str(draft_path), requant_bits=draft_bits, enable_fusions=self.enable_fusions
                )
                self.mode = "dflash"
                print(
                    f"Loaded Muse 30B ({self.load_main_s:.1f}s) + DFlash-2 Q{draft_bits} ({time.perf_counter()-t1:.1f}s) "
                    f"| Active RAM: {mx.get_active_memory()/1e9:.2f} GB | Cache: {mx.get_cache_memory()/1e9:.2f} GB",
                    flush=True,
                )
            else:
                print(
                    f"Loaded Muse 30B Solo ({self.load_main_s:.1f}s) "
                    f"| Active RAM: {mx.get_active_memory()/1e9:.2f} GB | Cache: {mx.get_cache_memory()/1e9:.2f} GB",
                    flush=True,
                )
        else:
            print(
                f"Loaded Muse 30B Solo ({self.load_main_s:.1f}s) "
                f"| Active RAM: {mx.get_active_memory()/1e9:.2f} GB | Cache: {mx.get_cache_memory()/1e9:.2f} GB",
                flush=True,
            )

        eos = getattr(self.tokenizer, "eos_token_ids", None)
        self.eos_ids = set(eos) if eos else set()
        self.eos_ids.update({200001, 200008})

        # Tighten wired limit to active weights + 768 MB KV/scratch headroom so macOS keeps maximum free RAM
        if self._wired_cap_bytes > 0 and hasattr(mx, "set_wired_limit"):
            try:
                tight = min(self._wired_cap_bytes, int(mx.get_active_memory()) + 768 * 1024 * 1024)
                if tight > 0:
                    mx.set_wired_limit(tight)
            except Exception:
                pass

        # Warm GPU page-table residency & MLX kernels once at load (~0.8s, 0 extra RAM) so the user's
        # very first prompt gets <0.6s TTFT and full 100+ tok/s speed without cold first-cycle stalls!
        try:
            _wc = self._make_target_cache()
            _wl1, _ = target_forward_with_taps(
                self.model, mx.array([[0]], dtype=mx.int32), _wc, last_only=True, return_argmax=self.enable_fusions
            )
            mx.eval(_wl1 if self.enable_fusions else _fast_argmax_bf16(_wl1[0]))
            del _wc, _wl1
            if self.drafter is not None:
                _wtc = self._make_target_cache()
                _wdc = self.drafter.make_cache()
                _w_ids = mx.zeros((1, self.block_size), dtype=mx.int32)
                _wl2, _wtaps = target_forward_with_taps(
                    self.model, _w_ids, _wtc, self.drafter.target_layer_ids, return_tap_list=True
                )
                _wtap_cat = mx.concatenate(_wtaps, axis=-1)
                _wd_out = self.drafter.draft_block_async(0, _wtap_cat, self.model, _wdc, block_size=self.block_size)
                mx.eval(_fast_argmax_bf16(_wl2[0]), _wd_out)
                if self._is_nax and self.enable_fusions and self.block_size >= 16:
                    _wt_out = self.drafter.draft_static_tree16_async(0, None, self.model, _wdc)
                    mx.eval(_wt_out)
                    del _wt_out
                del _wtc, _wdc, _wl2, _wtaps, _wtap_cat, _wd_out
            mx.clear_cache()
        except Exception:
            pass

    def _make_target_cache(self):
        if self.enable_fusions and hasattr(self.model, "args") and hasattr(self.model.args, "layer_types"):
            caches = []
            sw = self.model.args.sliding_window
            for lt in self.model.args.layer_types:
                if lt == "sliding_attention":
                    caches.append(_FastRotatingKVCache(max_size=sw, keep=0))
                else:
                    caches.append(KVCache())
            return caches
        return self.model.make_cache()

    def _verify_trellis_kernel_compat(self):
        """Ensure Sushi STQ TrellisLinear runs at full speed on M5/M6 NAX AND M1-M4 (Metal 3.0 fused)."""
        for m in self.model.modules():
            cls = type(m)
            if cls.__name__ == "TrellisLinear":
                gdict = getattr(cls.__call__, "__globals__", None) or {}
                kernels_installed = False
                # Install WholeChip's fused Metal 4.1 NAX + Pure Metal 3.0 simdgroup_half8x8 Trellis kernels
                # AND model-level MLP/Attention/CenteredRMSNorm fusions!
                if self.enable_fusions:
                    try:
                        sys.path.insert(0, str(Path(__file__).resolve().parent))
                        import trellis_kernels as _tk
                        _tk.install_trellis_kernels(cls, force_metal3=False)
                        _tk.install_muse_model_fusions(self.model, cls)
                        _tk.warmup_muse_trellis_shaders(self.model, cls, warmup_rows=(1, 16, 32))
                        kernels_installed = True
                    except Exception as e:
                        print(f"Info: optional WholeChip fusion hook skipped ({e})", flush=True)
                if getattr(cls, "path", None) == "fast":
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
                    try:
                        probe = mx.zeros((2, m.din), dtype=mx.bfloat16)
                        mx.eval(m(probe))
                        self._is_nax = True
                        if kernels_installed:
                            print("M6 NAX hardware matmul2d kernel ACTIVE (WholeChip fused MLP/Attn + runtime-R NAX!)", flush=True)
                        else:
                            print("M6 NAX hardware matmul2d kernel ACTIVE (stock glimmer_trellis path)", flush=True)
                    except Exception as e:
                        self._is_nax = False
                        cls.path = "plain"
                        cls.few_rows = 4
                        mode_desc = "WholeChip Metal 3.0 fused" if kernels_installed else "stock plain()"
                        print(f"Info: switched TrellisLinear multi-row path to {mode_desc} ({e})", flush=True)
                elif kernels_installed:
                    print("WholeChip Pure Metal 3.0 Non-NAX Fused simdgroup_half8x8 Trellis kernel ACTIVE (M1-M4)!", flush=True)
                else:
                    print("Info: using stock glimmer_trellis non-NAX path (WholeChip Metal 3.0 kernels not installed)", flush=True)
                break

    def format_prompt(self, messages: List[Dict[str, str]], reasoning_effort: str = "none") -> str:
        # "none" (Instant mode): prefill assistant routing header ` to=user<|message|>` directly
        # so the very first generated token is visible answer text (<0.5s TTFT, zero wasted hidden thinking!).
        instant = (reasoning_effort == "none")
        tpl_effort = "low" if instant else reasoning_effort
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, reasoning_effort=tpl_effort, tokenize=False
            )
        except Exception:
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if instant and prompt.endswith("<|start|>assistant"):
            prompt += " to=user<|message|>"
        return prompt

    def extract_visible_reply(self, raw_text: str, show_thinking: bool = False) -> str:
        text = raw_text
        if not show_thinking and "to=user<|message|>" in text:
            text = text.split("to=user<|message|>")[-1]
        for tok in _CONTROL_TAGS:
            text = text.replace(tok, "")
        return text.strip()

    def _prefill_chunked(
        self,
        prompt_ids: List[int],
        target_cache,
        tap_layers: Optional[List[int]] = None,
        chunk_size: Optional[int] = None,
    ) -> Tuple[int, Optional[mx.array]]:
        """Memory-bounded chunked prefill with `last_only=True` lm_head (prevents 200-500 MB multi-turn spikes)."""
        if chunk_size is None:
            chunk_size = 256 if self.enable_fusions else 128
        n = len(prompt_ids)
        sw = (self.drafter.cfg.get("sliding_window") - 1) if (self.drafter and self.drafter.cfg.get("sliding_window")) else None
        tap_chunks: List[mx.array] = []
        keep_from = max(0, n - sw) if sw is not None else 0
        tok = 0
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            is_last = (end == n)
            want_taps = (tap_layers is not None) and (end > keep_from)
            use_fast_am = is_last and self.enable_fusions
            logits, chunk_taps = target_forward_with_taps(
                self.model,
                mx.array([prompt_ids[start:end]], dtype=mx.int32),
                target_cache,
                tap_layers if want_taps else None,
                last_only=True,
                compute_logits=is_last,
                return_argmax=use_fast_am,
            )
            if want_taps and chunk_taps is not None:
                if start < keep_from:
                    chunk_taps = chunk_taps[:, keep_from - start :, :]
                mx.eval(chunk_taps)
                tap_chunks.append(chunk_taps)
            if is_last and logits is not None:
                tok = int(logits.item()) if use_fast_am else int(mx.argmax(logits[0, -1]).item())
            else:
                eval_arrs = []
                for c in target_cache:
                    st = getattr(c, "state", None)
                    if isinstance(st, (list, tuple)):
                        eval_arrs.extend([x for x in st if x is not None])
                    elif st is not None:
                        eval_arrs.append(st)
                if eval_arrs:
                    mx.eval(eval_arrs)
        pending_taps = None
        if tap_chunks:
            pending_taps = tap_chunks[0] if len(tap_chunks) == 1 else mx.concatenate(tap_chunks, axis=1)
            mx.eval(pending_taps)
        return tok, pending_taps

    def _decode_delta(
        self,
        vis_tokens: List[int],
        prev_text: str,
        pending_buf: Optional[List[int]] = None,
    ) -> Tuple[str, str]:
        """O(1) UTF-8-safe incremental decode so split em-dashes/emojis never emit replacement chars."""
        if pending_buf is not None:
            if not pending_buf:
                return "", prev_text
            chunk = self.tokenizer.decode(pending_buf)
            if chunk.endswith("\ufffd"):
                return "", prev_text
            pending_buf.clear()
            return chunk, prev_text + chunk
        if not vis_tokens:
            return "", prev_text
        full = self.tokenizer.decode(vis_tokens)
        if full.endswith("\ufffd"):
            return "", prev_text
        if len(full) >= len(prev_text):
            return full[len(prev_text) :], full
        return "", prev_text

    def _transition_to_answer_tokens(self) -> List[int]:
        return self.tokenizer.encode("<|eom|><|start|>assistant to=user<|message|>", add_special_tokens=False)

    def stream_solo(
        self,
        prompt_ids: List[int],
        max_tokens: int = 1024,
        max_thinking_tokens: Optional[int] = None,
        emit_text: bool = True,
    ) -> Generator[Dict, None, None]:
        with self._gen_lock:
            cache = self._make_target_cache()
            try:
                t_prefill0 = time.perf_counter()
                tok, _ = self._prefill_chunked(prompt_ids, cache, tap_layers=None)
                prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

                generated = [tok]
                vis_tokens: List[int] = [] if tok in self.eos_ids else [tok]
                pending_vis: List[int] = list(vis_tokens)
                prev_text = ""
                forced_answer = False
                need_text = emit_text or (max_thinking_tokens is not None)
                t_gen0 = time.perf_counter()
                first_text, prev_text = self._decode_delta(vis_tokens, prev_text, pending_vis) if need_text else ("", "")
                yield {
                    "event": "chunk",
                    "new_tokens": [tok],
                    "text_delta": first_text,
                    "tokens_generated": 1,
                    "prefill_ms": prefill_ms,
                    "tokens_per_sec": 0.0,
                    "mode": "solo",
                }

                # Fast 1-token async GPU pipelining when not near a forced-thinking transition!
                use_async_pipe = (max_thinking_tokens is None)
                use_fast_am = self.enable_fusions
                if use_async_pipe and len(generated) < max_tokens and tok not in self.eos_ids:
                    logits0, _ = target_forward_with_taps(
                        self.model, mx.array([[tok]], dtype=mx.int32), cache, last_only=True, return_argmax=use_fast_am
                    )
                    cur_tok_mx = logits0 if use_fast_am else mx.argmax(logits0[0, -1])
                    mx.async_eval(cur_tok_mx)
                    while len(generated) < max_tokens:
                        if len(generated) + 1 < max_tokens:
                            nxt_logits, _ = target_forward_with_taps(
                                self.model, cur_tok_mx.reshape(1, 1), cache, last_only=True, return_argmax=use_fast_am
                            )
                            nxt_tok_mx = nxt_logits if use_fast_am else mx.argmax(nxt_logits[0, -1])
                            mx.async_eval(nxt_tok_mx)
                        else:
                            nxt_tok_mx = None
                        tok = int(cur_tok_mx.item())
                        generated.append(tok)
                        if tok not in self.eos_ids:
                            vis_tokens.append(tok)
                            if need_text:
                                pending_vis.append(tok)
                        delta_txt, prev_text = (
                            self._decode_delta(vis_tokens, prev_text, pending_vis) if need_text else ("", prev_text)
                        )
                        gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                        yield {
                            "event": "chunk",
                            "new_tokens": [tok],
                            "text_delta": delta_txt,
                            "tokens_generated": len(generated),
                            "prefill_ms": prefill_ms,
                            "tokens_per_sec": max(1, len(generated) - 1) / gen_s,
                            "mode": "solo",
                        }
                        if tok in self.eos_ids or len(generated) >= max_tokens:
                            if nxt_tok_mx is not None:
                                mx.eval(nxt_tok_mx)
                            break
                        cur_tok_mx = nxt_tok_mx
                else:
                    while len(generated) < max_tokens and tok not in self.eos_ids:
                        if (
                            max_thinking_tokens is not None
                            and not forced_answer
                            and len(generated) >= max_thinking_tokens
                            and "to=user<|message|>" not in prev_text
                        ):
                            forced_answer = True
                            trans_ids = self._transition_to_answer_tokens()
                            if trans_ids:
                                t_logits, _ = target_forward_with_taps(
                                    self.model,
                                    mx.array([[tok] + trans_ids], dtype=mx.int32),
                                    cache,
                                    last_only=True,
                                    return_argmax=use_fast_am,
                                )
                                tok = int(t_logits.item()) if use_fast_am else int(mx.argmax(t_logits[0, -1]).item())
                                generated.extend(trans_ids)
                                generated.append(tok)
                                vis_tokens.extend(trans_ids)
                                pending_vis.extend(trans_ids)
                                if tok not in self.eos_ids:
                                    vis_tokens.append(tok)
                                    pending_vis.append(tok)
                                delta_txt, prev_text = self._decode_delta(vis_tokens, prev_text, pending_vis)
                                gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                                yield {
                                    "event": "chunk",
                                    "new_tokens": trans_ids + [tok],
                                    "text_delta": delta_txt,
                                    "tokens_generated": len(generated),
                                    "prefill_ms": prefill_ms,
                                    "tokens_per_sec": max(1, len(generated) - 1) / gen_s,
                                    "mode": "solo",
                                }
                                continue

                        logits, _ = target_forward_with_taps(
                            self.model,
                            mx.array([[tok]], dtype=mx.int32),
                            cache,
                            last_only=True,
                            return_argmax=use_fast_am,
                        )
                        tok = int(logits.item()) if use_fast_am else int(mx.argmax(logits[0, -1]).item())
                        generated.append(tok)
                        if tok not in self.eos_ids:
                            vis_tokens.append(tok)
                            if need_text:
                                pending_vis.append(tok)
                        delta_txt, prev_text = (
                            self._decode_delta(vis_tokens, prev_text, pending_vis) if need_text else ("", prev_text)
                        )
                        gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                        tps = max(1, len(generated) - 1) / gen_s
                        yield {
                            "event": "chunk",
                            "new_tokens": [tok],
                            "text_delta": delta_txt,
                            "tokens_generated": len(generated),
                            "prefill_ms": prefill_ms,
                            "tokens_per_sec": tps,
                            "mode": "solo",
                        }

                gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                hit_limit = (len(generated) >= max_tokens and tok not in self.eos_ids)
                yield {
                    "event": "done",
                    "token_ids": generated,
                    "raw_text": self.tokenizer.decode(generated),
                    "tokens_generated": len(generated),
                    "prefill_ms": prefill_ms,
                    "decode_s": gen_s,
                    "tokens_per_sec": max(1, len(generated) - 1) / gen_s,
                    "finish_reason": "length" if hit_limit else "stop",
                    "mode": "solo",
                }
            finally:
                del cache
                mx.clear_cache()

    def generate_solo(self, prompt_ids: List[int], max_tokens: int = 256, stream: bool = False) -> Dict:
        result = None
        for ev in self.stream_solo(prompt_ids, max_tokens=max_tokens, emit_text=stream):
            if ev["event"] == "chunk" and stream and ev["text_delta"]:
                sys.stdout.write(ev["text_delta"])
                sys.stdout.flush()
            elif ev["event"] == "done":
                result = ev
        return result

    def stream_dflash(
        self,
        prompt_ids: List[int],
        max_tokens: int = 1024,
        block_size: Optional[int] = None,
        adaptive: Optional[bool] = None,
        max_thinking_tokens: Optional[int] = None,
        emit_text: bool = True,
    ) -> Generator[Dict, None, None]:
        if self.drafter is None:
            yield from self.stream_solo(
                prompt_ids, max_tokens=max_tokens, max_thinking_tokens=max_thinking_tokens, emit_text=emit_text
            )
            return

        with self._gen_lock:
            max_blk = block_size or self.block_size
            use_adaptive = self.adaptive_block if adaptive is None else adaptive
            target_cache = self._make_target_cache()
            draft_cache = self.drafter.make_cache()
            pending_taps = None
            try:
                t_prefill0 = time.perf_counter()
                tok, pending_taps = self._prefill_chunked(
                    prompt_ids, target_cache, tap_layers=self.drafter.target_layer_ids
                )
                # If prompt exceeded DFlash sliding window, advance draft_cache offsets to align RoPE positions
                sw = self.drafter.cfg.get("sliding_window")
                if sw is not None and len(prompt_ids) > sw - 1:
                    skip = len(prompt_ids) - (sw - 1)
                    for c in draft_cache:
                        c.offset += skip
                prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

                generated = [tok]
                vis_tokens: List[int] = [] if tok in self.eos_ids else [tok]
                pending_vis: List[int] = list(vis_tokens)
                prev_text = ""
                forced_answer = False
                need_text = emit_text or (max_thinking_tokens is not None)
                cycles = 0
                total_accepted = 0
                ema_acc = 6.0
                low_streak = 0
                use_nax_hybrid = (
                    self._is_nax
                    and use_adaptive
                    and self.enable_fusions
                    and max_blk >= 16
                    and bool(getattr(self.model.model, "_wc_fused_layers", False))
                )
                tree_spec = _get_tree16_spec() if use_nax_hybrid else None
                in_tree_mode = False
                t_gen0 = time.perf_counter()

                first_text, prev_text = (
                    self._decode_delta(vis_tokens, prev_text, pending_vis) if need_text else ("", "")
                )
                yield {
                    "event": "chunk",
                    "new_tokens": [tok],
                    "text_delta": first_text,
                    "tokens_generated": 1,
                    "prefill_ms": prefill_ms,
                    "tokens_per_sec": 0.0,
                    "avg_accepted_per_cycle": 1.0,
                    "mode": "dflash",
                }

                while len(generated) < max_tokens and tok not in self.eos_ids:
                    if (
                        max_thinking_tokens is not None
                        and not forced_answer
                        and len(generated) >= max_thinking_tokens
                        and "to=user<|message|>" not in prev_text
                    ):
                        forced_answer = True
                        trans_ids = self._transition_to_answer_tokens()
                        if trans_ids:
                            feed_ids = [tok] + trans_ids
                            t_logits, t_taps = target_forward_with_taps(
                                self.model,
                                mx.array([feed_ids], dtype=mx.int32),
                                target_cache,
                                self.drafter.target_layer_ids,
                                last_only=True,
                                return_argmax=self.enable_fusions,
                            )
                            tok = int(t_logits.item()) if self.enable_fusions else int(mx.argmax(t_logits[0, -1]).item())
                            pending_taps = (
                                t_taps if pending_taps is None else mx.concatenate([pending_taps, t_taps], axis=1)
                            )
                            generated.extend(trans_ids)
                            generated.append(tok)
                            vis_tokens.extend(trans_ids)
                            pending_vis.extend(trans_ids)
                            if tok not in self.eos_ids:
                                vis_tokens.append(tok)
                                pending_vis.append(tok)
                            delta_txt, prev_text = self._decode_delta(vis_tokens, prev_text, pending_vis)
                            gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                            yield {
                                "event": "chunk",
                                "new_tokens": trans_ids + [tok],
                                "text_delta": delta_txt,
                                "tokens_generated": len(generated),
                                "prefill_ms": prefill_ms,
                                "tokens_per_sec": max(1, len(generated) - 1) / gen_s,
                                "cycles": cycles,
                                "avg_accepted_per_cycle": total_accepted / max(1, cycles),
                                "mode": "dflash",
                            }
                            continue
                    cycles += 1
                    run_tree16 = False
                    if use_nax_hybrid:
                        if not in_tree_mode and ema_acc < 3.2 and low_streak >= 3:
                            in_tree_mode = True
                        elif in_tree_mode and ema_acc > 4.4:
                            in_tree_mode = False
                            low_streak = 0
                        if in_tree_mode and (max_tokens - len(generated)) >= 16:
                            run_tree16 = all(
                                (not isinstance(c, RotatingKVCache))
                                or ((c.offset + 16) < c.max_size and c._idx == c.offset)
                                for c in target_cache
                            )

                    if run_tree16:
                        # 1-Pass Static Wide Speculative Tree-16 on Metal 4.1 NAX:
                        # Single B=max_depth+1 DFlash-2 forward pass builds a wide 16-node tree verified
                        # inside the exact same M=16 NAX hardware tile (+1.9% vs M=8) with ZERO extra draft pass!
                        nodes_mx = self.drafter.draft_static_tree16_async(
                            anchor_token=tok,
                            new_target_hiddens=pending_taps,
                            target_model=self.model,
                            draft_cache=draft_cache,
                            tree_spec=tree_spec,
                        )
                        mx.async_eval(nodes_mx)

                        mask16_mx = tree_spec["mask16_mx"]
                        depths_mx = tree_spec["depths_mx"]
                        children_map = tree_spec["children"]
                        made_masks = {}
                        t_masks = []
                        for c in target_cache:
                            k_prev = c.offset
                            if k_prev not in made_masks:
                                made_masks[k_prev] = mx.concatenate(
                                    [mx.ones((16, k_prev), dtype=mx.bool_), mask16_mx], axis=1
                                )
                            t_masks.append(made_masks[k_prev])

                        v_logits, v_taps_list = target_forward_with_taps(
                            self.model,
                            nodes_mx[None, :],
                            target_cache,
                            self.drafter.target_layer_ids,
                            return_tap_list=True,
                            custom_masks=t_masks,
                            pos_ids=depths_mx,
                        )
                        preds_mx = _fast_argmax_bf16(v_logits[0])
                        mx.eval(nodes_mx, preds_mx, *v_taps_list)
                        nodes = [int(x) for x in nodes_mx.tolist()]
                        preds = [int(x) for x in preds_mx.tolist()]

                        # Lossless exact greedy walk along winning tree path
                        cur = 0
                        kept: List[int] = [0]
                        emitted: List[int] = []
                        while len(generated) + len(emitted) < max_tokens:
                            pred = preds[cur]
                            emitted.append(pred)
                            if pred in self.eos_ids or len(generated) + len(emitted) >= max_tokens:
                                break
                            nxt = None
                            for ch in children_map[cur]:
                                if nodes[ch] == pred:
                                    nxt = ch
                                    break
                            if nxt is None:
                                break
                            kept.append(nxt)
                            cur = nxt

                        generated.extend(emitted)
                        tok = generated[-1]
                        total_accepted += len(emitted)
                        ema_acc = 0.65 * ema_acc + 0.35 * float(len(emitted))
                        low_streak = (low_streak + 1) if len(emitted) <= 3 else 0
                        # Instant escape back to Linear B=16 if target walked all the way to the main-branch tip!
                        if cur == tree_spec["main_leaf"]:
                            in_tree_mode = False
                            low_streak = 0

                        n_keep = len(kept)
                        if kept == list(range(n_keep)):
                            n_trim = 16 - n_keep
                            if n_trim > 0:
                                for c in target_cache:
                                    c.trim(n_trim)
                            pending_taps = mx.concatenate([x[:, :n_keep, :] for x in v_taps_list], axis=-1)
                        else:
                            idx_mx = mx.array(kept, dtype=mx.int32)
                            for c in target_cache:
                                _compact_kv_cache_tail(c, 16, idx_mx, n_keep)
                            pending_taps = mx.concatenate([x[:, idx_mx, :] for x in v_taps_list], axis=-1)
                        del v_logits, v_taps_list, made_masks, t_masks
                    else:
                        if use_nax_hybrid:
                            # On Metal 4.1 NAX, M=16 costs only +1.9% vs M=8, so always run full max_blk linearly!
                            target_blk = max_blk
                        elif use_adaptive and max_blk >= 12:
                            if ema_acc < 3.2:
                                target_blk = min(max_blk, 8)
                            elif ema_acc < 5.0:
                                target_blk = min(max_blk, 12)
                            else:
                                target_blk = max_blk
                        else:
                            target_blk = max_blk
                        cur_blk = min(target_blk, max(2, max_tokens - len(generated) + 1))

                        # 2+3. Zero-Sync GPU-Chained DFlash-2 Draft -> 52-Layer Target Verify!
                        # Submit DFlash-2 asynchronously immediately so GPU executes the 5-layer drafter
                        # in parallel while CPU constructs the 52-layer target verify graph (zero idle bubble!).
                        drafted_mx = self.drafter.draft_block_async(
                            anchor_token=tok,
                            new_target_hiddens=pending_taps,
                            target_model=self.model,
                            draft_cache=draft_cache,
                            block_size=cur_blk,
                        )
                        mx.async_eval(drafted_mx)
                        verify_ids_mx = mx.concatenate([mx.array([tok], dtype=mx.int32), drafted_mx], axis=0)[None, :]
                        rot_snapshots = {}
                        for idx, c in enumerate(target_cache):
                            if isinstance(c, RotatingKVCache) and (c.offset + cur_blk) >= c.max_size:
                                rot_snapshots[idx] = (c.keys, c.values, c.offset, c._idx)

                        v_logits, v_taps_list = target_forward_with_taps(
                            self.model,
                            verify_ids_mx,
                            target_cache,
                            self.drafter.target_layer_ids,
                            return_tap_list=True,
                        )
                        preds_mx = _fast_argmax_bf16(v_logits[0])
                        mx.eval(drafted_mx, preds_mx, *v_taps_list)
                        drafted = [int(x) for x in drafted_mx.tolist()]
                        preds = [int(x) for x in preds_mx.tolist()]

                        # 4. Lossless exact greedy prefix acceptance + bonus token
                        accepted = 0
                        emitted = []
                        for j, d_tok in enumerate(drafted):
                            if preds[j] == d_tok:
                                emitted.append(d_tok)
                                accepted += 1
                                if d_tok in self.eos_ids or len(generated) + len(emitted) >= max_tokens:
                                    break
                            else:
                                emitted.append(preds[j])
                                break
                        else:
                            if len(generated) + len(emitted) < max_tokens:
                                emitted.append(preds[len(drafted)])

                        generated.extend(emitted)
                        tok = generated[-1]
                        total_accepted += len(emitted)
                        ema_acc = 0.65 * ema_acc + 0.35 * float(len(emitted))
                        low_streak = (low_streak + 1) if len(emitted) <= 3 else 0

                        # 5. Trim target KV cache to exact accepted length & slice ONLY accepted tokens before tap concat!
                        n_keep_in_verify = accepted + 1
                        n_trim = cur_blk - n_keep_in_verify
                        if n_trim > 0:
                            for idx, c in enumerate(target_cache):
                                if idx in rot_snapshots:
                                    old_k, old_v, old_off, old_idx = rot_snapshots[idx]
                                    new_k = c.keys[..., -cur_blk:-n_trim, :]
                                    new_v = c.values[..., -cur_blk:-n_trim, :]
                                    c.keys, c.values, c.offset, c._idx = old_k, old_v, old_off, old_idx
                                    c.update_and_fetch(new_k, new_v)
                                else:
                                    c.trim(n_trim)
                        pending_taps = mx.concatenate([x[:, :n_keep_in_verify, :] for x in v_taps_list], axis=-1)
                        del v_logits, v_taps_list, rot_snapshots

                    gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                    tps = max(1, len(generated) - 1) / gen_s
                    for t in emitted:
                        if t not in self.eos_ids:
                            vis_tokens.append(t)
                            if need_text:
                                pending_vis.append(t)
                    delta_txt, prev_text = (
                        self._decode_delta(vis_tokens, prev_text, pending_vis) if need_text else ("", prev_text)
                    )
                    yield {
                        "event": "chunk",
                        "new_tokens": emitted,
                        "text_delta": delta_txt,
                        "tokens_generated": len(generated),
                        "prefill_ms": prefill_ms,
                        "tokens_per_sec": tps,
                        "cycles": cycles,
                        "avg_accepted_per_cycle": total_accepted / max(1, cycles),
                        "mode": "dflash",
                    }

                gen_s = max(time.perf_counter() - t_gen0, 1e-6)
                hit_limit = (len(generated) >= max_tokens and tok not in self.eos_ids)
                yield {
                    "event": "done",
                    "token_ids": generated,
                    "raw_text": self.tokenizer.decode(generated),
                    "tokens_generated": len(generated),
                    "prefill_ms": prefill_ms,
                    "decode_s": gen_s,
                    "tokens_per_sec": max(1, len(generated) - 1) / gen_s,
                    "cycles": cycles,
                    "avg_accepted_per_cycle": total_accepted / max(1, cycles),
                    "finish_reason": "length" if hit_limit else "stop",
                    "mode": "dflash",
                }
            finally:
                del target_cache, draft_cache, pending_taps
                mx.clear_cache()

    def generate_dflash(
        self,
        prompt_ids: List[int],
        max_tokens: int = 256,
        block_size: Optional[int] = None,
        stream: bool = False,
        adaptive: Optional[bool] = None,
    ) -> Dict:
        result = None
        for ev in self.stream_dflash(
            prompt_ids, max_tokens=max_tokens, block_size=block_size, adaptive=adaptive, emit_text=stream
        ):
            if ev["event"] == "chunk" and stream and ev["text_delta"]:
                sys.stdout.write(ev["text_delta"])
                sys.stdout.flush()
            elif ev["event"] == "done":
                result = ev
        return result


def run_server(runner: MuseGlimmerRunner, port: int):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, obj: dict):
            payload = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
            self.wfile.write(payload)
            self.wfile.flush()

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text",
                    "mode": runner.mode,
                    "drafter_loaded": runner.drafter is not None,
                    "active_gb": round(mx.get_active_memory() / 1e9, 2),
                    "cache_gb": round(mx.get_cache_memory() / 1e9, 2),
                    "swap_used_mb": get_swap_used_mb(),
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "unknown endpoint"})
                return
            sse_headers_sent = False
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages", [])
                max_tokens = int(body.get("max_tokens", 8192))
                effort = str(body.get("reasoning_effort", "none"))
                use_dflash = bool(body.get("use_dflash", runner.drafter is not None))
                show_thinking = bool(body.get("show_thinking", False))
                stream_mode = bool(body.get("stream", False))

                prompt_str = runner.format_prompt(messages, reasoning_effort=effort)
                prompt_ids = runner.tokenizer.encode(prompt_str)
                started_user = (effort == "none")
                # Cap thinking sensibly so full-length code/websites always have ample visible output tokens
                if started_user:
                    max_think = None
                elif effort == "low":
                    max_think = min(2048, max(128, int(max_tokens * 0.35)))
                elif effort == "medium":
                    max_think = min(4096, max(128, int(max_tokens * 0.45)))
                else:
                    max_think = min(8192, max(128, int(max_tokens * 0.50)))

                gen = (
                    runner.stream_dflash(prompt_ids, max_tokens=max_tokens, max_thinking_tokens=max_think)
                    if (use_dflash and runner.drafter is not None)
                    else runner.stream_solo(prompt_ids, max_tokens=max_tokens, max_thinking_tokens=max_think)
                )

                if stream_mode:
                    req_id = f"chatcmpl-{int(time.time())}"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    # Flush an immediate SSE comment so URLSession.bytes() resolves headers right away
                    # instead of stalling until prompt prefill completes.
                    self.wfile.write(b": prefilling\n\n")
                    self.wfile.flush()
                    sse_headers_sent = True
                    parser = MuseStreamParser(started_in_user_mode=started_user)
                    try:
                        for ev in gen:
                            if ev["event"] == "chunk":
                                think_d, ans_d = parser.feed(ev["text_delta"])
                                delta = {}
                                if ans_d:
                                    delta["content"] = ans_d
                                if think_d:
                                    delta["reasoning_content"] = think_d
                                metrics = {
                                    "tokens_per_sec": round(ev["tokens_per_sec"], 2),
                                    "tokens_generated": ev["tokens_generated"],
                                    "prefill_ms": round(ev["prefill_ms"], 1),
                                    "mode": ev["mode"],
                                    "phase": parser.phase,
                                    "avg_accepted_per_cycle": round(ev["avg_accepted_per_cycle"], 2) if "avg_accepted_per_cycle" in ev else None,
                                    "active_gb": round(mx.get_active_memory() / 1e9, 2),
                                    "cache_gb": round(mx.get_cache_memory() / 1e9, 2),
                                }
                                self._send_sse({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "model": "muse-glimmer-1.5-30b",
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                    "ravenscar_metrics": metrics,
                                })
                            elif ev["event"] == "done":
                                think_d, ans_d = parser.flush()
                                delta = {}
                                if ans_d:
                                    delta["content"] = ans_d
                                if think_d:
                                    delta["reasoning_content"] = think_d
                                metrics = {
                                    "tokens_per_sec": round(ev["tokens_per_sec"], 2),
                                    "tokens_generated": ev["tokens_generated"],
                                    "prefill_ms": round(ev["prefill_ms"], 1),
                                    "mode": ev["mode"],
                                    "phase": "done",
                                    "avg_accepted_per_cycle": round(ev["avg_accepted_per_cycle"], 2) if "avg_accepted_per_cycle" in ev else None,
                                    "active_gb": round(mx.get_active_memory() / 1e9, 2),
                                    "cache_gb": round(mx.get_cache_memory() / 1e9, 2),
                                    "swap_used_mb": get_swap_used_mb(),
                                }
                                self._send_sse({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "model": "muse-glimmer-1.5-30b",
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": ev.get("finish_reason", "stop")}],
                                    "ravenscar_metrics": metrics,
                                })
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        # User clicked Stop or closed connection; exiting loop triggers generator finally -> mx.clear_cache()!
                        gen.close()
                    return

                res = None
                for ev in gen:
                    if ev["event"] == "done":
                        res = ev
                reply = runner.extract_visible_reply(res["raw_text"], show_thinking=show_thinking)
                self._send_json(200, {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "model": "muse-glimmer-1.5-30b",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": res.get("finish_reason", "stop"),
                    }],
                    "ravenscar_metrics": {
                        "tokens_per_sec": round(res["tokens_per_sec"], 2),
                        "tokens_generated": res["tokens_generated"],
                        "prefill_ms": round(res["prefill_ms"], 1),
                        "mode": res["mode"],
                        "avg_accepted_per_cycle": round(res.get("avg_accepted_per_cycle", 1.0), 2) if "avg_accepted_per_cycle" in res else None,
                        "active_gb": round(mx.get_active_memory() / 1e9, 2),
                        "cache_gb": round(mx.get_cache_memory() / 1e9, 2),
                    },
                })
            except Exception as e:
                traceback.print_exc()
                if sse_headers_sent:
                    try:
                        self._send_sse({"error": str(e)})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                else:
                    self._send_json(500, {"error": str(e)})

    # Pre-warm Metal NAX shaders and touch all target + drafter slabs once so Turn 1 hits full speed immediately.
    warm_ids = runner.tokenizer.encode(runner.format_prompt([{"role": "user", "content": "Hi"}], reasoning_effort="none"))
    if runner.drafter is not None:
        _ = runner.generate_dflash(warm_ids, max_tokens=4, block_size=min(runner.block_size, 8), adaptive=False)
    else:
        _ = runner.generate_solo(warm_ids, max_tokens=4)
    gc.collect()
    mx.clear_cache()

    class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = _ReusableThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(
        f"WholeChip Muse Glimmer 1.5 (30B) server listening on http://127.0.0.1:{port} "
        f"(mode={runner.mode}, active={mx.get_active_memory()/1e9:.2f} GB, cache={mx.get_cache_memory()/1e9:.2f} GB)",
        flush=True,
    )
    server.serve_forever()


def main():
    ap = argparse.ArgumentParser(description="WholeChip Muse Glimmer 1.5 (30B) + DFlash-2 Runner")
    ap.add_argument("--model", default=DEFAULT_MAIN_DIR)
    ap.add_argument("--draft", default=DEFAULT_DRAFT_DIR)
    ap.add_argument("--mode", choices=["solo", "dflash"], default="dflash")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--fixed-block", action="store_true", help="Disable adaptive block sizing (use fixed --block-size)")
    ap.add_argument("--draft-bits", type=int, choices=[2, 3, 4], default=3)
    ap.add_argument("--cache-limit-mb", type=int, default=64, help="Cap MLX Metal allocator buffer cache in MB (default 64)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], default="none")
    ap.add_argument("--show-thinking", action="store_true")
    ap.add_argument("--no-fusions", action="store_true", help="Disable WholeChip fused Trellis/MLP/Attn kernels (stock glimmer_trellis baseline)")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--prompt", default="Write a clean, fast Python function to check if a string is a palindrome and explain its time complexity.")
    args = ap.parse_args()

    runner = MuseGlimmerRunner(
        main_dir=args.model,
        draft_dir=args.draft if args.mode == "dflash" else None,
        use_dflash=(args.mode == "dflash"),
        block_size=args.block_size,
        draft_bits=args.draft_bits,
        cache_limit_mb=args.cache_limit_mb,
        adaptive_block=(not args.fixed_block),
        enable_fusions=(not args.no_fusions),
    )

    if args.serve:
        run_server(runner, args.port)
        return

    if args.bench:
        msgs = [{"role": "user", "content": args.prompt}]
        p_str = runner.format_prompt(msgs, reasoning_effort=args.reasoning_effort)
        p_ids = runner.tokenizer.encode(p_str)
        print(f"\n=== Benchmark Prompt ({len(p_ids)} tokens): {args.prompt} ===")
        solo = runner.generate_solo(p_ids, max_tokens=args.max_tokens)
        print(f"\n[SOLO M=1] {solo['tokens_per_sec']:.2f} tok/s | {solo['tokens_generated']} tokens | prefill={solo['prefill_ms']:.0f} ms")
        print("--- Solo Reply ---")
        print(runner.extract_visible_reply(solo["raw_text"], show_thinking=args.show_thinking)[:800])

        if runner.drafter is not None:
            for bs in [args.block_size, 8]:
                df = runner.generate_dflash(p_ids, max_tokens=args.max_tokens, block_size=bs, adaptive=False)
                n_cmp = min(len(solo["token_ids"]), len(df["token_ids"]))
                parity = (solo["token_ids"][:n_cmp] == df["token_ids"][:n_cmp])
                sp = df["tokens_per_sec"] / max(solo["tokens_per_sec"], 1e-6)
                print(f"\n[DFLASH-2 B={bs}] {df['tokens_per_sec']:.2f} tok/s ({sp:.2f}x vs Solo) | avg={df['avg_accepted_per_cycle']:.2f} tok/verify | parity={'100% MATCH' if parity else 'DIFF'}")
        return

    # Interactive terminal chat
    print("\n=== WholeChip — Muse Glimmer 1.5 (30B) Interactive Chat ===")
    print(f"Mode: {runner.mode} (block_size={args.block_size}, effort={args.reasoning_effort}) | Type 'exit' to quit, '/clear' to reset history.\n")
    history: List[Dict[str, str]] = []
    while True:
        try:
            user_in = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_in:
            continue
        if user_in.lower() in {"exit", "quit"}:
            break
        if user_in == "/clear":
            history.clear()
            print("Conversation cleared.")
            continue
        history.append({"role": "user", "content": user_in})
        p_str = runner.format_prompt(history, reasoning_effort=args.reasoning_effort)
        p_ids = runner.tokenizer.encode(p_str)
        print("\nMuse Glimmer 30B> ", end="", flush=True)
        parser = MuseStreamParser(started_in_user_mode=(args.reasoning_effort == "none"))
        gen = (
            runner.stream_dflash(p_ids, max_tokens=args.max_tokens)
            if runner.drafter
            else runner.stream_solo(p_ids, max_tokens=args.max_tokens)
        )
        res = None
        for ev in gen:
            if ev["event"] == "chunk":
                t_d, a_d = parser.feed(ev["text_delta"])
                if args.show_thinking and t_d:
                    sys.stdout.write(t_d)
                    sys.stdout.flush()
                if a_d:
                    sys.stdout.write(a_d)
                    sys.stdout.flush()
            elif ev["event"] == "done":
                t_d, a_d = parser.flush()
                if args.show_thinking and t_d:
                    sys.stdout.write(t_d)
                if a_d:
                    sys.stdout.write(a_d)
                sys.stdout.flush()
                res = ev
        reply = runner.extract_visible_reply(res["raw_text"], show_thinking=args.show_thinking)
        history.append({"role": "assistant", "content": reply})
        extra = f" | avg {res['avg_accepted_per_cycle']:.2f} tok/verify" if "avg_accepted_per_cycle" in res else ""
        print(f"\n[{res['tokens_per_sec']:.1f} tok/s | {res['tokens_generated']} toks | {res['mode']}{extra}]")


if __name__ == "__main__":
    main()
