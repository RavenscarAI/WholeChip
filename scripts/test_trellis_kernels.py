#!/usr/bin/env python3
# Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial
"""
Numerical parity test suite for WholeChip's fused Sushi STQ Trellis Metal kernels
(`scripts/trellis_kernels.py`), verifying:
  1. Pure Metal 3.0 Non-NAX `stq_metal3_matmul` vs stock `plain()` across M = 1, 2, 4, 8, 16, 32
  2. Metal 4.1 NAX `stq_nax_matmul` vs stock `plain()` (when NAX is available) across M = 1..32
  3. `fused_trellis_mlp` vs unfused `down(silu(gate(x)) * up(x))` across M = 1, 4, 16 (NAX + Metal 3.0)
  4. `fused_trellis_qkvg` vs unfused Q/K/V/G projections across M = 1, 4, 16 (NAX + Metal 3.0)
  5. `fused_trellis_gated_oproj` vs unfused `o_proj(out * sigmoid(gate))` across M = 1, 4, 16 (NAX + Metal 3.0)
  6. `_PrebakedRMSNorm` vs `CenteredRMSNorm` reference
"""
import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muse_glimmer_chat as mgc
import trellis_kernels as tk

_ST_DTYPE_MAP = {
    "U32": (np.uint32, mx.uint32),
    "I32": (np.int32, mx.int32),
    "F16": (np.float16, mx.float16),
    "BF16": (np.uint16, mx.bfloat16),
    "F32": (np.float32, mx.float32),
    "U8": (np.uint8, mx.uint8),
}


def _read_tensor(model_dir: Path, key: str) -> mx.array:
    candidates = (key, f"language_model.{key}") if not key.startswith("language_model.") else (key,)
    for fp in sorted(model_dir.glob("*.safetensors")):
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            found = next((c for c in candidates if c in hdr), None)
            if found is None:
                continue
            meta = hdr[found]
            start, end = meta["data_offsets"]
            f.seek(8 + hlen + start)
            raw = f.read(end - start)
            np_dt, mx_dt = _ST_DTYPE_MAP[meta["dtype"]]
            arr = np.frombuffer(raw, dtype=np_dt).reshape(meta["shape"]).copy()
            return mx.array(arr).view(mx_dt) if meta["dtype"] == "BF16" else mx.array(arr, dtype=mx_dt)
    raise KeyError(f"Tensor {key!r} not found in {model_dir}")


def _cosine(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf))
    val = (num / mx.maximum(den, 1e-12)).item()
    return float(val)


def _max_abs_err(a: mx.array, b: mx.array) -> float:
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _load_trellis_proj(gt_mod, model_dir: Path, prefix: str, din: int, dout: int):
    t = _read_tensor(model_dir, f"{prefix}.trellis")
    suh = _read_tensor(model_dir, f"{prefix}.suh")
    svh = _read_tensor(model_dir, f"{prefix}.svh")
    return gt_mod.TrellisLinear(t, suh, svh, din, dout)


class _DummyAttn:
    def __init__(self, q, k, v, g, o):
        self.q_proj = q
        self.k_proj = k
        self.v_proj = v
        self.gate_proj = g
        self.o_proj = o


def main():
    ap = argparse.ArgumentParser(description="Verify numerical parity of scripts/trellis_kernels.py on real layer weights")
    ap.add_argument("--model", default=mgc.DEFAULT_MAIN_DIR)
    ap.add_argument("--layer", type=int, default=26)
    args = ap.parse_args()

    model_dir = Path(args.model)
    if not (model_dir / "glimmer_trellis.py").exists():
        print(f"SKIP: local Muse Glimmer checkpoint not found at {model_dir}")
        sys.exit(0)

    mx.set_cache_limit(64 * 1024 * 1024)
    mx.random.seed(2026)

    spec = importlib.util.spec_from_file_location("wc_gt_test", str(model_dir / "glimmer_trellis.py"))
    gt_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gt_mod)
    cls = gt_mod.TrellisLinear
    gdict = cls.__call__.__globals__
    plain_ref_2d = gdict["plain"]
    def plain_ref(proj, x):
        orig = x.shape
        y2 = plain_ref_2d(proj, x.reshape(-1, orig[-1]))
        return y2.reshape(*orig[:-1], proj.dout)
    has_nax = bool(gdict.get("NAX", False))

    L = args.layer
    gate = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.mlp.gate_proj", 6656, 19968)
    up = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.mlp.up_proj", 6656, 19968)
    down = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.mlp.down_proj", 19968, 6656)

    q_p = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.self_attn.q_proj", 6656, 4096)
    k_p = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.self_attn.k_proj", 6656, 256)
    v_p = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.self_attn.v_proj", 6656, 256)
    g_p = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.self_attn.gate_proj", 6656, 4096)
    o_p = _load_trellis_proj(gt_mod, model_dir, f"model.layers.{L}.self_attn.o_proj", 4096, 6656)
    attn = _DummyAttn(q_p, k_p, v_p, g_p, o_p)

    checks = 0

    # 1 & 2. Single-slab matmul: Metal 3.0 Non-NAX & Metal 4.1 NAX vs stock plain()
    for M in (1, 2, 4, 8, 16, 24, 32, 35, 64):
        x = mx.random.normal((M, 6656), dtype=mx.bfloat16)
        y_ref = plain_ref(gate, x)
        y_m3 = tk.stq_metal3_matmul(gdict, gate.trellis, gate.suh, gate.svh, gate.dout, x)
        mx.eval(y_ref, y_m3)
        c = _cosine(y_ref, y_m3)
        e = _max_abs_err(y_ref, y_m3)
        assert c >= 0.99995, f"stq_metal3_matmul M={M} cos={c} err={e}"
        checks += 1
        if has_nax:
            y_nax = tk.stq_nax_matmul(gdict, gate.trellis, gate.suh, gate.svh, gate.dout, x)
            mx.eval(y_nax)
            cn = _cosine(y_ref, y_nax)
            en = _max_abs_err(y_ref, y_nax)
            assert cn >= 0.99995, f"stq_nax_matmul M={M} cos={cn} err={en}"
            checks += 1
    print(f"[PASS] Single-slab matmul (M=1..32, Metal 3.0{' + NAX' if has_nax else ''}) vs plain()")

    # 3, 4, 5. Model-level fusions across both Metal 3.0 and NAX paths
    paths = ["plain", "fast"] if has_nax else ["plain"]
    for path in paths:
        cls.path = path
        cls.few_rows = 1
        for M in (1, 4, 16, 35):
            x3 = mx.random.normal((1, M, 6656), dtype=mx.bfloat16)

            # Fused MLP vs reference
            y_mlp_ref = plain_ref(down, nn.silu(plain_ref(gate, x3)) * plain_ref(up, x3))
            y_mlp_fused = tk.fused_trellis_mlp(
                gdict, cls, x3,
                gate.trellis, gate.suh, gate.svh,
                up.trellis, up.suh, up.svh,
                down.trellis, down.suh, down.svh,
                down.dout,
            )
            mx.eval(y_mlp_ref, y_mlp_fused)
            cm = _cosine(y_mlp_ref, y_mlp_fused)
            assert cm >= 0.9995, f"fused_trellis_mlp path={path} M={M} cos={cm}"
            checks += 1

            # Fused QKVG vs reference
            q_ref, k_ref, v_ref, g_ref = plain_ref(q_p, x3), plain_ref(k_p, x3), plain_ref(v_p, x3), plain_ref(g_p, x3)
            q_f, k_f, v_f, g_f = tk.fused_trellis_qkvg(gdict, cls, attn, x3)
            mx.eval(q_ref, k_ref, v_ref, g_ref, q_f, k_f, v_f, g_f)
            for tag, rr, ff in (("q", q_ref, q_f), ("k", k_ref, k_f), ("v", v_ref, v_f), ("g", g_ref, g_f)):
                cq = _cosine(rr, ff)
                assert cq >= 0.9999, f"fused_trellis_qkvg({tag}) path={path} M={M} cos={cq}"
                checks += 1

            # Fused Gated o_proj vs reference
            xo = mx.random.normal((1, M, 4096), dtype=mx.bfloat16)
            xg = mx.random.normal((1, M, 4096), dtype=mx.bfloat16)
            o_ref = plain_ref(o_p, xo * mx.sigmoid(xg))
            o_f = tk.fused_trellis_gated_oproj(gdict, cls, o_p, xo, xg)
            mx.eval(o_ref, o_f)
            co = _cosine(o_ref, o_f)
            assert co >= 0.9995, f"fused_trellis_gated_oproj path={path} M={M} cos={co}"
            checks += 1
    print(f"[PASS] Fused MLP, QKVG, and Gated o_proj ({'/'.join(paths)}, M=1,4,16) vs plain() references")

    # 6. Pre-baked CenteredRMSNorm parity
    w_raw = mx.random.normal((6656,), dtype=mx.bfloat16) * 0.1
    x_norm = mx.random.normal((1, 8, 6656), dtype=mx.bfloat16)
    ref_norm = mx.fast.rms_norm(x_norm, 1.0 + w_raw, 1e-5)
    prebaked = tk._PrebakedRMSNorm(1.0 + w_raw, 1e-5)(x_norm)
    mx.eval(ref_norm, prebaked)
    cnorm = _cosine(ref_norm, prebaked)
    assert cnorm >= 0.999999 and _max_abs_err(ref_norm, prebaked) == 0.0
    checks += 1
    print(f"[PASS] _PrebakedRMSNorm bit-exact match (cos={cnorm:.6f})")

    # 7. Fused QK-norm + qk_scale + transpose + NeoX RoPE & zero-copy gated o_proj_t
    rope_ref = nn.RoPE(128, traditional=False, base=500000.0)
    for L_test in (1, 16, 35):
        q_raw = mx.random.normal((1, L_test, 4096), dtype=mx.bfloat16)
        k_raw = mx.random.normal((1, L_test, 256), dtype=mx.bfloat16)
        v_raw = mx.random.normal((1, L_test, 256), dtype=mx.bfloat16)
        for use_r in (True, False):
            qr = mx.fast.rms_norm(q_raw.reshape(1, L_test, 32, 128), None, 1e-5) * 3.87
            kr = mx.fast.rms_norm(k_raw.reshape(1, L_test, 2, 128), None, 1e-5)
            qr, kr, vr = qr.transpose(0, 2, 1, 3), kr.transpose(0, 2, 1, 3), v_raw.reshape(1, L_test, 2, 128).transpose(0, 2, 1, 3)
            if use_r:
                qr, kr = rope_ref(qr, offset=173), rope_ref(kr, offset=173)
            qf, kf, vf = tk.fused_qk_norm_rope_t(gdict, q_raw, k_raw, v_raw, 32, 2, 1e-5, 3.87, use_r, 500000.0, 173)
            mx.eval(qr, kr, vr, qf, kf, vf)
            assert _cosine(qr, qf) >= 0.99999 and _cosine(kr, kf) >= 0.99999 and _max_abs_err(vr, vf) == 0.0
            checks += 1
        # Zero-copy [1, 32, L, 128] gated o_proj_t vs fused_trellis_gated_oproj
        out_4d = mx.random.normal((1, 32, L_test, 128), dtype=mx.bfloat16)
        gate_3d = mx.random.normal((1, L_test, 4096), dtype=mx.bfloat16)
        for path in paths:
            cls.path = path
            o_std = tk.fused_trellis_gated_oproj(gdict, cls, o_p, out_4d.transpose(0, 2, 1, 3).reshape(1, L_test, 4096), gate_3d)
            o_zc = tk.fused_trellis_gated_oproj_t(gdict, cls, o_p, out_4d, gate_3d)
            mx.eval(o_std, o_zc)
            assert _cosine(o_std, o_zc) >= 0.999999 and _max_abs_err(o_std, o_zc) == 0.0
            checks += 1

    # 8. Fused inter/intra-layer norm+residual+norm+FWHT kernels (few, nax, m3)
    w_post = (1.0 + mx.random.normal((6656,), dtype=mx.bfloat16) * 0.1).astype(mx.bfloat16)
    w_pre  = (1.0 + mx.random.normal((6656,), dtype=mx.bfloat16) * 0.1).astype(mx.bfloat16)
    eps_b = tk._get_float2_buf(1e-8, 1e-5)
    for R_test in (1, 16, 35):
        res_in = mx.random.normal((1, R_test, 6656), dtype=mx.bfloat16)
        h_in   = mx.random.normal((1, R_test, 6656), dtype=mx.bfloat16)
        ref_res = res_in + mx.fast.rms_norm(h_in, w_post, 1e-8)
        ref_pre = mx.fast.rms_norm(ref_res, w_pre, 1e-5)
        nra_out = tk._get_aux_kernel(gdict, "norm_res_add")(
            inputs=[res_in, h_in, w_post, eps_b], template=[("XW", 6656)],
            grid=(512, R_test, 1), threadgroup=(512, 1, 1),
            output_shapes=[(1, R_test, 6656)], output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(ref_res, ref_pre, nra_out)
        assert _cosine(ref_res, nra_out) >= 0.999995
        checks += 1
        if R_test == 1:
            r_out, xg, xu = tk._get_aux_kernel(gdict, "nrn_pair_few")(
                inputs=[res_in, h_in, w_post, w_pre, gate.suh, up.suh, eps_b], template=[("XW", 6656)],
                grid=(512, 1, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, 1, 6656), (1, 6656), (1, 6656)], output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
            )
            xg_r, xu_r = tk._get_aux_kernel(gdict, "few_in_pair")(
                inputs=[ref_pre.reshape(1, 6656), gate.suh, up.suh], template=[("TI", mx.bfloat16), ("XW", 6656), ("OW", 6656)],
                grid=(32 * 52, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, 6656), (1, 6656)], output_dtypes=[mx.float32, mx.float32],
            )
            mx.eval(r_out, xg, xu, xg_r, xu_r)
            assert _cosine(ref_res, r_out) >= 0.999995 and _cosine(xg_r, xg) >= 0.99999 and _cosine(xu_r, xu) >= 0.99999
            r4, xq, xk, xv, xgt = tk._get_aux_kernel(gdict, "nrn_in4_few")(
                inputs=[res_in, h_in, w_post, w_pre, q_p.suh, k_p.suh, v_p.suh, g_p.suh, eps_b], template=[("XW", 6656)],
                grid=(512, 1, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, 1, 6656)] + [(1, 6656)] * 4, output_dtypes=[mx.bfloat16] + [mx.float32] * 4,
            )
            xq_r, xk_r, xv_r, xgt_r = tk._get_aux_kernel(gdict, "few_in4")(
                inputs=[ref_pre.reshape(1, 6656), q_p.suh, k_p.suh, v_p.suh, g_p.suh], template=[("TI", mx.bfloat16), ("XW", 6656), ("OW", 6656)],
                grid=(32 * 52, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, 6656)] * 4, output_dtypes=[mx.float32] * 4,
            )
            mx.eval(r4, xq, xk, xv, xgt, xq_r, xk_r, xv_r, xgt_r)
            assert _cosine(ref_res, r4) >= 0.999995 and _cosine(xq_r, xq) >= 0.99999 and _cosine(xgt_r, xgt) >= 0.99999
            checks += 2
        else:
            rb = tk._get_r_buf(R_test)
            Bp = ((R_test + 15) // 16 + 1) // 2 * 2 if R_test > 16 else 1
            r_out, hg, hu = tk._get_aux_kernel(gdict, "nrn_pair_nax")(
                inputs=[res_in, h_in, w_post, w_pre, gate.suh, up.suh, eps_b, rb], template=[("XW", 6656), ("IT", 416)],
                grid=(512, Bp * 16, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, R_test, 6656), (Bp, 416, 256), (Bp, 416, 256)], output_dtypes=[mx.bfloat16, mx.float16, mx.float16],
            )
            hg_r, hu_r = tk._get_aux_kernel(gdict, "nax_in_pair")(
                inputs=[ref_pre.reshape(R_test, 6656), gate.suh, up.suh, rb], template=[("TI", mx.bfloat16), ("XW", 6656), ("IT", 416)],
                grid=(32 * 52, Bp * 16, 1), threadgroup=(32, 1, 1),
                output_shapes=[(Bp, 416, 256), (Bp, 416, 256)], output_dtypes=[mx.float16, mx.float16],
            )
            r4, hq, hk, hv, hgt = tk._get_aux_kernel(gdict, "nrn_in4_nax")(
                inputs=[res_in, h_in, w_post, w_pre, q_p.suh, k_p.suh, v_p.suh, g_p.suh, eps_b, rb], template=[("XW", 6656), ("IT", 416)],
                grid=(512, Bp * 16, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, R_test, 6656)] + [(Bp, 416, 256)] * 4, output_dtypes=[mx.bfloat16] + [mx.float16] * 4,
            )
            hq_r, hk_r, hv_r, hgt_r = tk._get_aux_kernel(gdict, "nax_in4")(
                inputs=[ref_pre.reshape(R_test, 6656), q_p.suh, k_p.suh, v_p.suh, g_p.suh, rb], template=[("TI", mx.bfloat16), ("XW", 6656), ("IT", 416)],
                grid=(32 * 52, Bp * 16, 1), threadgroup=(32, 1, 1),
                output_shapes=[(Bp, 416, 256)] * 4, output_dtypes=[mx.float16] * 4,
            )
            mx.eval(r_out, hg, hu, hg_r, hu_r, r4, hq, hk, hv, hgt, hq_r, hk_r, hv_r, hgt_r)
            assert _cosine(ref_res, r_out) >= 0.999995 and _cosine(hg_r, hg) >= 0.99999 and _cosine(hu_r, hu) >= 0.99999
            assert _cosine(ref_res, r4) >= 0.999995 and _cosine(hq_r, hq) >= 0.99999 and _cosine(hgt_r, hgt) >= 0.99999
            checks += 2
    print(f"[PASS] Fused QK-norm+RoPE, zero-copy gated o_proj_t, and NRN+FWHT layer boundary kernels")

    # 9. Serving & DFlash-2 primitives (Commit 3): _FastRotatingKVCache, GDConv+Res, merged Q3/Q4 projections, Q3 GEMV+Argmax, DynTree16
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    # 9a. _FastRotatingKVCache vs stock RotatingKVCache (prefill, multi-token, trim, chunk-grow, S=1, wrap-around)
    c_ref = RotatingKVCache(max_size=300, keep=0)
    c_fast = mgc._FastRotatingKVCache(max_size=300, keep=0)
    for step_s, trim_n in [(170, 0), (16, 10), (16, 5), (90, 0), (1, 0), (16, 0), (30, 0), (1, 0)]:
        kk = mx.random.normal((1, 2, step_s, 128), dtype=mx.bfloat16)
        vv = mx.random.normal((1, 2, step_s, 128), dtype=mx.bfloat16)
        kr, vr = c_ref.update_and_fetch(kk, vv)
        kf, vf = c_fast.update_and_fetch(kk, vv)
        mx.eval(kr, vr, kf, vf)
        assert c_ref.offset == c_fast.offset and kr.shape == kf.shape
        assert _max_abs_err(kr, kf) == 0.0 and _max_abs_err(vr, vf) == 0.0
        if trim_n > 0:
            c_ref.trim(trim_n)
            c_fast.trim(trim_n)
    checks += 1

    # 9b. _compact_kv_cache_tail on both KVCache and _FastRotatingKVCache
    for cache_cls in (lambda: KVCache(), lambda: mgc._FastRotatingKVCache(max_size=512, keep=0)):
        c_t = cache_cls()
        k0 = mx.random.normal((1, 2, 20, 128), dtype=mx.bfloat16)
        v0 = mx.random.normal((1, 2, 20, 128), dtype=mx.bfloat16)
        c_t.update_and_fetch(k0, v0)
        k16 = mx.random.normal((1, 2, 16, 128), dtype=mx.bfloat16)
        v16 = mx.random.normal((1, 2, 16, 128), dtype=mx.bfloat16)
        c_t.update_and_fetch(k16, v16)
        kept = [0, 5, 9, 14]
        idx_mx = mx.array(kept, dtype=mx.int32)
        mgc._compact_kv_cache_tail(c_t, 16, idx_mx, len(kept))
        k_next = mx.random.normal((1, 2, 4, 128), dtype=mx.bfloat16)
        v_next = mx.random.normal((1, 2, 4, 128), dtype=mx.bfloat16)
        kf, vf = c_t.update_and_fetch(k_next, v_next)
        k_exp = mx.concatenate([k0, k16[:, :, idx_mx, :], k_next], axis=2)
        v_exp = mx.concatenate([v0, v16[:, :, idx_mx, :], v_next], axis=2)
        mx.eval(kf, vf, k_exp, v_exp)
        assert c_t.offset == 28 and _max_abs_err(kf, k_exp) == 0.0 and _max_abs_err(vf, v_exp) == 0.0
        checks += 1

    # 9c. Fused GDConv stage-1 + residual add bit-exact parity
    gdc = mgc.GroupedDynamicCausalConv(512, kernel_size=2, group_size=16)
    gdc.base_kernel = mx.random.normal((2, 2, 512), dtype=mx.bfloat16) * 0.1
    gdc._ensure_base_bf16()
    for L_g in (1, 8, 16):
        h_g = mx.random.normal((1, L_g, 512), dtype=mx.bfloat16)
        r_g = mx.random.normal((1, L_g, 512), dtype=mx.bfloat16)
        d_g = mx.random.normal((1, L_g, 2 * 2 * (512 // 16)), dtype=mx.bfloat16) * 0.1
        ref_g = r_g + gdc.finish(h_g, d_g)
        fus_g = gdc.finish_add(h_g, d_g, r_g)
        mx.eval(ref_g, fus_g)
        assert _max_abs_err(ref_g, fus_g) == 0.0, f"GDConv finish_add mismatch L={L_g}"
        checks += 1

    # 9d. DFlash2MLP.merge_gate_up() and DFlash2Attention.merge_kv() parity (Q3 & Q4)
    for bits in (3, 4):
        dcfg = {
            "hidden_size": 512, "intermediate_size": 1024, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 128, "rms_norm_eps": 1e-5,
            "sliding_window": 256, "rope_parameters": {"rope_theta": 500000.0},
        }
        mlp_test = mgc.DFlash2MLP(dcfg)
        nn.quantize(mlp_test, group_size=64, bits=bits)
        x_m = mx.random.normal((1, 8, 512), dtype=mx.bfloat16)
        y_m_ref = mlp_test(x_m)
        mx.eval(y_m_ref)
        assert mlp_test.merge_gate_up()
        y_m_fus = mlp_test(x_m)
        mx.eval(y_m_fus)
        assert _cosine(y_m_ref, y_m_fus) >= 0.99999
        checks += 1

        attn_test = mgc.DFlash2Attention(dcfg)
        nn.quantize(attn_test, group_size=64, bits=bits)
        ctx_m = mx.random.normal((1, 6, 512), dtype=mx.bfloat16)
        y_a_ref = attn_test(x_m, ctx_m, None)
        mx.eval(y_a_ref)
        assert attn_test.merge_kv()
        y_a_fus = attn_test(x_m, ctx_m, None)
        mx.eval(y_a_fus)
        assert _cosine(y_a_ref, y_a_fus) >= 0.99999
        checks += 1

    # 9e. Fused M=1 Q3_64 lm_head GEMV+Argmax exact parity vs mx.argmax(QuantizedLinear)
    ql_lm = nn.QuantizedLinear(6656, 8192, bias=False, group_size=64, bits=3)
    mx.eval(ql_lm.parameters())
    for _ in range(10):
        x_lm = mx.random.normal((1, 6656), dtype=mx.bfloat16)
        ref_am = int(mx.argmax(ql_lm(x_lm)[0]).item())
        fus_am = int(mgc._fast_q3_lm_head_argmax_m1(x_lm[0], ql_lm).item())
        assert ref_am == fus_am, f"Q3_64 GEMV+Argmax mismatch: ref={ref_am} fus={fus_am}"
    checks += 1

    # 9f. 1-Pass Calibrated Dynamic Best-First Tree-16 invariants + calibrated branching behavior
    sel_t = mgc.CandidateSelector(vocab_size=256, hidden_size=64, rank=32, top_k=16)
    sel_t.predecessor_codebook.weight = mx.zeros((256, 32), dtype=mx.bfloat16)
    sel_t.successor_codebook.weight = mx.zeros((256, 32), dtype=mx.bfloat16)
    sel_t.hidden_projection.weight = mx.zeros((32, 64), dtype=mx.bfloat16)
    mx.eval(sel_t.parameters())
    h_t = mx.zeros((7, 64), dtype=mx.bfloat16)
    # Uncertain root (gap = 2.0 raw -> 0.39 nats after 0.196 scale) should branch at root!
    l_unc = mx.full((7, 256), -50.0, dtype=mx.bfloat16)
    l_unc[0, 10] = mx.array(20.0, dtype=mx.bfloat16)
    l_unc[0, 20] = mx.array(18.0, dtype=mx.bfloat16)
    l_unc[0, 30] = mx.array(17.0, dtype=mx.bfloat16)
    for d_i in range(1, 7):
        l_unc[d_i, 40 + d_i] = mx.array(20.0, dtype=mx.bfloat16)
        l_unc[d_i, 60 + d_i] = mx.array(15.0, dtype=mx.bfloat16)
    nodes_m, parents_m, depths_m, mask_m = sel_t.select_dyn_tree16_async(7, h_t, l_unc, logit_scale=0.196116135)
    mx.eval(nodes_m, parents_m, depths_m, mask_m)
    nodes_l = [int(x) for x in nodes_m.tolist()]
    parents_l = [int(x) for x in parents_m.tolist()]
    depths_l = [int(x) for x in depths_m.tolist()]
    mask_l = mask_m.tolist()
    assert nodes_l[0] == 7 and parents_l[0] == -1 and depths_l[0] == 0
    seen_edges = set()
    root_children = 0
    for u in range(1, 16):
        p = parents_l[u]
        assert 0 <= p < u and depths_l[u] == depths_l[p] + 1 and 1 <= depths_l[u] <= 7
        assert (p, nodes_l[u]) not in seen_edges
        seen_edges.add((p, nodes_l[u]))
        if p == 0:
            root_children += 1
    assert root_children >= 2, f"Calibrated Tree-16 failed to branch on uncertain root (root_children={root_children})"
    for i in range(16):
        anc = set()
        cur = i
        while cur >= 0:
            anc.add(cur)
            cur = parents_l[cur]
        for j in range(16):
            assert bool(mask_l[i][j]) == (j in anc), f"Tree mask mismatch at ({i},{j})"
    checks += 1

    # 9g. 1-Pass Static Wide Tree-16 selector exact top-k child selection & mask invariants
    spec_s = mgc._get_tree16_spec()
    st_nodes_mx = sel_t.select_static_tree16_async(7, h_t, l_unc, tree_spec=spec_s)
    mx.eval(st_nodes_mx)
    st_nodes = [int(x) for x in st_nodes_mx.tolist()]
    assert st_nodes[0] == 7
    root_ch = spec_s["children"][0]
    assert [st_nodes[c] for c in root_ch[:3]] == [10, 20, 30], f"StaticTree16 root top-3 mismatch: {[st_nodes[c] for c in root_ch]}"
    for u, chs in enumerate(spec_s["children"]):
        toks = [st_nodes[c] for c in chs]
        assert len(toks) == len(set(toks)), f"Duplicate sibling tokens at parent {u}: {toks}"
    checks += 1
    print(f"[PASS] Commit 3 serving primitives (_FastRotatingKVCache, GDConv-Res, merged Q3/Q4, Q3 GEMV+Argmax, Static+Dyn Tree16)")

    print(f"\nALL {checks}/{checks} trellis_kernels.py parity checks PASSED on L{L} ({mx.device_info().get('architecture', 'unknown')})!")


if __name__ == "__main__":
    main()
