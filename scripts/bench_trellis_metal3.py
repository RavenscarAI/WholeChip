#!/usr/bin/env python3
# Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial
"""
Reproducible micro-benchmark of WholeChip's Pure Metal 3.0 Non-NAX Fused `simdgroup_half8x8`
Sushi STQ Trellis kernel (`M = 1..32`, zero NAX, zero 266 MB temporary `dense()` allocation)
against stock `glimmer_trellis.py` (`few()` / `plain()`) and Apple M6 Metal 4.1 NAX `many()`.
"""
import argparse
import importlib.util
import json
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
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


def _read_safetensors_tensor(model_dir: Path, key: str) -> mx.array:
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


def main():
    ap = argparse.ArgumentParser(description="Benchmark Pure Metal 3.0 Non-NAX Fused Trellis kernel vs stock plain()/few()")
    ap.add_argument("--model", default=mgc.DEFAULT_MAIN_DIR)
    ap.add_argument("--layer", type=int, default=26)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--extended", action="store_true", help="Also benchmark M=1,64,128 (FEW V2 & NAX V4 TM=2 prefill)")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    model_dir = Path(args.model)
    mx.set_cache_limit(64 * 1024 * 1024)

    # Load ONLY ONE real 133M-param FFN slab (L26 mlp.gate_proj, 33.23 MB) directly from safetensors!
    spec = importlib.util.spec_from_file_location("wc_gt_bench", str(model_dir / "glimmer_trellis.py"))
    gt_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gt_mod)
    gdict = gt_mod.TrellisLinear.__call__.__globals__
    # Apply M6 NAX fix so we can compare against M6 NAX too
    old_expr = "get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>()"
    new_expr = (
        "get_destination_cooperative_tensor<"
        "decltype(g.template get_left_input_cooperative_tensor<half, half, float>()), "
        "decltype(g.template get_right_input_cooperative_tensor<half, half, float>()), "
        "float>()"
    )
    if old_expr in gdict.get("_MANY", ""):
        gdict["_MANY"] = gdict["_MANY"].replace(old_expr, new_expr)
        if "_K" in gdict:
            gdict["_K"].clear()

    prefix = f"model.layers.{args.layer}.mlp.gate_proj"
    t_arr = _read_safetensors_tensor(model_dir, f"{prefix}.trellis")
    suh = _read_safetensors_tensor(model_dir, f"{prefix}.suh")
    svh = _read_safetensors_tensor(model_dir, f"{prefix}.svh")

    proj = gt_mod.TrellisLinear(t_arr, suh, svh, 6656, 19968)
    plain_fn, few_fn, many_fn = gdict["plain"], gdict["few"], gdict["many"]
    has_nax = bool(gdict.get("NAX", False))

    m_list = [1, 2, 4, 8, 16, 24, 32, 64, 128] if args.extended else [2, 4, 8, 16, 24, 32]
    print(f"=== WholeChip Pure Metal 3.0 Non-NAX Fused Trellis V2 Benchmark (Real L{args.layer} mlp.gate_proj: 6656 x 19968, {t_arr.nbytes/1e6:.2f} MB) ===")
    rows = []
    for M in m_list:
        x = mx.random.normal((M, 6656), dtype=mx.bfloat16)
        mx.eval(x)

        y_ref = plain_fn(proj, x).astype(mx.float32)
        y_m3 = tk.stq_metal3_matmul(gdict, proj.trellis, proj.suh, proj.svh, proj.dout, x).astype(mx.float32)
        mx.eval(y_ref, y_m3)
        max_err = float(mx.max(mx.abs(y_ref - y_m3)).item())
        cos = float((mx.sum(y_ref * y_m3) / (mx.sqrt(mx.sum(y_ref**2)) * mx.sqrt(mx.sum(y_m3**2)))).item())
        cos_nax = None
        if has_nax:
            y_nax2 = tk.stq_nax_matmul(gdict, proj.trellis, proj.suh, proj.svh, proj.dout, x).astype(mx.float32)
            mx.eval(y_nax2)
            cos_nax = float((mx.sum(y_ref * y_nax2) / (mx.sqrt(mx.sum(y_ref**2)) * mx.sqrt(mx.sum(y_nax2**2)))).item())

        stock_name = "few" if M <= 4 else "plain"
        stock_fn = few_fn if M <= 4 else plain_fn

        # Measure peak temporary allocation of stock vs WholeChip M3!
        mx.clear_cache(); mx.reset_peak_memory()
        base_mem = mx.get_active_memory()
        mx.eval(stock_fn(proj, x))
        stock_temp_mb = max(0.0, (mx.get_peak_memory() - base_mem) / 1e6)

        mx.clear_cache(); mx.reset_peak_memory()
        base_mem = mx.get_active_memory()
        mx.eval(tk.stq_metal3_matmul(gdict, proj.trellis, proj.suh, proj.svh, proj.dout, x))
        m3_temp_mb = max(0.0, (mx.get_peak_memory() - base_mem) / 1e6)

        # Warm timed medians (single-shot + fused NAX v2 comparison)
        t_stock_l, t_m3_l, t_nax_l, t_nax2_l = [], [], [], []
        for _ in range(args.trials):
            t0 = time.perf_counter(); mx.eval(stock_fn(proj, x)); t_stock_l.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); mx.eval(tk.stq_metal3_matmul(gdict, proj.trellis, proj.suh, proj.svh, proj.dout, x)); t_m3_l.append((time.perf_counter() - t0) * 1e3)
            if has_nax:
                t0 = time.perf_counter(); mx.eval(many_fn(proj, x)); t_nax_l.append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter(); mx.eval(tk.stq_nax_matmul(gdict, proj.trellis, proj.suh, proj.svh, proj.dout, x)); t_nax2_l.append((time.perf_counter() - t0) * 1e3)
        t_stock_l.sort(); t_m3_l.sort(); t_nax_l.sort(); t_nax2_l.sort()
        med_stock = t_stock_l[len(t_stock_l) // 2]
        med_m3 = t_m3_l[len(t_m3_l) // 2]
        med_nax = t_nax_l[len(t_nax_l) // 2] if has_nax else None
        med_nax2 = t_nax2_l[len(t_nax2_l) // 2] if has_nax else None

        row = {
            "M": M,
            "stock_non_nax_path": stock_name,
            "stock_ms": round(med_stock, 3),
            "stock_temp_mb": round(stock_temp_mb, 1),
            "metal3_fused_ms": round(med_m3, 3),
            "metal3_temp_mb": round(m3_temp_mb, 1),
            "speedup_vs_stock": round(med_stock / med_m3, 2),
            "nax_stock_ms": round(med_nax, 3) if med_nax is not None else None,
            "nax_ms": round(med_nax2, 3) if med_nax2 is not None else None,
            "cos_vs_plain": round(cos, 6),
            "cos_nax_vs_plain": round(cos_nax, 6) if cos_nax is not None else None,
            "max_abs_err": float(f"{max_err:.3e}"),
        }
        rows.append(row)
        nax_s = f"{med_nax2:5.2f} ms (stock {med_nax:5.2f})" if med_nax2 is not None else "   n/a"
        print(
            f"  M={M:3d} | stock ({stock_name:5s}): {med_stock:6.2f} ms (temp {stock_temp_mb:5.1f} MB) | "
            f"WholeChip M3 Fused: {med_m3:5.2f} ms (temp {m3_temp_mb:4.1f} MB, {med_stock/med_m3:5.2f}x!) | "
            f"M6 NAX V4: {nax_s} | cos={cos:.6f}"
        )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "slab": f"L{args.layer} mlp.gate_proj (6656 x 19968, 33.23 MB 2-bit TCQ)",
            "device": mx.device_info().get("architecture", "unknown"),
            "rows": rows,
        }, indent=2))
        print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
