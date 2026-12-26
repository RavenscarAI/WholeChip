#!/usr/bin/env python3
# Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial
"""Reproducible MLX 4096^3 float16 / bfloat16 matmul control matching WholeChip's 2.5s x 3-trial probe."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser(description="Measure MLX 4096^3 FP16/BF16 matmul TFLOPS")
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--duration", type=float, default=2.5)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    n = args.size
    info = mx.device_info()
    out = {
        "mlx_version": mx.__version__,
        "is_nax_available": bool(mx.metal.is_nax_available()),
        "architecture": info.get("architecture"),
        "size": n,
        "duration_s": args.duration,
        "results": {},
    }
    print(f"mlx={mx.__version__} is_nax_available={out['is_nax_available']} arch={out['architecture']}")
    for name, dt in (("float16", mx.float16), ("bfloat16", mx.bfloat16)):
        a = mx.random.normal((n, n)).astype(dt)
        bs = [mx.random.normal((n, n)).astype(dt) for _ in range(4)]
        mx.eval(a, *bs)
        for _ in range(3):
            mx.eval(*[a @ b for b in bs])
        runs = []
        for _ in range(args.trials):
            t0, k = time.perf_counter(), 0
            while time.perf_counter() - t0 < args.duration:
                mx.eval(*[a @ b for b in bs])
                k += 4
            runs.append(round(2 * (n ** 3) * k / (time.perf_counter() - t0) / 1e12, 2))
        med = sorted(runs)[len(runs) // 2]
        out["results"][name] = {"trials_tflops": runs, "median_tflops": med}
        print(f"  {name}: trials={runs} median={med:.2f} TFLOPS")

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
