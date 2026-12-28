#!/usr/bin/env python3
# Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial
"""
Reproducible real-weights Muse Glimmer 1.5 (30B) + DFlash-2 benchmark runner.
Measures the 3 canonical prompts (math, Swift LRU code, unified-memory explanation)
across WholeChip Fused (Q3 & Q4) and Stock Unfused (Q3, enable_fusions=False) in clean
isolated subprocesses so model-level patches never bleed across configs.
"""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

PROMPTS = [
    ("math", "Solve: 3x + 7 = 28, show steps", 512),
    ("code_lru", "Write a fast Swift LRU cache", 512),
    ("explain", "Explain how Apple Silicon unified memory works", 512),
]


def _run_worker(draft_bits: int, fusions: bool, model: str, draft: str) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    import muse_glimmer_chat as mgc

    swap_before = mgc.get_swap_used_mb()
    runner = mgc.MuseGlimmerRunner(
        main_dir=model,
        draft_dir=draft,
        use_dflash=True,
        block_size=16,
        draft_bits=draft_bits,
        cache_limit_mb=64,
        adaptive_block=True,
        enable_fusions=fusions,
    )
    active_loaded = round(mx.get_active_memory() / 1e9, 2)
    cache_loaded = round(mx.get_cache_memory() / 1e9, 2)
    swap_loaded = mgc.get_swap_used_mb()

    # Warm once so all prompts measure steady-state warm prefill & decode
    warm_ids = runner.tokenizer.encode(
        runner.format_prompt([{"role": "user", "content": "Hi"}], reasoning_effort="none")
    )
    _ = runner.generate_dflash(warm_ids, max_tokens=4, block_size=8, adaptive=False)
    mx.clear_cache()

    results = []
    for name, prompt, max_toks in PROMPTS:
        p_str = runner.format_prompt([{"role": "user", "content": prompt}], reasoning_effort="none")
        p_ids = runner.tokenizer.encode(p_str)
        solo = runner.generate_solo(p_ids, max_tokens=max_toks)
        df = runner.generate_dflash(p_ids, max_tokens=max_toks, adaptive=True)
        n_cmp = min(len(solo["token_ids"]), len(df["token_ids"]))
        exact = (solo["token_ids"][:n_cmp] == df["token_ids"][:n_cmp])
        results.append({
            "prompt_name": name,
            "effort": "none",
            "prompt_tokens": len(p_ids),
            "tokens": df["tokens_generated"],
            "solo_tok_s": round(solo["tokens_per_sec"], 2),
            "solo_prefill_ms": round(solo["prefill_ms"], 1),
            "dflash_tok_s": round(df["tokens_per_sec"], 2),
            "speedup": round(df["tokens_per_sec"] / max(solo["tokens_per_sec"], 1e-6), 2),
            "avg_accepted": round(df.get("avg_accepted_per_cycle", 1.0), 2),
            "prefill_ms": round(df["prefill_ms"], 1),
            "exact_greedy_parity": exact,
            "active_gb": round(mx.get_active_memory() / 1e9, 2),
            "swap_after_mb": mgc.get_swap_used_mb(),
        })
        mx.clear_cache()

    return {
        "label": f"{'wholechip_fused' if fusions else 'stock_unfused'}_q{draft_bits}",
        "fusions_enabled": fusions,
        "draft_bits": draft_bits,
        "device": mx.device_info().get("architecture", "unknown"),
        "active_gb_loaded": active_loaded,
        "cache_gb_loaded": cache_loaded,
        "swap_before_mb": swap_before,
        "swap_loaded_mb": swap_loaded,
        "prompts": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--draft-bits", type=int, default=3)
    ap.add_argument("--no-fusions", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--json-out", default="docs/results/logs/muse30b-real-weights-bench.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import muse_glimmer_chat as mgc

    model = args.model or mgc.DEFAULT_MAIN_DIR
    draft = args.draft or mgc.DEFAULT_DRAFT_DIR

    if args.worker:
        out = _run_worker(args.draft_bits, not args.no_fusions, model, draft)
        print("__WC_JSON__" + json.dumps(out), flush=True)
        return

    swap_base = mgc.get_swap_used_mb()
    configs = []
    plan = [
        (3, False),  # Stock glimmer_trellis (unfused) + DFlash-2 Q3 control
        (3, True),   # WholeChip fused + DFlash-2 Q3
        (4, True),   # WholeChip fused + DFlash-2 Q4
    ]
    for bits, fusions in plan:
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--draft-bits", str(bits),
            "--model", model,
            "--draft", draft,
        ]
        if not fusions:
            cmd.append("--no-fusions")
        print(f"\n>>> Running {'WholeChip Fused' if fusions else 'Stock Unfused'} Q{bits}...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("__WC_JSON__"):
                payload = json.loads(line[len("__WC_JSON__"):])
            else:
                print("  " + line, flush=True)
        if payload is None:
            raise RuntimeError(f"Missing JSON payload from worker:\n{proc.stderr}")
        configs.append(payload)
        for p in payload["prompts"]:
            print(
                f"  [{payload['label']}] {p['prompt_name']:8s}: "
                f"solo={p['solo_tok_s']:5.2f} | dflash={p['dflash_tok_s']:6.2f} tok/s ({p['speedup']:.2f}x) | "
                f"prefill={p['prefill_ms']:5.1f} ms | parity={p['exact_greedy_parity']}",
                flush=True,
            )

    doc = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "main_revision": mgc.DEFAULT_MAIN_REVISION,
        "draft_revision": mgc.DEFAULT_DRAFT_REVISION,
        "swap_baseline_mb": swap_base,
        "configs": configs,
    }
    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
