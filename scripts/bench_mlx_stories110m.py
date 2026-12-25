#!/usr/bin/env python3
# Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial
"""
Reproducible Apple MLX baseline matching WholeChip's Stories110M preset identically:
  12L, dim=768, heads=12, head_dim=64, hidden=2048, seq=256, vocab=32000 (untied embed/lm_head = 134.11M params)
  Pre-RMSNorm (eps=1e-5) + Causal SDPA + SwiGLU + AdamW (lr=3e-4, betas=(0.9, 0.95), wd=0.01)
  Compiled via mx.compile in bfloat16 (or float16), non-overlapping uint16 TinyStories batches.

Usage:
  python3 scripts/bench_mlx_stories110m.py --data /path/to/tinystories_data00.bin --batch 8 --micro 1 --steps 50 --trials 3
"""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int, eps: float = 1e-5):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.wq(h).reshape(B, S, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(h).reshape(B, S, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(h).reshape(B, S, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        attn = attn.transpose(0, 2, 1, 3).reshape(B, S, D)
        x = x + self.wo(attn)
        h2 = self.norm2(x)
        x = x + self.w2(nn.silu(self.w1(h2)) * self.w3(h2))
        return x


class Stories110M(nn.Module):
    def __init__(self, num_layers=12, dim=768, heads=12, hidden=2048, vocab=32000, eps=1e-5):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = [TransformerBlock(dim, heads, hidden, eps=eps) for _ in range(num_layers)]
        self.final_norm = nn.RMSNorm(dim, eps=eps)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


def load_batches(data_path: str, seq: int, batch: int, micro: int, total_steps: int):
    raw = np.fromfile(data_path, dtype=np.uint16)
    train_len = int(len(raw) * 0.95)
    span = train_len - seq - 1
    seqs_per_step = batch * micro
    xs = []
    ys = []
    for step in range(total_steps):
        step_x = np.empty((micro, batch, seq), dtype=np.int32)
        step_y = np.empty((micro, batch, seq), dtype=np.int32)
        for m in range(micro):
            for b in range(batch):
                off = ((step * seqs_per_step + m * batch + b) * seq) % span
                step_x[m, b] = raw[off : off + seq]
                step_y[m, b] = raw[off + 1 : off + 1 + seq]
        xs.append(mx.array(step_x))
        ys.append(mx.array(step_y))
    return xs, ys


def main():
    ap = argparse.ArgumentParser(description="Reproducible MLX Stories110M training baseline")
    ap.add_argument("--data", required=True, help="Path to uint16 tinystories_data00.bin")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    dtype = mx.bfloat16 if args.dtype == "bf16" else mx.float16
    mx.random.seed(42)
    model = Stories110M()
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    n_params = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    optimizer = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    def loss_fn(m, x, y):
        logits = m(x)
        return nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    if args.micro == 1:
        @partial(mx.compile, inputs=state, outputs=state)
        def train_step(x_micro, y_micro):
            loss, grads = loss_and_grad(model, x_micro[0], y_micro[0])
            optimizer.update(model, grads)
            return loss
    else:
        @partial(mx.compile, inputs=state, outputs=state)
        def train_step(x_micro, y_micro):
            total_loss = mx.array(0.0, dtype=mx.float32)
            acc_grads = None
            inv_k = 1.0 / float(args.micro)
            for m_idx in range(args.micro):
                l, g = loss_and_grad(model, x_micro[m_idx], y_micro[m_idx])
                total_loss = total_loss + l * inv_k
                if acc_grads is None:
                    acc_grads = nn.utils.tree_map(lambda t: t * inv_k, g)
                else:
                    acc_grads = nn.utils.tree_map(lambda a, b: a + b * inv_k, acc_grads, g)
            optimizer.update(model, acc_grads)
            return total_loss

    total_steps = args.warmup + args.steps * args.trials
    xs, ys = load_batches(args.data, args.seq, args.batch, args.micro, total_steps)
    toks_per_step = args.batch * args.micro * args.seq

    print(
        f"MLX {mx.__version__} Stories110M ({n_params/1e6:.2f}M) | dtype={args.dtype} | "
        f"b={args.batch} m={args.micro} ({toks_per_step} tok/step) | warmup={args.warmup} + {args.trials}x{args.steps} steps",
        flush=True,
    )

    # Warmup
    idx = 0
    for _ in range(args.warmup):
        l = train_step(xs[idx], ys[idx])
        mx.eval(l, state)
        idx += 1

    trial_results = []
    for t in range(args.trials):
        step_times = []
        losses = []
        t_trial0 = time.perf_counter()
        for _ in range(args.steps):
            t0 = time.perf_counter()
            l = train_step(xs[idx], ys[idx])
            mx.eval(l, state)
            dt = time.perf_counter() - t0
            step_times.append(dt * 1000.0)
            losses.append(float(l.item()))
            idx += 1
        wall = time.perf_counter() - t_trial0
        med_ms = statistics.median(step_times)
        med_tps = toks_per_step / (med_ms / 1000.0)
        mean_tps = (args.steps * toks_per_step) / wall
        trial_results.append({
            "trial": t + 1,
            "median_ms_per_step": round(med_ms, 3),
            "median_tok_per_sec": round(med_tps, 1),
            "mean_tok_per_sec": round(mean_tps, 1),
            "wall_sec": round(wall, 2),
            "start_loss": round(losses[0], 4),
            "end_loss": round(losses[-1], 4),
        })
        print(
            f"  Trial {t+1}/{args.trials}: median={med_tps:,.1f} tok/s ({med_ms:.2f} ms/step) | "
            f"mean={mean_tps:,.1f} tok/s | wall={wall:.2f}s | loss={losses[0]:.4f}->{losses[-1]:.4f}",
            flush=True,
        )

    overall_med = statistics.median(r["median_tok_per_sec"] for r in trial_results)
    overall_mean = statistics.median(r["mean_tok_per_sec"] for r in trial_results)
    summary = {
        "mlx_version": mx.__version__,
        "model": "Stories110M",
        "params": n_params,
        "dtype": args.dtype,
        "batch": args.batch,
        "micro": args.micro,
        "seq": args.seq,
        "toks_per_step": toks_per_step,
        "warmup_steps": args.warmup,
        "steps_per_trial": args.steps,
        "trials": trial_results,
        "median_of_trials_tok_per_sec": round(overall_med, 1),
        "median_mean_tok_per_sec": round(overall_mean, 1),
    }
    print(f"Summary: median-of-trials={overall_med:,.1f} tok/s | sustained-mean={overall_mean:,.1f} tok/s", flush=True)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
