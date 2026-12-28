# WholeChip by Ravenscar AI

**License:** [AGPL-3.0](LICENSE) + [Commercial License](COMMERCIAL-LICENSE.md) · **DOI:** [10.5281/zenodo.25623941](https://doi.org/10.5281/zenodo.25623941) · **Tests:** 35/35 Passing · **Platform:** macOS Apple Silicon · **X:** [@RavenscarAI](https://x.com/RavenscarAI) · **Web:** [ravenscar.ai/wholechip](https://ravenscar.ai/wholechip)

### What is WholeChip?

Apple's M6 chip has two pieces of AI hardware that standard Mac ML tools mostly leave sitting idle during training: the 8-bit FP8 math units on the GPU and the 16-core Apple Neural Engine.

**WholeChip** (built by **Barnaby Carter-Scofield & Jo Fletcher**, Founders of **Ravenscar AI**) is a native, zero-dependency Swift engine and macOS app written from scratch to unlock both. On a stock 16 GB Apple M6 Mac mini, the FP8 GPU path trains small LLMs **2.1x to 2.4x faster than Apple's MLX** (`32.9k` vs `13.8k tok/s` on Stories110M, finishing a 400-step run `1.66x` faster in wall-clock time). WholeChip also runs a trained teacher model on the Neural Engine alongside the GPU student, documents what actually works and breaks on the M6 Neural Engine under macOS 27.2.1, and includes an optional Python/MLX runner (whose Metal 4.1 fix was merged upstream into NetProjects' repo) for running Meta's 30B Muse Glimmer model in 2-bit on 16 GB of RAM.

Every benchmark script and raw log is committed in this repository. Community probe runs and scaling results on M4, M5, and M6 Max or Ultra machines are welcome.

![WholeChip: Wake up the whole chip on Apple M6](docs/assets/hero-ravenscar.png)

---

### Technical Breakdown (Stock 16 GB Apple M6, macOS 27.2.1 `26B131`, SIP Enabled)

1. **Zero-Dependency Swift Metal 4.1 FP8 (`E4M3`) NAX + Direct-Device FlashAttention-2 Training (`2.09×–2.40×` Compiled Python MLX `0.33.0` BF16):**
   - Uses Metal 4.1 (`0x40001`) `metal_fp8_e4m3_format` `matmul2d` (`64×128`, `sg=4`) with delayed activation scaling, direct-device NAX FlashAttention-2 (`6.25 KB` fwd / `8.25 KB` bwd SRAM), fused `QKV`/`W13`, coalesced transposed `wLMHead_T`, and hardware BF16 2D gradients and AdamW moments (`-755 MB` on Stories110M, `-2.62 GB` on 28L 447M).
   - **Warm 3-trial `Stories110M` (`134.11M`, untied `V=32k`, identical non-overlapping batches; `mlx 0.33.0` with `mx.metal.is_nax_available() == True`):**
     - `b=8, m=1`: **`26,549 tok/s`** vs WholeChip FP16 **`15,980 tok/s`** (`1.66×`) vs compiled Python `mlx 0.33.0` BF16 **`12,725 tok/s`** (**`2.09×`**; script: [`scripts/bench_mlx_stories110m.py`](scripts/bench_mlx_stories110m.py)).
     - `b=8, m=4`: **`32,876 tok/s`** vs compiled Python `mlx 0.33.0` BF16 **`13,837 tok/s`** (**`2.38×`** at identical batch; idiomatic `b=32, m=1` MLX measured **`11,688 tok/s`**, `b=16, m=1` **`10,863 tok/s`**).
     - `b=8, m=8`: **`34,251 tok/s`** vs compiled Python `mlx 0.33.0` BF16 **`14,263 tok/s`** (Trial 3; Trials 1–2 hit memory pressure in unrolled `mx.compile` on 16 GB; **`2.40×`**).
   - **Sustained 400-step convergence curve (`3.28M` unique tokens, `b=8, m=4`, cosine LR `3e-4 → 3e-5`, one seed, held-out validation across 64 unseen sequences):** FP8 reaches **`3.2388`** held-out val loss in **`108.2 s`** (`31,382 tok/s`) vs FP16 **`3.2105`** in **`180.0 s`** (`18,645 tok/s`), a **`1.66×`** wall-clock speedup (`1.68×` median step throughput, **`2.27×`** sustained vs MLX `b=8, m=4`) within **`+0.028` nats** (still widening slowly: `−0.012` at step 150, `+0.014` at 300, `+0.028` at 400). *Note: the trainer FP8 vs FP16 comparison also includes `matmul2d` attention/QKV fusion and BF16 grads/moments vs MPS + FP32 grads/moments; the clean precision A/B is the identical-kernel `4096³` control below.*
   - **Same-batch `Qwen3-0.6B-MHA` (`447.28M`, 28L MHA @ `V=32k`, synthetic init):** `b=4, m=4` FP8 **`8,794 tok/s`** vs FP16 **`4,916 tok/s`** (**`1.79×`** at identical batch); `b=8, m=4` FP8 reaches **`9,334 tok/s`**.
   - **Same-kernel `4096³` hardware control (`ne-probe --whole-chip --trials 3`):** On a cool-start 3-trial run ([`whole-chip-apple-m6-26b131-v0.2.1-cool.json`](docs/results/whole-chip-apple-m6-26b131-v0.2.1-cool.json)), identical `matmul2d` (`64×128`, `sg=4`, `4096³`) achieves **`35.45 TFLOPS`** in FP8 vs **`17.46 TFLOPS`** in FP16 (**`2.03×`**), MPS FP16 (`2048³`) measures **`18.96 TFLOPS`**, and FP8 NAX + ANE + CPU simultaneous reaches **`42.03 TFLOPS`** (`42.07 / 42.03 / 41.88 TF`, **`2.22×`** vs MPS FP16). Under sustained warm thermal load (`v0.2.0` [`whole-chip-apple-m6-26b131.json`](docs/results/whole-chip-apple-m6-26b131.json)), FP8 NAX measures **`32.75 TFLOPS`** vs **`15.92 TFLOPS`** NAX FP16 (**`2.06×`**) and **`35.59 TFLOPS`** whole-chip (`1.97×` vs `18.07 TF` MPS FP16); `mlx 0.33.0` `4096³` measures **`15.26 TFLOPS`** (`float16`) and **`15.30 TFLOPS`** (`bfloat16`, **`2.14×–2.32×`**).
2. **Verified Apple M6 / macOS 27.2.1 Neural Engine Hardware Probe Findings:**
   - Documents and verifies against CPU FP32 references: two-`BLOBFILE` rejection, stale cached weights on file rewrite + unload/reload, alphabetical multi-output ordering, `_ANECompiler` rejection of `constexpr_affine_dequantize` (int8), and **CPU-verified execution of `constexpr_lut_to_dense` (4-bit LUT weights)** (`cos = 1.000000`, `maxErr = 0.0004`, `lo-nibble-first` packing, `19.7 ms` compile, `169.9 µs` eval; `0.52 MB` vs `2.10 MB` input blob, noting compile-time memory expansion inside `aned` is not observable from user-space).
3. **Single-`BLOBFILE` Spatial-Batched (`aneBatch=8`) Fused ANE Transformer + Pipelined `ANE Teacher ‖ FP8 GPU Student` Distillation:**
   - Fuses an entire transformer layer into one `_ANEInMemoryModel` program with `aneBatch=8` spatial batching and pipelines frozen ANE teacher execution concurrently ahead of the FP8 GPU student.
   - **Trained-teacher verification (`WholeChip-50M`, 60M ANE Teacher loaded via `--teacher-checkpoint` → 60M FP8 GPU Student, 150 steps):** The distilled student beats an equal-step no-teacher baseline on held-out validation loss (**`4.0429`** vs **`4.0686`**, from a teacher trained to `3.4427`) while running at **`55,718 tok/s`** (`GPU 147.0 ms` ‖ `ANE 116.9 ms` = **`1.80×`** pipelining gain vs sequential execution).
   - **Candid accounting:** Compared against training the student alone (`73,766 tok/s`), adding the teacher reduces end-to-end throughput by `24.5%` (GPU computes the teacher's `V=32k` LM-head + KL loss, and teacher hidden states currently copy through CPU for RMSNorm/transpose). In data-parallel `--mode hybrid`, GPU-only FP8 (`32.9k tok/s`) outperforms hybrid (`~21.6k tok/s`) once warm.
4. **Optional Python/MLX 30B Speculative Chat Runner (`scripts/muse_glimmer_chat.py`):**
   - Runs Meta's **Muse Glimmer 1.5 30B** (Apache 2.0) via NetProjects' **2-bit LayerFit™ TCQ text build** and **DFlash-2 4-bit drafter** on Python `mlx 0.33.0` + `mlx-lm 0.32.2`.
   - **Why it exists:** At our pinned commit `774da19`, stock `glimmer_trellis.py` failed to compile on macOS 27.2.1 Apple M6 (`no matching member function for call to 'get_destination_cooperative_tensor'`; our Metal 4.1 fix was merged upstream by NetProjects in `2d96c0e` on Dec 26), and falls back on non-NAX Macs (`M1–M4`) to `plain()`, which allocates a `265 MB` FP16 dense matrix per FFN slab. WholeChip patches both at load time via [`scripts/trellis_kernels.py`](scripts/trellis_kernels.py) (verified `49/49` by [`scripts/test_trellis_kernels.py`](scripts/test_trellis_kernels.py): Pure Metal 3.0 `simdgroup_half8x8` non-NAX kernel tested on M6 with non-NAX path forced is **`1.17×–10.35×`** faster across `M=2..32` on real `L26 gate_proj` with `0–1.3 MB` temp vs `265 MB`, `cos ≥ 0.999999`, plus fused M6 NAX MLP/Attention/RMSNorm kernels) and adds a custom MLX DFlash-2 runner with `mx.set_wired_limit()` memory pinning, load-time shader warmup, Q3 (`8.89 GB` active) or Q4 (`9.21 GB`) drafter requantization, adaptive block sizing (`B=8..16`), `64 MB` Metal buffer cache cap, `16K–24K` output limits in `WholeChip.app`, pinned Hugging Face commit SHAs, real `sysctl vm.swapusage` telemetry, and thinking-budget reservation.
   - **Measured range across prompts (Instant mode, [`scripts/bench_muse30b_real.py`](scripts/bench_muse30b_real.py) → [`muse30b-real-weights-bench.json`](docs/results/logs/muse30b-real-weights-bench.json)):** **`26.97–96.27 tok/s`** (Q3, `86.77 tok/s` Swift LRU code vs `78.38 tok/s` stock unfused `+10.7%`) and **`29.97–103.73 tok/s`** (Q4) vs `16.35–17.38 tok/s` solo (`1.55×–6.34×`, driven primarily by Meta's DFlash-2 drafter; solo M=1 rises `+5.3%–9.5%` from `15.58–15.93` to `16.41–17.37 tok/s` with WholeChip fusions).

---

![WholeChip Metal 4.1 FP8 NAX Training Benchmarks on Stock 16 GB Apple M6](docs/assets/training-m6.png)

![FP8 vs FP16 400-Step Convergence Curve and Held-Out Validation Loss](docs/assets/convergence-m6.png)

![Single-Chip Pipelined ANE Teacher || FP8 GPU Student Distillation](docs/assets/distillation-m6.png)

---

## Verified Benchmark Summary (Apple M6 `Mac18,5`, 16 GB, macOS 27.2.1)

Full training & probe report: [`docs/results/v0.2.0-benchmarks-apple-m6-26b131.md`](docs/results/v0.2.0-benchmarks-apple-m6-26b131.md) · `v0.2.1` raw logs: [`whole-chip-apple-m6-26b131-v0.2.1-cool.md`](docs/results/whole-chip-apple-m6-26b131-v0.2.1-cool.md), [`ne4-speculative-serve-apple-m6-26b131.md`](docs/results/ne4-speculative-serve-apple-m6-26b131.md), [`muse30b-apple-m6-26b131.json`](docs/results/muse30b-apple-m6-26b131.json), [`muse30b-real-weights-bench.json`](docs/results/logs/muse30b-real-weights-bench.json), [`trellis-metal3-vs-plain-m6.json`](docs/results/logs/trellis-metal3-vs-plain-m6.json), [`whole-chip-apple-m1-26c62.md`](docs/results/whole-chip-apple-m1-26c62.md) · Technical report (Zenodo `v0.2.0` DOI): [10.5281/zenodo.25623941](https://doi.org/10.5281/zenodo.25623941) ([`docs/ZENODO-REPORT.md`](docs/ZENODO-REPORT.md)).

### 1. Pure-Swift Training & Trained-Teacher Distillation (`tinystories_data00.bin`, `V=32,000`, Warm Medians)

| Model & Mode | Config | Median Speed | Comparison / Held-Out Val Loss | Raw Log |
| :--- | :--- | ---: | :--- | :--- |
| `Stories110M` (`134.11M`), Python `mlx 0.33.0` (bf16) | `b=8, m=1` | 12,725 tok/s | Reproducible MLX baseline (3 trials) | [`mlx-b8-m1.json`](docs/results/logs/mlx-stories110m-bf16-b8-m1.json) |
| `Stories110M`, WholeChip Swift **FP16** | `b=8, m=1` | 15,980 tok/s | `1.26×` MLX (3 trials) | [`wc-fp16-m1.jsonl`](docs/results/logs/wc-stories110m-fp16-b8-m1-t1.jsonl) |
| **`Stories110M`, WholeChip Swift FP8 NAX** | `b=8, m=1` | **26,549 tok/s** | **`2.09×` MLX** / `1.66×` WC FP16 (3 trials) | [`wc-fp8-m1.jsonl`](docs/results/logs/wc-stories110m-fp8-b8-m1-t1.jsonl) |
| `Stories110M`, Python `mlx 0.33.0` (bf16) | `b=8, m=4` | 13,837 tok/s | Reproducible MLX baseline (3 trials) | [`mlx-b8-m4.json`](docs/results/logs/mlx-stories110m-bf16-b8-m4.json) |
| **`Stories110M`, WholeChip Swift FP8 NAX** | `b=8, m=4` | **32,876 tok/s** | **`2.38×` MLX** (`31,382 tok/s` over 400 steps; val `3.2388` vs FP16 `3.2105`) | [`wc-fp8-400.jsonl`](docs/results/logs/wc-curve-stories110m-fp8-400.jsonl) |
| **`Stories110M`, WholeChip Swift FP8 NAX** | `b=8, m=8` | **34,251 tok/s** | **`2.40×` MLX** (T3: 14,263 tok/s) | [`wc-fp8-m8.jsonl`](docs/results/logs/wc-stories110m-fp8-b8-m8-t1.jsonl) |
| `Qwen3-0.6B-MHA` (`447.28M`, 28L @ `V=32k`), FP16 vs FP8 | `b=4, m=4` | 4,916 → **8,794 tok/s** | **`1.79×`** same-batch (`9,334 tok/s` at `b=8, m=4`) | [`wc-qwen06b.jsonl`](docs/results/logs/wc-qwen06b-fp8-b4-m4.jsonl) |
| `WholeChip-50M` (`60.04M`), Student alone vs **Trained ANE Teacher** | `b=8, m=4` (150 steps) | 73,766 → **55,718 tok/s** | Val **`4.0429`** vs `4.0686` (`1.80×` pipeline overlap vs sequential) | [`wc-distill.jsonl`](docs/results/logs/wc-distill-student50m-aneteacher.jsonl) |

### 2. Whole-Chip Synthetic Compute Controls (`ne-probe --whole-chip --trials 3`)

*Both cool-start (`v0.2.1`: [`whole-chip-apple-m6-26b131-v0.2.1-cool.json`](docs/results/whole-chip-apple-m6-26b131-v0.2.1-cool.json)) and sustained warm (`v0.2.0`: [`whole-chip-apple-m6-26b131.json`](docs/results/whole-chip-apple-m6-26b131.json)) 3-trial medians are committed side-by-side.*

| Configuration | Cool-Start Median (`v0.2.1`) | Warm Median (`v0.2.0`) | Ratio vs MPS FP16 |
| :--- | ---: | ---: | :--- |
| CPU Solo (Accelerate AMX/SME FP32 `1024³`) | 2.11 TF | 2.10 TF | 0.11×–0.12× |
| Python `mlx 0.33.0` FP16 / BF16 (`4096³`, `is_nax_available=True`) | — | 15.26 / 15.30 TF | 0.84×–0.85× |
| Metal 4.1 NAX `matmul2d` **FP16 control** (`64×128`, `4096³`) | 17.46 TF | 15.92 TF | 0.88×–0.92× |
| ANE Solo (FP16 `4× conv1x1` `2048×2048×256`) | 15.56 TF | 17.85 TF | 0.82×–0.99× |
| Metal MPS FP16 Solo (`4× 2048³`) | 18.96 TF | 18.07 TF | 1.00× |
| FP16 GPU + ANE + CPU Simultaneous | 30.84 TF | 27.95 TF | 1.55×–1.63× |
| **Metal 4.1 NAX `matmul2d` FP8 `E4M3` (`64×128`, `4096³`)** | **35.45 TF** | **32.75 TF** | **1.81×–1.87×** (**2.03×–2.06×** NAX FP16 · **2.14×–2.32×** MLX BF16) |
| **Mixed-Precision Aggregate (FP8 NAX + ANE FP16 + CPU FP32)** | **42.03 TF** | **35.59 TF** | **1.97×–2.22×** (`42.07 / 42.03 / 41.88 TF` across 3 cool trials) |

### 3. Optional Python 30B Runner (`scripts/muse_glimmer_chat.py`, MLX + `mlx-lm`)

Raw log: [`docs/results/logs/muse30b-real-weights-bench.json`](docs/results/logs/muse30b-real-weights-bench.json) (isolated subprocesses via [`scripts/bench_muse30b_real.py`](scripts/bench_muse30b_real.py)).

| Config | Active MLX RAM (Cache) | Explanation (512 tok) | Code (Swift LRU, 512 tok) | Math (`3x+7=28`, 106 tok) | Solo M=1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Stock Unfused `glimmer_trellis` + DFlash-2 Q3 (`--no-fusions`) | `8.89 GB` (`0.00 GB`) | 28.61 tok/s (`1.80×`) | 78.38 tok/s (`4.92×`, exact) | 94.82 tok/s (`6.08×`, exact) | 15.58–15.93 tok/s |
| **WholeChip Fused + DFlash-2 Q3 (`B=8..16`)** | `8.89 GB` (`0.00 GB`) | 26.97 tok/s (`1.55×`) | **86.77 tok/s** (`5.02×`, exact) | **96.27 tok/s** (`5.87×`, exact) | 16.41–17.37 tok/s |
| **WholeChip Fused + DFlash-2 Q4 (`B=8..16`)** | `9.21 GB` (`0.00 GB`) | **29.97 tok/s** (`1.79×`) | 83.12 tok/s (`4.78×`) | **103.73 tok/s** (`6.34×`, exact) | 16.35–17.38 tok/s |

*Caveats: (1) NetProjects reports `83.5%` same-next-token agreement on self-generated answers, `76.6%` on documents, and `187/200` on GSM8K for the 2-bit text build vs Meta BF16; (2) Math (Q3 & Q4) and Swift LRU code (Q3) match solo greedy tokens identically (`exact_greedy_parity: true`), whereas 512-token explanation (Q3/Q4) and Q4 code diverge on near-tied logits between `M=1` GEMV and batched `M=8..16` `bfloat16` Trellis kernels (`exact_greedy_parity: false` in the committed log); (3) Single-slab non-NAX Metal 3.0 Trellis numbers (`1.17×–10.35×` across `M=2..32`, `docs/results/logs/trellis-metal3-vs-plain-m6.json`) were measured on M6 forcing the non-NAX path and target M1–M4 hardware.*

---

## Architecture

- **`Bridge` + `BridgeObjC` (170 lines):** Runtime `dlopen`/`NSClassFromString` lookup for `_ANEInMemoryModel` and `e5rt`, page-aligned zero-copy `IOSurface ↔ MTLBuffer` sharing, and single-`BLOBFILE` weight packing.
- **`Reference`:** Independent FP32 CPU/Accelerate reference ops and full transformer forward/backward gradient checks (including finite-difference tests).
- **`Engine`:** Dynamic-weight ANE transformer blocks (`PersistentANELM`), spatial-batched single-`BLOBFILE` `FrozenANETeacher`, SIMD `vImage` conversions, decoupled AdamW/SGD with NaN/Inf guards.
- **`HybridEngine`:** Native runtime-compiled Metal 4.1 (`0x40001`) FP8 `E4M3` NAX + Direct-Device FlashAttention-2 + BF16 gradients/AdamW moments trainer (`--mode gpu|ane|hybrid|qlora|distill`), checkpoint save/resume with optimizer moments, cosine LR decay, and automatic FP16 fallback when hardware FP8 acceleration (`>= 1.15×` over FP16 `matmul2d`) is absent.
- **`ServingEngine`:** Fused single-encoder Pure-Swift Metal 3.0/4.1 + ANE synthetic-weight architecture & bandwidth simulator (`ne-serve`: `153.1 tok/s` GPU solo → **`376.6 tok/s`** ANE+GPU speculative, `100% MATCH`, [`docs/results/ne4-speculative-serve-apple-m6-26b131.md`](docs/results/ne4-speculative-serve-apple-m6-26b131.md); `ne-serve --muse30b`: `15.76 tok/s` / `137.2 GB/s` solo → `42.19–106.26 tok/s` spec, `0.89–0.94 ms` ANE stand-in, `100% MATCH`, [`docs/results/muse30b-apple-m6-26b131.json`](docs/results/muse30b-apple-m6-26b131.json)) plus header-only sharded `.safetensors` inspector (`ne-serve --mlx-dir`). Real quantized weight loading into the Swift serving engine is not yet implemented.
- **`WholeChip.app`:** Native SwiftUI + Swift Charts macOS interface for training, hardware probing (with live probe execution and report provenance), synthetic serving simulation, and local 30B chat via the bundled Python/MLX server script.

---

## Quick Start & Reproduction

```bash
git clone https://github.com/RavenscarAI/WholeChip.git
cd WholeChip

# Build all Swift CLIs & macOS app (zero third-party Swift packages)
swift build -c release --disable-sandbox

# Run all 35 hardware unit tests (requires Apple Silicon Metal + ANE access)
swift test --disable-sandbox

# 1. Hardware probes (ANE constraints + 4-bit LUT CPU check + whole-chip FP16/FP8 controls)
.build/release/ne-probe --skip-compile-loop --output-dir /tmp/wc-probe
.build/release/ne-probe --whole-chip --trials 3 --output-dir /tmp/wc-probe
.build/release/ne-probe --muse-bench

# 2. Pure-Swift Metal 4.1 FP8 training (reproduces warm 32.9k-34.3k tok/s on M6)
.build/release/ne-train --preset stories110m --mode gpu --fp8 \
  --data /path/to/tinystories_data00.bin --format uint16 \
  --steps 400 --gpu-batch 8 --gpu-micro 4 --lr 3e-4 --cosine --val-every 50 --val-seqs 64

# 3. Reproducible Python MLX BF16 baseline on the same TinyStories shard
python3 scripts/bench_mlx_stories110m.py --data /path/to/tinystories_data00.bin --batch 8 --micro 1 --steps 40 --trials 3

# 4. Trained-teacher single-chip ANE||GPU distillation (WholeChip-50M)
.build/release/ne-train --preset small50m --mode gpu --fp8 \
  --data /path/to/tinystories_data00.bin --format uint16 --steps 300 --gpu-batch 8 --gpu-micro 4 --lr 6e-4 --cosine --ckpt /tmp/wc-teacher-50m
.build/release/ne-train --preset small50m --mode distill --fp8 --teacher-checkpoint /tmp/wc-teacher-50m \
  --data /path/to/tinystories_data00.bin --format uint16 --steps 150 --gpu-batch 8 --gpu-micro 4 --lr 6e-4 --cosine --val-every 50 --val-seqs 64

# 5. Optional Python 30B chat runner (see scripts/requirements.txt; downloads pinned HF revisions with trust_remote_code=True)
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
./scripts/muse-chat.sh

# 6. Build & launch native macOS app (WholeChip.app)
./scripts/package-app.sh
open "dist/WholeChip.app"
```

---

## Limitations & Scope

- **Hardware coverage:** Core M6 benchmarks and tests were run on a stock **16 GB Apple M6 Mac mini** (`Mac18,5`, macOS `27.2.1` `26B131`), and `ne-probe` / `--whole-chip` has also been verified on a physical **Apple M1** (`macOS 27.3` `26C62`, confirming `supportsHardwareFP8()` stays on FP16 at `1.99 TF` vs `1.62 TF` emulated FP8 while FP16 whole-chip GPU+ANE+CPU reaches **`10.43 TF` = `5.47×`** M1 GPU solo — driven predominantly by M1's `9.24 TF` 16-core ANE; see [`docs/results/whole-chip-apple-m1-26c62.md`](docs/results/whole-chip-apple-m1-26c62.md) and [`docs/results/probe-apple-m1-26c62.md`](docs/results/probe-apple-m1-26c62.md)). Behavior on M2–M5 and Pro/Max/Ultra configurations welcomes community probe submissions.
- **Private macOS APIs:** WholeChip resolves `AppleNeuralEngine.framework` and `Espresso.framework` dynamically at runtime with SIP enabled. These interfaces are undocumented, changed in macOS 27.2, can break in any future macOS update, and are not suitable for Mac App Store distribution. No Apple source code, headers, or binaries are distributed in this repository.
- **Training features:** `ne-train` supports cosine LR decay, optimizer-moment checkpointing, and held-out validation loss, but does not yet implement gradient clipping, multi-node distributed training, or general Hugging Face pretrained-weight loading. Scaling the Metal 4.1 FP8 training and ANE distillation architecture to larger unified-memory Mac Studios (e.g. 512 GB) is future roadmap intent, not implemented or benchmarked in `v0.2.1`.
- **Simulated components clearly labeled:** `ne-serve --muse30b` and `ne-serve` (0.6B) use synthetic weights and simulated acceptance rates to measure verifier and ANE kernel timing; they do not perform real text generation. `QLoRAEngine.swift` quantizes and dequantizes weights to FP32 to measure quantization noise and does not reduce resident memory footprint.
- **Python 30B runner (`scripts/muse_glimmer_chat.py`):** Uses Python, Apple MLX, and `mlx-lm` (not pure Swift), and requires `trust_remote_code=True` for NetProjects' `glimmer_trellis.py` decoder (default Hugging Face downloads are pinned to verified commit SHAs; see [SECURITY.md](SECURITY.md)).

---

## Citation

If you use WholeChip or its Apple M6 / macOS 27.2 hardware probe results in your work, please cite the `v0.2.0` Zenodo technical report ([`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{carter_scofield_fletcher_2026_wholechip,
  author       = {Carter-Scofield, Barnaby and Fletcher, Jo},
  title        = {{WholeChip: Metal 4.1 FP8 (E4M3) NAX Training, Apple M6 Neural Engine Probes, and Pipelined ANE||GPU Distillation}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.2.0},
  doi          = {10.5281/zenodo.25623941},
  url          = {https://doi.org/10.5281/zenodo.25623941}
}
```

---

## Licensing, Credits & Non-Affiliation

- **Licensing:** Dual-licensed by **Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI)** under **[GNU AGPL-3.0](LICENSE)** and the **[Ravenscar AI Commercial License](COMMERCIAL-LICENSE.md)**. For commercial licensing or Apple Silicon engineering inquiries, email **[hello@ravenscar.ai](mailto:hello@ravenscar.ai)**.
- **Credits:** Full attribution for `maderix/ANE`, `Orion`, `ANEForge`, `Espresso`, `rustane`, Apple MLX / `mlx-lm`, Meta Superintelligence Labs (`Muse Glimmer 1.5`), z-lab / Inco AI (`DFlash-2`), NetProjects (`LayerFit™ TCQ`), and `Sushi` is documented in **[CREDITS.md](CREDITS.md)**.
- **Non-Affiliation:** WholeChip and Ravenscar AI are **not affiliated with, endorsed by, or sponsored by Apple Inc., Meta Platforms, Inc., NetProjects, Sushi, or z-lab / Inco AI**.
