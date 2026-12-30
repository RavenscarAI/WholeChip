# WholeChip — by Ravenscar AI

[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-EE462F?style=flat-square)](LICENSE)
[![Version](https://img.shields.io/badge/Release-v0.2.2-211916?style=flat-square&labelColor=EE462F)](https://github.com/RavenscarAI/WholeChip/releases/tag/v0.2.2)
[![Swift Tests](https://img.shields.io/badge/Tests-35%2F35%20Swift%20%2B%20101%2F101%20Kernel-211916?style=flat-square&labelColor=FCE79E)](Tests/)
[![Zenodo DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25623941-211916?style=flat-square&labelColor=EE462F)](https://doi.org/10.5281/zenodo.25623941)
[![Platform](https://img.shields.io/badge/Platform-macOS%20Apple%20Silicon-211916?style=flat-square)](https://ravenscar.ai/wholechip)

**Wake up the whole chip on Apple Silicon.**  
Built by **Barnaby Carter-Scofield & Jo Fletcher** at **[Ravenscar AI](https://ravenscar.ai/wholechip)** · **X:** [@RavenscarAI](https://x.com/RavenscarAI) · **Contact:** [hello@ravenscar.ai](mailto:hello@ravenscar.ai)

![WholeChip by Ravenscar AI: Wake up the whole chip on Apple Silicon](docs/assets/hero-ravenscar.png)

---

## What is WholeChip?

Modern Apple Silicon Macs have powerful AI hardware built directly into the chip — dedicated 8-bit GPU matrix units, Apple's Neural Engine (up to 32 cores across Dual-ANE on M6), and ARMv9 SME matrix units on the CPU. Standard Mac AI tools leave most of that hardware sitting idle.

**WholeChip** is a native macOS app and open-source pure-Swift engine written from scratch (zero third-party Swift dependencies) to put the **GPU, Neural Engine, and CPU to work together** over Apple Silicon's shared unified memory.

### What it unlocks on a base 16 GB Apple M6 Mac mini

- **3.4×–3.5× more raw AI compute (`64.6–65.8 TFLOPS`):** Running **Metal 4.1 NAX FP8**, **Dual-ANE (`2×` ANE, 32 cores at up to `33.3 TF`)**, and **ARMv9 SME2.1 CPU (`8.75 TF` FP8)** simultaneously reaches **64.63 TFLOPS** 3-trial median (**65.81 TFLOPS** Trial 1, **`3.44×–3.50×`** standard Mac GPU solo — up `+53.8%` from `42.03 TFLOPS` in `v0.2.1`).
- **2.1× to 2.4× faster local model training:** Trains small language models in pure Swift at **26.5k to 34.3k tokens/sec** versus **12.7k to 14.3k tokens/sec** in Apple's compiled Python MLX (`0.33.0`) on the exact same machine and data batches.
- **Two models training on one chip at once:** Runs a trained 60M teacher model on the Apple Neural Engine at the same time a 60M student model trains on the GPU (`55,718 tok/s`, beating an equal-step solo baseline on held-out validation loss).
- **Fast, private 30B local chat in ~9 GB of RAM:** Includes an optional Python/MLX chat runner and native Mac app UI for Meta's open 30-billion-parameter **Muse Glimmer 1.5** model (via NetProjects' 2-bit LayerFit™ TCQ build and Meta's DFlash-2 drafter, accelerated with WholeChip's ultra-fused 10-kernel/layer Metal Trellis kernels and Tree-16 speculative decoding) reaching **106.6 tokens/sec** on maths (`+20.4%` vs stock, exact parity), **86.4 tokens/sec** on Swift coding (`+33.1%` vs stock, exact parity), and **30.7 tokens/sec** on explanations completely offline.
- **Pure-Swift speculative serving simulator:** Single-dispatch fused ANE draft + single-encoder Metal architecture hits **393.9 tokens/sec** on a synthetic 0.6B target (`K=8`, `100% MATCH`, up from `376.6 tok/s` in `v0.2.1`) and **15.76 tok/s** solo (`137.2 GB/s` cool) / up to **106.3 tok/s** simulated speculative on a 52-layer 30B-shape backbone.
- **Verified beyond M6:** Hardware probes verified on a physical **Apple M1** (**10.43 TFLOPS** FP16 whole-chip, `5.47×` M1 GPU solo, driven primarily by M1's `9.24 TF` Neural Engine), plus standalone non-NAX Metal 3.0 kernels targeting M1–M4 Macs (**10.35×** faster on a real 30B FFN layer at `M=8` with `265 MB → 0.1 MB` temporary RAM when tested forced on M6).

**Built for verification, not hype:** Every number on this page is backed by a committed raw JSON/JSONL log in [`docs/results/`](docs/results/), **35/35** Swift hardware tests, **101/101** custom kernel parity checks, clear labels wherever a benchmark uses synthetic weights, and an honest Limitations section below.

![WholeChip Before & After Scorecard: Stock Mac vs v0.2.1 vs v0.2.2](docs/assets/benchmark-table-v0.2.2-x.png)

---

## Try It on Your Mac

Requirements: Apple Silicon Mac running macOS 15+ (Metal 4.1 FP8 training uses Apple M6 / macOS 27.2+; older Macs automatically fall back to FP16).

```bash
git clone https://github.com/RavenscarAI/WholeChip.git
cd WholeChip

# Build the pure-Swift CLIs and native macOS app (zero third-party Swift packages)
swift build -c release --disable-sandbox

# Run all 35 hardware unit tests
swift test --disable-sandbox

# Build and launch WholeChip.app
./scripts/package-app.sh
open "dist/WholeChip.app"
```

<details>
<summary><strong>Reproduce every benchmark command (probes, FP8 training, MLX baseline, distillation, 30B chat)</strong></summary>

```bash
# 1. Hardware probes (ANE constraints, 4-bit LUT CPU check, whole-chip FP16/FP8 controls)
.build/release/ne-probe --skip-compile-loop --output-dir /tmp/wc-probe
.build/release/ne-probe --whole-chip --trials 3 --output-dir /tmp/wc-probe
.build/release/ne-probe --muse-bench

# 2. Pure-Swift Metal 4.1 FP8 training (reproduces 32.9k-34.3k tok/s on M6)
.build/release/ne-train --preset stories110m --mode gpu --fp8 \
  --data /path/to/tinystories_data00.bin --format uint16 \
  --steps 400 --gpu-batch 8 --gpu-micro 4 --lr 3e-4 --cosine --val-every 50 --val-seqs 64

# 3. Reproducible Python MLX BF16 baseline on the exact same TinyStories shard
python3 scripts/bench_mlx_stories110m.py --data /path/to/tinystories_data00.bin --batch 8 --micro 1 --steps 40 --trials 3

# 4. Trained-teacher single-chip ANE||GPU distillation (WholeChip-50M)
.build/release/ne-train --preset small50m --mode gpu --fp8 \
  --data /path/to/tinystories_data00.bin --format uint16 --steps 300 --gpu-batch 8 --gpu-micro 4 --lr 6e-4 --cosine --ckpt /tmp/wc-teacher-50m
.build/release/ne-train --preset small50m --mode distill --fp8 --teacher-checkpoint /tmp/wc-teacher-50m \
  --data /path/to/tinystories_data00.bin --format uint16 --steps 150 --gpu-batch 8 --gpu-micro 4 --lr 6e-4 --cosine --val-every 50 --val-seqs 64

# 5. Optional Python 30B offline chat runner (downloads pinned HF revisions with trust_remote_code=True)
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
./scripts/muse-chat.sh

# 6. Verify all 101 custom Trellis Metal kernel parity checks
.venv/bin/python scripts/test_trellis_kernels.py
```

</details>

---

## Verified Benchmarks & Visual Proof

Tested on a stock **16 GB Apple M6 Mac mini** (`Mac18,5`, macOS `27.2.1` `26B131`, SIP enabled) plus a physical **8 GB Apple M1** (`macOS 27.3` `26C62`).

**Raw reports & logs:**  
[`v0.2.2` M6 Whole-Chip (`64.6–65.8 TF`)](docs/results/whole-chip-apple-m6-26b131-v0.2.2.md) · [`v0.2.2` Real 30B Stock vs Fused](docs/results/logs/muse30b-real-weights-bench-v0.2.2.json) · [`v0.2.2` Swift `ne-serve` 0.6B (`393.9 tok/s`)](docs/results/ne4-speculative-serve-apple-m6-26b131-v0.2.2.md) · [`v0.2.1` Cool M6 Probe (`42.0 TF`)](docs/results/whole-chip-apple-m6-26b131-v0.2.1-cool.md) · [`v0.2.0` Full Report](docs/results/v0.2.0-benchmarks-apple-m6-26b131.md) · [Physical M1 Probe](docs/results/whole-chip-apple-m1-26c62.md) · [Swift `ne-serve --muse30b`](docs/results/muse30b-apple-m6-26b131.json) · [Non-NAX Metal 3.0 Slab](docs/results/logs/trellis-metal3-vs-plain-m6.json) · [Zenodo `v0.2.0` Technical Report](docs/ZENODO-REPORT.md)

![WholeChip Metal 4.1 FP8 NAX Training Benchmarks on Stock 16 GB Apple M6](docs/assets/training-m6.png)

![FP8 vs FP16 400-Step Convergence Curve and Held-Out Validation Loss](docs/assets/convergence-m6.png)

![Single-Chip Pipelined ANE Teacher || FP8 GPU Student Distillation](docs/assets/distillation-m6.png)

### 1. Local Training & On-Chip Distillation (`tinystories_data00.bin`, Warm 3-Trial Medians)

| Workload | Config | Median Speed | Result / Comparison | Raw Log |
| :--- | :--- | ---: | :--- | :--- |
| `Stories110M` (`134M`), Python `mlx 0.33.0` (bf16) | `b=8, m=1` | 12,725 tok/s | Reproducible Apple MLX baseline | [`mlx-b8-m1.json`](docs/results/logs/mlx-stories110m-bf16-b8-m1.json) |
| `Stories110M`, WholeChip Swift **FP16** | `b=8, m=1` | 15,980 tok/s | `1.26×` MLX | [`wc-fp16-m1.jsonl`](docs/results/logs/wc-stories110m-fp16-b8-m1-t1.jsonl) |
| **`Stories110M`, WholeChip Swift FP8 NAX** | `b=8, m=1` | **26,549 tok/s** | **`2.09×` MLX** (`1.66×` WC FP16) | [`wc-fp8-m1.jsonl`](docs/results/logs/wc-stories110m-fp8-b8-m1-t1.jsonl) |
| `Stories110M`, Python `mlx 0.33.0` (bf16) | `b=8, m=4` | 13,837 tok/s | Reproducible Apple MLX baseline | [`mlx-b8-m4.json`](docs/results/logs/mlx-stories110m-bf16-b8-m4.json) |
| **`Stories110M`, WholeChip Swift FP8 NAX** | `b=8, m=4` | **32,876 tok/s** | **`2.38×` MLX** (`1.66×` wall-clock over 400 steps; val `3.2388` vs FP16 `3.2105`) | [`wc-fp8-400.jsonl`](docs/results/logs/wc-curve-stories110m-fp8-400.jsonl) |
| **`Stories110M`, WholeChip Swift FP8 NAX** | `b=8, m=8` | **34,251 tok/s** | **`2.40×` MLX** (T3: 14,263 tok/s) | [`wc-fp8-m8.jsonl`](docs/results/logs/wc-stories110m-fp8-b8-m8-t1.jsonl) |
| `Qwen3-0.6B-MHA` (`447M`, 28L), FP16 vs FP8 | `b=4, m=4` | 4,916 → **8,794 tok/s** | **`1.79×`** same-batch (`9,334 tok/s` at `b=8, m=4`) | [`wc-qwen06b.jsonl`](docs/results/logs/wc-qwen06b-fp8-b4-m4.jsonl) |
| `WholeChip-50M` (`60M`), Solo vs **Trained ANE Teacher** | `b=8, m=4` | 73,766 → **55,718 tok/s** | Val **`4.0429`** vs `4.0686` (`1.80×` pipeline overlap vs sequential) | [`wc-distill.jsonl`](docs/results/logs/wc-distill-student50m-aneteacher.jsonl) |

*Candid note on distillation & FP8 precision: Adding the teacher reduces throughput by `24.5%` versus training the student alone because the GPU computes the teacher's `V=32k` output head + KL loss and hidden states currently stage via CPU. The 400-step FP8 vs FP16 delta (`+0.028` nats) includes kernel fusions and BF16 moments; the clean precision A/B is the identical-kernel `4096³` control below (`2.03×–2.06×`).*

### 2. Whole-Chip Hardware Compute Controls (`ne-probe --whole-chip --trials 3`)

*`v0.2.2` unlocks Dual-ANE (`2×` ANE, 32 cores), swizzled Metal 4.1 NAX, and ARMv9 SME2.1 CPU FP16/FP8 (`ANE cos=0.999921`, `SME_FP16 cos=0.999999`, `SME_FP8 / GPU_FP8 cos=1.000000`). Previous `v0.2.1` and `v0.2.0` medians are preserved side-by-side.*

| Configuration | **`v0.2.2` Dual-ANE + SME2.1** | `v0.2.1` Cool | `v0.2.0` Warm | `v0.2.2` vs MPS FP16 |
| :--- | ---: | ---: | ---: | :--- |
| CPU Solo (FP32 AMX → **ARMv9 SME2.1 FP16 / FP8**) | **4.49 / 8.75 TF** | 2.11 TF | 2.10 TF | `0.24×` / **`0.47×`** |
| Python `mlx 0.33.0` FP16 / BF16 (`4096³`, NAX on) | — | — | 15.26 / 15.30 TF | `0.81×` (v0.2.0 ref) |
| Metal 4.1 NAX `matmul2d` **FP16 control** | **18.75 TF** | 17.46 TF | 15.92 TF | `1.00×` |
| Neural Engine Solo (1× ANE → **Dual-ANE 32-core 2×-stream**) | **28.89 TF** *(T1: 33.34)* | 15.56 TF | 17.85 TF | **`1.54×`** *(T1: 1.78×)* |
| Metal MPS FP16 Solo (`4× 2048³`) | 18.78 TF | 18.96 TF | 18.07 TF | `1.00×` |
| FP16 GPU + Dual-ANE Simultaneous | **45.22 TF** *(T1: 49.58)* | 24.89 TF | — | **`2.41×`** *(T1: 2.64×)* |
| **Metal 4.1 NAX `matmul2d` FP8 `E4M3` Solo** | **35.58 TF** | 35.45 TF | 32.75 TF | **`1.89×`** |
| **Metal 4.1 NAX FP8 + Dual-ANE Simultaneous** | **60.49 TF** | 39.19 TF | — | **`3.22×`** |
| **Whole-Chip Aggregate (FP8 NAX + Dual-ANE + SME2.1 CPU)** | **64.63 TF** *(T1: **65.81**)* | 42.03 TF | 35.59 TF | **`3.44×`** *(T1: **3.50×**; `+53.8%` vs v0.2.1)* |

### 3. Optional 30B Offline Chat Runner (`scripts/muse_glimmer_chat.py`, MLX + `mlx-lm`)

Raw `v0.2.2` log: [`muse30b-real-weights-bench-v0.2.2.json`](docs/results/logs/muse30b-real-weights-bench-v0.2.2.json) via [`scripts/bench_muse30b_real.py`](scripts/bench_muse30b_real.py) (previous `v0.2.1` log preserved in [`muse30b-real-weights-bench.json`](docs/results/logs/muse30b-real-weights-bench.json)). Upstream credit: NetProjects merged the macOS 27.2 Metal 4.1 compile fix on Dec 26 (`2d96c0e`, after our pinned `774da19`), enabling direct Stock Unfused (`--no-fusions`) vs WholeChip Fused A/B testing in the same run.

| Configuration (`v0.2.2` A/B Run) | Active RAM (Cache) | Explanation (512 tok) | Swift Code (512 tok) | Maths (`3x+7=28`) | Solo M=1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Stock Unfused + DFlash-2 Q3 (`--no-fusions`) | `8.89 GB` (`0.00 GB`) | 25.70 tok/s (`1.83×`) | 64.95 tok/s (`4.68×`, exact) | 88.57 tok/s (`5.66×`, exact) | 13.89–15.64 tok/s |
| **WholeChip Fused + DFlash-2 Q3 (Tree-16)** | `8.89 GB` (`0.00 GB`) | **29.61 tok/s** (`1.87×`, `+15.2%`) | **86.44 tok/s** (`5.32×`, **`+33.1%`**, exact) | **106.63 tok/s** (`6.59×`, **`+20.4%`**, exact) | **15.81–16.24 tok/s** |
| **WholeChip Fused + DFlash-2 Q4 (Tree-16)** | `9.21 GB` (`0.00 GB`) | **30.65 tok/s** (`1.93×`, **`+19.3%`**) | **81.45 tok/s** (`5.14×`, exact) | **98.85 tok/s** (`6.21×`, exact) | **15.85–15.92 tok/s** |

*Caveats: (1) Speculative speedup (`1.87×–6.59×`) combines Meta's DFlash-2 drafter with WholeChip's ultra-fused 10-kernel/layer Metal Trellis pipeline, `FastRotatingKVCache`, and Tree-16 speculative decoding — beating Stock Unfused (`--no-fusions`) by `+15.2%–19.3%` on explanation, `+20.4%` on maths, and `+33.1%` on Swift coding on the exact same machine run. (2) NetProjects reports `83.5%` same-next-token agreement on self-generated answers, `76.6%` on documents, and `187/200` on GSM8K for the 2-bit text build vs Meta BF16. (3) Maths (Q3/Q4) and Swift code (Q3/Q4) match solo greedy tokens identically (`exact_greedy_parity: true`), while 512-token explanation (Q3/Q4) diverges on near-tied `bfloat16` logits between `M=1` and batched kernels (`exact_greedy_parity: false`). (4) Non-NAX Metal 3.0 Trellis numbers (`1.17×–10.35×` across `M=2..32`, `docs/results/logs/trellis-metal3-vs-plain-m6.json`) were measured on one real FFN slab forced onto the non-NAX path on M6 targeting M1–M4 hardware.*

---

## Inside the Codebase

- **`WholeChip.app` (`Sources/WholeChipApp/`):** Native SwiftUI + Swift Charts macOS interface for local 30B chat, FP8 training, live hardware probing with report provenance, and speculative serving simulation.
- **`HybridEngine` (`Sources/HybridEngine/`):** Runtime-compiled Metal 4.1 FP8 `E4M3` NAX + direct-device FlashAttention-2 + BF16 gradients/AdamW moments trainer (`gpu`, `ane`, `hybrid`, `qlora`, `distill`), checkpoint save/resume with optimizer moments, cosine LR decay, and automatic FP16 fallback when hardware FP8 is absent.
- **`Engine` + `Bridge` (`Sources/Engine/`, `Sources/Bridge/`, `Sources/BridgeObjC/`):** Direct runtime bridge to Apple Neural Engine (`_ANEInMemoryModel` / `e5rt`, `QoS=33`, zero-alloc I/O, `SharedEvent`) with SIP enabled, Dual-ANE 2×-stream + multi-cluster ARMv9 SME2.1 C/Swift kernels (`SMEMatrixOps.c`), zero-copy `IOSurface ↔ MTLBuffer` sharing, 2-layer fused `FrozenANETeacher`, and CPU-verified M6 ANE hardware probes (`constexpr_lut_to_dense` 4-bit LUT weights at `cos = 1.000000`).
- **`ServingEngine` (`Sources/ServingEngine/`):** Single-dispatch fused ANE draft (`in-graph KV`) + two-CB zero-race `GPU lmHead ‖ ANE DFlash-2` pipelined Metal 3.0/4.1 synthetic-weight serving simulator (`ne-serve` and `ne-serve --muse30b`) plus header-only `.safetensors` checkpoint inspector (`ne-serve --mlx-dir`).
- **`Reference` (`Sources/Reference/`):** Independent FP32 CPU/Accelerate reference ops and finite-difference gradient checks backing all 35 Swift tests.
- **`scripts/trellis_kernels.py` + `scripts/muse_glimmer_chat.py`:** Standalone non-NAX Metal 3.0 & ultra-fused 10-kernel/layer M6 NAX Trellis kernels (`101/101` parity checks) and local 30B Tree-16 streaming chat server.

---

## Honest Limitations & Scope

- **Hardware tested so far:** Core benchmarks were measured on a stock **16 GB Apple M6 Mac mini** (`macOS 27.2.1`), with hardware probes also verified on a physical **Apple M1** (`macOS 27.3`, confirming FP16 fallback and **`10.43 TF` = `5.47×`** M1 GPU solo, driven mostly by M1's `9.24 TF` ANE). Community probe runs on M2–M5 and Pro/Max/Ultra Macs are welcome.
- **Private macOS APIs:** WholeChip loads `AppleNeuralEngine.framework` and `Espresso.framework` dynamically at runtime with SIP enabled. These interfaces are undocumented, can change in future macOS updates, and are not suitable for Mac App Store distribution. No Apple code, headers, or binaries are included in this repository.
- **Simulated vs real components:** `ne-serve` (0.6B) and `ne-serve --muse30b` use synthetic weights and simulated acceptance rates to benchmark verifier and ANE kernel timing (real quantized weight loading into the pure-Swift server is roadmap work). `QLoRAEngine.swift` quantizes/dequantizes to FP32 to measure quantization noise and does not cut resident memory.
- **Training scope:** `ne-train` supports cosine LR decay, optimizer-moment checkpointing, and held-out validation loss, but does not yet include gradient clipping, multi-node distributed training, or general Hugging Face pretrained weight loading. Scaling to 512 GB Mac Studios is roadmap intent, not implemented in `v0.2.2`.
- **Optional Python 30B runner:** Uses Python, Apple MLX, and `mlx-lm` (not pure Swift), and requires `trust_remote_code=True` for NetProjects' decoder (pinned to verified HF commit SHAs; see [SECURITY.md](SECURITY.md)).

---

## Licensing, Citation & Credits

- **Dual Licensing:** Open source under **[GNU AGPL-3.0](LICENSE)**, with a **[Ravenscar AI Commercial License](COMMERCIAL-LICENSE.md)** available for companies embedding WholeChip in proprietary products or private enterprise deployments. Contact **[hello@ravenscar.ai](mailto:hello@ravenscar.ai)** or visit **[ravenscar.ai/wholechip](https://ravenscar.ai/wholechip)**.
- **Citation:** If you use WholeChip or its Apple M6 / macOS 27.2 hardware probe findings in research, please cite the `v0.2.0` Zenodo technical report ([`CITATION.cff`](CITATION.cff), DOI: [10.5281/zenodo.25623941](https://doi.org/10.5281/zenodo.25623941)):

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

- **Credits & Non-Affiliation:** Full attribution for `maderix/ANE`, `Orion`, `ANEForge`, `Espresso`, `rustane`, Apple MLX / `mlx-lm`, Meta Superintelligence Labs (`Muse Glimmer 1.5`), z-lab / Inco AI (`DFlash-2`), NetProjects (`LayerFit™ TCQ`), and `Sushi` is in **[CREDITS.md](CREDITS.md)**. WholeChip and Ravenscar AI are **not affiliated with, endorsed by, or sponsored by Apple Inc., Meta Platforms, Inc., NetProjects, Sushi, or z-lab / Inco AI**.
