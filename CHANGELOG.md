# Changelog

## v0.2.2 — 2026-12-30

Dual-ANE + ARMv9 SME2.1 whole-chip silicon breakthrough (**64.63 TFLOPS** median / **65.81 TFLOPS** peak, `3.44×–3.50×` stock FP16 GPU), ultra-fused 10-kernel/layer Trellis Metal serving (**106.63 tok/s** on real 30B maths, `+33.1%` over stock on Swift code), and single-dispatch ANE + pipelined pure-Swift speculative serving (**35/35** Swift hardware unit tests + **101/101** Trellis kernel parity checks passing, zero third-party Swift dependencies, every headline number backed by a committed raw log in `docs/results/`).

### Whole-Chip Silicon & ANE Bridge (`Sources/Bridge/`, `Sources/BridgeObjC/`, `Sources/Engine/`, `Sources/ne-probe/`)
- **Dual-ANE + Swizzled Metal 4.1 NAX + ARMv9 SME2.1 (`SMEMatrixOps.c`, `SMEMatrix.swift`, `WholeChipBench.swift`):** Unlocks both Apple M6 Neural Engine clusters (`2× ANE`, `32` cores via 2×-stream dense SRAM convolutions), swizzled Metal 4.1 NAX FP8/FP16 kernels, and multi-cluster ARMv9 SME2.1 FP16/FP8 CPU matmuls.
- **Verified `v0.2.2` Apple M6 whole-chip probe ([`docs/results/whole-chip-apple-m6-26b131-v0.2.2.md`](docs/results/whole-chip-apple-m6-26b131-v0.2.2.md), `.json`):**
  - **Whole-Chip Simultaneous (FP8 NAX + Dual-ANE + ARMv9 SME2.1 FP8):** **`64.63 TFLOPS`** 3-trial median / **`65.81 TFLOPS`** Trial 1 (**`3.44×–3.50×`** stock `18.78 TF` MPS FP16 — **`+53.8%`** over `v0.2.1`'s `42.03 TF`).
  - **FP8 NAX + Dual-ANE Simultaneous:** **`60.49 TFLOPS`** (`3.22×` vs `39.19 TF` in `v0.2.1`).
  - **FP16 GPU + Dual-ANE Simultaneous:** **`45.22 TFLOPS`** median / **`49.58 TFLOPS`** Trial 1 (`2.41×–2.64×` vs `24.89 TF` in `v0.2.1`).
  - **Dual-ANE Solo (32 cores):** **`28.89 TFLOPS`** median / **`33.34 TFLOPS`** Trial 1 (up from `15.56 TF` in `v0.2.1`).
  - **ARMv9 SME2.1 CPU Solo:** **`4.49 TFLOPS`** FP16 / **`8.75 TFLOPS`** FP8→FP16 (up from `2.11 TF` FP32 AMX in `v0.2.1`).
  - Independent FP32 numerical verification passes on every unit (`ANE cos=0.999921`, `SME_FP16 cos=0.999999`, `SME_FP8 cos=1.000000`, `GPU_FP8 cos=1.000000`).
- **Low-Overhead ANE Runtime & Dynamic Kernels (`BridgeObjC.m`, `ANERuntime.swift`, `FrozenANETeacher.swift`, `ANEKernels.swift`):** Direct ANE eval (`QoS=33`), pre-mapped request cache, zero-alloc I/O, `SharedEvent` bridge, 2-layer fused `FrozenANETeacher`, and fused dynamic QKV/SwiGLU/backward ANE kernels (`16 → 9` dispatches/layer).

### 30B Real-Weights Runner & Ultra-Fused Trellis Metal Kernels (`scripts/trellis_kernels.py`, `scripts/muse_glimmer_chat.py`)
- **Ultra-Fused 10-Kernel/Layer Pipeline & Tree-16 Speculative Decoding:** Adds fused QK-norm+RoPE, zero-copy gated `o_proj`, NRN+FWHT layer boundary fusions, NAX V4 prefill kernels, `FastRotatingKVCache`, fused Q3 GEMV+Argmax, and static wide Tree-16 speculative decoding with hysteresis control.
- **Expanded Parity Suite:** **101/101** `scripts/test_trellis_kernels.py` parity checks passing on real `L26` weights (up from `49/49` in `v0.2.1`).
- **Verified `v0.2.2` Real 30B A/B Benchmark ([`docs/results/logs/muse30b-real-weights-bench-v0.2.2.json`](docs/results/logs/muse30b-real-weights-bench-v0.2.2.json)):**
  - **Maths (`3x+7=28`):** **`106.63 tok/s`** Q3 (`6.59×`, **`+20.4%`** over Stock Unfused `88.57 tok/s`, `exact_greedy_parity: true`) and **`98.85 tok/s`** Q4 (`6.21×`, `exact_greedy_parity: true`).
  - **Swift LRU Code (512 tok):** **`86.44 tok/s`** Q3 (`5.32×`, **`+33.1%`** over Stock Unfused `64.95 tok/s`, `exact_greedy_parity: true`) and **`81.45 tok/s`** Q4 (`5.14×`, `exact_greedy_parity: true` — restoring exact greedy parity on Q4 code).
  - **Explanation (512 tok):** **`29.61 tok/s`** Q3 (`+15.2%` vs Stock `25.70`) and **`30.65 tok/s`** Q4 (`+19.3%` vs Stock, `565.6 ms` prefill).
  - **Solo `M=1`:** **`15.81–16.24 tok/s`** (`+3.5%` to `+16.9%` over Stock Unfused `13.89–15.64 tok/s`).

### Pure-Swift Serving Engine (`Sources/ServingEngine/`)
- **Single-Dispatch ANE Draft & Fused Metal Kernels (`ANEDraftModel.swift`, `MetalKVCacheModel.swift`, `QuantizedMetalOps.swift`, `MuseGlimmerModel.swift`, `DFlash2ANEDrafter.swift`):** Fuses `ANEDraftModel` decode into 1 ANE dispatch with in-graph KV attention + `QoS=33`, adds two-CB zero-race `GPU lmHead ‖ ANE DFlash-2` pipelining, eliminates 57 RMSNorms via `partialSS`, adds fused `Q+Gate+K+V`, fused `W1+W3+SwiGLU+sumX`, fused `LMHead+Argmax`, `uint2` Q2 GEMV, and software-pipelined NAX kernels.
- **Verified `v0.2.2` `ne-serve` 0.6B Simulator ([`docs/results/ne4-speculative-serve-apple-m6-26b131-v0.2.2.md`](docs/results/ne4-speculative-serve-apple-m6-26b131-v0.2.2.md)):** Reaches **`393.9 tok/s`** at `K=8` (`2.77×` vs `142.3 tok/s` GPU solo, **`100% MATCH`** — up from `376.6 tok/s` in `v0.2.1`).

## v0.2.1 — 2026-12-28

Serving-engine optimization, standalone non-NAX Metal 3.0 Trellis kernels, physical Apple M1 verification, and `WholeChip.app` UX upgrades (**35/35** Swift hardware unit tests + **49/49** Trellis kernel parity checks passing, zero third-party Swift dependencies, every headline number backed by a committed raw log in `docs/results/`).

### Pure-Swift Serving Engine (`Sources/ServingEngine/`)
- **Single-encoder fused Metal transformer & ANE speculative overhaul (`MetalKVCacheModel.swift`, `QuantizedMetalOps.swift`, `ANEDraftModel.swift`, `DFlash2ANEDrafter.swift`, `SpeculativeDecoder.swift`, `BPETokenizer.swift`):** Replaced per-op MPS calls with a single-encoder fused Metal pass (fused QKV, SwiGLU Gate+Up, residual adds, SIMD FlashAttention, GPU argmax), fused ANE draft execution (2 dispatches/layer for 1L draft, 1 single-BLOBFILE program for DFlash-2), async ANE‖GPU prefetch, KV-gap bug fix, and faster BPE tokenization.
- **Verified post-optimization `ne-serve` synthetic benchmarks on Apple M6 (cool-start logs):**
  - 28L 0.6B target simulator ([`docs/results/ne4-speculative-serve-apple-m6-26b131.md`](docs/results/ne4-speculative-serve-apple-m6-26b131.md)): GPU solo `45.2 →` **`153.1 tok/s`** (`3.39×`), ANE+GPU speculative `59.3–74.3 →` **`334.9` (`K=3`) / `355.5` (`K=5`) / `376.6 tok/s` (`K=8`)** (`2.19×–2.46×` over fast GPU, `5.07×` vs v0.1.0 peak, `100% MATCH`).
  - 52L 30B-shape simulator (`ne-serve --muse30b`, [`docs/results/muse30b-apple-m6-26b131.json`](docs/results/muse30b-apple-m6-26b131.json)): Solo `M=1` **`15.76 tok/s`** (`63.5 ms/tok`, `137.2 GB/s` across `8.71 GB` weights), ANE stand-in **`0.89–0.94 ms`** (`4.0×–4.2×` vs v0.1.0 `3.75 ms`), parameterized `acc=4..12` sweep **`42.19–106.26 tok/s`** (`2.68×–6.74×` vs solo, `100% MATCH`).
- **Fresh cool-start 3-trial Apple M6 whole-chip probe ([`docs/results/whole-chip-apple-m6-26b131-v0.2.1-cool.md`](docs/results/whole-chip-apple-m6-26b131-v0.2.1-cool.md)):** **`42.03 TFLOPS`** (`42.07 / 42.03 / 41.88 TF`, **`2.22×`** vs `18.96 TF` MPS FP16; **`35.45 TF`** FP8 NAX solo vs `17.46 TF` NAX FP16 = `2.03×`), committed alongside the warm `v0.2.0` median (`35.59 TF`).

### 30B MLX Chat Runner & Custom Metal Trellis Kernels
- **Standalone Fused Trellis Metal Kernels (`scripts/trellis_kernels.py`, `scripts/test_trellis_kernels.py`, `scripts/bench_trellis_metal3.py`):**
  - Adds Pure Metal 3.0 non-NAX fused `simdgroup_half8x8` Trellis kernels targeting M1–M4 Macs plus Metal 4.1 NAX V2/V3 fused MLP/Attention/RMSNorm kernels wired into `scripts/muse_glimmer_chat.py` (with `--no-fusions` A/B switch and accurate install-status reporting).
  - Verified **49/49** parity checks in `scripts/test_trellis_kernels.py` on real `L26` weights.
  - Fresh single-slab benchmark on real `L26 mlp.gate_proj` forced onto the non-NAX path on M6 ([`docs/results/logs/trellis-metal3-vs-plain-m6.json`](docs/results/logs/trellis-metal3-vs-plain-m6.json)): faster than stock at every `M=2..32` — `1.17×` (`M=2`), `1.42×` (`M=4`), **`10.35×`** (`M=8`, `11.67 → 1.13 ms`, `265.3 → 0.1 MB` temp), **`8.05×`** (`M=16`, `11.70 → 1.45 ms`, `264.7 → 0.9 MB` temp), `6.29×` (`M=24`), `4.79×` (`M=32`, `0.0 MB` temp), `cos ≥ 0.999999`.
- **Reproducible Stock-vs-Fused Real 30B Benchmarks (`scripts/bench_muse30b_real.py` → [`docs/results/logs/muse30b-real-weights-bench.json`](docs/results/logs/muse30b-real-weights-bench.json)):**
  - Note: upstream NetProjects merged the macOS 27.2 Metal 4.1 compile fix on Dec 26 (`2d96c0e`, two commits after our pinned `774da19`); `--no-fusions` now benchmarks unfused `glimmer_trellis` directly against WholeChip's fused kernels.
  - Stock Unfused Q3 vs WholeChip Fused Q3 (`8.89 GB` active RAM): solo `M=1` rises **`+5.3%–9.5%`** (`15.58–15.93 → 16.41–17.37 tok/s`); Swift LRU code rises **`+10.7%`** (`78.38 → 86.77 tok/s`, `exact_greedy_parity: true`); math reaches **`96.27 tok/s`** (`exact_greedy_parity: true`) and **`103.73 tok/s`** in Q4 (`9.21 GB`, `6.34×`, `exact_greedy_parity: true`). Explanation (`26.97–29.97 tok/s`) and Q4 code (`83.12 tok/s`) record `exact_greedy_parity: false` due to near-tied `bfloat16` logits between `M=1` GEMV and batched `M=8..16` kernels.
- **More Resilient 16 GB 30B Runner (`scripts/muse_glimmer_chat.py`):**
  - Safe `mx.set_wired_limit()` memory pinning preventing macOS VM from compressing `7.5+ GB` of model weights while idle between prompts.
  - Load-time shader warmup (`584–649 ms` first-prompt prefill), immediate `: prefilling` SSE flush, `allow_reuse_address`, safe mid-stream SSE error events, real `finish_reason: "length"`, smart per-effort thinking caps, and Cycle-1 `B=16` (`ema_acc = 6.0`).

### `WholeChip.app`, Physical Apple M1 Verification & Tests
- **`WholeChip.app` upgrades (`WholeChipApp.swift`, `AppState.swift`, `scripts/package-app.sh`, `scripts/muse-server.sh`):** Raised per-reply output limits to **`16,384`** (Instant/Low), **`20,480`** (Med), and **`24,576`** (High) with `hit max length` telemetry; dedicated `300 s` `URLSession` + `NSAllowsLocalNetworking`; bundles `ne-probe`, `ne-serve`, and `trellis_kernels.py` inside `WholeChip.app`.
- **Physical Apple M1 hardware probe results ([`docs/results/whole-chip-apple-m1-26c62.md`](docs/results/whole-chip-apple-m1-26c62.md), [`docs/results/probe-apple-m1-26c62.md`](docs/results/probe-apple-m1-26c62.md)):** Verified on physical Apple M1 (`macOS 27.3` `26C62`), confirming `supportsHardwareFP8()` stays on FP16 (`1.99 TF` FP16 vs `1.62 TF` emulated FP8), measuring **`10.43 TFLOPS`** FP16 simultaneous GPU+ANE+CPU (**`5.47×`** M1 GPU solo — driven predominantly by M1's `9.24 TF` 16-core ANE), and documenting M1 `H13G` FP16-only ANE I/O behavior.
- **Expanded test suites:** **35/35** Swift hardware unit tests passing (added `testQuantizedMetalOpsNumericalParity`, `testMetalKVCacheModelAllBatchPathsMatchSequential`, and `testBPETokenizerCRLFAndMultiWordRoundTrip`) plus **49/49** `scripts/test_trellis_kernels.py` parity checks.

## v0.2.0 — 2026-12-25

Major scientific audit, bug-fix, and reproducibility release following external code review.

### Core Engine Fixes
- **Fixed dataset batch overlap (`Dataset.swift`):** Replaced hardcoded `step * 7` stride with `step * sequencesPerStep + microBatchIndex`, eliminating overlapping sequences at `b=8, m=4` and `m=8`. Added held-out validation split indexing.
- **Fixed checkpoint save/resume (`WholeChipTrainer.swift`, `MetalGPUTransformer.swift`):** Saved and restored AdamW `(m, v)` moments in `optimizer.safetensors` for both CPU and GPU (FP32/BF16) paths, reset `stepCount` cleanly if resuming weights-only checkpoints, and recorded actual `lastLoss` instead of `bestLoss` in `state.json`.
- **Unified AdamW `beta2` (`Optimizer.swift`, `WholeChipTrainer.swift`):** Aligned CPU and GPU AdamW defaults (`beta2 = 0.95`), passed all optimizer hyperparameters explicitly, and extended `testGPUAdamWMatchesCPUAndHaltsOnNaN` to 3 multi-step updates.
- **Fixed `supportsHardwareFP8()` (`MetalGPUTransformer.swift`):** Replaced compile-only check with a cached `1024³` FP8 vs FP16 `matmul2d` timing probe requiring `>= 1.15×` speedup so GPUs that emulate FP8 (e.g. Apple M4) stay on FP16 automatically.
- **Added `--teacher-checkpoint`, cosine LR decay, and multi-sequence GPU validation (`WholeChipTrainer.swift`, `ne-train`):** Enables genuine trained-teacher ANE‖GPU distillation and held-out validation curves.
- **Fixed `SafetensorsIO` & checkpoint inspector (`SafetensorsIO.swift`, `MuseGlimmerModel.swift`):** Added `U32` (and full standard dtype set) plus header-only `readHeader(from:)` via `FileHandle` so `ne-serve --mlx-dir` inspects multi-GB MLX checkpoints without copying tensor payloads.
- **Fixed ANE temp directory cleanup (`BridgeObjC.m`):** Removed temporary directory when weight blob writes fail.
- **Upgraded ANE 4-bit LUT probe (`MuseSiliconBench.swift`):** Feeds non-zero inputs, verifies ANE output against an independent CPU FP32 reference (`cos = 1.000000`, `maxErr = 0.0004`, `lo-nibble-first`), and notes `aned` compile-time memory behavior candidly.
- **Added same-size FP16 `matmul2d` `4096³` control (`WholeChipBench.swift`):** Reports `15.92 TF` (FP16) vs `32.75 TF` (FP8) = `2.06×` on the identical kernel.
- **Relabeled synthetic serving benchmarks (`ne-serve`, `ServeView.swift`, `AppState.swift`):** Explicitly marked `ne-serve --muse30b` and the 28L 0.6B demo as synthetic-weight architecture & bandwidth simulators.

### App & Python Runner Fixes
- **Thread-safe control flags (`AppState.swift`):** Guarded `stopRequested` and `pauseRequested` with `NSLock`.
- **Report provenance & live probe (`ProbeView.swift`, `AppState.swift`):** Shows exact loaded filename/machine timestamp and adds a **Run Live Probe** button.
- **Bundled scripts in `WholeChip.app` (`package-app.sh`, `AppState.swift`):** Copies helper scripts into `Contents/Resources/scripts/` and removes hardcoded `~/Developer/ne-references` fallbacks.
- **Pinned Hugging Face revisions & real swap telemetry (`muse_glimmer_chat.py`, `scripts/requirements.txt`):** Pinned default HF commit SHAs for `trust_remote_code=True`, added `sysctl -n vm.swapusage` reporting, and added a 65% thinking-token budget cap so `High` reasoning always transitions cleanly to a visible answer.

### Benchmarks, Documentation & Hygiene
- Committed reproducible MLX baseline script (`scripts/bench_mlx_stories110m.py`), warm 3-trial JSON/JSONL logs, 400-step FP8 vs FP16 held-out validation curves, trained-teacher distillation proof, and full-range 30B prompt benchmarks (`docs/results/logs/`).
- Expanded `CREDITS.md` (Meta, z-lab / Inco AI, NetProjects + 2-bit quality caveat, Sushi, MLX/`mlx-lm`), corrected `COMMERCIAL-LICENSE.md`, archived superseded pre-release notes in `docs/archive/`, added `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, and per-file SPDX headers.
- Expanded hardware unit tests to **32/32 passing** (0 warnings, 0 failures, 0 skipped).

## v0.1.0 — 2026-12-25
- Initial public release.
