# Changelog

## v0.2.1 — 2026-12-28

Major serving-engine optimization, M1–M4 compatibility, and `WholeChip.app` UX release (zero quality loss, zero new dependencies, **35/35** Swift hardware unit tests passing).

### Pure-Swift Serving Engine (`Sources/ServingEngine/`)
- **Single-encoder fused Metal transformer & ANE speculative overhaul (`MetalKVCacheModel.swift`, `QuantizedMetalOps.swift`, `ANEDraftModel.swift`, `DFlash2ANEDrafter.swift`, `SpeculativeDecoder.swift`, `BPETokenizer.swift`):** Replaced per-op MPS calls with a single-encoder fused Metal pass (fused QKV, SwiGLU Gate+Up, residual adds, SIMD FlashAttention, GPU argmax), fused ANE draft execution (2 dispatches/layer for 1L draft, 1 single-BLOBFILE program for DFlash-2), async ANE‖GPU prefetch, KV-gap bug fix, and faster BPE tokenization.
- **Verified post-optimization `ne-serve` synthetic benchmarks on Apple M6 (`docs/results/ne4-speculative-serve-apple-m6-26b131.md`):**
  - 28L 0.6B Target GPU solo: `46.3 →` **`138.7 tok/s`** (`3.0×`), ANE+GPU speculative: `89.8 →` **`336.0–337.2 tok/s`** (`K=5..8`, **`2.42×–2.43×`** over fast GPU, `100% MATCH`).
  - 52L 30B-shape simulator (`--muse30b`): Solo `M=1` **`15.8–15.9 tok/s`** (`~138 GB/s`, saturating M6 memory bandwidth), ANE stand-in **`0.85–0.90 ms`**, `100% MATCH`.

### 30B MLX Chat Runner & Custom Metal Trellis Kernels
- **Standalone Fused Trellis Metal Kernels (`scripts/trellis_kernels.py`, `scripts/bench_trellis_metal3.py`):** Adds Pure Metal 3.0 Non-NAX fused `simdgroup_half8x8` Trellis kernels (**`8.24×–8.77×`** faster than stock `plain()` on M1–M4 Macs with **`265 MB → 0 MB`** temporary RAM, `cos = 1.000000`) plus Metal 4.1 NAX V2/V3 fused MLP/Attention/RMSNorm kernels wired automatically into `scripts/muse_glimmer_chat.py`.
- **Faster & More Resilient 16 GB 30B Runner (`scripts/muse_glimmer_chat.py`):**
  - **6.1× faster cold prefill (`3,742 ms → 610–619 ms`)** via load-time shader/residency warmup, vectorized `GDConv V3`, and async GPU-chained DFlash-2 → target verify.
  - Safe `mx.set_wired_limit()` memory wiring preventing macOS VM from compressing `7.5+ GB` of model weights while idle between prompts.
  - Immediate `: prefilling` SSE flush, `allow_reuse_address`, safe mid-stream SSE error events, real `finish_reason: "length"`, smart per-effort thinking caps, and Cycle-1 `B=16` (`ema_acc = 6.0`, hitting `93 tok/s` on math in `WholeChip.app`).

### `WholeChip.app`, Physical Apple M1 Verification & Tests
- **`WholeChip.app` upgrades (`WholeChipApp.swift`, `AppState.swift`, `scripts/package-app.sh`, `scripts/muse-server.sh`):** Raised per-reply output limits to **`16,384`** (Instant/Low), **`20,480`** (Med), and **`24,576`** (High) with `hit max length` telemetry; dedicated `300 s` `URLSession` + `NSAllowsLocalNetworking`; bundles `ne-probe`, `ne-serve`, and `trellis_kernels.py` inside `WholeChip.app`.
- **Physical Apple M1 hardware probe results (`docs/results/whole-chip-apple-m1-26c62.md`, `docs/results/probe-apple-m1-26c62.md`):** Verified on physical Apple M1 (`macOS 27.3` `26C62`), measuring **`10.84 TFLOPS`** simultaneous GPU+ANE+CPU (**`5.68×`** M1 GPU solo), confirming `supportsHardwareFP8()` FP16 fallback, and documenting M1 `H13G` FP16-only ANE I/O behavior.
- **Expanded hardware unit tests to 35/35 passing** (added `testQuantizedMetalOpsNumericalParity`, `testMetalKVCacheModelAllBatchPathsMatchSequential`, and `testBPETokenizerCRLFAndMultiWordRoundTrip`).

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
