# Changelog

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
