# WholeChip: Metal 4.1 FP8 (`E4M3`) NAX Training, Apple M6 Neural Engine Probes, and Pipelined `ANE Teacher ‖ FP8 GPU Student` Distillation

**Authors:** Barnaby Carter-Scofield & Jo Fletcher, Founders of Ravenscar AI  
**Date:** December 25, 2026  
**Version / Tag:** `v0.2.0` · **DOI:** https://doi.org/10.5281/zenodo.25623941 · **Repository:** https://github.com/RavenscarAI/WholeChip  
**Website & Contact:** https://ravenscar.ai/wholechip · `hello@ravenscar.ai` · `@RavenscarAI`  
**Hardware Under Test:** Stock 16 GB Apple M6 Mac mini (`Mac18,5`, `applegpu_g18g`, macOS `27.2.1` build `26B131`, Swift `6.4.4`, `mlx 0.33.0`, `mlx-lm 0.32.2`, SIP enabled)

---

## Abstract

Apple M6 Silicon exposes hardware-accelerated FP8 (`E4M3`) matrix operations through Metal 4.1 (`0x40001`) alongside an independent Apple Neural Engine (ANE) sharing unified memory. Existing macOS ML stacks primarily train on FP16/BF16 GPU paths, leaving Metal 4.1 FP8 matrix units and the ANE unused during training.

We present **WholeChip (`v0.2.0`)**, a zero-dependency Swift and Metal 4.1 training, hardware-probing, and distillation engine (plus an optional Python/MLX runner for local 30B speculative serving). Every result below is backed by committed JSON/JSONL logs on a single stock 16 GB Apple M6 Mac mini with SIP enabled:

1. **Zero-Dependency Swift Metal 4.1 FP8 (`E4M3`) NAX Training (`2.09×–2.40×` Compiled Python MLX `0.33.0` BF16):** On `Stories110M` (`134.11M` params, untied `V=32k`, non-overlapping `tinystories_data00.bin` sequences, warm 3-trial medians, `mlx 0.33.0` with `mx.metal.is_nax_available() == True`), WholeChip FP8 reaches **`26,549 tok/s`** at `b=8, m=1` vs **`15,980 tok/s`** WholeChip FP16 (`1.66×`) and **`12,725 tok/s`** compiled Python `mlx 0.33.0` BF16 (**`2.09×`**); **`32,876 tok/s`** at `b=8, m=4` vs **`13,837 tok/s`** MLX (**`2.38×`**; idiomatic `b=32, m=1` MLX measured `11,688 tok/s`); and **`34,251 tok/s`** at `b=8, m=8` (**`2.40×`** vs MLX Trial 3 `14,263 tok/s`). Over a sustained **400-step (`3.28M` unique tokens)** cosine-LR run (one seed), FP8 reaches **`3.2388`** held-out validation loss (64 unseen sequences) in **`108.2 s`** (`31,382 tok/s`) versus **`3.2105`** in **`180.0 s`** (`18,645 tok/s`) for FP16 (**`1.66×`** wall-clock speedup, `1.68×` median step throughput, **`2.27×`** sustained vs MLX `b=8, m=4`, within `+0.028` nats). On 28-layer `Qwen3-0.6B-MHA` (`447.28M` @ `V=32k`), FP8 achieves **`8,794 tok/s`** vs **`4,916 tok/s`** FP16 at identical `b=4, m=4` (**`1.79×`**) and **`9,334 tok/s`** at `b=8, m=4`. On an identical `4096³` `matmul2d` (`64×128`, `sg=4`) control kernel, FP8 measures **`32.75 TFLOPS`** vs **`15.92 TFLOPS`** in FP16 (**`2.06×`**; **`1.81×`** vs MPS FP16 `2048³` `18.07 TFLOPS`; **`2.14×–2.15×`** vs MLX `4096³` BF16 `15.30` / FP16 `15.26 TFLOPS`).
2. **Verified Apple M6 / macOS 27.2.1 Neural Engine Findings:** We confirm and reproduce two-`BLOBFILE` rejection, stale weight-file reload caching, alphabetical multi-output ordering, `_ANECompiler` rejection of `constexpr_affine_dequantize` (int8), and **CPU-verified execution of `constexpr_lut_to_dense` (4-bit LUT weights)** (`cos = 1.000000`, `maxErr = 0.0004`, `lo-nibble-first` packing, `19.7 ms` compile, `169.9 µs` eval).
3. **Trained-Teacher Pipelined `ANE Teacher ‖ FP8 GPU Student` Distillation:** Packing an entire transformer layer into a single 64-byte-aligned `BLOBFILE` with `aneBatch=8` spatial batching allows a frozen trained `WholeChip-50M` teacher (loaded via `--teacher-checkpoint`, val loss `3.4427`) to execute on the ANE concurrently behind the FP8 GPU student (`GPU 147.0 ms` ‖ `ANE 116.9 ms` = **`1.80×`** pipelining overlap vs sequential). At 150 steps (`55,718 tok/s` vs `73,766 tok/s` student-only), the distilled student beats an equal-step no-teacher baseline on held-out validation loss (**`4.0429`** vs **`4.0686`**).
4. **macOS 27.2.1 M6 Fix & 16 GB Runner for Meta Muse Glimmer 1.5 (30B) + DFlash-2:** Stock `mlx-lm 0.32.2` fails to compile NetProjects' `glimmer_trellis.py` kernel during prefill on macOS 27.2.1 M6 (`no matching member function for call to 'get_destination_cooperative_tensor'`). WholeChip's optional Python/MLX runner patches that kernel, caps the Metal allocator cache at `64 MB`, pins Hugging Face revisions, and runs Meta's DFlash-2 drafter at **`27.5–87.6 tok/s`** (Q3, `8.89 GB` active MLX RAM) and **`29.1–97.6 tok/s`** (Q4, `9.21 GB`) across explanation, coding, and math prompts.

---

## 1. Architecture & Engineering Details

### 1.1 Metal 4.1 (`0x40001`) FP8 `E4M3` NAX Training & Direct-Device FlashAttention-2
- **Homogeneous `E4M3 × E4M3` NAX `matmul2d` (`64×128`, `sg=4`):** Computes forward, backward-weight, and backward-input GEMMs (`QKV`, `W13`, `WO`, `W2`, `LMHead`) with delayed per-tensor activation scaling (`amax / 200`, providing `2.24×` dynamic-range headroom below `448.0`). Runtime capability detection (`supportsHardwareFP8()`) benchmarks a cached `1024³` FP8 vs FP16 `matmul2d` probe and requires `>= 1.15×` measured speedup before enabling FP8, keeping pre-M6 GPUs without hardware FP8 acceleration (e.g., Apple M4 at most `0.94×` per Rigel arXiv:2606.12765; Apple M5 Max `0.97–1.00×` per arXiv:2611.00486 Table 10) on FP16 automatically.
- **Direct-Device NAX FlashAttention-2:** Reads `Q, K, V` directly from fused `[B, S, 3·D]` `tensor<device half>` slices without `sQ`/`sK`/`sV`/`sDO` threadgroup staging (`6.25 KB` fwd / `8.25 KB` bwd SRAM, zero attention-matrix DRAM allocation).
- **Hardware `bfloat` (BF16) 2D Gradients & AdamW Moments:** Accumulates weight gradients in FP32 inside NAX `matmul2d` and stores 2D gradients and AdamW `(m, v)` moments in hardware `bfloat`/`bfloat4` while keeping full FP32 master weights, FP32 update arithmetic, and atomic NaN/Inf halts. Reclaims `755 MB` on `Stories110M` and `2.62 GB` on `Qwen3-0.6B-MHA` (`447.28M`). Checkpoints save and restore both `weights.safetensors` and `optimizer.safetensors`.

### 1.2 Single-`BLOBFILE` ANE Teacher & Pipelined Distillation
- All frozen teacher layer weights are packed into a single 64-byte-aligned `BLOBFILE` with RMSNorm gammas folded into projections and `aneBatch=8` spatial batching.
- Each microbatch pipelines the ANE forward pass for microbatch `mb+1` concurrently with the GPU student forward+backward pass (plus FP8 GPU projection of the teacher's `V=32,000` LM-head and KL+CE gradient) for microbatch `mb`.
- **Current overhead & copy note:** Teacher hidden states currently transfer through a Swift `[Float]` CPU array (`FrozenANETeacher.swift`) for final RMSNorm and transpose prior to FP16 Metal upload; zero-copy `IOSurface ↔ MTLBuffer` sharing is currently used in the serving tap, block check, and unit tests. End-to-end distillation throughput is `24.5%` slower on `WholeChip-50M` (`55,718` vs `73,766 tok/s`) and `34%` slower on `Stories110M` (`21,655` vs `32,876 tok/s`) than student-only GPU training because of the extra GPU teacher LM-head projection, KL loss, and CPU staging, while pipelining hides the full ANE forward latency (`1.65×–1.80×` faster than sequential ANE→GPU execution).

### 1.3 Apple M6 / macOS 27.2.1 Neural Engine Probes
- All 18 Door 1 / Door 2 checks are verified against independent FP32 CPU references (`vDSP_mmul` / Accelerate) with SIP enabled.
- For `constexpr_lut_to_dense` (4-bit LUT weights), feeding non-zero deterministic inputs (`1024×1024, S=64`) and checking both nibble orders against an independent FP32 CPU reference confirms exact numerical execution (`cos = 1.000000`, `maxErr = 0.0004`, `lo-nibble-first` packing, `compile = 19.7 ms`, `eval = 169.9 µs`). Input blob size drops `4×` (`0.52 MB` vs `2.10 MB` FP16); whether `aned` retains 4-bit weights in SRAM/DRAM or expands them to fp16 during compilation is not directly observable from user-space.

### 1.4 Optional Python/MLX 30B Runner (`scripts/muse_glimmer_chat.py`)
- Built on Apple MLX (`0.33.0`) and `mlx-lm` (`0.32.2`) running Meta's Muse Glimmer 1.5 30B (Apache 2.0) via NetProjects' LayerFit™ TCQ 2-bit text checkpoint (pinned rev `774da19`, using Sushi MIT trellis coding) and NetProjects' 4-bit MLX conversion of Meta's DFlash-2 assistant (pinned rev `f443a5b`, architecture by z-lab / Inco AI).
- Patches macOS 27.2.1's `get_destination_cooperative_tensor` compile failure in `glimmer_trellis.py`, implements DFlash-2 in MLX with custom Metal top-16 / grouped-dynamic-conv kernels, caps MLX allocator cache to `64 MB`, reserves 35% of `max_tokens` for the visible answer in reasoning modes, and reports real OS swap via `sysctl -n vm.swapusage`.

---

## 2. Verified Benchmark Summary (Apple M6 `Mac18,5`, 16 GB, macOS 27.2.1)

All raw JSON/JSONL logs are committed in `docs/results/` and `docs/results/logs/`.

| Benchmark | Configuration | Median | Comparison / Empirical Notes |
| :--- | :--- | ---: | :--- |
| Same-kernel `matmul2d` (`4096³`) | FP16 vs **FP8 `E4M3`** (`64×128`, `sg=4`) | 15.92 → **32.75 TF** | **`2.06×`** same-kernel (**`1.81×`** vs MPS FP16 `2048³` `18.07 TF`; **`2.14×`** vs MLX `4096³` BF16 `15.30 TF`) |
| Whole-Chip Concurrency (synthetic) | FP8 NAX + ANE FP16 + CPU FP32 | **35.59 TF** | `1.97×` vs MPS FP16 (`1.09×` above FP8 solo; mixed-precision aggregate) |
| `Stories110M` (`134.11M`) Train | `b=8, m=1` (3 warm trials) | **26,549 tok/s** | **`2.09×`** MLX `0.33.0` BF16 (`12,725`) · `1.66×` WC FP16 (`15,980`) |
| `Stories110M` (`134.11M`) Train | `b=8, m=4` (3 warm trials) | **32,876 tok/s** | **`2.38×`** MLX `0.33.0` BF16 (`13,837`; idiomatic `b=32, m=1`: `11,688`) |
| `Stories110M` (`134.11M`) Train | `b=8, m=8` (3 warm trials) | **34,251 tok/s** | **`2.40×`** MLX `0.33.0` BF16 T3 (`14,263`) |
| `Stories110M` 400-step Curve (`3.28M` tok) | `b=8, m=4`, cosine LR, 64 val seqs | **31,382 tok/s** (108.2 s) | Val **`3.2388`** vs FP16 **`3.2105`** (180.0 s, `18,645 tok/s` — **`1.66×`** wall-clock / `1.68×` step rate) |
| `Qwen3-0.6B-MHA` (`447.28M`, 28L @ `V=32k`) | `b=4, m=4` FP16 vs **FP8** | 4,916 → **8,794 tok/s** | **`1.79×`** same-batch (`9,334 tok/s` at `b=8, m=4`) |
| `WholeChip-50M` (`60.04M`) Trained Distill | `60M` ANE Teacher ‖ `60M` FP8 GPU (150 steps) | **55,718 tok/s** | Val **`4.0429`** vs `4.0686` solo (`1.80×` pipeline overlap vs sequential) |
| `Stories110M` Untrained Distill Bench | `134M` ANE ‖ `134M` FP8 GPU (`seed=9001`) | **21,655 tok/s** | `GPU 378.2 ms` ‖ `ANE 245.1 ms` (`1.65×` pipeline overlap) |
| Muse Glimmer 1.5 (30B) + DFlash-2 (Python/MLX) | Q3 (`8.89 GB`) / Q4 (`9.21 GB`), Instant | **27.5–87.6 / 29.1–97.6 tok/s** | Solo `16.8–17.4 tok/s` (`1.63×–5.62×`; explain / code / math range) |

---

## 3. Verification, Limitations & Future Work

- **Unit Tests:** All **32/32 hardware unit tests** pass (`swift test --disable-sandbox`, 0 failures, 0 skipped, 0 warnings), covering FP8 NAX + Direct-Device FlashAttention-2 parity, multi-step (`3-step`) GPU vs CPU AdamW `beta2` parity, NaN/Inf halts, non-overlapping dataset batch striding, optimizer-moment checkpoint save/resume, `U32` + header-only safetensors parsing, frozen ANE teacher CPU reference parity, zero-copy `IOSurface ↔ MTLBuffer` round-trips, and speculative decoder verification against deliberately corrupted drafts.
- **Known Limitations:** Tested on one 16 GB Apple M6 Mac mini on macOS 27.2.1; relies on undocumented private Apple frameworks for ANE access (not App Store eligible); data-parallel `--mode hybrid` currently trails GPU-only FP8 once warm; `ne-serve --muse30b` is a synthetic-weight architecture/bandwidth simulator (real Swift weight loading is not yet implemented); `QLoRAEngine.swift` is a simulated-quantization FP32/ANE prototype; and 2-bit Muse Glimmer 1.5 carries NetProjects' published accuracy trade-offs (`83.5%` / `76.6%` token match vs BF16, `187/200` GSM8K) with occasional greedy tie-break divergence between `M=1` GEMV and batched verification over 512-token outputs.
- **Future Roadmap:** Direct `IOSurface ↔ MTLBuffer` zero-copy staging for `FrozenANETeacher`, gradient clipping, Hugging Face weight loading for Swift serving/training, and evaluation on higher-memory Apple Silicon systems (such as 512 GB Mac Studios) are planned future work and are not implemented in `v0.2.0`.
