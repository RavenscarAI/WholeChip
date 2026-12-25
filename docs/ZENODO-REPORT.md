# WholeChip: Unlocking Metal 4.1 FP8 NAX Training and Simultaneous ANE‖GPU Online Distillation on Apple Silicon

**Authors:** Barnaby Carter-Scofield & Jo Fletcher, Founders of Ravenscar AI  
**Date:** December 25, 2026  
**Repository:** https://github.com/RavenscarAI/wholechip  
**Website & Contact:** https://ravenscar.ai/wholechip · `hello@ravenscar.ai` · `@RavenscarAI` (X)  
**Hardware Under Test:** Stock 16 GB Apple M6 Mac mini (`Mac18,5`, `applegpu_g18g`, macOS `27.2.1` build `26B131`, Swift `6.4.4`, SIP enabled)

---

## Abstract

Modern Apple Silicon SoCs integrate three distinct compute engines—programmable Metal GPU cores (including Apple M5/M6 hardware `NAX` matrix engines), the Apple Neural Engine (ANE), and CPU AMX/SME units—sharing a single coherent pool of unified memory. Standard ML frameworks on macOS typically execute on only a single FP16/BF16 GPU path, leaving both the Metal 4.1 FP8 `NAX` matrix units and the Apple Neural Engine idle during training and online distillation.

We present **WholeChip**, a zero-dependency Swift/Metal/ANE engine that activates the entire SoC concurrently with System Integrity Protection (SIP) enabled. On a stock 16 GB Apple M6 Mac mini with zero swap, WholeChip achieves:

1. **`26,768 tok/s` (`2.06×` apples-to-apples vs. compiled Python `mlx 0.33.0` at `b=8, m=1`, `0.0013`-nat step-15 loss parity vs. FP16) scaling to `34,443 tok/s` (`m=8` grad-accum, `2.65×` vs. MLX `m=1`, `14.02×` vs. `maderix/ANE`)** on `Stories110M` (`134.11M` params, untied `V=32k`), plus **`9,392 tok/s`** (`25.20 effective TFLOPS` = `132%` of M6's raw FP16 GPU ceiling) on 28-layer `Qwen3-0.6B-shape` (`447.28M` @ `V=32,000`).
2. **`10.90×–11.82×` faster single-chip online knowledge distillation (`ANE Teacher ‖ FP8 GPU Student`)**, hiding **100% of ANE Teacher latency behind the FP8 GPU Student** over zero-copy `IOSurface` ↔ `MTLBuffer` unified memory: **`23,461 tok/s`** on `Stories110M` (`1.80×` faster than single-model MLX while executing two 134M models concurrently), **`54,894 tok/s`** on `WholeChip-50M`, and **`7,055 tok/s`** distilling two full 28-layer `447M` `Qwen3-0.6B-shape` models (**`895M` active parameters**) inside 16 GB RAM with zero swap.
3. **`41.81 TFLOPS` sustained whole-chip mixed-precision aggregate (`2.20×` FP16 GPU solo)** running Metal 4.1 FP8 NAX (`36.60 TF`) + ANE FP16 (`15.64 TF`) + CPU AMX/SME FP32 (`2.11 TF`) simultaneously.
4. **Live 30-billion-parameter speculative serving (`Muse Glimmer 1.5 30B` real weights + real `DFlash-2` weights) up to `82.98 tok/s` (`4.75×` vs. solo, `100%` exact greedy token parity)** in `8.89–9.21 GB` RAM, alongside a pure zero-dependency Swift `ne-serve --muse30b` architecture/bandwidth benchmark (`29.5–56.22 tok/s` using synthetic weights and parameterized `acc=6..12`, `3.75 ms` ANE `DFlash-2` drafting).
5. **Silicon discovery on Apple M6 ANE Door 1 (`macOS 27.2.1`):** Door 1 rejects `constexpr_affine_dequantize` (int8) while natively compiling and executing **`constexpr_lut_to_dense` (4-bit LUT weights)** in `60.3 ms` at `531.0 µs` (`4×` weight compression).

---

## 1. Key Architectural Contributions

### 1.1 Metal 4.1 (`0x40001`) FP8 `E4M3` NAX Training & Direct-Device FlashAttention-2
- **Homogeneous `E4M3 × E4M3` NAX `matmul2d` (`64×128`, `sg=4`)**: Reaches `33.0–37.4 TFLOPS` across forward, backward-weight, and backward-input GEMMs (`QKV`, `W13`, `WO`, `W2`, `LMHead`), with delayed activation scaling (`amax / 200` providing `2.24×` E4M3 headroom against `448.0` max).
- **Direct-Device NAX FlashAttention-2 (`nax_flash_fwd_direct_qkv3`, `nax_flash_bwd_direct_qkv3`)**: Reads `Q, K, V` directly from fused `[B, S, 3·D]` `tensor<device half>` slices with zero `sQ`/`sK`/`sV`/`sDO` threadgroup staging, `exp2` fast-math, and aliased output SRAM (`6.25 KB` Fwd / `8.25 KB` Bwd SRAM -> `3–4×` occupancy). Cuts 12-layer attention from `17.4 ms` (MPS) -> `6.27 ms` (`2.78×`, `0 bytes` attention-matrix DRAM).
- **Fused `QKV` / `W13` + Coalesced `NT` `wLMHead_T`**: Eliminates split GEMMs, `accFlag=1` reload traffic, and uncoalesced `NN` `Head BwdX` (`21.7 → 28.4 TF`, `-1.1 ms/microbatch` for a `0.37 ms` once-per-step transpose).
- **Hardware `bfloat` (BF16) 2D Weight Gradients & BF16 2D AdamW Moments**: Accumulates weight gradients in FP32 inside NAX `matmul2d`, stores 2D gradients and AdamW moments in hardware `bfloat`/`bfloat4` while keeping full FP32 master weights and FP32 update arithmetic + atomic Rule-5 NaN/Inf halts. Reduces optimizer traffic `29 → 19 B/param` (`29.0 → 20.0 ms` Stories110M; `98 → 64 ms` Qwen3-0.6B) and frees **`755 MB`** on Stories110M and **`2.62 GB`** on Qwen3-0.6B.

### 1.2 Single-Chip Simultaneous Online Distillation (`ANE Teacher ‖ FP8 GPU Student`)
- Packs all frozen teacher layer weights into a single 64-byte-aligned `BLOBFILE` (working around macOS 27.2's single-weight-file rule on Door 1), folds RMSNorm gammas into projections, and runs spatial batching (`aneBatch=8`) across the ANE.
- Microbatch-pipelines the ANE Teacher asynchronously ahead of the Metal 4.1 FP8 GPU Student over page-aligned zero-copy `IOSurface` ↔ `MTLBuffer` unified memory, projecting final teacher hidden states through an FP8 GPU LM-head.
- Because ANE Teacher latency (`126.5 ms` WholeChip-50M, `277.5 ms` Stories110M, `370.5 ms` Qwen3-0.6B) completes entirely inside the concurrent FP8 GPU Student step (`150.0 ms`, `349.9 ms`, `590.0 ms`), **Teacher inference adds zero wall-clock time**.

### 1.3 Memory-Bounded 30B Serving on 16 GB Unified Memory
- Fixes macOS 27.2's `cooperative_tensor` compilation for Sushi STQ `TrellisLinear` NAX `matmul2d`, pairs 2-bit `Muse-Glimmer-1.5-30B` (`7.53 GB`) with a custom MLX `DFlash-2` parallel block-diffusion drafter (`Q3`/`Q4`), zero-spill 512-thread `bfloat4` Metal Top-16 V2 (`0.21 ms`), runtime-`L` bilinear path selector, adaptive block sizing (`B=8..16`), `last_only` chunked prefill, and a `64 MB` Metal buffer cache cap.

---

## 2. Verified Benchmark Summary (Apple M6 `Mac18,5`, 16 GB, Zero Swap)

| Benchmark | Config | Median | Peak | Comparison |
| :--- | :--- | ---: | ---: | :--- |
| Whole-Chip Concurrency | FP8 NAX + ANE + CPU | **41.81 TFLOPS** | **41.86 TF** | **2.20×** FP16 GPU (`19.07 TF`) |
| `Stories110M` (`134.11M`) FP8 Train | `b=8, m=1` (exact MLX batch) | **26,768 tok/s** | **26,796 tok/s** | **2.06×** MLX (`13,021`), `0.0013` nat parity |
| `Stories110M` (`134.11M`) FP8 Train | `b=8, m=8` | **34,443 tok/s** | **34,457 tok/s** | **2.65×** MLX / **14.02×** `maderix/ANE` |
| `WholeChip-50M` (`60.04M`) FP8 Train | `b=8, m=4` | **74,576 tok/s** | **74,681 tok/s** | Loss `10.56 → 7.79` in `1.13 s` |
| `Qwen3-0.6B` (`447.28M`, 28L) FP8 Train | `b=8, m=4` | **9,392 tok/s** | **9,410 tok/s** | **2.62×** FP16 (`25.20 eff. TF`) |
| `Stories110M` ANE‖GPU Online Distill | `134M ANE ‖ 134M GPU` | **23,461 tok/s** | **25,034 tok/s** | **10.90×** NE-3 / **1.80×** single-model MLX |
| `WholeChip-50M` ANE‖GPU Online Distill | `60M ANE ‖ 60M GPU` | **54,894 tok/s** | **57,373 tok/s** | **11.82×** NE-3 (ANE 100% hidden) |
| `Qwen3-0.6B` ANE‖GPU Online Distill | `447M ANE ‖ 447M GPU` (`895M`) | **7,055 tok/s** | **7,404 tok/s** | **1.97×** FP16 solo, 0 swap in 16 GB |
| Muse Glimmer 1.5 (30B) + `DFlash-2` | Code (`Q4`, `9.21 GB`) | **82.98 tok/s** | — | **4.75×** solo (`avg 7.29`, exact parity) |
| Pure-Swift `ne-serve --muse30b` | `Q2` NAX + ANE `DFlash-2` (`8.71 GB`) | **56.22 tok/s** | — | **6.17×** solo (`100% MATCH`, `3.75 ms` ANE) |

---

## 3. Scaling Implications: Multi-Terabyte Tethered Mac Studio Clusters

WholeChip's three multipliers—`~2.6×` FP8 NAX training, `~35%` RAM savings from BF16 grads/moments, and zero-wall-clock-overhead ANE Teacher execution—compose linearly with unified memory capacity:
- **1× 512 GB Mac Studio Ultra (~300 W):** Capable of holding a **200B–400B quantized Teacher** alongside a **14B–32B FP8 Student** for single-box online distillation.
- **8×–16× Tethered 512 GB Mac Studios (4 TB–8 TB Unified RAM over Thunderbolt 5 / RDMA, ~2.5–5 kW):** While datacenter H100/B200 clusters retain the lead for dense from-scratch pre-training over 10+ trillion tokens due to higher raw dense FLOPS and HBM3 bandwidth, tethered Apple Silicon clusters equipped with WholeChip provide multi-terabyte unified memory in an office power envelope—directly targeting unified-memory-bound workloads such as frontier online distillation (400B–1T+ Teachers -> 32B–120B Students), RLVR post-training, synthetic data generation, and private multi-terabyte serving.

---

## 4. Verification & Reproducibility

All 30 unit tests pass (`swift test`, 0 failures, 0 skipped), covering FP8 NAX + Direct-Device FlashAttention-2 vs. FP16 numerical parity, BF16 multi-microbatch gradient accumulation and AdamW convergence, Rule-5 NaN/Inf halts, frozen ANE teacher cosine parity, zero-copy `IOSurface` ↔ `MTLBuffer` round-trips, and exact token-for-token speculative parity. Full reproduction commands are published at https://github.com/RavenscarAI/wholechip.
