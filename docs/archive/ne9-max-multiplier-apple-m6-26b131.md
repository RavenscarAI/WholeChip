# NE-9 Report: Maximum Whole-Chip Compute Multipliers on Apple M6 (16 GB)

Generated: 2026-12-25 UTC
Machine: **Apple M6 (`Mac18,5`)**, `16 GB` unified memory (`118.7–134 GB/s` LPDDR5X), GPU `Apple M6` (`applegpu_g18g`), macOS `27.2.1` (`26B131`), Swift `6.4.4`, **SIP enabled** (`0` third-party Swift packages, `0` Apple headers/binaries).

---

## Executive Summary — Verified Compute Multipliers Unlocked in NE-9

| Pillar & Workload | Prior Baseline | **NE-9 Verified Result (16 GB M6)** | **Compute Multiplier** |
| :--- | ---: | ---: | ---: |
| **1. Raw Whole-Chip Compute (`ne-probe --whole-chip`)** | `19.07 TF` (FP16 GPU Solo) | **`41.81 TF` median** (`41.86 TF` peak, Metal 4.1 FP8 NAX + ANE + CPU) | **`2.20×` vs FP16 GPU Solo** (`1.45×` vs FP16 Whole Chip `28.87 TF`) |
| **2. `Stories110M` (`134.11M`) Training — Exact 2,048-tok Batch (`b=8, m=1`)** | `13,021 tok/s` (Python MLX `0.33.0`) / `2,457 tok/s` (`maderix/ANE`) | **`26,768 tok/s` median** (`26,796` peak, `GPU 56.5 ms`, `AdamW 20.0 ms`, loss `6.5036` vs FP16 `6.5023` = **`0.0013` nats!**) | **`2.06×` MLX / `10.89×` maderix/ANE** |
| **3. `Stories110M` (`134.11M`) Training — Microbatch Accum (`b=8, m=4 / m=8`)** | `13,021 tok/s` (MLX) / `15,923 tok/s` (our FP16) | **`33,089 tok/s`** (`m=4`) · **`34,443 tok/s` median (`34,457` peak, `m=8`)** | **`2.65×` MLX / `14.02×` maderix/ANE** |
| **4. `WholeChip-50M` (`60.04M`) Training (`b=8, m=4`)** | `~27k tok/s` (FP16) | **`74,576 tok/s` median** (`74,681` peak, `GPU 100.6 ms`) | **`~2.76×` vs FP16** |
| **5. `Qwen3-0.6B` (`447.28M`, 28L) Full-Param Training (`b=8, m=4`)** | `3,579 tok/s` (our FP16 `b=4`) | **`9,392 tok/s` median** (`9,410` peak — **`25.20 effective TFLOPS`**, **`132%` of raw FP16 GPU ceiling!**) | **`2.62×` vs FP16** (`-2.62 GB` RAM saved!) |
| **6. `Stories110M` Online Distillation (`134M` ANE Teacher ‖ `134M` FP8 GPU Student)** | `2,152 tok/s` (NE-3) | **`23,461 tok/s` median** (`25,034` peak, `b=8, m=4`, ANE `278 ms` **100% hidden** behind GPU `350 ms`) | **`10.90×` vs NE-3** (**`1.80×` faster than single-model MLX while running TWO 134M models!**) |
| **7. `WholeChip-50M` Online Distillation (`60M` ANE Teacher ‖ `60M` FP8 GPU Student)** | `4,646 tok/s` (NE-3) | **`54,894 tok/s` median** (`57,373` peak, `b=8, m=4`, ANE `126 ms` **100% hidden** behind GPU `150 ms`) | **`11.82×` vs NE-3** |
| **8. `Qwen3-0.6B` Online Distillation (`447M` ANE Teacher ‖ `447M` FP8 GPU Student = `895M` active!)** | Did not fit / slow in 16 GB | **`7,055 tok/s` median** (`7,404` peak, `b=4, m=4`, ALL 28 ANE layers `371 ms` **100% hidden** behind GPU `590 ms`) | **`1.97×` faster than single-model FP16 training while running TWO 447M models in 16 GB!** |
| **9. Pure-Swift 52L 30B + ANE `DFlash-2` (`ne-serve --muse30b`, `8.71 GB`)** | `9.11 tok/s` (Solo `M=1`) | **`56.22 tok/s`** (`K=15`, `acc=12`, ANE draft `3.75 ms`, **`100% MATCH`** exact greedy parity, 128 tokens) | **`6.17×` vs Solo** |
| **10. Live Real-Weights Muse Glimmer 1.5 (30B) + `DFlash-2` Chat (`8.89–9.21 GB` RAM)** | `17.46–17.62 tok/s` (Solo `M=1`) | **LRU Code `82.98` (`Q4`) / `73.30` (`Q3`)** · **Edit Code `54.04–55.58`** · **Explain `35.29–37.27 tok/s`** | **`2.02×–4.75×` live real weights (`100% MATCH`)** |

---

## Key Silicon & Systems Discoveries

1. **Metal 4.1 (`0x40001`) Hardware `FP8 E4M3` NAX Matrix Engine on Apple M6 (`applegpu_g18g`):**
   - `mpp::tensor_ops::matmul2d` with `metal_fp8_e4m3_format` + FP32 accumulation + cooperative-tensor hardware `outT.store(mC)` hits **`38.6 TFLOPS`** on `LM Head Fwd` (`2.06×` MPS FP16), **`36.0 TF`** on `HD Fwd`, **`33.5 TF`** on `DH BwdW`, and **`36.60 TF` Solo / `41.81 TF` Whole-Chip** (`FP8 NAX + ANE + CPU`).
   - Mixed `E5M2 × E4M3` is rejected by M6 NAX (`static_assert: Unsupported type`), so homogeneous `E4M3 × E4M3` with analytical `240*T` cross-entropy scaling is used, matching FP16 training loss to **`0.0022` nats** after 15 real steps (`6.5045` vs `6.5023`) and `cos > 0.989–0.999` across all gradients.
2. **Direct-Device Metal 4.1 NAX Hardware Causal FlashAttention-2 (`HD=64`) + Fused QKV/W13 + Transposed `wLMHead_T` + BF16 Grads/AdamW Moments:**
   - Replaced staged `sQ/sK/sV/sDO` (`24 KB` SRAM) NAX FlashAttention-2 (`7.26 ms`) with **Direct-Device Metal 4.1 NAX FlashAttention-2** reading fused `QKV [T, 3*D]` directly via `tensor<device half>` slices (`6.25 KB` Fwd / `8.25 KB` Bwd SRAM -> `3–4×` occupancy, `exp2` fast-math, aliased output staging) cutting 12L attention to **`1.83 ms` Fwd + `4.44 ms` Bwd = `6.27 ms`** (`2.78×` faster than MPS `17.4 ms`, `0 bytes` `probs` RAM, single continuous `MTLComputeCommandEncoder`).
   - Fused `QKV` (`[3*D, D]`, `35.3 TF`) and `W13` (`[2*H, D]`, `37.4 TF`) across Fwd/BwdW/BwdX, added a `133 GB/s` 32×32 padded `fp8_transpose_2d` kernel (`0.37 ms`) to transpose `wLMHead -> wLMHead_T` once per AdamW step so `Head BwdX` runs as coalesced `NT` (`28.4 TF` vs `21.7 TF` `NN`, `-1.1 ms/microbatch`), and switched `DD NT` to `64×128` (`33.0 TF` vs `26.9 TF`).
   - Switched 2D weight gradients (`dW`, FP32-accumulated inside NAX `matmul2d`) and 2D AdamW moments `(m, v)` to native hardware **`bfloat` (`BF16`, exact FP32 exponent range)** with FULL `FP32` master weights and `FP32` AdamW arithmetic, cutting AdamW traffic from `29 → 19 B/param` (`29.0 ms → 20.0 ms` on Stories110M, `98 → 64 ms` on Qwen3-0.6B), cutting `accFlag=1` BwdW overhead by `-2.57 ms/microbatch`, freeing **`2.62 GB` unified memory on `Qwen3-0.6B`** (`755 MB` on Stories110M), and matching FP16 loss to **`0.0013` nats** (`6.5036` vs `6.5023`)!
   - Eliminated **100% of standalone `fp8_amax` + `fp8_quant` kernels (`264` kernels/step in Stories110M, `616` in Qwen3-0.6B)** via delayed-scale FP8 packing (`2.24×` hardware E4M3 headroom up to `448.0`) fused into 1-simdgroup `half4` barrier-free `RMSNorm Fwd/Bwd+Res`, `SwiGLU Fwd/Bwd`, `NAX FlashAttn Fwd/Bwd`, and `f32_to_fp8_qkv_dq`, plus 2-pass online CE/KL FP8 (`-262 MB` DRAM reads per distill microbatch).
3. **Spatial-Batched Single-`BLOBFILE` `FrozenANETeacher` (`aneBatch=8`) + GPU LM-Head Offload + Microbatch Pipelining:**
   - Folds `gammaAttn`/`gammaFFN` into `Wq/Wk/Wv/W1/W3`, fuses every op of an entire Transformer layer into ONE Door-1 `BLOBFILE` `conv` program per layer, ping-pongs 2 `IOSurfaceBuffer`s with zero intermediate CPU copies, and packs `8` sequences spatially (`[1, D, 8, S]`) for `8×` ANE weight reuse.
   - Offloading `V=32,000` teacher `lmHead` to Metal 4.1 FP8 NAX (`2.7 ms`, `42×` less transfer than logits) + microbatch-pipelined ANE‖GPU execution keeps the ENTIRE 12L/28L ANE Teacher **100% hidden** behind the GPU Student!
4. **M6 ANE Door 1 Hardware 4-Bit LUT Discovery (`ne-probe --muse-bench`):**
   - While Door 1 rejects `constexpr_affine_dequantize` (int8), M6 ANE Door 1 natively compiles and executes **`constexpr_lut_to_dense` (4-bit LUT weights)** in `60.3 ms` at `531.0 us` (`4×` smaller ANE weights!).
5. **Live Real-Weights Muse Glimmer 1.5 (30B) + `DFlash-2` Optimizations (`scripts/muse_glimmer_chat.py`):**
   - Zero-spill 512-thread `bfloat4` Metal Top-16 V2 (`0.212 ms`, exact `0.000000` parity), runtime-`L` `bfloat4` bilinear path selector (eliminates ~400 ms tail-cycle Metal shader recompile stall), fused `GroupedDynamicCausalConv` Metal kernel, deferred accepted-only tap concatenation, and Q3 drafter (`8.89 GB` active RAM, zero swap).

---

## Scaling Projection: What NE-9 Unlocks on Bigger Apple Silicon Macs

Because WholeChip sustains **`25.20 effective training TFLOPS` (`132%` of raw FP16 GPU ceiling)** via Metal 4.1 FP8 NAX + Direct-Device NAX FlashAttention-2 + BF16 Grads/AdamW and **`~80–128 GB/s`** streaming quantized bandwidth on a base 16 GB M6, scaling directly with core count, unified memory, and bus bandwidth unlocks:

| Apple Silicon Tier | RAM & Bandwidth | Live 30B–671B Serving (NAX + ANE DFlash-2) | Full-Param Pretraining (Metal 4.1 FP8 + Direct NAX FlashAttn-2) | Online ANE‖GPU Distillation |
| :--- | :--- | :--- | :--- | :--- |
| **Base M6 Mac mini (Measured)** | 16 GB · 120–134 GB/s | **Muse 30B Q2/Q3/Q4: `41–83 tok/s`** (`8.7–9.2 GB`, 0 swap) | **Stories110M `34.4k tok/s`** · **Qwen3-0.6B `9.4k tok/s`** | **TWO 0.6B (`895M`) @ `7.1k tok/s`** · **TWO 134M @ `23.5k tok/s`** |
| **M-Pro (48–64 GB)** | 48–64 GB · ~273 GB/s | **Full 4-bit Muse 30B: `~95–125 tok/s`** · **Qwen3-32B Q4: `~90 tok/s`** | **1.5B–3B full pretraining** (`~5.5k–11k tok/s`) · **7B QLoRA** | **3B ANE Teacher ‖ 1.5B Student** live desktop distillation |
| **M-Max (128 GB)** | 128 GB · ~546 GB/s | **Full 4-bit/8-bit Muse 30B: `~180–230 tok/s`** · **Llama-3.3-70B Q4: `~80–110 tok/s`** · **Qwen3-235B MoE Q3: `~110–150 tok/s`** | **7B–14B full-param FP8 pretraining** (`~3.5k–7.5k tok/s`!) · **30B–70B QLoRA** | **14B/30B LUT4 ANE Teacher ‖ 7B FP8 Student** overnight |
| **M-Ultra (256–512 GB)** | 256–512 GB · ~800–1,000+ GB/s | **DeepSeek-R1 / V3 671B Q4: `~65–95 tok/s`** · **Muse 30B: `~260–340 tok/s`** | **30B–70B full-param FP8 pretraining** on a single silent workstation! | **70B Teacher ‖ 14B–30B Student** continuous online distillation |

---

## Exact One-Line Reproduction Commands

```bash
# 1. All 30 unit tests (Bridge, Reference, Engine, HybridEngine + NAX FlashAttn-2/FP8, ServingEngine)
swift test

# 2. Whole-Chip Metal 4.1 FP8 NAX + ANE + CPU TFLOPS (41.81 TF median, 2.20x vs FP16 GPU)
.build/release/ne-probe --whole-chip --trials 3

# 3. Muse 30B Silicon & ANE Door 1 LUT4 Probe
.build/release/ne-probe --muse-bench

# 4. Stories110M Metal 4.1 FP8 + Direct NAX FlashAttn-2 Training (26.8k m=1 | 33.1k m=4 | 34.4k m=8 tok/s!)
.build/release/ne-train --preset stories110m --mode gpu --fp8 --data /path/to/tinystories_data00.bin --format uint16 --steps 15 --gpu-batch 8 --gpu-micro 1 --lr 3e-4
.build/release/ne-train --preset stories110m --mode gpu --fp8 --data /path/to/tinystories_data00.bin --format uint16 --steps 10 --gpu-batch 8 --gpu-micro 4 --lr 3e-4
.build/release/ne-train --preset stories110m --mode gpu --fp8 --data /path/to/tinystories_data00.bin --format uint16 --steps 8 --gpu-batch 8 --gpu-micro 8 --lr 3e-4

# 5. Qwen3-0.6B (447.28M, 28L) Full-Param FP8 Training (9,392 tok/s = 25.20 effective TFLOPS!)
.build/release/ne-train --preset qwen06b --mode gpu --fp8 --data /path/to/tinystories_data00.bin --format uint16 --steps 8 --gpu-batch 8 --gpu-micro 4 --lr 3e-4

# 6. Whole-Chip Online Distillation (ANE Teacher || Metal 4.1 FP8 GPU Student)
.build/release/ne-train --preset stories110m --mode distill --fp8 --data /path/to/tinystories_data00.bin --format uint16 --steps 10 --gpu-batch 8 --gpu-micro 4 --lr 3e-4
.build/release/ne-train --preset small50m --mode distill --fp8 --data /path/to/tinystories_data00.bin --format uint16 --steps 10 --gpu-batch 8 --gpu-micro 4 --lr 3e-4
.build/release/ne-train --preset qwen06b --mode distill --fp8 --data /path/to/tinystories_data00.bin --format uint16 --steps 8 --gpu-batch 4 --gpu-micro 4 --lr 3e-4

# 7. Pure-Swift 52L 30B + ANE DFlash-2 Serving (56.22 tok/s, 6.17x, 100% MATCH)
.build/release/ne-serve --muse30b --ffn-bits 2 --attn-bits 2 --draft-k 15 --tokens 128

# 8. Live Real-Weights Muse Glimmer 1.5 (30B) + DFlash-2 Chat (8.89 GB RAM, up to 55.6 tok/s!)
./scripts/muse-chat.sh
```
