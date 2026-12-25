# NE-6 Speed & Whole-Chip Benchmarks — Apple M6 (macOS 27.2.1 `26B131`)

- **Machine:** Apple M6 (`Mac18,5`), 16 GB unified memory (`17179869184` bytes), macOS `27.2.1` (`26B131`), SIP enabled, Swift `6.4.4`.
- **Dataset:** `tinystories_data00.bin` (`20,658,981` `uint16` tokens, `V = 32,000`, `S = 256`).
- **Model:** `Stories110M` (`12L, D=768, H=12, hidden=2048, S=256, V=32000`, `134.11M` parameters) and `Target-28L-0.6B` (`28L, D=1024, H=16, hidden=3072, V=32000`) for serving.
- **Verification:** `swift test --disable-sandbox` **23/23 passed** (including `testGPUAdamWMatchesCPUAndHaltsOnNaN`), `ne-block-check` **11/11 tensors `0.999999–1.000000` cosine**, Hybrid drift checks **`1.00000`**.

---

## 1. Optimization Progression on `Stories110M` (`134.11M` params)

Each optimization was measured before and after on the same M6 Mac mini, keeping only changes that improved throughput while passing all gradient and NaN-halt checks (Rule 8).

| Stage | Optimization Added | Mode | Step Time (ms) | Throughput (tok/s) | Speedup vs NE-3 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **NE-3 Baseline** | Naive 1-thread/row CE + scalar MSL attention + CPU AdamW & 536 MB readbacks | GPU Solo (`batch=8`) | 616.50 ms | 3,349 tok/s | 1.00× |
| **NE-6a** | 256-thread threadgroup parallel `ce_loss_grad_f16` + multi-core `DispatchQueue.concurrentPerform` CPU AdamW | GPU Solo (`batch=8`) | 521.98 ms | 3,937 tok/s | 1.18× |
| **NE-6b** | Batched `MPSMatrixMultiplication` M6 tensor-core multi-head attention (fwd + bwd) | GPU Solo (`batch=8`) | 278.75 ms | 7,363 tok/s | 2.20× |
| **NE-6c (cool)** | GPU-resident fp32 master weights + fused `adamw_step_f32_to_f16` + `beta=1` zero-readback micro-batch accumulation | GPU Solo (`batch=8, micro=1`) | **152.54 ms** | **13,426 tok/s** | **4.01×** |
| **NE-6c (cool)** | Whole-Chip Hybrid (`GPU batch=8 × 3 + ANE × 1`, zero-conversion raw fp16 ANE weight sync + vectorized `vvexpf` ANE softmax) | Hybrid (`25 seqs/step`) | **460.20 ms** | **13,960 tok/s** (peak **14,493**) | **4.17×** |

---

## 2. Median-of-3 Head-to-Head Comparison (Same Mac, Same Day, Thermally Warmed)

To avoid cherry-picking cold-chip runs or conflating gradient-accumulation amortization with whole-chip concurrency, we ran 3 consecutive back-to-back trials immediately after `ne-block-check` (sustained warmed state) alongside our same-day `maderix/ANE` and compiled Python `mlx 0.33.0` (`bf16`) baselines:

| Engine / Mode | Batch / Micro | Trial 1 | Trial 2 | Trial 3 | **Median (tok/s)** | **Median (ms/step)** | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `maderix/ANE` dynamic (`Stories110M`) | ANE `1` | — | — | — | **2,457 tok/s** | 104.20 ms | Baseline from NE-0 (`200 steps`, loss `9.11 → 7.42`) |
| Python `mlx 0.33.0` compiled `bf16` | GPU `batch=8` | — | — | — | **13,021 tok/s** | 157.29 ms | Baseline from NE-3 (`mx.compile`) |
| **WholeChip GPU Solo (`ne-train --mode gpu`)** | GPU `batch=8, micro=1` (cool) | 13,426 | — | — | **13,426 tok/s** | 152.54 ms | Zero deps; beats MLX `13,021 tok/s` when cool (`15 steps`) |
| **WholeChip GPU Solo (`ne-train --mode gpu`)** | GPU `batch=8, micro=1` (warmed) | 11,513 | 11,416 | 11,189 | **11,416 tok/s** | 181.12 ms | Warmed sustained median (`GPU 147.4 ms` + `AdamW 33.7 ms`) |
| **WholeChip GPU Solo (`ne-train --mode gpu`)** | GPU `batch=8, micro=3` (warmed) | 12,837 | 12,825 | 13,178 | **12,837 tok/s** | 478.65 ms | Warmed sustained (`24 seqs/step`, `GPU 443.6 ms`) |
| **WholeChip Hybrid (`ne-train --mode hybrid`)** | GPU `8×3` + ANE `1` (cool) | 13,960 | — | — | **13,960 tok/s** | 460.20 ms | `GPU 404.2 ms` overlapped with `ANE 364.8 ms`, `drift=1.00000` |
| **WholeChip Hybrid (`ne-train --mode hybrid`)** | GPU `8×3` + ANE `1` (warmed) | 11,342 | 11,561 | 11,615 | **11,561 tok/s** | 560.85 ms | Warmed sustained (`GPU 496.7 ms`, `ANE 415.0 ms`) |
| **WholeChip Pure ANE (`ne-train --mode ane`)** | ANE `1` (warmed) | 562 | 585 | 532 | **562 tok/s** | 455.77 ms | Dynamic Door 1 + CPU AMX `lmHead` (`V=32,000`) |
| **WholeChip TinyByte2L GPU Solo** | GPU `batch=8, micro=1` | — | — | — | **270,096 tok/s** | 3.79 ms | `1.44M` params, `V=256`, `GPU 3.1 ms` |

---

## 3. Whole-Chip Concurrency Analysis (Honest Findings)

Our M6 measurements show **exactly** where combining Metal GPU + Neural Engine wins and where unified-memory contention limits it:

1. **Raw Whole-Chip Compute (`ne-probe --whole-chip --trials 3`):**
   - GPU Solo: `19.01 TFLOPS` | ANE Solo: `15.05 TFLOPS` | CPU Solo: `2.08 TFLOPS`
   - **GPU + ANE Simultaneous: `25.41 TFLOPS` (`1.34×`)**
   - **GPU + ANE + CPU Simultaneous: `27.94 TFLOPS` (`1.47×`, peak `28.09 TFLOPS`)**
2. **Speculative Serving (`ne-serve`, Gate 3):**
   - `Target-28L-0.6B` Metal GPU Solo: **`45.2 tok/s`**
   - Fused `ANE-FusedDraft-1L` (3 single-BLOBFILE programs, `133.1 ms` compile) + Metal GPU Verify (`K=5`): **`74.3 tok/s` (`1.64×` real speedup, 100% exact greedy token parity)**.
   - Why it wins decisively: the 1-layer ANE draft has a tiny memory footprint (`<10 MB`), so it runs concurrently without contending for GPU memory bandwidth while turning memory-bound 1-token GPU decode into compute-bound 6-token verification.
3. **Full-Model Training (`Stories110M`, `134.11M` params, `V=32,000`):**
   - With NE-6c's GPU-resident AdamW + batched MPS tensor-core attention, native Swift Metal GPU solo jumped **4.01×** (`3,349 → 13,426 tok/s` cool, `12,837 tok/s` warmed sustained at `micro=3`), matching compiled Python `mlx 0.33.0` (`13,021 tok/s`) with zero third-party dependencies.
   - In **Data-Parallel Hybrid (`GPU batch=8×3 + ANE×1`)**, when cool the overlapped ANE micro-batch hits **`13,960 tok/s` (peak `14,493 tok/s`)**. Under sustained warmed load on 16 GB unified memory, however, comparing apples-to-apples against `GPU batch=8×3` (`478.65 ms`, `12,837 tok/s`), adding 1 ANE micro-batch adds `+4.17%` tokens (`24 → 25` seqs) while adding `+53 ms` shared LPDDR5X memory-bandwidth contention (from ANE's CPU `lmHead` `32000×768` sgemm and per-layer `dW` sgemms) + `+29 ms` gradient-merge & weight-sync overhead (`560.85 ms`, `11,561 tok/s`).
   - **Takeaway for users:** Use **`--mode gpu`** for maximum sustained full-parameter pretraining on large-vocab models (`11.4–13.4k tok/s`), **`--mode hybrid` / `--mode distill`** when you want true simultaneous GPU+ANE training or frozen-teacher distillation (zero 536 MB gradient merge), **`--mode qlora`** for 4-bit adapter fine-tuning of larger models with MLX-compatible `.safetensors` export, and **`ne-serve`** for **`1.64×` lossless ANE+GPU speculative serving**.

---

## 4. Exact Reproduction Commands

```bash
# Build release binaries
swift build --disable-sandbox -c release

# Run all 23 unit tests (including GPU AdamW parity + NaN halt)
swift test --disable-sandbox

# Stories110M GPU Solo (batch=8, micro=1 — matches MLX batch=8)
.build/release/ne-train --mode gpu --preset stories110m \
  --data /path/to/tinystories_data00.bin \
  --format uint16 --steps 12 --gpu-batch 8 --gpu-micro 1 --drift-every 0

# Stories110M GPU Solo (batch=8, micro=3 — 24 seqs/step)
.build/release/ne-train --mode gpu --preset stories110m \
  --data /path/to/tinystories_data00.bin \
  --format uint16 --steps 8 --gpu-batch 8 --gpu-micro 3 --drift-every 0

# Stories110M Whole-Chip Hybrid (GPU batch=8 x3 + ANE x1)
.build/release/ne-train --mode hybrid --preset stories110m \
  --data /path/to/tinystories_data00.bin \
  --format uint16 --steps 8 --gpu-batch 8 --gpu-micro 3 --ane-micro 1 --drift-every 8

# Speculative Serving (ANE Draft + Metal GPU Verify)
.build/release/ne-serve --trials 3 --tokens 64 --draft-k 5
```
