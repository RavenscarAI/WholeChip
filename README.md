# WholeChip — by Ravenscar AI

**Whole-Chip Apple Silicon Training, Single-Chip `ANE Teacher ‖ FP8 GPU Student` Distillation, and Live 30B Local Serving**

**License:** [AGPL-3.0](LICENSE) + [Ravenscar AI Commercial License](COMMERCIAL-LICENSE.md) · **Platform:** macOS Apple Silicon (Metal 4.1 FP8 NAX + ANE) · **Tests:** 30/30 Passing · **X:** [@RavenscarAI](https://x.com/RavenscarAI)

> **WholeChip Studio (Signed Mac App Early Access) · Commercial Licenses · Multi-Mac Studio Cluster Pilots**
> - **Project Page & Early Access:** [ravenscar.ai/wholechip](https://ravenscar.ai/wholechip)
> - **Embedding WholeChip in a closed product or building a 512 GB–16 TB Mac Studio cluster?** Dual-licensed under **AGPL-3.0** + **[Ravenscar AI Commercial License](COMMERCIAL-LICENSE.md)** — email **[hello@ravenscar.ai](mailto:hello@ravenscar.ai)** or DM **[@RavenscarAI](https://x.com/RavenscarAI)**.
> - **Follow upcoming 512 GB Mac Studio 70B/400B single-chip distillation releases:** [@RavenscarAI on X](https://x.com/RavenscarAI) · [github.com/RavenscarAI](https://github.com/RavenscarAI)

![WholeChip Metal 4.1 FP8 NAX Training Benchmarks on Stock 16 GB Apple M6](docs/assets/training-m6.png)

---

**WholeChip** (built from scratch in zero-dependency Swift by **Ravenscar AI**) unlocks the sleeping half of Apple Silicon. Instead of leaving the **Metal 4.1 FP8 NAX matrix engines** and the **Apple Neural Engine (ANE)** idle, WholeChip orchestrates **FP8 NAX GPU + Apple Neural Engine + CPU AMX/SME simultaneously** over shared unified memory—multiplying real training speed, running Teacher-into-Student distillation inside a single chip, and serving 30-billion-parameter models live on a base **16 GB Apple M6 Mac mini** with zero swap.

### Headline Breakthroughs (Verified Live on a Stock 16 GB Apple M6 Mac mini, Zero Swap)

- **`26,768 tok/s` (`2.06×` Apple MLX at identical batch) → `34,443 tok/s` (`2.65×` vs MLX `m=1`, `14.02×` `maderix/ANE`) in Pure Zero-Dependency Swift:**
  Powered by **Metal 4.1 (`0x40001`) Hardware FP8 `E4M3` NAX**, **Direct-Device Metal 4.1 NAX FlashAttention-2** (`6.25 KB` Fwd / `8.25 KB` Bwd SRAM, `6.27 ms` 12L = `2.78×` faster than MPS), **fused QKV/W13 GEMMs** (`35–37 TFLOPS`), **coalesced NT transposed `wLMHead_T`**, and **hardware BF16 2D weight gradients + BF16 AdamW moments** (`-2.62 GB` RAM on Qwen3-0.6B-shape).
  - `Stories110M` (`134.11M`, untied `V=32k`): **`26,768 tok/s`** at the exact same 2,048-token batch (`b=8, m=1`, `lr=3e-4`) as compiled Python `mlx 0.33.0` (`13,021 tok/s`, **`2.06×` apples-to-apples**, matching FP16 step-15 loss to **`0.0013` nats**); **`33,089 tok/s`** (`m=4`) and **`34,443 tok/s`** (`34,457` peak, `m=8` grad-accum amortizing AdamW).
  - `Qwen3-0.6B-shape` (`447.28M`, 28L @ `V=32,000` TinyStories vocab; official HF Qwen3-0.6B is `596M` with `V=151,936`): **`9,392 tok/s`** (`9,410` peak — **`25.20 effective TFLOPS` = `132%` of M6's raw FP16 GPU ceiling**).
- **`10.9×–11.8×` Faster Single-Chip Online Distillation (`ANE Teacher ‖ FP8 GPU Student`) — Teacher Runs 100% FREE:**
  Spatial-batched (`aneBatch=8`) single-`BLOBFILE` fused ANE teachers + GPU FP8 teacher LM-head projection + microbatch-pipelined overlap hide **100% of the ANE Teacher behind the GPU**:
  - `Stories110M` (`134M ANE ‖ 134M GPU`): **`23,461 tok/s`** (`25,034` peak — **`10.90×`** vs sequential and **`1.80×` faster than single-model MLX while running TWO 134M models!**)
  - `WholeChip-50M` (`60M ANE ‖ 60M GPU`): **`54,894 tok/s`** (`57,373` peak — **`11.82×`**)
  - `Qwen3-0.6B` (`447M ANE ‖ 447M GPU = 895M active params inside 16 GB!`): **`7,055 tok/s`** (`7,404` peak — **`1.97×`** single-model FP16, zero swap).
- **LIVE 30-Billion-Parameter Streaming Chat (`Muse Glimmer 1.5 30B` + `DFlash-2`) up to `58–83 tok/s` Under `9.0 GB` RAM:**
  Runs `Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text` (`7.53 GB`) + `DFlash-2` parallel block-diffusion drafter with a macOS 27.2 M6 NAX fix, zero-spill 512-thread `bfloat4` Metal Top-16 V2 (`0.21 ms`), runtime-`L` bilinear selector, `64 MB` Metal allocator cache cap, adaptive block sizing (`B=8..16`), and live SSE token streaming inside `WholeChip.app`:
  - **Write Code (LRU Cache):** **`82.98 tok/s`** (`Q4`, `4.75×`, `avg 7.29 tok/verify`) / **`73.30 tok/s`** (`Q3`, `4.20×`) CLI; **`58.0–92.4 tok/s`** live streaming in `WholeChip.app` (`8.92–8.96 GB` RAM, zero swap).
  - **Pure Zero-Dependency Swift `ne-serve --muse30b`** *(52L architecture & bandwidth benchmark, synthetic weights, parameterized `acc=6..12`)*: Metal 4.1 NAX `uint2b`/`uint4b` + ANE `DFlash-2` (`3.75 ms` draft) reaches **`29.5–56.22 tok/s`** (`3.24×–6.17×` vs Solo, `100% MATCH`).
- **`41.81 TFLOPS` Sustained Whole-Chip Mixed-Precision Aggregate (`2.20×` vs FP16 GPU Solo):**
  Simultaneous **Metal 4.1 NAX FP8 (`36.60 TF`) + Apple Neural Engine FP16 (`15.64 TF`) + CPU AMX/SME FP32 (`2.11 TF`)** executing together at **`41.81 TFLOPS` median (`41.86 TF` peak)** with SIP enabled.
- **Apple M6 ANE Door 1 Native 4-Bit LUT Discovery:**
  Proves Door 1 rejects `constexpr_affine_dequantize` (int8) while natively compiling and executing **`constexpr_lut_to_dense` (4-bit LUT weights)** in `60.3 ms` at `531.0 us` (`4×` ANE weight compression).

---

![Single-Chip ANE Teacher || FP8 GPU Student Online Distillation](docs/assets/distillation-m6.png)

## Why This Matters at Cluster Scale (512 GB Mac Studios → Multi-TB Clusters)

![Scaling WholeChip From 16 GB to Multi-Terabyte Clusters](docs/assets/cluster-scaling.png)

On a base 16 GB Mac mini, WholeChip proves the **silicon multiplier** (`2.65×` FP8 training + `35%` RAM savings + free parallel ANE Teacher + `3–5×` speculative serving). Scaling the exact same architecture to tethered **512 GB Mac Studios (Thunderbolt 5 / RDMA)**:
- **1× 512 GB Mac Studio (~300 W):** Holds a **200B–400B Teacher** distilling into a **14B–32B Student** inside a single desktop chassis.
- **8×–16× Tethered 512 GB Mac Studios (4 TB–8 TB Unified RAM, ~2.5–5 kW over Thunderbolt 5 / RDMA):** Pools multi-terabyte coherent unified memory across desktop-class nodes for frontier online distillation (`400B–1T+` Teachers → `32B–120B` Students), RL post-training, and private multi-agent serving inside a standard office power envelope.

---

## Architecture

- **Pure-Swift Whole-Chip Engine (zero third-party Swift packages):**
  - `Bridge` + minimal `BridgeObjC` (170 lines): Runtime-loaded access to **Door 1** (`_ANEInMemoryModel`) and **Door 2** (`e5rt`), page-aligned zero-copy `IOSurface` ↔ `MTLBuffer` sharing, and single-`BLOBFILE` packing (macOS 27.2 rule).
  - `Reference`: Independent fp32 CPU/Accelerate reference ops and full transformer forward/backward checks.
  - `Engine`: Dynamic-weight ANE transformer blocks (`PersistentANELM`), **Spatial-Batched Single-`BLOBFILE` Fused `FrozenANETeacher`** (`aneBatch=8`), SIMD `vImage` fp16/fp32 conversion, decoupled AdamW/SGD, and Rule-5 NaN/Inf/drift guards.
  - `HybridEngine`: Native runtime-compiled **Metal 4.1 (`0x40001`) Hardware FP8 `E4M3` NAX + Direct-Device NAX FlashAttention-2 + Fused QKV/W13 + BF16 Grads/AdamW Moments** trainer (automatic FP16 fallback on pre-M6 Macs) supporting **5 modes**: `gpu`, `ane`, `hybrid`, `qlora`, and `distill`.
  - `ServingEngine`: Pure-Swift 52-layer `MuseGlimmerModel` (Metal 4.1 NAX `uint2b`/`uint4b`), fused ANE `DFlash2ANEDrafter` (`3.75 ms`), `SpeculativeDecoder` (`1.64×` on 28L 0.6B), and zero-dependency `BPETokenizer`.
  - `WholeChip.app`: Native SwiftUI + Swift Charts macOS application with **Live Streaming 30B Chat** (Instant + Reasoning modes, formatted code blocks, Stop button, live RAM & tok/s), **Metal 4.1 FP8 Training**, **Speculative Serving**, and **41.81 TF Whole-Chip Probe**.

---

## Verified Results — Apple M6 (`Mac18,5`), 16 GB, macOS 27.2.1 (`26B131`)

Full benchmark log & reproduction report: [docs/results/ne9-max-multiplier-apple-m6-26b131.md](docs/results/ne9-max-multiplier-apple-m6-26b131.md) · Zenodo technical report: [docs/ZENODO-REPORT.md](docs/ZENODO-REPORT.md).

### 1. Whole-Chip Concurrent Compute (`ne-probe --whole-chip --trials 3`)

| Configuration | Median Throughput | Multiplier vs FP16 GPU Solo |
| :--- | ---: | ---: |
| CPU Solo (Accelerate AMX/SME fp32) | 2.11 TFLOPS | 0.11× |
| Neural Engine Solo (Door 1 `conv1x1` fp16) | 15.64 TFLOPS | 0.82× |
| Metal GPU Solo (`MPSMatrixMultiplication` fp16) | 19.07 TFLOPS | 1.00× |
| FP16 GPU + ANE + CPU Simultaneous | 28.87 TFLOPS | 1.51× |
| Metal 4.1 NAX FP8 Solo (`E4M3` hardware matrix unit) | 36.60 TFLOPS | 1.92× |
| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **41.81 TFLOPS** (peak **41.86**) | **2.20×** |

### 2. Pure-Swift Training & Online Distillation (`tinystories_data00.bin`, `V=32,000`, ZERO SWAP)

| Model & Mode | Config | Median Speed | Peak Speed | Multiplier / Notes |
| :--- | :--- | ---: | ---: | :--- |
| `Stories110M` (`134.11M`) — `maderix/ANE` baseline | ANE `b=1` | 2,457 tok/s | — | Reference ANE-only baseline |
| `Stories110M` (`134.11M`) — Python `mlx 0.33.0` (`mx.compile` bf16) | GPU `b=8, m=1` | 13,021 tok/s | — | Reference official Python MLX |
| **`Stories110M` — WholeChip FP8 + Direct NAX FlashAttn-2 (same batch!)** | GPU `b=8, m=1` | **26,768 tok/s** | **26,796 tok/s** | **`2.06×` MLX / `10.89×` maderix** · Loss matches FP16 to **`0.0013` nats** |
| **`Stories110M` — WholeChip FP8 + Direct NAX FlashAttn-2 (`m=4` / `m=8`)** | GPU `b=8, m=4 / 8` | **33,089 / 34,443 tok/s** | **34,457 tok/s** | **`2.65×` MLX / `14.02×` maderix** · `56.5 ms` GPU, `20.0 ms` AdamW |
| **`WholeChip-50M` (`60.04M`) — WholeChip FP8 + Direct NAX FlashAttn-2** | GPU `b=8, m=4` | **74,576 tok/s** | **74,681 tok/s** | Loss `10.56 → 7.79` in `1.13 s` |
| **`Qwen3-0.6B` (`447.28M`, 28L) — WholeChip FP8 + Direct NAX FlashAttn-2** | GPU `b=8, m=4` | **9,392 tok/s** | **9,410 tok/s** | **`2.62×` FP16 (`3,579`)** · **`25.20 eff. TF` (`132%` FP16 ceiling!)** |
| **`Stories110M` Hybrid (`GPU FP8 + ANE` Data-Parallel)** | GPU `8×4` + ANE `1` | **21,586 tok/s** | **21,986 tok/s** | Live concurrent FP8 GPU + ANE gradients |
| **`Stories110M` Online Distillation (`134M` ANE ‖ `134M` FP8 GPU)** | `b=8, m=4` (`aneB=8`) | **23,461 tok/s** | **25,034 tok/s** | **`10.90×` vs NE-3** · **`1.80×` faster than single-model MLX!** |
| **`WholeChip-50M` Online Distillation (`60M` ANE ‖ `60M` FP8 GPU)** | `b=8, m=4` (`aneB=8`) | **54,894 tok/s** | **57,373 tok/s** | **`11.82×` vs NE-3** · ANE `126 ms` 100% hidden |
| **`Qwen3-0.6B` Online Distillation (`447M` ANE ‖ `447M` FP8 GPU)** | `b=4, m=4` (`aneB=4`) | **7,055 tok/s** | **7,404 tok/s** | **TWO 28L 447M models (`895M` params!) in 16 GB · `1.97×` FP16 solo!** |

### 3. Live 52-Layer Muse Glimmer 1.5 (30B, `V=202,048`) on 16 GB M6

| Live Task (`reasoning_effort=low` CLI / `none` App) | Active RAM | Solo `M=1` | **DFlash-2 Turbo** | Avg Tok/Verify | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Write Code — LRU Cache (`Q4` / `Q3`, `B=16`)** | **9.21 / 8.89 GB** | 17.46 tok/s | **82.98 / 73.30 tok/s** | **7.29 / 6.22** | **4.75× / 4.20×** (`100% MATCH`) |
| **Live Streaming Chat (`WholeChip.app`, 643 tokens, Swift LRU)** | **8.96 GB (0 swap)** | — | **58.0 tok/s** | **5.31** | Live SSE streaming |
| **Edit / Refactor Python Code (`Q3`, `B=16`)** | **8.89 GB** | 17.62 tok/s | **54.04–55.58 tok/s** | **4.72–5.00** | **3.07×–3.16×** (`256/256` parity) |
| **Pure-Swift `ne-serve --muse30b` *(synthetic weights, `acc=6..12`)* ** | **8.71 GB** | 9.11 tok/s | **29.5–56.22 tok/s** | `K=15` (`3.75 ms` ANE) | **3.24×–6.17×** (`100% MATCH`) |

---

## Quick Start & Reproduction

```bash
git clone https://github.com/RavenscarAI/wholechip.git
cd wholechip

# Build all CLI tools & Mac app in release mode (zero third-party Swift deps!)
swift build -c release

# Run all 30 hardware unit tests
swift test

# 1. Whole-Chip Metal 4.1 FP8 NAX + ANE + CPU TFLOPS (41.81 TF) & ANE LUT4 Probe
.build/release/ne-probe --whole-chip --trials 3
.build/release/ne-probe --muse-bench

# 2. Pure-Swift Metal 4.1 FP8 + Direct-Device NAX FlashAttention-2 Training (34.4k tok/s!)
.build/release/ne-train --preset stories110m --mode gpu --fp8 \
  --data /path/to/tinystories_data00.bin --format uint16 --steps 12 --gpu-batch 8 --gpu-micro 8 --lr 3e-4
.build/release/ne-train --preset qwen06b --mode gpu --fp8 \
  --data /path/to/tinystories_data00.bin --format uint16 --steps 10 --gpu-batch 8 --gpu-micro 4 --lr 3e-4

# 3. Single-Chip Online Distillation (ANE Teacher || FP8 GPU Student — 23.5k tok/s!)
.build/release/ne-train --preset stories110m --mode distill --fp8 \
  --data /path/to/tinystories_data00.bin --format uint16 --steps 10 --gpu-batch 8 --gpu-micro 4 --lr 3e-4

# 4. Pure-Swift 52-Layer Muse Glimmer 1.5 (30B) + ANE DFlash-2 Benchmark (56.22 tok/s)
.build/release/ne-serve --muse30b --ffn-bits 2 --attn-bits 2 --draft-k 15 --tokens 128

# 5. Live Real-Weights 30B Chat (auto-downloads HF weights if not local; requires Python mlx + mlx-lm)
./scripts/muse-chat.sh
./scripts/muse-server.sh --port 8089

# 6. Build & Launch Native macOS App (WholeChip.app)
./scripts/package-app.sh
open "dist/WholeChip.app"
```

*(Environment variables supported by `scripts/muse-chat.sh` and `scripts/muse-server.sh`: `WHOLECHIP_PYTHON`, `WHOLECHIP_MAIN_MODEL`, `WHOLECHIP_DRAFT_MODEL`.)*

---

## Licensing

**WholeChip** is dual-licensed by **Ravenscar AI**:
- **Open-Source:** [GNU AGPL-3.0](LICENSE) — free for open-source projects, academic research, benchmarks, and personal use.
- **Commercial:** [Ravenscar AI Commercial License](COMMERCIAL-LICENSE.md) — required for proprietary/closed-source products, commercial SaaS/APIs, or enterprise multi-Mac cluster deployments.

---

## Credits & Disclaimer

Built by **Barnaby Carter-Scofield & Jo Fletcher**, Founders of **Ravenscar AI**. See [CREDITS.md](CREDITS.md) for full attribution of public research (`maderix/ANE`, `Orion`, `ANEForge`, `Espresso`, `rustane`, and Sushi STQ / DFlash-2 formats). Every line of WholeChip's Swift, Metal, and Python orchestration code was written from scratch.

- WholeChip dynamically resolves undocumented macOS private frameworks (`AppleNeuralEngine.framework` and `Espresso.framework`) at runtime via Objective-C/C runtime lookup with SIP enabled.
- **No Apple source code, headers, binaries, or class dumps are included in this repository.**
- WholeChip is **not affiliated with, endorsed by, or sponsored by Apple Inc.** "Apple", "Apple Silicon", "Metal", and "Neural Engine" are trademarks of Apple Inc.
- Future macOS updates may modify or remove private interfaces without notice.
