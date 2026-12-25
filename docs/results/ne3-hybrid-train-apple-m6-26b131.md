# NE-3 Report: Whole-Chip Hybrid Trainer (`ne-train`)

Recorded: 2026-12-24 (NZDT, UTC+13)
Machine: Mac mini, Apple M6 (`Mac18,5`), 16 GB, macOS 27.2.1 (`26B131`), Swift 6.4.4, SIP enabled.

## Architecture decision recorded

`mlx-swift 0.33.1` failed `CompileMetalFile` on this Mac because Xcode's offline `MetalToolchain` component is not installed (`xcodebuild -downloadComponent MetalToolchain`). Rather than blocking on an Xcode toolchain download, we built `MetalGPUTransformer` directly on Apple's built-in `Metal.framework` runtime shader compiler (`MTLDevice.makeLibrary(source:)`) + `MPSMatrixMultiplication` fp16 — zero third-party dependencies, 5-second release builds, direct unified-memory sharing with our ANE `Bridge`, and verified `>= 0.999` cosine similarity against `TransformerBlockRef`. Python `mlx 0.33.0` is used for head-to-head GPU baselines and safetensors verification.

## 1. TinyByte2L (`docs/PLAN.md`, 1.44M params, 2L, D=256, H=4, hidden=512, S=128, V=256)

| Mode | Command highlights | Loss | Median ms/step | Median tok/s | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `gpu` | `--mode gpu --gpu-batch 4 --steps 30` | `5.5986 -> 3.0701` | `8.07` | `64,832` | Native Metal MPS + MSL |
| `ane` | `--mode ane --ane-micro 1 --steps 30` | `5.6830 -> 3.4975` | `13.02` | `9,837` | Persistent fp16 weight surfaces, `drift=1.00000` |
| `hybrid` | `--mode hybrid --gpu-batch 4 --ane-micro 2 --steps 30` | `5.5742 -> 3.0597` | `24.70` | `31,119` | GPU (`11.7 ms`) + ANE (`22.9 ms`) simultaneous, `drift=1.00000` |
| `hybrid --resume` | `--resume --steps 10` | `2.9941 -> 2.9210` (best `2.7528`) | `24.51` | `32,022` | Seamless checkpoint continuation |
| `qlora` | `--mode qlora --lora-rank 8 --steps 40` | `5.6945 -> 4.1056` | `11.57` | `11,071` | **Held-out val loss `5.5939 -> 4.0071`**; exported `.safetensors` verified in Python `mlx 0.33.0` (28 adapter tensors, 21 merged tensors) |
| `distill` | `--mode distill --steps 20` | `3.0321 -> 2.0207` | `13.93` | `9,241` | Frozen ANE teacher (`6.8 ms`) + Metal GPU student (`5.9 ms`) |

## 2. Stories110M (`tinystories_data00.bin`, 12L, D=768, H=12, hidden=2048, S=256, V=32,000, 134.11M untied params)

| Mode | Configuration | Loss | Median ms/step | Median tok/s | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `gpu` | `--mode gpu --gpu-batch 8 --steps 10` | `10.5085 -> 7.9393` | `616.54` | `3,349` | Pre-NE-6 baseline (`487 ms` GPU + `125 ms` CPU AdamW/sync) |
| `ane` | `--mode ane --ane-micro 1 --steps 5` | `10.2025 -> 9.1149` | `516.56` | `496` | Pre-NE-6 unfused kernels (`381 ms` ANE), `drift=1.00000` |
| `hybrid` | `--mode hybrid --gpu-batch 8 --gpu-micro 2 --ane-micro 1 --steps 10` | `10.5435 -> 7.5095` | `1462.34` | `3,026` | Simultaneous GPU (`1162 ms`) + ANE (`632 ms`), `drift=1.00000`, steepest loss drop |
| Reference: Python `mlx 0.33.0` | `bf16 + mx.compile`, `batch=8` | `5.53` (finite) | `157.29` | `13,021` | Target for NE-6 GPU + Hybrid speed tuning |
| Reference: `maderix/ANE` (NE-0) | Dynamic packed, `batch=1`, vocab-compacted | `9.11 -> 7.42` | `104.20` | `2,457` | Target for NE-6 pure-ANE speed tuning |

## Identified NE-6 optimization levers (measured)

1. GPU `ce_loss_grad_f16` loops serially over `V=32,000` per thread — threadgroup SIMDgroup parallel reduction + vocab compaction will cut GPU time dramatically.
2. Moving AdamW + weight sync onto Metal GPU eliminates `~125 ms/step` of CPU overhead on Stories110M.
3. Fusing ANE QKV and FFN kernels + keeping fp16 activations resident between ANE kernels eliminates `fp16 <-> fp32` host conversions and targets beating `maderix/ANE`'s `104.2 ms/step`.
