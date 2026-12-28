# Whole-Chip Concurrency Benchmark: Apple M6 — macOS 27.2.1 (26B131)

Generated: 2026-12-28T05:02:39Z
Command: `ne-probe --whole-chip --trials 3 --output-dir docs/results`
Machine: `Apple M6`, `17179869184` bytes (16 GiB), macOS `27.2.1` (`26B131`), GPU `Apple M6`, `System Integrity Protection status: enabled.`

## Median of 3 runs (2.5 s sustained per phase)

| Configuration | Median TFLOPS | Multiplier vs FP16 GPU Solo |
| --- | ---: | ---: |
| CPU Solo (Accelerate AMX/SME fp32 1024^3) | 2.11 | 0.11x |
| ANE Solo (Door 1 fp16 4x conv 2048x2048x256) | 15.56 | 0.82x |
| GPU Solo (Metal MPS fp16 4x 2048^3) | 18.96 | 1.00x |
| GPU Solo (Metal 4.1 NAX matmul2d fp16 4x 4096^3 control) | 17.46 | 0.92x |
| **FP16 GPU + ANE Simultaneous** | **24.89** | **1.31x** |
| **FP16 GPU + ANE + CPU Simultaneous** | **30.84** | **1.63x** |
| Metal 4.1 NAX FP8 Solo (E4M3 64x128 4x 4096^3) | 35.45 | 1.87x |
| **Metal 4.1 NAX FP8 + ANE Simultaneous** | **39.19** | **2.07x** |
| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **42.03** | **2.22x** |

## Per-trial breakdown

| Trial | MPS FP16 | NAX FP16 4096^3 | ANE | CPU | FP16 G+A+C | NAX FP8 4096^3 | NAX FP8+ANE+CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.70 | 17.58 | 15.56 | 2.11 | **30.68** | 35.43 | **42.07** |
| 2 | 18.96 | 17.46 | 15.44 | 2.10 | **30.86** | 35.45 | **42.03** |
| 3 | 18.97 | 17.40 | 15.60 | 2.11 | **30.84** | 35.49 | **41.88** |
