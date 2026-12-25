# Whole-Chip Concurrency Benchmark: Apple M6 — macOS 27.2.1 (26B131)

Generated: 2026-12-24T12:25:11Z
Command: `ne-probe --whole-chip --trials 3 --output-dir docs/results`
Machine: `Apple M6`, `17179869184` bytes (16 GiB), macOS `27.2.1` (`26B131`), GPU `Apple M6`, `System Integrity Protection status: enabled.`

## Median of 3 runs (2.5 s sustained per phase)

| Configuration | Median TFLOPS | Multiplier vs FP16 GPU Solo |
| --- | ---: | ---: |
| CPU Solo (Accelerate AMX/SME fp32 1024^3) | 2.11 | 0.11x |
| ANE Solo (Door 1 fp16 4x conv 2048x2048x256) | 15.64 | 0.82x |
| GPU Solo (Metal MPS fp16 4x 2048^3) | 19.07 | 1.00x |
| **FP16 GPU + ANE Simultaneous** | **26.67** | **1.40x** |
| **FP16 GPU + ANE + CPU Simultaneous** | **28.87** | **1.51x** |
| Metal 4.1 NAX FP8 Solo (E4M3 64x128 hardware matrix unit) | 36.60 | 1.92x |
| **Metal 4.1 NAX FP8 + ANE Simultaneous** | **40.93** | **2.15x** |
| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **41.81** | **2.19x** |

## Per-trial breakdown

| Trial | GPU FP16 | ANE | CPU | FP16 G+A+C | NAX FP8 Solo | NAX FP8+ANE+CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.99 | 15.69 | 2.11 | **28.79** | 36.58 | **41.81** |
| 2 | 19.07 | 15.64 | 2.12 | **28.98** | 36.62 | **41.86** |
| 3 | 19.07 | 15.53 | 2.11 | **28.87** | 36.60 | **41.75** |
