# Whole-Chip Concurrency Benchmark: Apple M6 — macOS 27.2.1 (26B131)

Generated: 2026-12-25T05:22:21Z
Command: `ne-probe --whole-chip --trials 3 --output-dir docs/results`
Machine: `Apple M6`, `17179869184` bytes (16 GiB), macOS `27.2.1` (`26B131`), GPU `Apple M6`, `System Integrity Protection status: enabled.`

## Median of 3 runs (2.5 s sustained per phase)

| Configuration | Median TFLOPS | Multiplier vs FP16 GPU Solo |
| --- | ---: | ---: |
| CPU Solo (Accelerate AMX/SME fp32 1024^3) | 2.10 | 0.12x |
| ANE Solo (Door 1 fp16 4x conv 2048x2048x256) | 17.85 | 0.99x |
| GPU Solo (Metal MPS fp16 4x 2048^3) | 18.07 | 1.00x |
| GPU Solo (Metal 4.1 NAX matmul2d fp16 4x 4096^3 control) | 15.92 | 0.88x |
| **FP16 GPU + ANE Simultaneous** | **26.12** | **1.45x** |
| **FP16 GPU + ANE + CPU Simultaneous** | **27.95** | **1.55x** |
| Metal 4.1 NAX FP8 Solo (E4M3 64x128 4x 4096^3) | 32.75 | 1.81x |
| **Metal 4.1 NAX FP8 + ANE Simultaneous** | **33.95** | **1.88x** |
| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **35.59** | **1.97x** |

## Per-trial breakdown

| Trial | MPS FP16 | NAX FP16 4096^3 | ANE | CPU | FP16 G+A+C | NAX FP8 4096^3 | NAX FP8+ANE+CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.07 | 15.82 | 17.97 | 2.10 | **27.95** | 33.29 | **35.69** |
| 2 | 18.39 | 15.92 | 17.85 | 2.10 | **28.26** | 32.75 | **33.38** |
| 3 | 17.49 | 16.08 | 16.42 | 2.04 | **27.35** | 32.49 | **35.59** |
