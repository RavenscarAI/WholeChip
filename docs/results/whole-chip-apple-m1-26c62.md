# Whole-Chip Concurrency Benchmark: Apple M1 — macOS 27.3 (26C62)

Generated: 2026-12-27T07:33:08Z
Command: `ne-probe --whole-chip --trials 3 --output-dir docs/results`
Machine: `Apple M1`, `8589934592` bytes (8 GiB), macOS `27.3` (`26C62`), GPU `Apple M1`, `System Integrity Protection status: enabled.`

## Median of 3 runs (2.5 s sustained per phase)

| Configuration | Median TFLOPS | Multiplier vs FP16 GPU Solo |
| --- | ---: | ---: |
| CPU Solo (Accelerate AMX/SME fp32 1024^3) | 0.90 | 0.47x |
| ANE Solo (Door 1 fp16 4x conv 2048x2048x256) | 9.24 | 4.85x |
| GPU Solo (Metal MPS fp16 4x 2048^3) | 1.91 | 1.00x |
| GPU Solo (Metal 4.1 NAX matmul2d fp16 4x 4096^3 control) | 1.99 | 1.04x |
| **FP16 GPU + ANE Simultaneous** | **10.08** | **5.29x** |
| **FP16 GPU + ANE + CPU Simultaneous** | **10.43** | **5.47x** |
| Metal 4.1 NAX FP8 Solo (E4M3 64x128 4x 4096^3) | 1.62 | 0.85x |
| **Metal 4.1 NAX FP8 + ANE Simultaneous** | **9.54** | **5.00x** |
| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **10.84** | **5.68x** |

## Per-trial breakdown

| Trial | MPS FP16 | NAX FP16 4096^3 | ANE | CPU | FP16 G+A+C | NAX FP8 4096^3 | NAX FP8+ANE+CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.89 | 1.94 | 9.13 | 0.90 | **10.05** | 1.62 | **11.09** |
| 2 | 1.92 | 2.00 | 9.32 | 0.90 | **10.43** | 1.62 | **10.82** |
| 3 | 1.91 | 1.99 | 9.24 | 0.87 | **10.45** | 1.61 | **10.84** |
