# Whole-Chip Concurrency Benchmark: Apple M6 — macOS 27.2.1 (26B131)

Generated: 2026-12-30T02:06:37Z
Command: `ne-probe --whole-chip --trials 3 --output-dir docs/results`
Machine: `Apple M6`, `17179869184` bytes (16 GiB), macOS `27.2.1` (`26B131`), GPU `Apple M6`, ANE `h18g` (`2`× ANE, `32` cores), CPU `ARMv9 SME2.1 Multi-Cluster FP16 1024^3`, `System Integrity Protection status: enabled.`
Verification: `ANE(cos=0.999921,rms=0.249), SME_FP16(cos=0.999999), SME_FP8(cos=1.000000), GPU_FP8(cos=1.000000)`

## Median of 3 runs (2.5 s sustained per phase)

| Configuration | Median TFLOPS | Multiplier vs FP16 GPU Solo |
| --- | ---: | ---: |
| CPU Solo (ARMv9 SME2.1 Multi-Cluster FP16 1024^3) | 4.49 | 0.24x |
| CPU Solo (ARMv9 SME2.1 Multi-Cluster FP8->FP16 1024^3) | 8.75 | 0.47x |
| ANE Solo (Door 1 Direct Dense FP16 2x-stream 32x conv 512x512x4096) | 28.89 | 1.54x |
| GPU Solo (Metal MPS fp16 4x 2048^3) | 18.78 | 1.00x |
| GPU Solo (Metal 4.1 NAX matmul2d fp16 2048^3 swizzle4) | 18.75 | 1.00x |
| **FP16 GPU + ANE Simultaneous** | **45.22** | **2.41x** |
| **FP16 GPU + ANE + CPU Simultaneous** | **43.70** | **2.33x** |
| Metal 4.1 NAX FP8 Solo (E4M3 128x128 sg8 swizzle4 4096^3) | 35.11 | 1.87x |
| Metal 4.1 NAX FP8 Solo (E4M3 64x128 sg4 swizzle4 2048^3 pipelined) | 35.58 | 1.89x |
| **Metal 4.1 NAX FP8 + ANE Simultaneous** | **60.49** | **3.22x** |
| **Metal 4.1 NAX FP8 + ANE + CPU Whole-Chip Simultaneous** | **64.63** | **3.44x** |

## Per-trial breakdown

| Trial | MPS FP16 | NAX FP16 | ANE | CPU | FP16 G+A+C | NAX FP8 4096 | NAX FP8 2048 | FP8+ANE+CPU (G + A + C) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.78 | 18.89 | 33.34 | 4.58 | **43.70** | 34.59 | 34.79 | **65.81** (32.89 + 25.85 + 7.08) |
| 2 | 18.83 | 18.52 | 28.89 | 4.49 | **46.98** | 35.51 | 35.58 | **64.63** (33.61 + 25.08 + 5.94) |
| 3 | 18.48 | 18.75 | 25.60 | 4.39 | **43.57** | 35.11 | 35.84 | **60.65** (33.10 + 21.15 + 6.40) |
