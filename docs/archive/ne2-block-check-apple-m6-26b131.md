# NE-2 Report: One Transformer Block + 2-Block Smoke Test

Generated: 2026-12-24T09:17:08Z
Machine: `Apple M6`, `17179869184` bytes (16 GiB), macOS `27.2.1` (`26B131`), `System Integrity Protection status: enabled.`
Command: `ne-block-check --output-dir docs/results`

## 1. Stories110M Block Gradient Check (ANE vs Independent fp32 CPU Reference)

- Shape: `dim=768, heads=12, hd=64, hidden=2048, seq=256`
- One-time compile (8 shared kernels): `295.2 ms`
- Single-block timing: forward `22.16 ms`, backward `22.77 ms`
- Loss scale during ANE backward: `256.0`
- Pass threshold: cosine similarity >= `0.999`
- Zero-copy `IOSurface` <-> `MTLBuffer` verified: `true`

### Execution placement

| Component | Runs on |
| --- | --- |
| Q/K/V projections (fwd) | ANE (Door 1 dynamic fp16 matmul) |
| Multi-head causal attention (fwd) | ANE (Door 1 explicit causal mask + softmax + matmul) |
| Output projection (fwd) | ANE (Door 1 dynamic fp16 matmul) |
| FFN W1/W3/W2 (fwd) | ANE (Door 1 dynamic fp16 matmul) |
| RMSNorm & SwiGLU | CPU fp32 (Accelerate / scalar exact) |
| Input-grad projections (bwd) | ANE (Door 1 dynamic fp16 transposed matmul) |
| Multi-head attention (bwd) | ANE (Door 1 attention backward kernel) |
| Weight gradients dW (bwd) | CPU Accelerate AMX/SME (async cblas_sgemm overlapped with ANE) |

### Tensor comparison (all outputs & gradients)

| Tensor | Elements | Cosine similarity | Max abs error | Mean abs error | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `fwd.y` | 196608 | 1.000000 | 1.5729e-03 | 2.4293e-04 | **PASS** |
| `bwd.dx` | 196608 | 1.000000 | 1.1232e-03 | 1.1466e-04 | **PASS** |
| `bwd.dGammaA` | 768 | 1.000000 | 1.0697e-03 | 2.2831e-04 | **PASS** |
| `bwd.dWq` | 589824 | 0.999999 | 9.6192e-04 | 1.3063e-04 | **PASS** |
| `bwd.dWk` | 589824 | 0.999999 | 8.8814e-04 | 1.3168e-04 | **PASS** |
| `bwd.dWv` | 589824 | 1.000000 | 3.6020e-03 | 3.2282e-04 | **PASS** |
| `bwd.dWo` | 589824 | 1.000000 | 3.3262e-03 | 3.8825e-04 | **PASS** |
| `bwd.dGammaF` | 768 | 0.999999 | 2.1723e-03 | 5.5894e-04 | **PASS** |
| `bwd.dW1` | 1572864 | 1.000000 | 3.1965e-03 | 4.0374e-04 | **PASS** |
| `bwd.dW3` | 1572864 | 1.000000 | 3.1362e-03 | 3.8248e-04 | **PASS** |
| `bwd.dW2` | 1572864 | 1.000000 | 4.3532e-03 | 6.4816e-04 | **PASS** |

## 2. Two-Block Byte-Level Smoke Test (200 steps)

- Input text: `docs/PLAN.md`
- Shape: `2` layers, `dim=256`, `heads=4`, `hidden=512`, `seq=128`, vocab `256`
- Loss scale: `256.0`
- Loss: `5.7607` -> `3.0506` (min `2.4596`), NaN/Inf: `NO`
- Speed: `14.47 ms/step` (`2894.1 ms` total for 200 steps)
