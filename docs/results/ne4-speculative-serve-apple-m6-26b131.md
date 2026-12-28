# NE-4 Report: Whole-Chip Speculative Serving (ANE Draft + Metal GPU Verifier)

Generated: 2026-12-28T03:25:46Z
Machine: `Apple M6`, macOS `27.2.1` (`26B131`)
Target (Metal GPU KV-cache): `Target-28L-0.6B`
Draft (ANE Door 1 static weights): `ANE-FusedDraft-1L` (compiled in `181.0 ms`)

| Draft K | Target-Only (tok/s) | ANE+GPU Speculative (tok/s) | Speedup | Acceptance | Avg tok/verify | Exact Greedy Parity |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3 | 138.7 | **321.2** | **2.32x** | 90.2% | 3.56 | **100% MATCH** |
| 5 | 138.7 | **336.0** | **2.42x** | 82.3% | 4.92 | **100% MATCH** |
| 8 | 138.7 | **337.2** | **2.43x** | 83.3% | 7.11 | **100% MATCH** |
