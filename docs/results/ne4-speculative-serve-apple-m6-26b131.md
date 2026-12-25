# NE-4 Report: Whole-Chip Speculative Serving (ANE Draft + Metal GPU Verifier)

Generated: 2026-12-24T09:43:53Z
Machine: `Apple M6`, macOS `27.2.1` (`26B131`)
Target (Metal GPU KV-cache): `Target-28L-0.6B`
Draft (ANE Door 1 static weights): `ANE-FusedDraft-1L` (compiled in `133.1 ms`)

| Draft K | Target-Only (tok/s) | ANE+GPU Speculative (tok/s) | Speedup | Acceptance | Avg tok/verify | Exact Greedy Parity |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3 | 45.2 | **59.3** | **1.31x** | 35.6% | 2.00 | **100% MATCH** |
| 5 | 45.2 | **74.3** | **1.64x** | 41.0% | 3.05 | **100% MATCH** |
| 8 | 45.2 | **61.3** | **1.35x** | 27.5% | 3.20 | **100% MATCH** |
