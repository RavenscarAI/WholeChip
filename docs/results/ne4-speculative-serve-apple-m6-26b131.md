# NE-4 Report: Whole-Chip Speculative Serving (ANE Draft + Metal GPU Verifier)

Generated: 2026-12-28T05:05:03Z
Machine: `Apple M6`, macOS `27.2.1` (`26B131`)
Target (Metal GPU KV-cache): `Target-28L-0.6B`
Draft (ANE Door 1 static weights): `ANE-FusedDraft-1L` (compiled in `247.4 ms`)

| Draft K | Target-Only (tok/s) | ANE+GPU Speculative (tok/s) | Speedup | Acceptance | Avg tok/verify | Exact Greedy Parity |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3 | 153.1 | **334.9** | **2.19x** | 90.2% | 3.56 | **100% MATCH** |
| 5 | 153.1 | **355.5** | **2.32x** | 82.3% | 4.92 | **100% MATCH** |
| 8 | 153.1 | **376.6** | **2.46x** | 83.3% | 7.11 | **100% MATCH** |
