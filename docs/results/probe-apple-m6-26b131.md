# Probe Report: Apple M6 — macOS 27.2.1 (26B131)

Generated: 2026-12-24T03:01:51Z

## Machine

| Field | Value |
| --- | --- |
| Chip | `Apple M6` |
| Memory | `17179869184` bytes (16 GiB) |
| macOS | `27.2.1` (`26B131`) |
| SIP | `System Integrity Protection status: enabled.` |
| Target | `arm64-apple-macosx` |

## Weight updates on this Mac

- **Weights packed into input buffer (no recompile):** `passed` — Output followed new weights with NO recompile (eval2 vs W2 cos=1.000000, vs W1 cos=-0.0114)
- **Weight file rewrite + unload/reload (no recompile):** `wrong_numbers` — STALE WEIGHTS: output matched old W1 (cos=1.000000), NOT W2 (cos=-0.0075)

## Checks

| Check | Status | Summary | Tolerance | Max err | Cosine |
| --- | --- | --- | --- | --- | --- |
| `classes_and_methods_present` | **passed** | All 4 private classes and 9 required selectors resolved | — | — | — |
| `compile_load_eval_unload` | **passed** | Smallest add(x, x) program ran and matched CPU reference | max_abs <= 0.02, cosine >= 0.9999 | 4.883e-04 | 1.000000 |
| `buffer_types_fp32_fp16` | **passed** | Both fp32 (0.388 ms) and fp16 (0.316 ms) work; fp16 speedup 1.23x | finite output, cosine >= 0.9999 | 4.883e-04 | 1.000000 |
| `op_add` | **passed** | Matches Accelerate fp32 add | max_abs <= 0.01, cosine >= 0.9999 | 9.297e-04 | 1.000000 |
| `op_multiply` | **passed** | Matches Accelerate fp32 mul | max_abs <= 0.01, cosine >= 0.9999 | 6.438e-04 | 1.000000 |
| `op_softmax` | **passed** | Matches Accelerate fp32 softmax | max_abs <= 5e-3, cosine >= 0.9999 | 2.289e-05 | 1.000000 |
| `op_matmul` | **passed** | 128x128 matmul matches vDSP fp32 | max_abs <= 2e-2, cosine >= 0.9999 | 3.678e-04 | 1.000000 |
| `op_conv1x1` | **passed** | 256x256x64 conv1x1 matches vDSP fp32 | max_abs <= 2e-2, cosine >= 0.9999 | 4.685e-04 | 1.000000 |
| `multiple_inputs` | **passed** | equal=ok; unequal=ok | — | — | — |
| `three_outputs` | **passed** | Returned [a_plus1, b_plus2, c_plus3] — alphabetical (not declaration order c_plus3, a_plus1, b_plus2) | — | — | — |
| `dynamic_weights_in_input` | **passed** | Output followed new weights with NO recompile (eval2 vs W2 cos=1.000000, vs W1 cos=-0.0114) | cosine >= 0.9999 for both W1 and W2 | 2.972e-04 | 1.000000 |
| `weight_file_rewrite_reload` | **wrong_numbers** | STALE WEIGHTS: output matched old W1 (cos=1.000000), NOT W2 (cos=-0.0075) | eval2 cosine vs W2 >= 0.9999 | 1.274e+00 | -0.007548 |
| `compile_loop_200` | **skipped** | Skipped via --skip-compile-loop | — | — | — |
| `fused_attention_causal_mask` | **passed** | Causal mask HONOURED (causal cos=1.000000, unmasked cos=0.4617) | causal cosine >= 0.999 | 2.927e-04 | 1.000000 |
| `slice_offset_last_axis` | **passed** | Matches reference (offsets 48, 16; width 32) | max_abs <= 2e-2, cosine >= 0.9999 | 3.213e-04 | 1.000000 |
| `two_weight_files` | **failed** | Rejected on this macOS | — | — | — |
| `near_empty_eval_latency` | **passed** | Median 0.3315 ms (331.5 µs), p95 0.5575 ms over 100 evals | — | — | — |
| `door2_e5rt_spike` | **passed** | e5rt ANE (0x4) ran: compile 17.2 ms, median eval 0.2522 ms (252.2 µs) | max_abs <= 0.02, cosine >= 0.9999 | 4.883e-04 | 1.000000 |

## Failures and mismatches

### `weight_file_rewrite_reload` — Weight file rewrite + unload/reload
- Status: `wrong_numbers`
- Summary: STALE WEIGHTS: output matched old W1 (cos=1.000000), NOT W2 (cos=-0.0075)
- eval1_vs_w1_cos: `1.000000`
- eval2_vs_w1_cos: `1.000000`
- eval2_vs_w2_cos: `-0.007548`

### `two_weight_files` — Program with two BLOBFILE weight files
- Status: `failed`
- Summary: Rejected on this macOS
- Error: `Compile failed: com.apple.appleneuralengine (code=10): verifyBundleAtPath: invalid model`

