# Probe Report: Apple M1 — macOS 27.3 (26C62)

Generated: 2026-12-27T07:31:57Z

## Machine

| Field | Value |
| --- | --- |
| Chip | `Apple M1` |
| Memory | `8589934592` bytes (8 GiB) |
| macOS | `27.3` (`26C62`) |
| SIP | `System Integrity Protection status: enabled.` |
| Target | `arm64-apple-macosx` |

## Weight updates on this Mac

- **Weights packed into input buffer (no recompile):** `failed` — Failed to run packed dynamic weights check
- **Weight file rewrite + unload/reload (no recompile):** `failed` — Failed during rewrite/reload probe

## Checks

| Check | Status | Summary | Tolerance | Max err | Cosine |
| --- | --- | --- | --- | --- | --- |
| `classes_and_methods_present` | **passed** | All 4 private classes and 9 required selectors resolved | — | — | — |
| `compile_load_eval_unload` | **failed** | Lifecycle failed | max_abs <= 0.02, cosine >= 0.9999 | — | — |
| `buffer_types_fp32_fp16` | **failed** | fp32=fail, fp16=ok | finite output, cosine >= 0.9999 | 4.883e-04 | 1.000000 |
| `op_add` | **failed** | Failed to run add | — | — | — |
| `op_multiply` | **failed** | Failed to run mul | — | — | — |
| `op_softmax` | **failed** | Failed to run softmax | — | — | — |
| `op_matmul` | **failed** | Failed to run matmul | — | — | — |
| `op_conv1x1` | **failed** | Failed to run conv1x1 | — | — | — |
| `multiple_inputs` | **failed** | equal=fail(Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED); unequal=fail(Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED) | — | — | — |
| `three_outputs` | **failed** | Failed to run 3-output program | — | — | — |
| `dynamic_weights_in_input` | **failed** | Failed to run packed dynamic weights check | — | — | — |
| `weight_file_rewrite_reload` | **failed** | Failed during rewrite/reload probe | — | — | — |
| `compile_loop_200` | **skipped** | Skipped via --skip-compile-loop | — | — | — |
| `fused_attention_causal_mask` | **failed** | Fused SDPA with mask failed to compile or run | — | — | — |
| `slice_offset_last_axis` | **failed** | Slice-offset matmul failed | — | — | — |
| `two_weight_files` | **failed** | Rejected on this macOS | — | — | — |
| `near_empty_eval_latency` | **passed** | Median 0.1516 ms (151.6 µs), p95 0.1720 ms over 100 evals | — | — | — |
| `door2_e5rt_spike` | **passed** | e5rt ANE (0x4) ran: compile 52.0 ms, median eval 0.1643 ms (164.3 µs) | max_abs <= 0.02, cosine >= 0.9999 | 4.883e-04 | 1.000000 |

## Failures and mismatches

### `compile_load_eval_unload` — Compile, load, evaluate, unload
- Status: `failed`
- Summary: Lifecycle failed
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `buffer_types_fp32_fp16` — fp32 and fp16 buffers, in and out
- Status: `failed`
- Summary: fp32=fail, fp16=ok
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`
- fp16_median_ms: `0.1541`
- fp32_error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `op_add` — Arithmetic: add
- Status: `failed`
- Summary: Failed to run add
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `op_multiply` — Arithmetic: multiply
- Status: `failed`
- Summary: Failed to run mul
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `op_softmax` — Arithmetic: softmax
- Status: `failed`
- Summary: Failed to run softmax
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `op_matmul` — Arithmetic: matmul
- Status: `failed`
- Summary: Failed to run matmul
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `op_conv1x1` — Arithmetic: 1x1 conv
- Status: `failed`
- Summary: Failed to run conv1x1
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `multiple_inputs` — Two inputs: equal size, then unequal size
- Status: `failed`
- Summary: equal=fail(Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED); unequal=fail(Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED)
- equal_size: `fail(Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED)`
- unequal_size: `fail(Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED)`

### `three_outputs` — Three outputs ordering
- Status: `failed`
- Summary: Failed to run 3-output program
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `dynamic_weights_in_input` — Weights packed in input, changed between evals
- Status: `failed`
- Summary: Failed to run packed dynamic weights check
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `weight_file_rewrite_reload` — Weight file rewrite + unload/reload
- Status: `failed`
- Summary: Failed during rewrite/reload probe
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `fused_attention_causal_mask` — Fused SDPA with causal mask
- Status: `failed`
- Summary: Fused SDPA with mask failed to compile or run
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `slice_offset_last_axis` — Two slices at different last-axis offsets feeding matmuls
- Status: `failed`
- Summary: Slice-offset matmul failed
- Error: `Compile failed: com.apple.appleneuralengine.compiler (code=1): _ANECompiler : ANECCompile() FAILED`

### `two_weight_files` — Program with two BLOBFILE weight files
- Status: `failed`
- Summary: Rejected on this macOS
- Error: `Compile failed: com.apple.appleneuralengine (code=10): verifyBundleAtPath: invalid model`

