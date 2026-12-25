# M6 Baseline Report (NE-0)

Recorded: 2026-12-24 (NZDT, UTC+13)

## Machine record

| Field | Value |
| --- | --- |
| Hardware | Mac mini, Apple M6 (`Mac18,5`), 16 GB unified memory |
| `sw_vers` | macOS 27.2.1 (Build `26B131`) |
| `sysctl -n machdep.cpu.brand_string` | `Apple M6` |
| `sysctl -n hw.memsize` | `17179869184` (16 GiB) |
| `swift --version` | `Apple Swift version 6.4.4 (swiftlang-6.4.4.3.6 clang-2100.5.3.3)`, `Target: arm64-apple-macosx27.2.0` |
| `csrutil status` | `System Integrity Protection status: enabled.` |

See also [machine-M6.md](machine-M6.md).

## Reference commits tested

| Reference | Commit |
| --- | --- |
| `maderix/ANE` | `d91c9845c0784dec7753048954fc6d0e8411fe29` |
| `sbryngelson/ANEForge` | `32ef5213e1b59683d62c09ef8e7a3a79afa14463` |
| `christopherkarani/Espresso` | `05ea6a3da91be642abd3d4741c0341a941ce1064` |
| `mechramc/Orion` (cloned for docs) | `4dcc1c2a626c9ee1f35576bd0b290d489db17d08` |

## Baseline to beat (Stories110M shape)

**104.2 ms/step average** (train time over 200 steps; steady-state step prints **106.8–112.3 ms/step**), measured by `maderix/ANE` dynamic trainer on Apple M6 (`Mac18,5`), 16 GB, macOS 27.2.1 (`26B131`).

Shape: 12 layers, width 768, 12/12 heads (MHA, head dim 64), hidden 2048, sequence 256, vocab 32,000 (compacted to 9,205 active tokens), 109.5M params.

Note: This is a single 200-step reference baseline run (NE-0). Gate 4 comparisons in NE-6 must re-run medians of >= 3 runs on the same Mac on the same day per rule 7.

## Results summary

| Reference | Check / command | Status | Result / exact failure |
| --- | --- | --- | --- |
| `maderix/ANE` (Door 1) | `make MODEL=stories110m && ./train --scratch --steps 200 --lr 1e-4` | **PASS** | Compiled 10 shared kernels in **788 ms** (one-time). 200 steps: **20,842 ms train time (104.2 ms/step avg)**, **28.1 s wall time**. Loss `9.1105` → `7.4160` (step 180) / `7.5435` (step 190), no NaN. Data: `tinystories_data00.bin` (20,658,981 tokens, 41.3 MB). |
| `ANEForge` (Door 2, `e5rt`) | `sh aneforge/_lib/build.sh` | **PASS** | Built `libane_e5rt_dispatch.dylib` cleanly. |
| `ANEForge` | `.venv/bin/python bench/canary.py` | **PASS** | **GATE GREEN (90/90 green)** in 9.0s corpus; `slice_offset` 6.4s (`not OK: raw 9, default 0, routed 0`); `program_limits` 17.7s (`ports 255, slots 127 alone / 27 beside 100`); `numeric_cliffs` 0.5s (`matmul cliff 32758.8, slice cliff None, reduce exact <= 2048`). |
| `ANEForge` | `.venv/bin/python bench/program_limits_probe.py` | **PASS** | Ports per program: **255 compile, 256 do not** (both 1-in+N-out and mixed). Loaded programs: **127 alone**, **27 with another process holding 100**. |
| `ANEForge` | `.venv/bin/python bench/slice_offset_probe.py` | **PASS (fault reproduced)** | **macOS 27.2 slice-offset fault reproduces on M6.** `raw`: 9/15 fail (`touch`/`swap` fail to compile for `(1,0),(3,1),(2,6)`; `swap+elim` silently returns wrong numbers: max abs error `2.73`, `3.67`, `3.76`). `default`: 15/15 OK. `routed`: 15/15 OK. |
| `ANEForge` | `.venv/bin/python examples/train_charlm.py` | **PASS** | 4 causal LLaMA-style layers, D=64, vocab=18, 40 parameter tensors; fwd + bwd + optimizer on ANE. Loss `2.9098` → `0.0023` (150 steps), **100.0% accuracy**, output `'the apple neural engine trains a language model '`. Warning: ANEForge treats `'Apple M6'` as unknown and falls back to conservative H13 floor. |
| `ANEForge` | `.venv/bin/pytest tests/test_autograd.py tests/test_slice_routing.py tests/test_numerical.py tests/test_runtime_limits.py -q` | **81 passed, 1 failed** (67.27 s) | Failed: `tests/test_autograd.py::test_unrolled_trainer_resident_trains_and_state_stays_resident` — accuracy **`0.103`** vs `> 0.85` (all predictions `0`). Note: full `pytest -m requires_ane` collected 609 tests (+ 3 collection errors in `test_onnx*.py` without the optional `onnx` extra); only the 4 core suites above were run in NE-0. |
| `Espresso` (Door 1) | `./espresso doctor` | **ABORTED (Rule 10)** | Unexpectedly began auto-bootstrapping GPT-2 demo artifacts and installing `numpy`, `torch`, and `transformers` into `~/Library/Application Support/Espresso/tools/python/gpt2-tools-3_9`. Killed immediately and partial folder removed. |
| `Espresso` | `./.build/debug/espresso-train` (default args) | **FAIL** | Exit 1: `[pretrained load failed, random init: fileNotFound("../../assets/models/stories110M.bin")]` followed by `espresso-train error: fileNotFound("tinystories_data00.bin")`. |
| `Espresso` | `./.build/debug/espresso-train --data .../tinystories_data00.bin --steps 20` | **FAIL (infinite loop)** | Repeats forever at step 0: `ANE compile failed: Error Domain=com.apple.appleneuralengine Code=10 "verifyBundleAtPath: invalid model" UserInfo={NSLocalizedDescription=verifyBundleAtPath: invalid model}`, retries 5/5, triggers `[exec() restart step 0, 100 compiles, loss=999.0000]`, resumes at step 0, repeats. |

## Detailed `maderix/ANE` step timing breakdown (M6)

Representative steady-state step (`step 50`, `106.8 ms/step`, `loss=8.3403`):

| Phase | ms | Share of step |
| --- | ---: | ---: |
| `ane_fwd` | 23.6 | 22.1% |
| `ane_bwd` | 36.6 | 34.3% |
| `cls` (CPU) | 11.3 | 10.6% |
| `io_bwd` | 8.8 | 8.2% |
| `silu` (CPU) | 8.4 | 7.9% |
| `io_fwd` | 3.6 | 3.4% |
| `rms_bwd` (CPU) | 3.2 | 3.0% |
| `dw_copy` | 2.8 | 2.6% |
| `rms` (CPU) | 1.4 | 1.3% |
| `cblas_wait` | 0.0 | 0.0% |

Steps 0 (`240.3 ms`) and 100 (`240.0 ms`, checkpoint step) spiked above steady state. Notice that **~39.5 ms (~37%)** of a steady-state step is CPU/IO work outside `ane_fwd` and `ane_bwd`.

## Exact `slice_offset_probe.py` table on M6

```
Apple M6  n=8   (C-FAIL=compile, D-FAIL wrong(e)=max abs error e vs numpy)

  stage 1    k1 k2   raw                  default              routed
  touch       0  1   OK                   OK                   OK
  touch       1  0   C-FAIL RuntimeError  OK                   OK
  touch       3  1   C-FAIL RuntimeError  OK                   OK
  touch       2  6   C-FAIL RuntimeError  OK                   OK
  touch       3  3   OK                   OK                   OK
  swap        0  1   OK                   OK                   OK
  swap        1  0   C-FAIL RuntimeError  OK                   OK
  swap        3  1   C-FAIL RuntimeError  OK                   OK
  swap        2  6   C-FAIL RuntimeError  OK                   OK
  swap        3  3   OK                   OK                   OK
  swap+elim   0  1   OK                   OK                   OK
  swap+elim   1  0   D-FAIL wrong(2.73)   OK                   OK
  swap+elim   3  1   D-FAIL wrong(3.67)   OK                   OK
  swap+elim   2  6   D-FAIL wrong(3.76)   OK                   OK
  swap+elim   3  3   OK                   OK                   OK
```

## Key findings vs "What is known" in `docs/PLAN.md`

1. **Both doors work on Apple M6 (`Mac18,5`) under macOS 27.2.1 (`26B131`).**
   - Door 1 (`_ANEInMemoryModel` with dynamic weights packed into IOSurface) compiles in 788 ms and trains Stories110M cleanly.
   - Door 2 (`e5rt`) passes ANEForge's canary (90/90 green) and trains a 4-layer char-LM end to end.
2. **The macOS 27.2 slice-offset fault IS present on M6** — and fails silently with errors of `2.73`–`3.76` in `swap+elim` `raw` mode.
3. **System-wide loaded program limit on M6 is 127** (`27` remaining with another process holding `100`), and port limit is **255** (256 fails to compile).
4. **Resident optimizer state caveat on M6:** ANEForge's `test_unrolled_trainer_resident_trains_and_state_stays_resident` failed (`0.103` accuracy, predicting all `0`s). Do not assume resident state works reliably on M6 without probing it directly.
5. **ANE compilation requires sandbox access outside standard terminal sandboxes** (`sandbox_extension_issue_file failed ... Operation not permitted`).
6. **Espresso's training path fails on macOS 27.2.1** (`verifyBundleAtPath: invalid model` Code 10 in an infinite `exec()` restart loop).
