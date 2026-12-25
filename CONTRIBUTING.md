# Contributing to WholeChip

Thank you for your interest in contributing to **WholeChip**.

## How to Contribute

1. **Bug reports & hardware probes:** If you run `ne-probe` or `ne-probe --whole-chip` on another Apple Silicon chip (M1–M6, Pro/Max/Ultra) or macOS version, please open an issue with the generated JSON output.
2. **Pull requests:** Keep changes focused, avoid third-party Swift dependencies, and include unit tests (`swift test --disable-sandbox`) verifying numerical parity against CPU FP32 references where applicable.
3. **Coding standards:**
   - Do not include Apple headers, binaries, private framework dumps, or proprietary model weights.
   - Verify that numerical changes pass existing reference and finite-difference checks.

## Contributor License Agreement (Dual Licensing)

WholeChip is dual-licensed under **GNU AGPL-3.0** and the **Ravenscar AI Commercial License** (copyright Barnaby Carter-Scofield & Jo Fletcher, Ravenscar AI).

Before a pull request can be merged into this repository, contributors must confirm in the pull request that they grant **Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI)** a perpetual, worldwide, non-exclusive, irrevocable license to distribute and re-license their contribution under both AGPL-3.0 and the Ravenscar AI Commercial License.

## Continuous Integration Note

GitHub-hosted runners do not provide Apple M5/M6 GPUs with Metal 4.1 FP8 NAX units or Apple Neural Engine access under macOS 27.2. All hardware unit tests (`swift test --disable-sandbox`) are executed locally on Apple Silicon hardware prior to tagging releases.
