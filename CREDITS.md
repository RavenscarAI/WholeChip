# Credits & Third-Party Attribution

**Authors:** Barnaby Carter-Scofield & Jo Fletcher, Founders of **Ravenscar AI** (`https://ravenscar.ai/wholechip` · `https://github.com/RavenscarAI` · `@RavenscarAI`)

WholeChip's Swift, Metal, and Python orchestration code is written from scratch. No source code is copied from third-party repositories. Hardware documentation, model architectures, quantized checkpoints, and runtime libraries that WholeChip builds upon or interoperates with are credited below.

---

## Apple Neural Engine Research & Documentation (MIT)

- **maderix/ANE** (https://github.com/maderix/ANE) — Dynamic weights packed into `IOSurface` input buffers; `_ANEInMemoryModel` calling sequence and QoS 21; Stories110M benchmark shape (`12L, D=768, H=12, hidden=2048, S=256, V=32,000`) and TinyStories `uint16` shard format; *"Inside the M4 Apple Neural Engine"* articles (parts 1–3).
- **Orion** (https://github.com/mechramc/Orion) — `_ANEInMemoryModelDescriptor` / `_ANEInMemoryModel` / `_ANERequest` / `_ANEIOSurfaceObject` runtime documentation, `BLOBFILE` 128-byte header with `offset = uint64(64)`, alphabetical input/output ordering behavior, and minimum `IOSurface` allocation constraints.
- **ANEForge** (https://github.com/sbryngelson/ANEForge) — `e5rt` ABI conventions (out-pointer-first constructors, `void **` release calls, `int64_t` status codes, device mask `0x4` for ANE); macOS 27.2 two-weight-file rejection and last-axis slice-offset diagnostic ideas.
- **Espresso** (https://github.com/christopherkarani/Espresso) — Architectural inspiration separating a small Objective-C/C private-API bridge from pure-Swift runtime and Accelerate reference layers.
- **rustane** (https://github.com/ncdrone/rustane) — Reference background on power and unified-memory characteristics for small-model Apple Neural Engine training.

---

## Optional Python 30B Speculative Runner (`scripts/muse_glimmer_chat.py`, `scripts/trellis_kernels.py`)

The optional local 30B chat runner and fused Trellis kernels use Python and interoperate with the following upstream frameworks, models, and conversions:

- **Apple MLX & `mlx-lm`** (https://github.com/ml-explore/mlx, https://github.com/ml-explore/mlx-lm, MIT) — Array runtime, Metal execution backend, model loading, and KV-cache infrastructure powering `scripts/muse_glimmer_chat.py` and the reproducible baseline `scripts/bench_mlx_stories110m.py`.
- **Meta Superintelligence Labs — Muse Glimmer 1.5 30B & DFlash-2 Assistant** (https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B, https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant, Apache 2.0 with Meta's Usage Policy) — Base 30B language model and companion parallel block-diffusion drafter weights.
- **z-lab / Inco AI — DFlash & DFlash-2** (https://github.com/z-lab/dflash) — Parallel block-diffusion speculative decoding architecture implemented in `scripts/muse_glimmer_chat.py`.
- **NetProjects — LayerFit™ TCQ 2-bit Text Build & DFlash-2 4-bit MLX Build** (https://netprojects.com/, https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text, https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit, Apache 2.0) — Quantized MLX checkpoints specifically targeting 16 GB Macs (`glimmer_trellis.py` decoder and LayerFit™ quantization recipe). *LayerFit™ is a trademark of NetProjects.*
- **Sushi** (https://github.com/beamivalice/sushi, MIT) — Trellis-coded quantization (TCQ) format and rounding library used inside NetProjects' LayerFit™ TCQ checkpoints.

---

## Non-Affiliation Notice

WholeChip and Ravenscar AI are **not affiliated with, endorsed by, or sponsored by Apple Inc., Meta Platforms, Inc., NetProjects, Sushi, or z-lab / Inco AI**. All product names, logos, and trademarks are the property of their respective owners.
