# Credits

**Authors:** Barnaby Carter-Scofield & Jo Fletcher, Founders of **Ravenscar AI** (`https://ravenscar.ai` · `https://github.com/RavenscarAI` · `@RavenscarAI`)

WholeChip (by Ravenscar AI) is written from scratch. No source code is copied from any other project. Ideas, hardware observations, and interface documentation credited below were read from MIT-licensed public reference projects:

- **maderix/ANE** (https://github.com/maderix/ANE) — Dynamic weights packed into IOSurface input buffers; `_ANEInMemoryModel` Door 1 calling sequence; QoS 21; Stories110M benchmark shape (`12L, D=768, H=12, hidden=2048, S=256, V=32,000`) and TinyStories `uint16` dataset format; articles *"Inside the M4 Apple Neural Engine"* parts 1–3.
- **Orion** (https://github.com/mechramc/Orion) — Door 1 API documentation (`docs/ane_api_reference.md`, `docs/ane_constraints.md`): `_ANEInMemoryModelDescriptor` / `_ANEInMemoryModel` / `_ANERequest` / `_ANEIOSurfaceObject` runtime lookup, `BLOBFILE` 128-byte header with `offset = uint64(64)`, alphabetical input/output ordering behavior, and minimum IOSurface allocation constraints.
- **ANEForge** (https://github.com/sbryngelson/ANEForge) — Door 2 (`e5rt`) calling sequence and ABI conventions documented in `docs/e5rt-dispatch-reference.md` (out-pointer-first constructors, `void **` release functions, `int64_t` status codes, device mask `0x4` for ANE); macOS 27.2 two-weight-file rejection and last-axis slice-offset diagnostic ideas (`docs/faq.md`, `docs/numeric-cliffs.md`).
- **Espresso** (https://github.com/christopherkarani/Espresso) — Module architecture inspiration separating a minimal Objective-C/C private-API bridge from pure Swift runtime and Accelerate reference layers.
- **rustane** (https://github.com/ncdrone/rustane) — Reference background on power and unified-memory expectations for small-model Apple Neural Engine training.
