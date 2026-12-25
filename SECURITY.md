# Security Policy

## Reporting a Vulnerability

If you discover a security issue in WholeChip, please email **hello@ravenscar.ai** rather than opening a public issue. We will acknowledge receipt promptly and coordinate a fix before disclosure.

## Notes on `scripts/muse_glimmer_chat.py` and `trust_remote_code=True`

- The optional Python 30B chat runner (`scripts/muse_glimmer_chat.py`) loads `netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text`, which includes a custom MLX decoder (`glimmer_trellis.py`) requiring `trust_remote_code=True`.
- To mitigate upstream supply-chain risk, remote Hugging Face downloads from the default repositories are **pinned to verified commit SHAs** (`DEFAULT_MAIN_REVISION` and `DEFAULT_DRAFT_REVISION`) in `scripts/muse_glimmer_chat.py`.
- The local HTTP server (`./scripts/muse-server.sh`) binds strictly to `127.0.0.1` (loopback only) and is not intended to be exposed to untrusted networks.
- The core Swift packages (`Bridge`, `Reference`, `Engine`, `HybridEngine`, `ServingEngine`) do not execute remote code and do not perform network requests.
