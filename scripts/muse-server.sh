#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# 1. Prefer self-contained portable Python bundled inside WholeChip.app/Contents/Resources/python
if [[ -x "$ROOT/python/bin/python3.12" ]]; then
  export PYTHONHOME="$ROOT/python"
  export PYTHONPATH="$ROOT/python/site-packages"
  export PYTHONNOUSERSITE=1
  if [[ -f "$ROOT/python/site-packages/certifi/cacert.pem" ]]; then
    export SSL_CERT_FILE="$ROOT/python/site-packages/certifi/cacert.pem"
  elif [[ -f "/etc/ssl/cert.pem" ]]; then
    export SSL_CERT_FILE="/etc/ssl/cert.pem"
  fi
  PYTHON="$ROOT/python/bin/python3.12"
elif [[ -n "${WHOLECHIP_PYTHON:-}" ]]; then
  PYTHON="$WHOLECHIP_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$PWD/.venv/bin/python" ]]; then
  PYTHON="$PWD/.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

# 2. Auto-detect local models next to the app, or use /tmp cache when launched from read-only /Volumes
BUNDLE_PARENT="$(cd "$ROOT/../../.." 2>/dev/null && pwd || true)"
for cand in "$ROOT/models" "$BUNDLE_PARENT/models"; do
  if [[ -z "${WHOLECHIP_MAIN_MODEL:-}" && -d "$cand/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text" ]]; then
    export WHOLECHIP_MAIN_MODEL="$cand/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit-text"
  fi
  if [[ -z "${WHOLECHIP_DRAFT_MODEL:-}" && -d "$cand/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit" ]]; then
    export WHOLECHIP_DRAFT_MODEL="$cand/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"
  fi
done
if [[ "$ROOT" == /Volumes/* && -z "${HF_HOME:-}" ]]; then
  export HF_HOME="/tmp/wholechip-hf-cache"
fi

if ! "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if (importlib.util.find_spec('mlx') and importlib.util.find_spec('mlx_lm')) else 1)" 2>/dev/null; then
  echo "Error: Python packages 'mlx' and 'mlx-lm' not found in $PYTHON." >&2
  exit 1
fi

exec "$PYTHON" "$ROOT/scripts/muse_glimmer_chat.py" --serve "$@"
