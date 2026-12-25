#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -n "${WHOLECHIP_PYTHON:-}" ]]; then
  PYTHON="$WHOLECHIP_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$PWD/.venv/bin/python" ]]; then
  PYTHON="$PWD/.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi
if ! "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if (importlib.util.find_spec('mlx') and importlib.util.find_spec('mlx_lm')) else 1)" 2>/dev/null; then
  echo "Error: Python packages 'mlx' and 'mlx-lm' not found in $PYTHON. Run: python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt (or set WHOLECHIP_PYTHON)." >&2
  exit 1
fi
exec "$PYTHON" "$ROOT/scripts/muse_glimmer_chat.py" --serve "$@"
