#!/bin/zsh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -n "${WHOLECHIP_PYTHON:-}" ]]; then
  PYTHON="$WHOLECHIP_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$HOME/Developer/ne-references/mlx-venv/bin/python" ]]; then
  PYTHON="$HOME/Developer/ne-references/mlx-venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi
exec "$PYTHON" "$ROOT/scripts/muse_glimmer_chat.py" --serve "$@"
