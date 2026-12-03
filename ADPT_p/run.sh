#!/usr/bin/env bash
# Launch ADPT (Astrodynamics & Propulsion Trade-Study) on Linux/macOS.
# Automatically selects local .venv, or falls back to an existing $BSK_VENV.

set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
  PY="$PROJECT_DIR/.venv/bin/python"
elif [ -n "${BSK_VENV:-}" ] && [ -x "$BSK_VENV/bin/python" ]; then
  PY="$BSK_VENV/bin/python"
else
  echo "[error] No virtual environment found. Run ./setup_venv.sh first."
  exit 1
fi

PORT="${PORT:-5000}"
HOST="${HOST:-0.0.0.0}"

echo "[ADPT] Python: $PY"
echo "[ADPT] Local interface: http://127.0.0.1:${PORT} (Ctrl+C to stop)"
cd "$PROJECT_DIR"
exec "$PY" "$PROJECT_DIR/app.py" "$@"
