#!/usr/bin/env bash
# Cross-platform Linux/macOS virtual environment setup for ADPT.
# Usage:
#   ./setup_venv.sh                 # Core install (Analytic + Excel + UI + charts)
#   ./setup_venv.sh --with-basilisk # Full install including Basilisk 3-DOF simulator

set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
WITH_BSK=0

for arg in "$@"; do
  case "$arg" in
    --with-basilisk) WITH_BSK=1 ;;
    *) echo "Unknown argument: $arg"; exit 1 ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "[ADPT setup] Using interpreter: $($PYTHON_BIN --version)"

if [ ! -d "$VENV_DIR" ]; then
  echo "[ADPT setup] Creating virtual environment at $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

echo "[ADPT setup] Upgrading pip..."
"$VENV_DIR/bin/python" -m pip install --upgrade pip

if [ "$WITH_BSK" -eq 1 ]; then
  echo "[ADPT setup] Installing core dependencies + Basilisk (bsk)..."
  "$VENV_DIR/bin/pip" install -r "$PROJECT_DIR/requirements-basilisk.txt"
else
  echo "[ADPT setup] Installing core dependencies (Analytic mode)..."
  "$VENV_DIR/bin/pip" install -r "$PROJECT_DIR/requirements.txt"
fi

echo "[ADPT setup] Done. Verify with: PYTHONPATH=\"$PROJECT_DIR\" \"$VENV_DIR/bin/pytest\" -v \"$PROJECT_DIR/tests\""
