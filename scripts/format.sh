#!/bin/bash
# Auto-format the codebase: sort imports (isort), then format code (black).
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV  # always use the project .venv managed by uv

echo "==> isort"
uv run isort backend main.py
echo "==> black"
uv run black backend main.py
echo "Formatting complete."
