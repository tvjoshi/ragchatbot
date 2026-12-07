#!/bin/bash
# Full pre-commit gate: quality checks + test suite (live tests auto-skip without ANTHROPIC_API_KEY).
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV  # always use the project .venv managed by uv

./scripts/lint.sh
echo "==> pytest"
uv run pytest -q
