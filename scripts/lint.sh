#!/bin/bash
# Check-only quality checks (no files modified). Exits non-zero on any failure.
set -uo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV  # always use the project .venv managed by uv

status=0
echo "==> isort --check"
uv run isort --check-only --diff backend main.py || status=1
echo "==> black --check"
uv run black --check --diff backend main.py || status=1
echo "==> flake8"
uv run flake8 backend main.py || status=1

if [ $status -eq 0 ]; then echo "All checks passed."; else echo "Quality checks failed. Run ./scripts/format.sh to auto-fix formatting."; fi
exit $status
