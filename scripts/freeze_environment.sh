#!/usr/bin/env bash
set -euo pipefail
# Freeze the currently active shared ML environment; do not activate/create a new venv here.
python -m pip freeze --all > requirements-lock.txt
echo "Wrote requirements-lock.txt using: $(python --version) / $(command -v python)"
