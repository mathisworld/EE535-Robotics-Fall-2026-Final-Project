#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")"
command -v uv >/dev/null || { echo "Install uv 0.11.17 first (see README.md)." >&2; exit 1; }
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
exec uv run --no-project --python 3.10.20 python -u tools/launch.py "$@"
