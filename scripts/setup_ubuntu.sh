#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")/.."
command -v uv >/dev/null || { echo "Install uv and reopen this shell. See README.md." >&2; exit 1; }
exec uv run --no-project --python 3.10.20 python -u tools/launch.py setup --target "${1:-paper}"
