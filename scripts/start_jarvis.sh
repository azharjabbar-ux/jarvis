#!/usr/bin/env bash
# JARVIS Startup Script — Linux / macOS (laptop app defaults to full GUI mode)
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

if [[ ! -f .env ]]; then
  echo "Warning: .env missing. Run: bash scripts/setup_laptop.sh" >&2
fi

# Default to full laptop mode when no args are passed.
if [[ "$#" -eq 0 ]]; then
  exec python main.py --mode full
fi
exec python main.py "$@"
