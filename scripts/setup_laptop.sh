#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# JARVIS — Laptop / desktop app setup (GUI + voice)
#
# Creates .venv, installs requirements-desktop.txt, copies .env.example → .env
# if missing, and pre-creates runtime data directories.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
  else
    PY="$(command -v python)"
  fi
fi

echo "==> Using Python: $($PY --version 2>&1) at $PY"

if [[ ! -d .venv ]]; then
  echo "==> Creating virtualenv .venv"
  "$PY" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
PIP=(python -m pip)
echo "==> Upgrading pip"
"${PIP[@]}" install --upgrade pip >/dev/null

echo "==> Installing laptop desktop dependencies (GUI + voice)"
"${PIP[@]}" install -r requirements-desktop.txt

if [[ ! -f .env ]]; then
  if [[ -f .env.example ]]; then
    cp .env.example .env
    echo "==> Created .env from .env.example — add ANTHROPIC_API_KEY or OPENAI_API_KEY"
  elif [[ -f env.example ]]; then
    cp env.example .env
    echo "==> Created .env from env.example — add ANTHROPIC_API_KEY or OPENAI_API_KEY"
  fi
else
  echo "==> .env already present"
fi

echo "==> Creating runtime data directories"
mkdir -p \
  data/logs data/audit_logs \
  data/memory_store data/memory_backup data/vectordb \
  data/temp data/outputs data/uploads \
  data/creative/images data/finance data/speaker_profiles

echo "==> Environment check"
python scripts/check_laptop_env.py || true

OS="$(uname -s 2>/dev/null || echo unknown)"
echo ""
echo "==> Optional system packages (install once with your OS package manager):"
case "$OS" in
  Darwin)
    echo "    brew install portaudio tesseract ffmpeg"
    ;;
  Linux)
    echo "    sudo apt-get install -y portaudio19-dev tesseract-ocr ffmpeg python3-dev"
    ;;
  *)
    echo "    See README — Installation → System Dependencies"
    ;;
esac

echo ""
echo "==> JARVIS laptop environment ready."
echo "    Activate:  source .venv/bin/activate"
echo "    Run app:   bash scripts/start_jarvis.sh --mode full"
echo "    Or:        python main.py --mode full"
