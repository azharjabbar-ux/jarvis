#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# JARVIS — Cloud Agent install (headless core profile).
#
# Idempotent, non-interactive. Installs the dependency subset that runs in a
# headless Linux VM (no mic/webcam/GPU/display) and pre-creates the runtime data
# directories the memory and logging layers write to. Safe to run repeatedly.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PY="$(command -v python3)"
echo "==> Using Python: $("$PY" --version 2>&1) at $PY"

# Ubuntu marks the base image's Python as externally managed (PEP 668). The
# Cloud Agent VM is disposable, so a user-site install (--user) is safe and lets
# `python3 main.py ...` work directly without activating a virtualenv.
PIP_ARGS=(--user --break-system-packages --disable-pip-version-check)

echo "==> Upgrading pip"
"$PY" -m pip install "${PIP_ARGS[@]}" --upgrade pip >/dev/null

echo "==> Installing JARVIS core (headless) dependencies"
"$PY" -m pip install "${PIP_ARGS[@]}" -r "$SCRIPT_DIR/requirements-core.txt"

echo "==> Pre-creating runtime data directories"
mkdir -p \
  data/logs data/audit_logs \
  data/memory_store data/memory_backup data/vectordb \
  data/temp data/outputs data/uploads \
  data/creative/images data/finance data/speaker_profiles

echo "==> JARVIS core environment ready."
echo "    Run the assistant:  python3 main.py --mode cli --no-auth --no-briefing"
echo "    Run the tests:      python3 -m pytest tests/ -q"
