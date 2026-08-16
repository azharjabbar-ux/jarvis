#!/usr/bin/env python3
"""Report whether this machine is ready to run the JARVIS laptop (GUI + voice) app."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED = [
    ("PyQt6", "Floating UI"),
    ("dotenv", "Env loading (python-dotenv)"),
    ("yaml", "Config (PyYAML)"),
    ("psutil", "System monitoring"),
    ("aiohttp", "Async HTTP"),
]

VOICE = [
    ("pyaudio", "Microphone capture"),
    ("sounddevice", "Audio I/O"),
    ("pyttsx3", "Offline TTS fallback"),
    ("speech_recognition", "SpeechRecognition"),
]

VISION = [
    ("cv2", "OpenCV"),
    ("PIL", "Pillow"),
    ("mss", "Screen capture"),
    ("pytesseract", "OCR bridge"),
]

AUTOMATION = [
    ("pyautogui", "Mouse/keyboard"),
    ("pynput", "Global listeners"),
    ("pyperclip", "Clipboard"),
]


def _check_mod(name: str) -> tuple[bool, str]:
    try:
        importlib.import_module(name)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001 — report any import failure
        return False, f"{type(exc).__name__}: {exc}"


def _section(title: str, mods: list[tuple[str, str]]) -> list[bool]:
    print(f"\n== {title} ==")
    results = []
    for mod, label in mods:
        ok, detail = _check_mod(mod)
        mark = "OK  " if ok else "MISS"
        print(f"  [{mark}] {label:28} ({mod}) {'' if ok else detail}")
        results.append(ok)
    return results


def main() -> int:
    print("JARVIS laptop environment check")
    print(f"  OS:       {platform.platform()}")
    print(f"  Python:   {sys.version.split()[0]} @ {sys.executable}")
    print(f"  Repo:     {ROOT}")
    print(f"  Display:  {os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY') or '(none / Windows session)'}")

    env_path = ROOT / ".env"
    print(f"\n== Config ==")
    print(f"  [{('OK  ' if env_path.exists() else 'MISS')}] .env file")
    if env_path.exists():
        text = env_path.read_text(encoding="utf-8", errors="ignore")
        has_llm = any(
            line.startswith(k) and "your_" not in line.lower() and "CHANGE_ME" not in line
            for k in ("ANTHROPIC_API_KEY=", "OPENAI_API_KEY=")
            for line in text.splitlines()
            if line.startswith(k)
        )
        print(f"  [{('OK  ' if has_llm else 'WARN')}] ANTHROPIC_API_KEY or OPENAI_API_KEY set")

    bins = ["ffmpeg", "tesseract"]
    print(f"\n== System binaries ==")
    for b in bins:
        path = shutil.which(b)
        print(f"  [{('OK  ' if path else 'WARN')}] {b:28} {path or 'not on PATH (optional)'}")

    req_ok = _section("Required (app boot + UI)", REQUIRED)
    print("\n== LLM SDK ==")
    anth_ok, anth_detail = _check_mod("anthropic")
    oai_ok, oai_detail = _check_mod("openai")
    llm_ok = anth_ok or oai_ok
    print(f"  [{('OK  ' if anth_ok else 'MISS')}] anthropic                   {'' if anth_ok else anth_detail}")
    print(f"  [{('OK  ' if oai_ok else 'MISS')}] openai                      {'' if oai_ok else oai_detail}")
    if not llm_ok:
        print("  [MISS] Need at least one of anthropic / openai")

    voice_ok = _section("Voice", VOICE)
    _section("Vision / screen", VISION)
    _section("PC automation", AUTOMATION)

    print("\n== How to run ==")
    print("  Full laptop app:  python main.py --mode full")
    print("  UI only, no mic:  python main.py --mode full --no-voice")
    print("  Text CLI:         python main.py --mode cli")

    if not (all(req_ok) and llm_ok):
        print("\nResult: NOT READY — install with:  bash scripts/setup_laptop.sh")
        return 1
    if not all(voice_ok):
        print("\nResult: UI READY, voice incomplete — you can still run with --no-voice")
        return 0
    print("\nResult: READY for laptop GUI + voice")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
