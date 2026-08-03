"""Macro Recorder — Record and replay user actions"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — MACRO RECORDER                                   ║
║                automation/macro_recorder.py                                  ║
║                                                                              ║
║  Records and replays user actions (mouse + keyboard) as reusable macros.    ║
║  Save macros to JSON. Edit, name, schedule, and trigger by voice command.   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import time
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.MacroRecorder")


@dataclass
class MacroEvent:
    """A single recorded input event."""
    type: str               # mouse_move | mouse_click | key_press | key_release | scroll | wait
    timestamp: float
    x: int = 0
    y: int = 0
    button: str = ""
    key: str = ""
    delta: int = 0          # scroll delta
    duration: float = 0.0   # wait duration

    def to_dict(self) -> dict:
        return {k: v for k, v in vars(self).items() if v != 0 and v != "" and v != 0.0}


@dataclass
class Macro:
    """A named, reusable sequence of input events."""
    macro_id: str
    name: str
    description: str = ""
    events: List[MacroEvent] = field(default_factory=list)
    trigger_phrase: str = ""      # Voice phrase to trigger this macro
    hotkey: str = ""              # Keyboard shortcut
    repeat_count: int = 1
    playback_speed: float = 1.0   # 1.0 = recorded speed, 2.0 = 2x faster
    created_at: float = field(default_factory=time.time)
    play_count: int = 0
    tags: List[str] = field(default_factory=list)

    def duration_sec(self) -> float:
        if not self.events:
            return 0.0
        return self.events[-1].timestamp - self.events[0].timestamp

    def to_dict(self) -> dict:
        return {
            "macro_id": self.macro_id, "name": self.name,
            "description": self.description,
            "events": [e.to_dict() for e in self.events],
            "trigger_phrase": self.trigger_phrase, "hotkey": self.hotkey,
            "repeat_count": self.repeat_count, "playback_speed": self.playback_speed,
            "created_at": self.created_at, "play_count": self.play_count,
            "tags": self.tags, "duration_sec": self.duration_sec(),
        }


class MacroRecorder:
    """
    Record, save, edit, and replay user macros.

    Features:
    - Record mouse + keyboard in background thread
    - Configurable: capture mouse moves, clicks, keys, waits
    - Smart compression (remove redundant mouse moves)
    - Playback at variable speeds (0.5x to 5x)
    - Named macros with voice trigger phrases
    - Import/export to JSON
    - Macro scheduling via JARVIS scheduler
    """

    def __init__(self, macros_dir: str = "data/macros"):
        self.macros_dir   = macros_dir
        self._macros: Dict[str, Macro] = {}
        self._recording   = False
        self._playing     = False
        self._current_events: List[MacroEvent] = []
        self._record_start = 0.0
        self._listener_mouse  = None
        self._listener_kb     = None
        self._stats = {"recorded": 0, "played": 0, "total_events": 0}
        os.makedirs(macros_dir, exist_ok=True)
        self._load_macros()

    # ── RECORDING ─────────────────────────────────────────────────────────────

    async def start_recording(
        self,
        name: str = "",
        capture_mouse_moves: bool = False,
        capture_keyboard: bool = True,
    ) -> Dict:
        """Start recording user input."""
        if self._recording:
            return {"success": False, "text": "Already recording — stop first"}
        self._recording     = True
        self._current_events = []
        self._record_start  = time.time()
        self._record_name   = name or f"Macro_{int(time.time())}"
        logger.info(f"🔴 Recording macro: {self._record_name}")

        loop = asyncio.get_event_loop()
        threading.Thread(
            target=self._recording_thread,
            args=(capture_mouse_moves, capture_keyboard, loop),
            daemon=True, name="MacroRecordThread"
        ).start()

        return {"success": True, "text": f"🔴 Recording '{self._record_name}'... say 'Stop recording' when done"}

    async def stop_recording(
        self,
        description: str = "",
        trigger_phrase: str = "",
        hotkey: str = "",
        speed: float = 1.0,
    ) -> Optional[Macro]:
        """Stop recording and save the macro."""
        if not self._recording:
            return None
        self._recording = False
        await asyncio.sleep(0.1)   # Let recorder thread finish

        # Stop pynput listeners
        if self._listener_mouse:
            try:
                self._listener_mouse.stop()
            except Exception:
                pass
        if self._listener_kb:
            try:
                self._listener_kb.stop()
            except Exception:
                pass

        # Compress events
        events = self._compress_events(self._current_events)
        macro  = Macro(
            macro_id=str(uuid.uuid4()),
            name=self._record_name,
            description=description,
            events=events,
            trigger_phrase=trigger_phrase,
            hotkey=hotkey,
            playback_speed=speed,
        )
        self._macros[macro.macro_id] = macro
        self._save_macro(macro)
        self._stats["recorded"] += 1
        self._stats["total_events"] += len(events)
        logger.info(f"✅ Recorded '{macro.name}': {len(events)} events, {macro.duration_sec():.1f}s")
        return macro

    def _recording_thread(self, capture_moves: bool, capture_kb: bool, loop):
        """Background thread — listens to mouse and keyboard."""
        try:
            from pynput import mouse, keyboard

            def on_move(x, y):
                if not self._recording or not capture_moves:
                    return
                # Only record if significant movement
                if self._current_events:
                    last = self._current_events[-1]
                    if last.type == "mouse_move" and abs(last.x - x) < 5 and abs(last.y - y) < 5:
                        return
                self._current_events.append(MacroEvent("mouse_move", time.time() - self._record_start, x, y))

            def on_click(x, y, button, pressed):
                if not self._recording:
                    return False
                self._current_events.append(MacroEvent(
                    "mouse_click", time.time() - self._record_start,
                    x, y, button=str(button).split(".")[-1] + ("_down" if pressed else "_up")
                ))

            def on_scroll(x, y, dx, dy):
                if not self._recording:
                    return
                self._current_events.append(MacroEvent(
                    "scroll", time.time() - self._record_start, x, y, delta=int(dy * 3)
                ))

            def on_key_press(key):
                if not self._recording or not capture_kb:
                    return
                try:
                    k = key.char or str(key).replace("Key.", "")
                except Exception:
                    k = str(key).replace("Key.", "")
                self._current_events.append(MacroEvent("key_press", time.time() - self._record_start, key=k))

            def on_key_release(key):
                if not self._recording or not capture_kb:
                    return
                try:
                    k = key.char or str(key).replace("Key.", "")
                except Exception:
                    k = str(key).replace("Key.", "")
                self._current_events.append(MacroEvent("key_release", time.time() - self._record_start, key=k))

            mouse_listener = mouse.Listener(on_move=on_move, on_click=on_click, on_scroll=on_scroll)
            kb_listener    = keyboard.Listener(on_press=on_key_press, on_release=on_key_release)
            self._listener_mouse = mouse_listener
            self._listener_kb    = kb_listener

            mouse_listener.start()
            if capture_kb:
                kb_listener.start()

            while self._recording:
                time.sleep(0.05)

            mouse_listener.stop()
            if capture_kb:
                kb_listener.stop()

        except ImportError:
            logger.warning("pynput not installed — macro recording unavailable")

    # ── PLAYBACK ──────────────────────────────────────────────────────────────

    async def play(
        self,
        macro_id: str = None,
        name: str = None,
        speed: float = None,
        repeat: int = None,
    ) -> Dict:
        """Play a saved macro."""
        macro = None
        if macro_id:
            macro = self._macros.get(macro_id)
        elif name:
            macro = next((m for m in self._macros.values()
                          if m.name.lower() == name.lower()), None)

        if not macro:
            return {"success": False, "text": f"Macro not found: {name or macro_id}"}
        if self._playing:
            return {"success": False, "text": "Already playing a macro — wait for it to finish"}

        actual_speed  = speed or macro.playback_speed
        actual_repeat = repeat or macro.repeat_count

        self._playing = True
        logger.info(f"▶️  Playing macro: {macro.name} x{actual_repeat} @ {actual_speed}x")

        try:
            for _ in range(actual_repeat):
                await self._replay_events(macro.events, actual_speed)

            macro.play_count += 1
            self._stats["played"] += 1
            self._save_macro(macro)
            return {"success": True, "text": f"✅ Macro '{macro.name}' completed"}
        except Exception as e:
            return {"success": False, "text": f"Playback error: {e}"}
        finally:
            self._playing = False

    async def _replay_events(self, events: List[MacroEvent], speed: float):
        """Replay a sequence of events at given speed."""
        try:
            import pyautogui
            pyautogui.FAILSAFE = True
        except ImportError:
            logger.error("pyautogui not available for macro playback")
            return

        prev_ts = 0.0
        for event in events:
            # Wait for inter-event delay
            delay = (event.timestamp - prev_ts) / speed
            if delay > 0.001:
                await asyncio.sleep(min(delay, 5.0))   # Cap at 5s
            prev_ts = event.timestamp

            try:
                if event.type == "mouse_move":
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda e=event: pyautogui.moveTo(e.x, e.y, duration=0.1)
                    )
                elif event.type == "mouse_click":
                    button = event.button.replace("_down", "").replace("_up", "")
                    if "_down" in event.button:
                        await asyncio.get_event_loop().run_in_executor(
                            None, lambda e=event, b=button: pyautogui.mouseDown(e.x, e.y, button=b)
                        )
                    else:
                        await asyncio.get_event_loop().run_in_executor(
                            None, lambda e=event, b=button: pyautogui.mouseUp(e.x, e.y, button=b)
                        )
                elif event.type == "key_press":
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda e=event: pyautogui.keyDown(e.key) if len(e.key) > 1 else pyautogui.press(e.key)
                    )
                elif event.type == "key_release":
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda e=event: pyautogui.keyUp(e.key) if len(e.key) > 1 else None
                    )
                elif event.type == "scroll":
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda e=event: pyautogui.scroll(e.delta, e.x, e.y)
                    )
            except Exception as ex:
                logger.debug(f"Event replay error ({event.type}): {ex}")

    def _compress_events(self, events: List[MacroEvent]) -> List[MacroEvent]:
        """Remove redundant mouse-move events, keep key events."""
        compressed = []
        for i, event in enumerate(events):
            if event.type == "mouse_move":
                # Keep only if followed by a click or at interval > 100ms
                if i + 1 < len(events) and events[i+1].type in ("mouse_click", "scroll"):
                    compressed.append(event)
                elif not compressed or (event.timestamp - compressed[-1].timestamp) > 0.1:
                    compressed.append(event)
            else:
                compressed.append(event)
        return compressed

    # ── MANAGEMENT ────────────────────────────────────────────────────────────

    def get_macro(self, name_or_id: str) -> Optional[Macro]:
        if name_or_id in self._macros:
            return self._macros[name_or_id]
        return next((m for m in self._macros.values() if m.name.lower() == name_or_id.lower()), None)

    def list_macros(self) -> List[Dict]:
        return [
            {"id": m.macro_id, "name": m.name, "description": m.description,
             "events": len(m.events), "duration_sec": round(m.duration_sec(), 1),
             "play_count": m.play_count, "trigger": m.trigger_phrase}
            for m in self._macros.values()
        ]

    def delete_macro(self, macro_id: str) -> bool:
        if macro_id in self._macros:
            macro = self._macros.pop(macro_id)
            path  = os.path.join(self.macros_dir, f"{macro_id}.json")
            if os.path.exists(path):
                os.remove(path)
            return True
        return False

    def find_by_trigger(self, phrase: str) -> Optional[Macro]:
        phrase_low = phrase.lower()
        return next(
            (m for m in self._macros.values()
             if m.trigger_phrase and m.trigger_phrase.lower() in phrase_low),
            None
        )

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_macro(self, macro: Macro):
        path = os.path.join(self.macros_dir, f"{macro.macro_id}.json")
        with open(path, "w") as f:
            json.dump(macro.to_dict(), f, indent=2)

    def _load_macros(self):
        if not os.path.exists(self.macros_dir):
            return
        for fname in os.listdir(self.macros_dir):
            if not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.macros_dir, fname)) as f:
                    data = json.load(f)
                events = [MacroEvent(**{k: v for k, v in e.items() if k in MacroEvent.__dataclass_fields__})
                           for e in data.get("events", [])]
                macro  = Macro(
                    macro_id=data["macro_id"], name=data["name"],
                    description=data.get("description", ""),
                    events=events,
                    trigger_phrase=data.get("trigger_phrase", ""),
                    hotkey=data.get("hotkey", ""),
                    repeat_count=data.get("repeat_count", 1),
                    playback_speed=data.get("playback_speed", 1.0),
                    created_at=data.get("created_at", time.time()),
                    play_count=data.get("play_count", 0),
                    tags=data.get("tags", []),
                )
                self._macros[macro.macro_id] = macro
            except Exception as e:
                logger.debug(f"Could not load macro {fname}: {e}")
        logger.info(f"Loaded {len(self._macros)} macros")

    def is_recording(self) -> bool:
        return self._recording

    def is_playing(self) -> bool:
        return self._playing

    def get_stats(self) -> dict:
        return {**self._stats, "total_macros": len(self._macros),
                "recording": self._recording, "playing": self._playing}

    def __repr__(self):
        return f"<MacroRecorder macros={len(self._macros)} recording={self._recording}>"