"""Clipboard Manager — Smart clipboard history and paste"""
"""JARVIS — Clipboard Manager | automation/clipboard_manager.py
Smart clipboard with history, search, type detection, and auto-paste.
"""
import asyncio, json, logging, os, re, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.ClipboardManager")


@dataclass
class ClipboardEntry:
    content: str
    content_type: str     # text | url | email | code | number | json | color | file_path
    timestamp: float = field(default_factory=time.time)
    source_app: str = ""
    pinned: bool = False
    label: str = ""
    char_count: int = 0

    def preview(self, max_len: int = 80) -> str:
        text = self.content.replace("\n", " ").strip()
        return text[:max_len] + ("..." if len(text) > max_len else "")

    def to_dict(self) -> dict:
        return {
            "content": self.content, "type": self.content_type,
            "timestamp": self.timestamp, "source_app": self.source_app,
            "pinned": self.pinned, "label": self.label, "chars": self.char_count,
        }


class ClipboardManager:
    """
    Intelligent clipboard manager with history and smart features.

    Features:
    - History of last 200 clipboard entries
    - Content type detection (URL, email, code, JSON, color, etc.)
    - Pin important entries (never expire)
    - Search through history
    - Smart paste (transform content on paste)
    - Copy/paste by voice command
    - Export history to file
    - Auto-monitor clipboard changes
    - Template snippets (save reusable text)
    """

    def __init__(self, history_size: int = 200, snippets_file: str = "data/snippets.json"):
        self.history_size  = history_size
        self.snippets_file = snippets_file
        self._history: List[ClipboardEntry] = []
        self._snippets: Dict[str, str] = {}
        self._monitoring   = False
        self._last_content = ""
        self._stats = {"copies": 0, "pastes": 0, "searches": 0}
        self._load_snippets()

    # ── COPY ──────────────────────────────────────────────────────────────────

    async def copy(self, text: str, label: str = "") -> bool:
        """Copy text to clipboard and add to history."""
        try:
            import pyperclip
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: pyperclip.copy(text))
            self._add_to_history(text, label=label)
            self._stats["copies"] += 1
            logger.debug(f"Copied: {text[:50]}")
            return True
        except ImportError:
            logger.warning("pyperclip not installed — clipboard operations limited")
            return False
        except Exception as e:
            logger.error(f"Copy failed: {e}")
            return False

    async def get(self) -> str:
        """Get current clipboard content."""
        try:
            import pyperclip
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, pyperclip.paste)
        except Exception:
            return ""

    async def paste(self, transform: str = None) -> str:
        """
        Get clipboard content with optional transformation.
        transform: 'upper' | 'lower' | 'title' | 'strip' | 'json_format' | 'url_encode'
        """
        content = await self.get()
        self._stats["pastes"] += 1
        if transform and content:
            content = self._transform(content, transform)
        return content

    async def paste_and_type(self, transform: str = None) -> bool:
        """Paste clipboard content by typing it at cursor position."""
        content = await self.paste(transform)
        if not content:
            return False
        try:
            import pyautogui
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: pyautogui.hotkey("ctrl", "v"))
            return True
        except Exception:
            try:
                import pyautogui
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, lambda: pyautogui.typewrite(content[:200], interval=0.02))
                return True
            except Exception as e:
                logger.error(f"Paste-and-type failed: {e}")
                return False

    # ── HISTORY ───────────────────────────────────────────────────────────────

    def _add_to_history(self, content: str, source_app: str = "", label: str = ""):
        if not content or content == self._last_content:
            return
        self._last_content = content
        content_type = self._detect_type(content)
        entry = ClipboardEntry(
            content=content, content_type=content_type,
            source_app=source_app, label=label, char_count=len(content)
        )
        # Remove duplicates
        self._history = [h for h in self._history if h.content != content]
        self._history.insert(0, entry)
        # Keep pinned entries
        if len(self._history) > self.history_size:
            # Remove oldest non-pinned
            for i in reversed(range(self.history_size, len(self._history))):
                if not self._history[i].pinned:
                    self._history.pop(i)
                    break

    def get_history(self, limit: int = 20, content_type: str = None) -> List[Dict]:
        entries = self._history
        if content_type:
            entries = [e for e in entries if e.content_type == content_type]
        return [e.to_dict() for e in entries[:limit]]

    async def copy_from_history(self, index: int) -> bool:
        """Copy a historical entry back to clipboard."""
        if 0 <= index < len(self._history):
            return await self.copy(self._history[index].content)
        return False

    def pin_entry(self, index: int, label: str = "") -> bool:
        if 0 <= index < len(self._history):
            self._history[index].pinned = True
            if label:
                self._history[index].label = label
            return True
        return False

    def clear_history(self, keep_pinned: bool = True):
        if keep_pinned:
            self._history = [e for e in self._history if e.pinned]
        else:
            self._history.clear()

    # ── SEARCH ────────────────────────────────────────────────────────────────

    def search(self, query: str, limit: int = 10) -> List[Dict]:
        """Search clipboard history by content."""
        self._stats["searches"] += 1
        query_low = query.lower()
        results   = [
            e for e in self._history
            if query_low in e.content.lower() or query_low in e.label.lower()
        ]
        return [e.to_dict() for e in results[:limit]]

    # ── SNIPPETS ──────────────────────────────────────────────────────────────

    async def save_snippet(self, name: str, content: str = None) -> bool:
        """Save current clipboard (or given content) as a named snippet."""
        if content is None:
            content = await self.get()
        if not content:
            return False
        self._snippets[name] = content
        self._save_snippets()
        return True

    async def paste_snippet(self, name: str) -> bool:
        """Copy a named snippet to clipboard and paste it."""
        content = self._snippets.get(name)
        if not content:
            return False
        return await self.copy(content)

    def list_snippets(self) -> List[Dict]:
        return [{"name": k, "preview": v[:60], "chars": len(v)} for k, v in self._snippets.items()]

    def delete_snippet(self, name: str) -> bool:
        if name in self._snippets:
            del self._snippets[name]
            self._save_snippets()
            return True
        return False

    # ── MONITORING ────────────────────────────────────────────────────────────

    async def start_monitoring(self, interval: float = 0.5):
        """Monitor clipboard for changes and auto-add to history."""
        self._monitoring = True
        logger.info("Clipboard monitoring started")
        while self._monitoring:
            try:
                current = await self.get()
                if current and current != self._last_content:
                    self._add_to_history(current)
            except Exception:
                pass
            await asyncio.sleep(interval)

    def stop_monitoring(self):
        self._monitoring = False

    # ── SMART FEATURES ────────────────────────────────────────────────────────

    def _detect_type(self, content: str) -> str:
        """Auto-detect content type."""
        content_s = content.strip()
        if re.match(r"^https?://\S+$", content_s):             return "url"
        if re.match(r"^[\w.+-]+@[\w-]+\.\w+$", content_s):    return "email"
        if re.match(r"^\d+\.?\d*$", content_s):                return "number"
        if re.match(r"^#[0-9a-fA-F]{3,6}$", content_s):       return "color"
        if re.match(r"^(/|C:\\|~/)", content_s):               return "file_path"
        try:
            json.loads(content_s)
            return "json"
        except Exception:
            pass
        code_patterns = [r"def ", r"function ", r"class ", r"import ", r"#include", r"SELECT "]
        if any(re.search(p, content) for p in code_patterns):  return "code"
        return "text"

    def _transform(self, content: str, transform: str) -> str:
        transforms = {
            "upper":       lambda t: t.upper(),
            "lower":       lambda t: t.lower(),
            "title":       lambda t: t.title(),
            "strip":       lambda t: t.strip(),
            "json_format": lambda t: json.dumps(json.loads(t), indent=2),
            "url_encode":  lambda t: __import__("urllib.parse", fromlist=["quote"]).quote(t),
            "url_decode":  lambda t: __import__("urllib.parse", fromlist=["unquote"]).unquote(t),
            "base64_enc":  lambda t: __import__("base64").b64encode(t.encode()).decode(),
            "base64_dec":  lambda t: __import__("base64").b64decode(t).decode(),
            "reverse":     lambda t: t[::-1],
            "word_count":  lambda t: f"{len(t.split())} words, {len(t)} chars",
        }
        fn = transforms.get(transform)
        if fn:
            try:
                return fn(content)
            except Exception:
                pass
        return content

    async def export_history(self, output_path: str = "data/clipboard_history.json") -> str:
        """Export clipboard history to JSON file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump([e.to_dict() for e in self._history], f, indent=2)
        return output_path

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_snippets(self):
        try:
            os.makedirs(os.path.dirname(self.snippets_file), exist_ok=True)
            with open(self.snippets_file, "w") as f:
                json.dump(self._snippets, f, indent=2)
        except Exception as e:
            logger.debug(f"Snippet save error: {e}")

    def _load_snippets(self):
        if not os.path.exists(self.snippets_file):
            return
        try:
            with open(self.snippets_file) as f:
                self._snippets = json.load(f)
        except Exception:
            pass

    def get_stats(self) -> dict:
        return {**self._stats, "history": len(self._history), "snippets": len(self._snippets),
                "pinned": sum(1 for e in self._history if e.pinned)}

    def __repr__(self):
        return f"<ClipboardManager history={len(self._history)} snippets={len(self._snippets)}>"