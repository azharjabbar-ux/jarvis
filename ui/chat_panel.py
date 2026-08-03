"""Chat Panel — Conversational text interface"""
"""JARVIS — Chat Panel | ui/chat_panel.py
Full-featured conversational chat interface with history, markdown, code blocks.
"""
import asyncio, logging, time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
logger = logging.getLogger("JARVIS.ChatPanel")


@dataclass
class ChatMessage:
    sender: str           # "user" | "jarvis" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    emotion: str = "neutral"
    msg_type: str = "text"   # text | code | image | action | error
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_html(self) -> str:
        from datetime import datetime
        ts   = datetime.fromtimestamp(self.timestamp).strftime("%H:%M")
        colors = {"user": "#58a6ff", "jarvis": "#3fb950", "system": "#8b949e"}
        color  = colors.get(self.sender, "#c9d1d9")
        name   = self.sender.upper() if self.sender == "jarvis" else "You"
        content = self._format_content()
        return (f"<div style='margin:6px 0; padding:8px 10px;"
                f"background:rgba(22,27,34,150); border-radius:8px;"
                f"border-left: 3px solid {color};'>"
                f"<span style='color:{color}; font-weight:600; font-size:12px;'>{name}</span>"
                f"<span style='color:#484f58; font-size:10px; margin-left:6px;'>{ts}</span>"
                f"<div style='color:#c9d1d9; margin-top:4px;'>{content}</div>"
                f"</div>")

    def _format_content(self) -> str:
        import re
        content = self.content
        # Code blocks
        content = re.sub(r"```(\w*)\n?([\s\S]*?)```",
            lambda m: f"<pre style='background:rgba(13,17,23,200);padding:8px;border-radius:6px;"
                      f"color:#e6edf3;font-family:monospace;font-size:12px;overflow-x:auto;'>"
                      f"{m.group(2)}</pre>", content)
        # Inline code
        content = re.sub(r"`([^`]+)`",
            r"<code style='background:rgba(88,166,255,30);padding:1px 4px;"
            r"border-radius:3px;font-family:monospace;color:#79c0ff;'>\1</code>", content)
        # Bold
        content = re.sub(r"\*\*(.*?)\*\*", r"<b style='color:#e6edf3;'>\1</b>", content)
        # Italic
        content = re.sub(r"\*(.*?)\*", r"<i>\1</i>", content)
        # New lines
        content = content.replace("\n", "<br>")
        return content


class ChatPanel:
    """
    Rich chat panel with markdown rendering, code highlighting,
    message history export, search, and typing indicators.
    """

    def __init__(self, master_brain=None, tts_engine=None):
        self.master     = master_brain
        self.tts        = tts_engine
        self._messages: List[ChatMessage] = []
        self._max_messages = 500
        self._typing   = False
        self._callbacks_on_message: List[Callable] = []
        self._stats = {"sent": 0, "received": 0}

    def add_message(self, sender: str, content: str, emotion: str = "neutral",
                    msg_type: str = "text", metadata: Dict = None) -> ChatMessage:
        msg = ChatMessage(sender=sender, content=content, emotion=emotion,
                          msg_type=msg_type, metadata=metadata or {})
        self._messages.append(msg)
        if len(self._messages) > self._max_messages:
            self._messages = self._messages[-self._max_messages + 100:]
        for cb in self._callbacks_on_message:
            try: cb(msg)
            except Exception: pass
        return msg

    def add_user_message(self, text: str, emotion: str = "neutral") -> ChatMessage:
        self._stats["sent"] += 1
        return self.add_message("user", text, emotion)

    def add_jarvis_message(self, text: str, emotion: str = "neutral") -> ChatMessage:
        self._stats["received"] += 1
        return self.add_message("jarvis", text, emotion)

    def add_system_message(self, text: str) -> ChatMessage:
        return self.add_message("system", text, msg_type="system")

    async def send_and_respond(self, text: str, emotion: str = "neutral") -> Optional[str]:
        """Send user message and get JARVIS response."""
        self.add_user_message(text, emotion)
        if not self.master:
            return None
        try:
            response = await self.master.process(input_text=text, source="ui", emotion=emotion)
            if response:
                resp_text = response.get("text", "")
                self.add_jarvis_message(resp_text, emotion)
                if self.tts and response.get("speak"):
                    await self.tts.speak(response.get("speak", resp_text))
                return resp_text
        except Exception as e:
            self.add_system_message(f"Error: {str(e)[:80]}")
        return None

    def get_history(self, limit: int = 50) -> List[ChatMessage]:
        return self._messages[-limit:]

    def get_history_html(self, limit: int = 50) -> str:
        return "".join(m.to_html() for m in self._messages[-limit:])

    def search_messages(self, query: str) -> List[ChatMessage]:
        q = query.lower()
        return [m for m in self._messages if q in m.content.lower()]

    def clear_history(self):
        self._messages.clear()

    def export_txt(self, path: str):
        from datetime import datetime
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"JARVIS Chat Export — {datetime.now().isoformat()}\n{'='*50}\n\n")
            for msg in self._messages:
                ts = datetime.fromtimestamp(msg.timestamp).strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"[{ts}] {msg.sender.upper()}: {msg.content}\n\n")

    def set_typing(self, is_typing: bool):
        self._typing = is_typing

    def is_typing(self) -> bool:
        return self._typing

    def on_message(self, callback: Callable):
        self._callbacks_on_message.append(callback)

    def get_stats(self) -> dict:
        return {**self._stats, "total_messages": len(self._messages)}

    def __repr__(self):
        return f"<ChatPanel messages={len(self._messages)}>"