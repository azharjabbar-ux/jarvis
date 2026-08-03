"""Telegram Plugin — Bot integration for remote control"""
"""JARVIS — Telegram Plugin | plugins/telegram_plugin.py
Send/receive Telegram messages, manage chats, and bot commands via Bot API.
"""
import asyncio, logging, os, time
from typing import Any, Dict, List, Optional
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.TelegramPlugin")


class TelegramPlugin(BasePlugin):
    name        = "telegram"
    version     = "2.0.0"
    description = "Send/receive Telegram messages, photos, files via Bot API"
    author      = "JARVIS Core"
    requires    = ["httpx"]

    def __init__(self):
        super().__init__()
        self._bot_token  = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self._default_chat = os.getenv("TELEGRAM_CHAT_ID", "")
        self._base_url   = ""
        self._last_update_id = 0
        self._polling_task  = None

    async def initialize(self) -> bool:
        if not self._bot_token:
            logger.info("Telegram: TELEGRAM_BOT_TOKEN not set")
            return False
        self._base_url = f"https://api.telegram.org/bot{self._bot_token}"
        try:
            bot_info = await self._api_call("getMe")
            if bot_info.get("ok"):
                name = bot_info["result"].get("username", "")
                logger.info(f"Telegram Bot connected: @{name} ✅")
                return True
        except Exception as e:
            logger.warning(f"Telegram init failed: {e}")
        return False

    def get_commands(self) -> List[str]:
        return ["send telegram", "telegram message", "message via telegram",
                "send via telegram", "telegram photo", "get telegram messages",
                "check telegram", "reply telegram"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        handlers = {
            "send_message":   self._send_message,
            "send_photo":     self._send_photo,
            "send_file":      self._send_file,
            "get_updates":    self._get_updates,
            "get_unread":     self._get_updates,
            "pin_message":    self._pin_message,
            "delete_message": self._delete_message,
            "handle_command": self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            return await handler(payload)
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text = payload.get("text", "").lower()
        if "check" in text or "get" in text or "unread" in text:
            return await self._get_updates(payload)
        if "photo" in text or "image" in text:
            return await self._send_photo(payload)
        return await self._send_message(payload)

    async def _send_message(self, payload: Dict) -> Dict:
        message = payload.get("message", payload.get("text", payload.get("query", "")))
        chat_id = payload.get("chat_id", self._default_chat)
        parse   = payload.get("parse_mode", "Markdown")
        if not message:
            return self.fail("No message content provided")
        if not chat_id:
            return self.fail("No Telegram chat ID configured. Set TELEGRAM_CHAT_ID in .env")
        try:
            result = await self._api_call("sendMessage", {
                "chat_id": chat_id, "text": message, "parse_mode": parse,
                "disable_notification": payload.get("silent", False),
            })
            if result.get("ok"):
                msg_id = result["result"]["message_id"]
                return self.ok(f"✅ Telegram message sent (ID: {msg_id})",
                               {"message_id": msg_id, "chat_id": chat_id})
            return self.fail(f"Telegram API error: {result.get('description')}")
        except Exception as e:
            return self.fail(str(e))

    async def _send_photo(self, payload: Dict) -> Dict:
        photo_path = payload.get("photo_path", payload.get("image_path", ""))
        caption    = payload.get("caption", payload.get("message", ""))
        chat_id    = payload.get("chat_id", self._default_chat)
        if not photo_path or not os.path.exists(photo_path):
            return self.fail(f"Photo file not found: {photo_path}")
        try:
            import httpx
            async with httpx.AsyncClient(timeout=30) as client:
                with open(photo_path, "rb") as f:
                    r = await client.post(
                        f"{self._base_url}/sendPhoto",
                        data={"chat_id": chat_id, "caption": caption},
                        files={"photo": f},
                    )
                data = r.json()
            if data.get("ok"):
                return self.ok(f"✅ Photo sent to Telegram")
            return self.fail(f"Photo send failed: {data.get('description')}")
        except Exception as e:
            return self.fail(str(e))

    async def _send_file(self, payload: Dict) -> Dict:
        file_path = payload.get("file_path", "")
        chat_id   = payload.get("chat_id", self._default_chat)
        caption   = payload.get("caption", "")
        if not file_path or not os.path.exists(file_path):
            return self.fail(f"File not found: {file_path}")
        try:
            import httpx
            async with httpx.AsyncClient(timeout=60) as client:
                with open(file_path, "rb") as f:
                    r = await client.post(
                        f"{self._base_url}/sendDocument",
                        data={"chat_id": chat_id, "caption": caption},
                        files={"document": f},
                    )
                data = r.json()
            if data.get("ok"):
                return self.ok(f"✅ File sent: {os.path.basename(file_path)}")
            return self.fail(data.get("description", "Unknown error"))
        except Exception as e:
            return self.fail(str(e))

    async def _get_updates(self, payload: Dict) -> Dict:
        limit = int(payload.get("limit", 10))
        try:
            result = await self._api_call("getUpdates", {
                "offset": self._last_update_id + 1, "limit": limit, "timeout": 0,
            })
            if not result.get("ok"):
                return self.fail("Could not get updates")
            updates = result.get("result", [])
            if updates:
                self._last_update_id = updates[-1]["update_id"]

            messages = []
            for update in updates:
                msg = update.get("message", {})
                if msg:
                    messages.append({
                        "from": msg.get("from", {}).get("first_name", "Unknown"),
                        "text": msg.get("text", ""),
                        "date": msg.get("date", 0),
                        "chat_id": msg.get("chat", {}).get("id", ""),
                    })

            if messages:
                formatted = "\n".join([f"📨 {m['from']}: {m['text']}" for m in messages])
                return self.ok(f"**{len(messages)} Telegram message(s):**\n{formatted}",
                               {"messages": messages, "count": len(messages)})
            return self.ok("No new Telegram messages.", {"messages": [], "count": 0})
        except Exception as e:
            return self.fail(str(e))

    async def _pin_message(self, payload: Dict) -> Dict:
        chat_id    = payload.get("chat_id", self._default_chat)
        message_id = payload.get("message_id", 0)
        result     = await self._api_call("pinChatMessage",
                                           {"chat_id": chat_id, "message_id": message_id})
        return self.ok("📌 Message pinned") if result.get("ok") else self.fail("Pin failed")

    async def _delete_message(self, payload: Dict) -> Dict:
        chat_id    = payload.get("chat_id", self._default_chat)
        message_id = payload.get("message_id", 0)
        result     = await self._api_call("deleteMessage",
                                           {"chat_id": chat_id, "message_id": message_id})
        return self.ok("🗑️ Message deleted") if result.get("ok") else self.fail("Delete failed")

    async def start_polling(self, callback=None):
        """Start polling for new messages in background."""
        async def _poll():
            logger.info("Telegram polling started")
            while True:
                try:
                    result = await self._get_updates({"limit": 100})
                    msgs   = result.get("data", {}).get("messages", [])
                    if msgs and callback:
                        for msg in msgs:
                            await callback(msg)
                except Exception as e:
                    logger.debug(f"Polling error: {e}")
                await asyncio.sleep(3)
        self._polling_task = asyncio.create_task(_poll())

    async def stop_polling(self):
        if self._polling_task:
            self._polling_task.cancel()

    async def _api_call(self, method: str, params: Dict = None) -> Dict:
        import httpx
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(f"{self._base_url}/{method}", json=params or {})
            return r.json()

    async def shutdown(self):
        await self.stop_polling()
        await super().shutdown()