"""WhatsApp Plugin — Send/receive messages via Twilio"""
"""JARVIS — WhatsApp Plugin | plugins/whatsapp_plugin.py
Send/receive WhatsApp messages via Twilio WhatsApp API or unofficial API.
"""
import asyncio, logging, os
from typing import Any, Dict, List
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.WhatsAppPlugin")


class WhatsAppPlugin(BasePlugin):
    name        = "whatsapp"
    version     = "2.0.0"
    description = "Send/receive WhatsApp messages via Twilio or WA Business API"
    author      = "JARVIS Core"
    requires    = ["httpx"]

    def __init__(self):
        super().__init__()
        self._twilio_sid    = os.getenv("TWILIO_ACCOUNT_SID", "")
        self._twilio_token  = os.getenv("TWILIO_AUTH_TOKEN", "")
        self._twilio_from   = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")
        self._wa_api_key    = os.getenv("WHATSAPP_API_KEY", "")
        self._default_phone = os.getenv("WHATSAPP_DEFAULT_PHONE", "")
        self._backend       = None

    async def initialize(self) -> bool:
        if self._twilio_sid and self._twilio_token:
            self._backend = "twilio"
            logger.info("WhatsApp via Twilio ✅")
            return True
        if self._wa_api_key:
            self._backend = "wa_api"
            logger.info("WhatsApp via WA API ✅")
            return True
        logger.info("WhatsApp: no credentials configured")
        return False

    def get_commands(self) -> List[str]:
        return ["whatsapp", "send whatsapp", "message via whatsapp",
                "whatsapp to", "send on whatsapp", "text via whatsapp"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        handlers = {
            "send_message":    self._send_message,
            "send_media":      self._send_media,
            "send_template":   self._send_template,
            "handle_command":  self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            return await handler(payload)
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        return await self._send_message(payload)

    async def _send_message(self, payload: Dict) -> Dict:
        message = payload.get("message", payload.get("text", payload.get("query", "")))
        phone   = payload.get("phone", self._default_phone)
        if not message:
            return self.fail("No message content provided")
        if not phone:
            return self.fail("No phone number. Set WHATSAPP_DEFAULT_PHONE in .env or provide phone in request")

        if self._backend == "twilio":
            return await self._send_twilio(message, phone)
        elif self._backend == "wa_api":
            return await self._send_wa_api(message, phone)
        return self.fail("WhatsApp backend not configured")

    async def _send_twilio(self, message: str, phone: str) -> Dict:
        try:
            from twilio.rest import Client
            to_number = f"whatsapp:{phone}" if not phone.startswith("whatsapp:") else phone
            loop      = asyncio.get_event_loop()
            def _send():
                client = Client(self._twilio_sid, self._twilio_token)
                return client.messages.create(
                    body=message, from_=self._twilio_from, to=to_number
                )
            msg = await loop.run_in_executor(None, _send)
            return self.ok(f"✅ WhatsApp sent to {phone} (SID: {msg.sid[:12]}...)",
                           {"sid": msg.sid, "status": msg.status})
        except ImportError:
            return self.fail("twilio not installed: pip install twilio")
        except Exception as e:
            return self.fail(f"Twilio error: {e}")

    async def _send_wa_api(self, message: str, phone: str) -> Dict:
        try:
            import httpx
            phone_clean = phone.replace("+", "").replace(" ", "").replace("-", "")
            async with httpx.AsyncClient(timeout=15) as client:
                r = await client.post(
                    f"https://api.whatsapp.com/v1/messages",
                    headers={"Authorization": f"Bearer {self._wa_api_key}",
                             "Content-Type": "application/json"},
                    json={"recipient_type": "individual",
                          "to": phone_clean,
                          "type": "text",
                          "text": {"body": message}},
                )
                data = r.json()
            if r.status_code in (200, 201):
                return self.ok(f"✅ WhatsApp sent to {phone}")
            return self.fail(f"WA API error: {data}")
        except Exception as e:
            return self.fail(str(e))

    async def _send_media(self, payload: Dict) -> Dict:
        media_url  = payload.get("media_url", "")
        caption    = payload.get("caption", "")
        phone      = payload.get("phone", self._default_phone)
        if not media_url:
            return self.fail("No media URL provided")
        try:
            from twilio.rest import Client
            to_number = f"whatsapp:{phone}" if not phone.startswith("whatsapp:") else phone
            loop      = asyncio.get_event_loop()
            def _send():
                client = Client(self._twilio_sid, self._twilio_token)
                return client.messages.create(
                    body=caption, from_=self._twilio_from,
                    to=to_number, media_url=[media_url],
                )
            msg = await loop.run_in_executor(None, _send)
            return self.ok(f"✅ Media sent via WhatsApp", {"sid": msg.sid})
        except Exception as e:
            return self.fail(str(e))

    async def _send_template(self, payload: Dict) -> Dict:
        template  = payload.get("template", "")
        variables = payload.get("variables", [])
        phone     = payload.get("phone", self._default_phone)
        # Format template with variables
        message   = template
        for i, var in enumerate(variables):
            message = message.replace(f"{{{{{i+1}}}}}", str(var))
        return await self._send_message({"message": message, "phone": phone})