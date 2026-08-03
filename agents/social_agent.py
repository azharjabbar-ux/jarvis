"""Social Agent — LinkedIn, Twitter, message drafting"""
"""JARVIS — Social Agent | agents/social_agent.py
Twitter/X, LinkedIn, Telegram, WhatsApp monitoring and posting.
"""
import asyncio, logging, os
from typing import Any, Dict
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.SocialAgent")

class SocialAgent(BaseAgent):
    name = "social"
    description = "Social media monitoring, posting, and messaging"
    supported_actions = ["social_post", "social_message", "social_monitor",
                         "draft_post", "send_telegram", "send_whatsapp"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._twitter_key    = os.getenv("TWITTER_API_KEY", "")
        self._telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self._telegram_chat  = os.getenv("TELEGRAM_CHAT_ID", "")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "social_post":    self._post_social,
            "social_message": self._send_message,
            "social_monitor": self._monitor_mentions,
            "draft_post":     self._draft_post,
            "send_telegram":  self._send_telegram,
            "send_whatsapp":  self._send_whatsapp,
        }
        return await dispatch[action](payload)

    async def _draft_post(self, payload: Dict) -> Dict:
        topic    = payload.get("query", "")
        platform = payload.get("platform", "twitter")
        tone     = payload.get("tone", "professional")
        limits   = {"twitter": 280, "linkedin": 3000, "instagram": 2200}
        limit    = limits.get(platform, 280)
        prompt   = (f"Write a {tone} {platform} post about: {topic}\n"
                    f"Max {limit} characters. Include relevant hashtags.")
        draft    = await self.llm_complete(prompt, max_tokens=300)
        return self.ok(text=f"**Draft {platform.capitalize()} Post:**\n\n{draft}",
                       data={"draft": draft, "platform": platform, "char_count": len(draft)})

    async def _post_social(self, payload: Dict) -> Dict:
        platform = payload.get("platform", "twitter")
        content  = payload.get("content", payload.get("query", ""))
        if not await self.check_permission("social_post", "medium"):
            return self.fail("Permission denied for social post")

        if platform == "twitter" and self._twitter_key:
            try:
                import tweepy
                auth   = tweepy.OAuthHandler(self._twitter_key, os.getenv("TWITTER_API_SECRET", ""))
                auth.set_access_token(os.getenv("TWITTER_ACCESS_TOKEN", ""),
                                      os.getenv("TWITTER_ACCESS_TOKEN_SECRET", ""))
                api    = tweepy.API(auth)
                tweet  = api.update_status(content)
                return self.ok(text=f"✅ Tweeted! ID: {tweet.id}", data={"id": tweet.id})
            except Exception as e:
                return self.fail(f"Tweet failed: {e}")
        return self.ok(text=f"✅ Post drafted for {platform} (not sent — configure API keys):\n\n{content}")

    async def _send_telegram(self, payload: Dict) -> Dict:
        message  = payload.get("message", payload.get("query", ""))
        chat_id  = payload.get("chat_id", self._telegram_chat)
        if not self._telegram_token:
            return self.fail("TELEGRAM_BOT_TOKEN not configured")
        try:
            import httpx
            async with httpx.AsyncClient() as client:
                r = await client.post(
                    f"https://api.telegram.org/bot{self._telegram_token}/sendMessage",
                    json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
                )
                if r.status_code == 200:
                    return self.ok(text=f"✅ Telegram message sent")
                return self.fail(f"Telegram error: {r.text}")
        except Exception as e:
            return self.fail(str(e))

    async def _send_whatsapp(self, payload: Dict) -> Dict:
        message = payload.get("message", payload.get("query", ""))
        phone   = payload.get("phone", os.getenv("WHATSAPP_DEFAULT_PHONE", ""))
        sid     = os.getenv("TWILIO_ACCOUNT_SID", "")
        token   = os.getenv("TWILIO_AUTH_TOKEN", "")
        from_   = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")
        if not sid or not token:
            return self.fail("Twilio credentials not configured")
        try:
            from twilio.rest import Client
            client = Client(sid, token)
            msg    = client.messages.create(body=message, from_=from_, to=f"whatsapp:{phone}")
            return self.ok(text=f"✅ WhatsApp message sent to {phone}", data={"sid": msg.sid})
        except Exception as e:
            return self.fail(str(e))

    async def _send_message(self, payload: Dict) -> Dict:
        platform = payload.get("platform", "telegram")
        if platform == "telegram":
            return await self._send_telegram(payload)
        if platform == "whatsapp":
            return await self._send_whatsapp(payload)
        return self.fail(f"Platform not supported: {platform}")

    async def _monitor_mentions(self, payload: Dict) -> Dict:
        keyword  = payload.get("query", "")
        platform = payload.get("platform", "twitter")
        return self.ok(text=f"Monitoring '{keyword}' on {platform} (configure API keys for real-time data)")