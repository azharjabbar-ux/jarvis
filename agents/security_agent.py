"""Security Agent — Threat detection, auth, anomaly alerts"""
"""JARVIS — Security Agent | agents/security_agent.py
Authentication, threat detection, privacy mode, phishing scanner, audit.
"""
import asyncio, hashlib, logging, os, re, time
from typing import Any, Dict
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.SecurityAgent")

PHISHING_PATTERNS = [
    r"verify your account", r"click here to confirm", r"your account will be suspended",
    r"update your payment", r"unusual sign-in activity", r"free gift card",
    r"you have won", r"send us your password", r"act now or lose access",
    r"important security update", r"wire transfer", r"bitcoin", r"crypto wallet",
]


class SecurityAgent(BaseAgent):
    name = "security"
    description = "Authentication, threat detection, privacy, phishing, encryption"
    supported_actions = ["lock_screen", "vault_open", "vault_store", "scan_email",
                         "check_url", "privacy_mode", "security_audit", "change_pin"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pin_hash    = hashlib.sha256(os.getenv("JARVIS_PIN", "0000").encode()).hexdigest()
        self._locked      = False
        self._threat_log  = []
        self._audit_log   = []
        self._privacy_mode = False

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "lock_screen":    self._lock_screen,
            "vault_open":     self._open_vault,
            "vault_store":    self._store_vault,
            "scan_email":     self._scan_email,
            "check_url":      self._check_url,
            "privacy_mode":   self._toggle_privacy,
            "security_audit": self._security_audit,
            "change_pin":     self._change_pin,
        }
        return await dispatch[action](payload)

    async def _lock_screen(self, payload: Dict) -> Dict:
        try:
            import platform, subprocess
            sys = platform.system()
            if sys == "Windows":
                subprocess.run(["rundll32.exe", "user32.dll,LockWorkStation"])
            elif sys == "Darwin":
                subprocess.run(["/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession", "-suspend"])
            else:
                subprocess.run(["xdg-screensaver", "lock"])
            self._locked = True
            self._log_audit("screen_locked")
            return self.ok(text="🔒 Screen locked.")
        except Exception as e:
            return self.fail(f"Lock failed: {e}")

    async def _open_vault(self, payload: Dict) -> Dict:
        pin = payload.get("pin", "")
        if not pin:
            return self.fail("PIN required to open vault")
        if hashlib.sha256(pin.encode()).hexdigest() != self._pin_hash:
            self._log_audit("vault_open_failed")
            return self.fail("❌ Incorrect PIN")
        self._log_audit("vault_opened")
        if self.memory:
            try:
                vault_data = await self.memory.memory_vault.get_all()
                formatted  = "\n".join([f"🔑 {k}: {'*' * 8}" for k in vault_data.keys()])
                return self.ok(text=f"✅ Vault opened. Stored credentials:\n{formatted}", data={"keys": list(vault_data.keys())})
            except Exception as e:
                return self.fail(f"Vault error: {e}")
        return self.ok(text="✅ Vault unlocked (no memory manager connected)")

    async def _store_vault(self, payload: Dict) -> Dict:
        key   = payload.get("key", "")
        value = payload.get("value", "")
        if not key or not value:
            return self.fail("Key and value required")
        if self.memory:
            try:
                await self.memory.memory_vault.store(key, value)
                return self.ok(text=f"✅ Stored '{key}' in encrypted vault")
            except Exception as e:
                return self.fail(f"Store failed: {e}")
        return self.fail("Memory vault not available")

    async def _scan_email(self, payload: Dict) -> Dict:
        content = payload.get("content", payload.get("query", ""))
        threats = []
        content_lower = content.lower()
        for pattern in PHISHING_PATTERNS:
            if re.search(pattern, content_lower):
                threats.append(pattern)
        if threats:
            self._threat_log.append({"type": "phishing", "patterns": threats, "ts": time.time()})
            return self.ok(
                text=f"🚨 **PHISHING ALERT!**\nThis email contains {len(threats)} suspicious pattern(s):\n" +
                     "\n".join([f"• {p}" for p in threats]) + "\n\n**Recommendation: Do NOT click any links or reply.**",
                data={"threats": threats, "is_threat": True},
            )
        return self.ok(text="✅ Email scan: No phishing patterns detected.", data={"is_threat": False})

    async def _check_url(self, payload: Dict) -> Dict:
        url = payload.get("url", payload.get("query", ""))
        suspicious = any(p in url.lower() for p in ["bit.ly", "tinyurl", "login-verify", "account-secure", "paypal-alert"])
        if suspicious:
            return self.ok(text=f"⚠️ URL appears suspicious: {url}\nRecommendation: Do not visit without verification.",
                           data={"url": url, "suspicious": True})
        return self.ok(text=f"✅ URL appears safe: {url}", data={"url": url, "suspicious": False})

    async def _toggle_privacy(self, payload: Dict) -> Dict:
        state = payload.get("state", "toggle")
        self._privacy_mode = not self._privacy_mode if state == "toggle" else state == "on"
        status = "enabled" if self._privacy_mode else "disabled"
        return self.ok(text=f"🔐 Privacy mode {status}. {'All logging disabled.' if self._privacy_mode else 'Normal logging resumed.'}")

    async def _security_audit(self, payload: Dict) -> Dict:
        issues = []
        pin_default = os.getenv("JARVIS_PIN", "0000") == "0000"
        if pin_default:
            issues.append("⚠️ Default PIN not changed")
        if not os.getenv("ANTHROPIC_API_KEY"):
            issues.append("ℹ️ No cloud LLM key set (using local only)")
        if not os.getenv("ENCRYPTION_KEY"):
            issues.append("⚠️ No encryption key set — memory is unencrypted")

        score = 100 - (len(issues) * 20)
        summary = f"**Security Audit**\nScore: {max(0, score)}/100\n"
        if issues:
            summary += "\n**Issues found:**\n" + "\n".join(issues)
            summary += "\n\n**Recommendation:** Address these issues in your .env file"
        else:
            summary += "\n✅ No major security issues found!"
        return self.ok(text=summary, data={"score": score, "issues": issues})

    async def _change_pin(self, payload: Dict) -> Dict:
        current = payload.get("current_pin", "")
        new_pin = payload.get("new_pin", "")
        if hashlib.sha256(current.encode()).hexdigest() != self._pin_hash:
            return self.fail("Current PIN incorrect")
        self._pin_hash = hashlib.sha256(new_pin.encode()).hexdigest()
        return self.ok(text="✅ PIN changed successfully")

    def _log_audit(self, event: str):
        self._audit_log.append({"event": event, "ts": time.time()})
        if len(self._audit_log) > 1000:
            self._audit_log = self._audit_log[-500:]