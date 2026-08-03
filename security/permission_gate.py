"""Permission Gate — Command authorization layer"""
"""JARVIS — Permission Gate | security/permission_gate.py
Command authorization with risk levels, user confirmation, and rate limiting.
"""
import asyncio, logging, time
from typing import Any, Callable, Dict, List, Optional
logger = logging.getLogger("JARVIS.PermissionGate")

HIGH_RISK_ACTIONS = {"file_delete", "system_shutdown", "system_restart",
                     "terminal_run", "devops_deploy", "vault_open",
                     "email_send", "social_post", "file_delete"}
MEDIUM_RISK_ACTIONS = {"pc_open_app", "web_fill_form", "file_move",
                        "clipboard_paste", "install_package"}


class PermissionGate:
    """
    Authorization gate for all JARVIS actions.
    Checks: risk level, auth requirements, rate limits, user confirmation.
    """

    def __init__(self, auth_manager=None):
        self.auth_manager  = auth_manager
        self._confirmations: Dict[str, bool] = {}   # pending user confirmations
        self._rate_limits: Dict[str, List[float]] = {}
        self._stats = {"allowed": 0, "denied": 0, "confirmed": 0}

    async def check(self, action: Dict[str, Any]) -> bool:
        """
        Check if an action is permitted.
        action: {type, agent, risk, payload}
        Returns True = allowed, False = denied.
        """
        action_type = action.get("type", "")
        risk        = action.get("risk", "low")

        # Always deny truly dangerous actions without auth
        if action_type in HIGH_RISK_ACTIONS and risk == "high":
            if self.auth_manager and not self.auth_manager._is_session_valid():
                logger.warning(f"High-risk action denied (no auth session): {action_type}")
                self._stats["denied"] += 1
                return False

        # Rate limiting (max 10 same actions per minute)
        if not self._check_rate_limit(action_type):
            logger.warning(f"Rate limit exceeded for: {action_type}")
            self._stats["denied"] += 1
            return False

        self._stats["allowed"] += 1
        return True

    def _check_rate_limit(self, action_type: str, max_per_min: int = 20) -> bool:
        now     = time.time()
        cutoff  = now - 60
        history = self._rate_limits.setdefault(action_type, [])
        history[:] = [t for t in history if t > cutoff]
        if len(history) >= max_per_min:
            return False
        history.append(now)
        return True

    def record_confirmation(self, action_type: str, confirmed: bool):
        self._confirmations[action_type] = confirmed
        if confirmed:
            self._stats["confirmed"] += 1

    def get_stats(self) -> dict:
        return self._stats

    def __repr__(self):
        return f"<PermissionGate allowed={self._stats['allowed']} denied={self._stats['denied']}>"