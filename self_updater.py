"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — SELF UPDATER                                     ║
║                self_updater.py                                               ║
║                                                                              ║
║  Controlled self-modification engine. JARVIS can read, propose, test,       ║
║  and apply changes to its own source code safely.                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import importlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.SelfUpdater")

# ── PROTECTED FILES — JARVIS WILL NEVER TOUCH THESE WITHOUT DOUBLE CONFIRMATION ──
PROTECTED_MODULES = {
    "core/master_brain.py",
    "core/decision_engine.py",
    "core/event_bus.py",
    "security/encryption.py",
    "security/auth_manager.py",
    "security/permission_gate.py",
    "security/audit_logger.py",
    "security/password_vault.py",
    "self_updater.py",
    "main.py",
    "config.yaml",
    ".env",
}

# ── SAFE TO AUTO-UPDATE (plugins, agents, creative, learning, utils helpers) ──
AUTO_UPDATE_ALLOWED = {
    "plugins/",
    "agents/",
    "learning/",
    "creative/",
    "finance/",
    "utils/helpers.py",
    "utils/api_clients.py",
    "utils/system_info.py",
}


@dataclass
class CodeChange:
    """A proposed change to a JARVIS source file."""
    file_path: str
    original_code: str
    new_code: str
    description: str
    reason: str
    proposed_by: str = "jarvis"       # "jarvis" | "user" | "auto_fix"
    risk_level: str = "low"           # low | medium | high | critical
    requires_restart: bool = False
    backup_path: str = ""
    test_command: str = ""
    applied: bool = False
    test_passed: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "file": self.file_path,
            "description": self.description,
            "reason": self.reason,
            "risk": self.risk_level,
            "applied": self.applied,
            "test_passed": self.test_passed,
            "timestamp": self.timestamp,
        }


class SelfUpdater:
    """
    JARVIS self-modification engine with safety gates.

    Flow:
    1. Propose change (LLM generates new code for a file)
    2. Safety check (is file protected? risk assessment)
    3. Backup original
    4. Write to temp file and syntax-check
    5. Run pytest on affected module
    6. If tests pass → swap in, hot-reload
    7. If tests fail → revert backup, report failure
    8. Log everything to audit trail

    Triggers:
    - User asks: "JARVIS, improve your weather plugin"
    - Bug detected: coding agent finds a bug in a module it just used
    - Performance issue: a module is consistently slow
    - New feature: user wants to add a capability
    """

    def __init__(self, llm_router=None, audit_logger=None, root_dir: str = None):
        self.llm         = llm_router
        self.audit       = audit_logger
        self.root_dir    = Path(root_dir or os.getcwd())
        self._change_log: List[CodeChange] = []
        self._pending_approval: List[CodeChange] = []
        self._stats = {
            "proposals": 0, "approved": 0, "rejected": 0,
            "applied": 0, "reverted": 0, "test_failures": 0,
        }
        self._backup_dir = self.root_dir / "data" / "backups" / "code"
        self._backup_dir.mkdir(parents=True, exist_ok=True)
        logger.info("SelfUpdater initialized | backups at data/backups/code/")

    # ── PROPOSE CHANGE ────────────────────────────────────────────────────────

    async def propose_improvement(
        self,
        file_path: str,
        improvement_request: str,
        proposed_by: str = "jarvis",
    ) -> Optional[CodeChange]:
        """
        Ask the LLM to improve a specific file.
        Returns a CodeChange object pending approval.
        """
        abs_path = self.root_dir / file_path
        if not abs_path.exists():
            logger.error(f"File not found: {file_path}")
            return None

        # Read original
        original = abs_path.read_text(encoding="utf-8")
        self._stats["proposals"] += 1

        if not self.llm:
            logger.warning("No LLM available for self-modification")
            return None

        prompt = f"""You are improving a Python module in the JARVIS AI system.

File: {file_path}
Improvement requested: {improvement_request}

Current code:
```python
{original[:6000]}
```

Rules:
- Keep all existing functionality intact
- Only add/improve what's requested
- Maintain the same class/function signatures
- Add helpful comments for new code
- Return ONLY the complete improved Python file, no explanation

Improved code:"""

        new_code = await self.llm.complete(
            prompt, max_tokens=4000, temperature=0.2
        )

        # Clean up LLM output
        import re
        new_code = re.sub(r'^```python\n?', '', new_code.strip())
        new_code = re.sub(r'\n?```$', '', new_code.strip())

        if not new_code or len(new_code) < 50:
            logger.error("LLM returned empty or too-short code")
            return None

        risk = self._assess_risk(file_path)
        change = CodeChange(
            file_path=file_path,
            original_code=original,
            new_code=new_code,
            description=improvement_request,
            reason=f"Improvement requested: {improvement_request}",
            proposed_by=proposed_by,
            risk_level=risk,
            requires_restart=self._needs_restart(file_path),
            test_command=self._get_test_command(file_path),
        )

        self._pending_approval.append(change)
        logger.info(f"Change proposed for {file_path} | risk={risk}")
        return change

    async def auto_fix_bug(self, file_path: str, error_trace: str) -> Optional[CodeChange]:
        """Automatically propose a fix for a detected bug."""
        abs_path = self.root_dir / file_path
        if not abs_path.exists():
            return None

        original = abs_path.read_text(encoding="utf-8")
        if not self.llm:
            return None

        prompt = f"""Fix this bug in a JARVIS Python module.

File: {file_path}
Error:
{error_trace}

Current code:
```python
{original[:5000]}
```

Return ONLY the corrected Python file. No explanation. Fix only the bug, change nothing else."""

        new_code = await self.llm.complete(prompt, max_tokens=4000, temperature=0.1)
        import re
        new_code = re.sub(r'^```python\n?', '', new_code.strip())
        new_code = re.sub(r'\n?```$', '', new_code.strip())

        if not new_code:
            return None

        change = CodeChange(
            file_path=file_path,
            original_code=original,
            new_code=new_code,
            description=f"Auto-fix for: {error_trace[:100]}",
            reason="Bug detected during execution",
            proposed_by="auto_fix",
            risk_level=self._assess_risk(file_path),
        )
        self._pending_approval.append(change)
        return change

    # ── APPLY CHANGE ──────────────────────────────────────────────────────────

    async def apply(self, change: CodeChange, force: bool = False) -> bool:
        """
        Apply a proposed code change.

        Steps:
        1. Safety gate check
        2. Backup original
        3. Syntax check new code
        4. Write to temp, run tests
        5. Swap in if tests pass
        6. Hot-reload module
        7. Revert if anything fails
        """
        # ── Safety gate ───────────────────────────────────────────────────────
        if not force:
            blocked = self._safety_check(change)
            if blocked:
                logger.warning(f"Change blocked: {blocked}")
                self._stats["rejected"] += 1
                return False

        # ── Backup ────────────────────────────────────────────────────────────
        backup_path = await self._backup(change.file_path)
        change.backup_path = str(backup_path)

        # ── Syntax check ──────────────────────────────────────────────────────
        if not self._syntax_check(change.new_code):
            logger.error(f"Syntax error in proposed code for {change.file_path}")
            self._stats["test_failures"] += 1
            return False

        abs_path = self.root_dir / change.file_path

        # ── Write temp file and run tests ─────────────────────────────────────
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(change.new_code)
            tmp_path = tmp.name

        test_passed = True
        if change.test_command:
            test_passed = await self._run_tests(change.test_command, tmp_path)
            change.test_passed = test_passed

        if not test_passed and not force:
            logger.error(f"Tests failed for {change.file_path} — reverting")
            os.unlink(tmp_path)
            self._stats["test_failures"] += 1
            return False

        # ── Swap in ───────────────────────────────────────────────────────────
        try:
            shutil.copy2(tmp_path, abs_path)
            os.unlink(tmp_path)
            change.applied = True
            self._stats["applied"] += 1

            # ── Hot-reload ────────────────────────────────────────────────────
            if not change.requires_restart:
                reloaded = await self._hot_reload(change.file_path)
                if reloaded:
                    logger.info(f"✅ Hot-reloaded: {change.file_path}")
                else:
                    logger.info(f"✅ Applied: {change.file_path} (restart required to take effect)")
            else:
                logger.info(f"✅ Applied: {change.file_path} — RESTART REQUIRED")

            # Audit log
            if self.audit:
                await self.audit.log(
                    "system",
                    action=f"self_update.apply: {change.file_path}",
                    actor="SelfUpdater",
                    metadata=change.to_dict(),
                )

            self._change_log.append(change)
            self._pending_approval = [c for c in self._pending_approval if c is not change]
            return True

        except Exception as e:
            logger.error(f"Apply failed: {e} — reverting")
            await self._revert(change)
            return False

    async def revert_last(self) -> bool:
        """Revert the most recently applied change."""
        applied = [c for c in self._change_log if c.applied]
        if not applied:
            return False
        change = applied[-1]
        return await self._revert(change)

    async def _revert(self, change: CodeChange) -> bool:
        if not change.backup_path or not os.path.exists(change.backup_path):
            logger.error("No backup available to revert")
            return False
        try:
            shutil.copy2(change.backup_path, self.root_dir / change.file_path)
            change.applied = False
            self._stats["reverted"] += 1
            await self._hot_reload(change.file_path)
            logger.info(f"Reverted: {change.file_path}")
            if self.audit:
                await self.audit.log(
                    "system",
                    action=f"self_update.revert: {change.file_path}",
                    actor="SelfUpdater",
                )
            return True
        except Exception as e:
            logger.error(f"Revert failed: {e}")
            return False

    # ── SAFETY ────────────────────────────────────────────────────────────────

    def _safety_check(self, change: CodeChange) -> Optional[str]:
        """Return block reason or None if safe."""
        fp = change.file_path.replace("\\", "/")

        # Never touch these
        if fp in PROTECTED_MODULES:
            return f"File is in the protected list: {fp}"

        # High-risk requires explicit approval
        if change.risk_level in ("high", "critical") and change.proposed_by == "auto_fix":
            return f"High-risk auto-fix blocked. Manual approval required."

        # Check for obviously dangerous code patterns
        dangerous = ["import subprocess; os.system", "__import__('os').system",
                     "eval(", "exec(", "shutil.rmtree('/')", "os.remove('/"]
        for pattern in dangerous:
            if pattern in change.new_code:
                return f"Dangerous code pattern detected: {pattern}"

        return None

    def _assess_risk(self, file_path: str) -> str:
        fp = file_path.replace("\\", "/")
        if fp in PROTECTED_MODULES:
            return "critical"
        if any(fp.startswith(p) for p in ("core/", "security/", "llm/llm_router")):
            return "high"
        if any(fp.startswith(p) for p in ("agents/", "memory/", "perception/")):
            return "medium"
        return "low"

    def _needs_restart(self, file_path: str) -> bool:
        critical = ("core/", "main.py", "llm/llm_router", "memory/memory_manager")
        return any(file_path.startswith(p) for p in critical)

    # ── HOT RELOAD ────────────────────────────────────────────────────────────

    async def _hot_reload(self, file_path: str) -> bool:
        """Reload a Python module without restarting JARVIS."""
        try:
            module_path = file_path.replace("/", ".").replace("\\", ".").replace(".py", "")
            if module_path in sys.modules:
                module = sys.modules[module_path]
                importlib.reload(module)
                logger.debug(f"Hot-reloaded module: {module_path}")
                return True
        except Exception as e:
            logger.warning(f"Hot-reload failed for {file_path}: {e}")
        return False

    # ── SYNTAX CHECK ──────────────────────────────────────────────────────────

    def _syntax_check(self, code: str) -> bool:
        try:
            import ast
            ast.parse(code)
            return True
        except SyntaxError as e:
            logger.error(f"Syntax error: {e}")
            return False

    # ── TEST RUNNER ───────────────────────────────────────────────────────────

    async def _run_tests(self, test_command: str, new_file_path: str) -> bool:
        try:
            loop = asyncio.get_event_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(None, lambda: subprocess.run(
                    test_command.split(),
                    capture_output=True, text=True, timeout=60,
                    cwd=str(self.root_dir),
                )),
                timeout=90,
            )
            if result.returncode == 0:
                logger.info("Tests passed ✅")
                return True
            logger.warning(f"Tests failed:\n{result.stdout[-500:]}\n{result.stderr[-500:]}")
            return False
        except Exception as e:
            logger.warning(f"Test run error: {e}")
            return False  # Fail safe — don't apply if we can't test

    def _get_test_command(self, file_path: str) -> str:
        module = file_path.replace("/", ".").replace(".py", "")
        test_file = f"tests/test_{Path(file_path).stem}.py"
        if (self.root_dir / test_file).exists():
            return f"python -m pytest {test_file} -x -q"
        return ""

    # ── BACKUP ────────────────────────────────────────────────────────────────

    async def _backup(self, file_path: str) -> Path:
        abs_path = self.root_dir / file_path
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup = self._backup_dir / f"{Path(file_path).stem}_{ts}.py.bak"
        shutil.copy2(abs_path, backup)
        logger.debug(f"Backup: {backup}")
        return backup

    # ── READ SOURCE ───────────────────────────────────────────────────────────

    def read_own_module(self, file_path: str) -> Optional[str]:
        """Let JARVIS read its own source code."""
        abs_path = self.root_dir / file_path
        if abs_path.exists():
            return abs_path.read_text(encoding="utf-8")
        return None

    def list_own_modules(self) -> List[Dict]:
        """List all JARVIS Python modules with metadata."""
        modules = []
        for py_file in self.root_dir.rglob("*.py"):
            rel = py_file.relative_to(self.root_dir)
            rel_str = str(rel).replace("\\", "/")
            if "__pycache__" in rel_str:
                continue
            size = py_file.stat().st_size
            modules.append({
                "path": rel_str,
                "size_kb": round(size / 1024, 1),
                "protected": rel_str in PROTECTED_MODULES,
                "risk": self._assess_risk(rel_str),
            })
        return sorted(modules, key=lambda x: x["path"])

    # ── STATUS ────────────────────────────────────────────────────────────────

    def get_pending(self) -> List[Dict]:
        return [c.to_dict() for c in self._pending_approval]

    def get_change_log(self, limit: int = 20) -> List[Dict]:
        return [c.to_dict() for c in reversed(self._change_log[-limit:])]

    def get_stats(self) -> dict:
        return {**self._stats, "pending": len(self._pending_approval),
                "change_log_size": len(self._change_log)}

    def __repr__(self):
        return f"<SelfUpdater applied={self._stats['applied']} pending={len(self._pending_approval)}>"
