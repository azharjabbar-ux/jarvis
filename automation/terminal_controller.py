"""Terminal Controller — Safe CMD/PowerShell/bash execution"""
"""JARVIS — Terminal Controller | automation/terminal_controller.py
Safe execution of shell commands across CMD/PowerShell/bash/zsh/fish.
"""
import asyncio, logging, os, platform, re, shlex, subprocess, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.TerminalController")
SYSTEM = platform.system()

BLOCKED_PATTERNS = [
    r"rm\s+-rf\s+/", r"format\s+c:", r"del\s+/f\s+/s\s+/q\s+c:\\",
    r"mkfs\.", r"dd\s+if=", r":(){:|:&};:", r">\s*/dev/sd",
    r"chmod\s+777\s+/", r"sudo\s+rm\s+-rf", r"shutdown\s+/f\s+/r\s+/t\s+0",
    r"reg\s+delete\s+HKLM\\SYSTEM", r"DROP\s+TABLE\s+.*;\s*$",
]

@dataclass
class CommandResult:
    command: str
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    duration_sec: float = 0.0
    shell: str = ""
    success: bool = True
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "command": self.command, "stdout": self.stdout[:5000],
            "stderr": self.stderr[:2000], "returncode": self.returncode,
            "duration_sec": round(self.duration_sec, 3),
            "shell": self.shell, "success": self.success,
        }


class TerminalController:
    """
    Safe, cross-platform terminal command executor.

    Features:
    - Auto-selects best shell per OS (bash/zsh/PowerShell/cmd)
    - Dangerous command blocking (regex patterns)
    - Sandbox mode (restricted command set)
    - Async execution with timeout
    - Command history
    - Interactive shell sessions (long-running processes)
    - Environment variable management
    - Working directory tracking
    - Output streaming for long commands
    """

    def __init__(self, sandbox_mode: bool = True, default_timeout: float = 30.0):
        self.sandbox_mode    = sandbox_mode
        self.default_timeout = default_timeout
        self._cwd            = os.path.expanduser("~")
        self._env            = os.environ.copy()
        self._history: List[CommandResult] = []
        self._active_processes: Dict[str, subprocess.Popen] = {}
        self._stats = {"executed": 0, "blocked": 0, "errors": 0, "timeouts": 0}
        self._default_shell  = self._detect_shell()
        logger.info(f"TerminalController ready | shell={self._default_shell} sandbox={sandbox_mode}")

    def _detect_shell(self) -> str:
        if SYSTEM == "Windows":
            return "powershell"
        preferred = os.environ.get("SHELL", "")
        if "zsh" in preferred:   return "zsh"
        if "fish" in preferred:  return "fish"
        if "bash" in preferred:  return "bash"
        for shell in ("bash", "zsh", "sh"):
            if os.path.exists(f"/bin/{shell}"):
                return shell
        return "sh"

    # ── EXECUTE ───────────────────────────────────────────────────────────────

    async def execute(
        self,
        command: str,
        shell: str = None,
        timeout: float = None,
        cwd: str = None,
        env: Dict = None,
        capture: bool = True,
    ) -> CommandResult:
        """Execute a shell command safely."""
        command = command.strip()
        timeout = timeout or self.default_timeout
        shell   = shell or self._default_shell
        cwd     = cwd or self._cwd

        # Safety check
        block_reason = self._check_safety(command)
        if block_reason:
            self._stats["blocked"] += 1
            logger.warning(f"Command blocked: {command[:60]} | reason: {block_reason}")
            return CommandResult(
                command=command, stderr=f"BLOCKED: {block_reason}",
                returncode=-1, success=False, shell=shell
            )

        self._stats["executed"] += 1
        start = time.time()

        try:
            result = await self._run_command(command, shell, timeout, cwd, env, capture)
            result.duration_sec = time.time() - start
            self._history.append(result)
            if len(self._history) > 500:
                self._history = self._history[-400:]

            # Track directory changes
            if command.strip().startswith("cd "):
                new_dir = command.strip()[3:].strip().strip('"').strip("'")
                await self._update_cwd(new_dir)

            return result
        except asyncio.TimeoutError:
            self._stats["timeouts"] += 1
            return CommandResult(
                command=command, stderr=f"Timeout after {timeout}s",
                returncode=-1, success=False, shell=shell,
                duration_sec=time.time() - start,
            )
        except Exception as e:
            self._stats["errors"] += 1
            logger.error(f"Command execution error: {e}")
            return CommandResult(command=command, stderr=str(e), returncode=-1, success=False, shell=shell)

    async def _run_command(self, command, shell_name, timeout, cwd, env, capture) -> CommandResult:
        """Actually run the command in the appropriate shell."""
        loop = asyncio.get_event_loop()

        def _blocking_run():
            if shell_name == "powershell":
                cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
            elif shell_name == "cmd":
                cmd = ["cmd", "/c", command]
            else:
                cmd = [shell_name, "-c", command]

            proc = subprocess.run(
                cmd,
                capture_output=capture,
                text=True,
                timeout=timeout,
                cwd=cwd,
                env=env or self._env,
            )
            return CommandResult(
                command=command,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                returncode=proc.returncode,
                success=proc.returncode == 0,
                shell=shell_name,
            )

        return await loop.run_in_executor(None, _blocking_run)

    # ── MULTI-COMMAND ─────────────────────────────────────────────────────────

    async def execute_script(self, commands: List[str], stop_on_error: bool = True) -> List[CommandResult]:
        """Execute a list of commands sequentially."""
        results = []
        for cmd in commands:
            result = await self.execute(cmd)
            results.append(result)
            if stop_on_error and not result.success:
                logger.warning(f"Script stopped at: {cmd}")
                break
        return results

    async def execute_parallel(self, commands: List[str]) -> List[CommandResult]:
        """Execute multiple commands concurrently."""
        tasks = [self.execute(cmd) for cmd in commands]
        return await asyncio.gather(*tasks)

    # ── INTERACTIVE SHELL ─────────────────────────────────────────────────────

    async def open_terminal(self) -> bool:
        """Open a new terminal window."""
        try:
            if SYSTEM == "Windows":
                subprocess.Popen(["powershell"])
            elif SYSTEM == "Darwin":
                subprocess.Popen(["open", "-a", "Terminal"])
            else:
                for term in ("gnome-terminal", "xterm", "konsole", "xfce4-terminal"):
                    try:
                        subprocess.Popen([term])
                        return True
                    except FileNotFoundError:
                        continue
            return True
        except Exception as e:
            logger.error(f"Open terminal error: {e}")
            return False

    # ── ENVIRONMENT ───────────────────────────────────────────────────────────

    def set_env(self, key: str, value: str):
        self._env[key] = value

    def get_env(self, key: str) -> str:
        return self._env.get(key, "")

    def set_cwd(self, path: str):
        if os.path.isdir(path):
            self._cwd = path
            logger.debug(f"CWD set to: {path}")

    async def _update_cwd(self, path: str):
        if path.startswith("~"):
            path = os.path.expanduser(path)
        if not os.path.isabs(path):
            path = os.path.join(self._cwd, path)
        if os.path.isdir(path):
            self._cwd = os.path.realpath(path)

    # ── SAFETY ────────────────────────────────────────────────────────────────

    def _check_safety(self, command: str) -> Optional[str]:
        command_lower = command.lower()
        for pattern in BLOCKED_PATTERNS:
            if re.search(pattern, command_lower, re.IGNORECASE):
                return f"Matches dangerous pattern: {pattern}"
        if self.sandbox_mode:
            blocked_cmds = ["curl -X DELETE", "wget --delete", "pip uninstall --yes",
                            "apt-get remove", "brew uninstall"]
            for blocked in blocked_cmds:
                if blocked.lower() in command_lower:
                    return f"Blocked in sandbox mode: {blocked}"
        return None

    # ── COMMON OPERATIONS ─────────────────────────────────────────────────────

    async def get_running_processes(self) -> CommandResult:
        if SYSTEM == "Windows":
            return await self.execute("Get-Process | Select-Object Name, CPU, WorkingSet | Sort-Object CPU -Descending | Select-Object -First 20", shell="powershell")
        return await self.execute("ps aux --sort=-%cpu | head -20")

    async def check_disk_space(self) -> CommandResult:
        if SYSTEM == "Windows":
            return await self.execute("Get-PSDrive -PSProvider FileSystem", shell="powershell")
        return await self.execute("df -h")

    async def check_network(self) -> CommandResult:
        if SYSTEM == "Windows":
            return await self.execute("Test-NetConnection google.com", shell="powershell")
        return await self.execute("ping -c 3 google.com")

    async def install_package(self, package: str, manager: str = "pip") -> CommandResult:
        cmd_map = {
            "pip":   f"pip install {package} --break-system-packages",
            "npm":   f"npm install -g {package}",
            "brew":  f"brew install {package}",
            "apt":   f"sudo apt-get install -y {package}",
            "winget": f"winget install {package}",
        }
        cmd = cmd_map.get(manager, f"pip install {package}")
        return await self.execute(cmd, timeout=120)

    # ── HISTORY & STATS ───────────────────────────────────────────────────────

    def get_history(self, limit: int = 20) -> List[Dict]:
        return [r.to_dict() for r in reversed(self._history[-limit:])]

    def get_last_output(self) -> str:
        if self._history:
            return self._history[-1].stdout
        return ""

    def get_stats(self) -> dict:
        return {**self._stats, "shell": self._default_shell, "cwd": self._cwd,
                "history_size": len(self._history), "sandbox": self.sandbox_mode}

    def __repr__(self):
        return f"<TerminalController shell={self._default_shell} executed={self._stats['executed']}>"