"""DevOps Agent — Server monitoring, logs, deploy pipelines"""
"""JARVIS — DevOps Agent | agents/devops_agent.py
Server monitoring, log analysis, deployment pipelines, SSH, Docker.
"""
import asyncio, logging, os, subprocess
from typing import Any, Dict
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.DevOpsAgent")


class DevOpsAgent(BaseAgent):
    name = "devops"
    description = "Server monitoring, logs, deployments, Docker, SSH"
    supported_actions = ["devops_deploy", "devops_logs", "devops_monitor",
                         "devops_ssh", "devops_docker", "devops_health"]

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "devops_deploy":  self._deploy,
            "devops_logs":    self._analyze_logs,
            "devops_monitor": self._monitor_servers,
            "devops_ssh":     self._ssh_command,
            "devops_docker":  self._docker_ops,
            "devops_health":  self._server_health,
        }
        return await dispatch[action](payload)

    async def _deploy(self, payload: Dict) -> Dict:
        if not await self.check_permission("devops_deploy", "high"):
            return self.fail("Permission denied for deployment")
        service = payload.get("service", "")
        env     = payload.get("environment", "staging")
        script  = payload.get("script", "")
        if script:
            result = subprocess.run(script, shell=True, capture_output=True, text=True, timeout=120)
            return self.ok(
                text=f"{'✅' if result.returncode == 0 else '❌'} Deploy to {env}:\n```\n{result.stdout or result.stderr}\n```",
                data={"returncode": result.returncode, "output": result.stdout},
            )
        return self.ok(text=f"Deploy script not provided. Configure deploy script for {service}@{env}")

    async def _analyze_logs(self, payload: Dict) -> Dict:
        log_path = payload.get("log_path", "/var/log/syslog")
        lines    = int(payload.get("lines", 100))
        keyword  = payload.get("keyword", "error")
        try:
            result = subprocess.run(["tail", "-n", str(lines), log_path], capture_output=True, text=True, timeout=10)
            log_content = result.stdout or result.stderr
            filtered = [l for l in log_content.split("\n") if keyword.lower() in l.lower()]
            if filtered:
                prompt  = f"Analyze these log entries and identify issues:\n{''.join(filtered[:50])}"
                analysis = await self.llm_complete(prompt, max_tokens=600)
                return self.ok(
                    text=f"**Log Analysis ({len(filtered)} {keyword} entries):**\n{analysis}",
                    data={"errors_found": len(filtered), "log_path": log_path},
                )
            return self.ok(text=f"✅ No '{keyword}' entries in last {lines} lines of {log_path}")
        except FileNotFoundError:
            return self.fail(f"Log file not found: {log_path}")
        except Exception as e:
            return self.fail(str(e))

    async def _monitor_servers(self, payload: Dict) -> Dict:
        try:
            import psutil
            cpu   = psutil.cpu_percent(interval=1)
            ram   = psutil.virtual_memory()
            disk  = psutil.disk_usage("/")
            net   = psutil.net_io_counters()
            report = (
                f"**System Health Monitor**\n"
                f"CPU:  {cpu:.1f}% {'🔴' if cpu > 90 else '🟡' if cpu > 70 else '🟢'}\n"
                f"RAM:  {ram.percent:.1f}% ({ram.used // (1024**3):.1f}GB / {ram.total // (1024**3):.1f}GB)\n"
                f"Disk: {disk.percent:.1f}% ({disk.used // (1024**3):.1f}GB / {disk.total // (1024**3):.1f}GB)\n"
                f"Net:  ↑{net.bytes_sent // (1024**2):.1f}MB ↓{net.bytes_recv // (1024**2):.1f}MB"
            )
            alerts = []
            if cpu > 90:   alerts.append("CPU critical")
            if ram.percent > 85: alerts.append("RAM high")
            if disk.percent > 90: alerts.append("Disk nearly full")
            if alerts:
                report += f"\n\n⚠️ **Alerts:** {', '.join(alerts)}"
            return self.ok(text=report, data={"cpu": cpu, "ram": ram.percent, "disk": disk.percent})
        except ImportError:
            return self.fail("psutil not installed")

    async def _ssh_command(self, payload: Dict) -> Dict:
        host    = payload.get("host", "")
        user    = payload.get("user", os.getenv("SSH_USER", ""))
        command = payload.get("command", "uptime")
        key     = payload.get("key_path", os.path.expanduser("~/.ssh/id_rsa"))
        if not host:
            return self.fail("No SSH host specified")
        if not await self.check_permission("devops_ssh", "high"):
            return self.fail("Permission denied for SSH")
        try:
            import paramiko
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(host, username=user, key_filename=key, timeout=15)
            _, stdout, stderr = client.exec_command(command)
            output = stdout.read().decode() or stderr.read().decode()
            client.close()
            return self.ok(text=f"SSH [{user}@{host}] $ {command}\n```\n{output}\n```", data={"output": output})
        except ImportError:
            return self.fail("paramiko not installed. Run: pip install paramiko")
        except Exception as e:
            return self.fail(f"SSH failed: {e}")

    async def _docker_ops(self, payload: Dict) -> Dict:
        operation = payload.get("operation", "ps")
        container = payload.get("container", "")
        cmd_map   = {
            "ps":      ["docker", "ps", "--format", "table {{.Names}}\t{{.Status}}\t{{.Ports}}"],
            "logs":    ["docker", "logs", "--tail", "50", container] if container else ["docker", "ps"],
            "restart": ["docker", "restart", container] if container else None,
            "stop":    ["docker", "stop", container] if container else None,
            "images":  ["docker", "images", "--format", "table {{.Repository}}\t{{.Tag}}\t{{.Size}}"],
        }
        cmd = cmd_map.get(operation)
        if not cmd:
            return self.fail(f"Unknown Docker operation: {operation}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            output = result.stdout or result.stderr
            return self.ok(text=f"**Docker {operation}:**\n```\n{output}\n```", data={"output": output})
        except Exception as e:
            return self.fail(str(e))

    async def _server_health(self, payload: Dict) -> Dict:
        return await self._monitor_servers(payload)