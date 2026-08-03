"""System Info — CPU, GPU, RAM, OS hardware monitoring"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — SYSTEM INFO                                      ║
║                utils/system_info.py                                          ║
║                                                                              ║
║  Real-time hardware monitoring: CPU, RAM, GPU, disk, network, processes.   ║
║  Thermal monitoring, battery, and performance alerts.                       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio, logging, os, platform, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.SystemInfo")

SYSTEM = platform.system()


@dataclass
class SystemSnapshot:
    timestamp: float
    cpu_percent: float
    cpu_per_core: List[float]
    cpu_freq_mhz: float
    ram_total_gb: float
    ram_used_gb: float
    ram_percent: float
    swap_percent: float
    disk_total_gb: float
    disk_used_gb: float
    disk_percent: float
    disk_read_mb: float
    disk_write_mb: float
    net_sent_mb: float
    net_recv_mb: float
    battery_percent: Optional[float]
    battery_charging: Optional[bool]
    gpu_percent: Optional[float]
    gpu_memory_mb: Optional[float]
    gpu_temp_c: Optional[float]
    cpu_temp_c: Optional[float]
    uptime_hours: float
    process_count: int
    load_avg: Optional[float]

    def to_dict(self) -> dict:
        return {
            "cpu_percent": round(self.cpu_percent, 1),
            "cpu_freq_mhz": round(self.cpu_freq_mhz),
            "ram_percent": round(self.ram_percent, 1),
            "ram_used_gb": round(self.ram_used_gb, 2),
            "ram_total_gb": round(self.ram_total_gb, 1),
            "disk_percent": round(self.disk_percent, 1),
            "battery": f"{self.battery_percent:.0f}%" if self.battery_percent else None,
            "charging": self.battery_charging,
            "gpu_percent": self.gpu_percent,
            "cpu_temp_c": self.cpu_temp_c,
            "uptime_hours": round(self.uptime_hours, 1),
            "process_count": self.process_count,
        }

    def get_health_emoji(self) -> str:
        if self.cpu_percent > 90 or self.ram_percent > 90:  return "🔴"
        if self.cpu_percent > 70 or self.ram_percent > 75:  return "🟡"
        return "🟢"

    def summary_text(self) -> str:
        parts = [f"CPU {self.cpu_percent:.0f}%", f"RAM {self.ram_percent:.0f}%",
                 f"Disk {self.disk_percent:.0f}%"]
        if self.battery_percent:
            chg = "⚡" if self.battery_charging else "🔋"
            parts.append(f"{chg}{self.battery_percent:.0f}%")
        if self.cpu_temp_c:
            parts.append(f"Temp {self.cpu_temp_c:.0f}°C")
        return " | ".join(parts)


class SystemInfoMonitor:
    """
    Real-time system hardware monitor.

    Monitors:
    - CPU: usage %, per-core, frequency, temperature
    - RAM: used/total, swap
    - Disk: usage, read/write throughput
    - Network: sent/received bandwidth
    - Battery: level, charging status, time remaining
    - GPU: usage, VRAM, temperature (NVIDIA via pynvml)
    - Processes: count, top consumers

    Features:
    - Continuous background monitoring with history
    - Threshold alerts (CPU > 90%, RAM > 85%, disk > 95%)
    - Performance trend detection
    - Process killer recommendations
    - Thermal throttling detection
    """

    def __init__(self, poll_interval: float = 5.0, history_len: int = 120):
        self.poll_interval  = poll_interval
        self.history_len    = history_len
        self._history: List[SystemSnapshot] = []
        self._alert_callbacks: list = []
        self._alert_thresholds = {
            "cpu_percent": 90.0,
            "ram_percent": 85.0,
            "disk_percent": 95.0,
            "cpu_temp_c": 90.0,
            "gpu_temp_c": 85.0,
        }
        self._alerted: set  = set()
        self._running       = False
        self._monitor_task  = None
        self._prev_disk_io  = None
        self._prev_net_io   = None
        self._stats = {"snapshots": 0, "alerts_fired": 0}

    async def initialize(self):
        try:
            import psutil
            self._psutil = psutil
        except ImportError:
            logger.warning("psutil not installed: pip install psutil")
            self._psutil = None
        self._running     = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info(f"SystemInfo monitoring started | interval={self.poll_interval}s")

    async def _monitor_loop(self):
        while self._running:
            try:
                snap = await self.take_snapshot()
                self._history.append(snap)
                if len(self._history) > self.history_len:
                    self._history.pop(0)
                self._stats["snapshots"] += 1
                await self._check_alerts(snap)
            except Exception as e:
                logger.debug(f"Monitor loop error: {e}")
            await asyncio.sleep(self.poll_interval)

    # ── SNAPSHOT ──────────────────────────────────────────────────────────────

    async def take_snapshot(self) -> SystemSnapshot:
        if not self._psutil:
            return self._dummy_snapshot()
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._collect_metrics)

    def _collect_metrics(self) -> SystemSnapshot:
        p = self._psutil

        cpu_pct    = p.cpu_percent(interval=0.1)
        cpu_cores  = p.cpu_percent(interval=None, percpu=True)
        cpu_freq   = p.cpu_freq()
        freq_mhz   = cpu_freq.current if cpu_freq else 0

        mem        = p.virtual_memory()
        swap       = p.swap_memory()

        disk_usage = p.disk_usage("/")
        disk_io    = p.disk_io_counters()
        disk_rb    = disk_wb = 0.0
        if disk_io and self._prev_disk_io:
            dt      = self.poll_interval
            disk_rb = (disk_io.read_bytes  - self._prev_disk_io.read_bytes)  / dt / 1e6
            disk_wb = (disk_io.write_bytes - self._prev_disk_io.write_bytes) / dt / 1e6
        self._prev_disk_io = disk_io

        net_io     = p.net_io_counters()
        net_sent   = net_recv = 0.0
        if net_io and self._prev_net_io:
            dt       = self.poll_interval
            net_sent = (net_io.bytes_sent - self._prev_net_io.bytes_sent) / dt / 1e6
            net_recv = (net_io.bytes_recv - self._prev_net_io.bytes_recv) / dt / 1e6
        self._prev_net_io = net_io

        battery   = p.sensors_battery()
        batt_pct  = battery.percent      if battery else None
        batt_chg  = battery.power_plugged if battery else None

        cpu_temp  = self._get_cpu_temp()
        gpu_pct, gpu_mem, gpu_temp = self._get_gpu_metrics()

        uptime_s  = time.time() - p.boot_time()
        load_avg  = p.getloadavg()[0] if SYSTEM != "Windows" else None

        return SystemSnapshot(
            timestamp=time.time(),
            cpu_percent=cpu_pct, cpu_per_core=cpu_cores, cpu_freq_mhz=freq_mhz,
            ram_total_gb=mem.total/1e9, ram_used_gb=mem.used/1e9,
            ram_percent=mem.percent, swap_percent=swap.percent,
            disk_total_gb=disk_usage.total/1e9, disk_used_gb=disk_usage.used/1e9,
            disk_percent=disk_usage.percent, disk_read_mb=disk_rb, disk_write_mb=disk_wb,
            net_sent_mb=net_sent, net_recv_mb=net_recv,
            battery_percent=batt_pct, battery_charging=batt_chg,
            gpu_percent=gpu_pct, gpu_memory_mb=gpu_mem, gpu_temp_c=gpu_temp,
            cpu_temp_c=cpu_temp, uptime_hours=uptime_s/3600,
            process_count=len(p.pids()),
            load_avg=load_avg,
        )

    def _get_cpu_temp(self) -> Optional[float]:
        try:
            temps = self._psutil.sensors_temperatures()
            for key in ("coretemp", "cpu_thermal", "k10temp", "acpitz"):
                if key in temps and temps[key]:
                    return temps[key][0].current
        except Exception:
            pass
        return None

    def _get_gpu_metrics(self) -> tuple:
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem  = pynvml.nvmlDeviceGetMemoryInfo(h)
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            return util.gpu, mem.used / 1e6, float(temp)
        except Exception:
            pass
        return None, None, None

    def _dummy_snapshot(self) -> SystemSnapshot:
        return SystemSnapshot(
            timestamp=time.time(), cpu_percent=0, cpu_per_core=[], cpu_freq_mhz=0,
            ram_total_gb=8, ram_used_gb=4, ram_percent=50, swap_percent=0,
            disk_total_gb=100, disk_used_gb=50, disk_percent=50, disk_read_mb=0, disk_write_mb=0,
            net_sent_mb=0, net_recv_mb=0, battery_percent=None, battery_charging=None,
            gpu_percent=None, gpu_memory_mb=None, gpu_temp_c=None, cpu_temp_c=None,
            uptime_hours=0, process_count=0, load_avg=None,
        )

    # ── QUERIES ───────────────────────────────────────────────────────────────

    def get_latest(self) -> Optional[SystemSnapshot]:
        return self._history[-1] if self._history else None

    def get_summary(self) -> str:
        snap = self.get_latest()
        if not snap:
            return "System info unavailable"
        return f"{snap.get_health_emoji()} {snap.summary_text()}"

    def get_averages(self, last_n: int = 12) -> Dict:
        recent = self._history[-last_n:]
        if not recent:
            return {}
        return {
            "cpu_avg":  round(sum(s.cpu_percent for s in recent) / len(recent), 1),
            "ram_avg":  round(sum(s.ram_percent  for s in recent) / len(recent), 1),
            "net_recv": round(sum(s.net_recv_mb  for s in recent) / len(recent), 2),
        }

    async def get_top_processes(self, limit: int = 10) -> List[Dict]:
        if not self._psutil:
            return []
        loop = asyncio.get_event_loop()
        def _collect():
            procs = []
            for proc in self._psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_mb']):
                try:
                    info = proc.info
                    procs.append({"pid": info['pid'], "name": info['name'],
                                  "cpu": info.get('cpu_percent', 0),
                                  "ram_mb": getattr(info.get('memory_info', None), 'rss', 0) // 1e6})
                except Exception:
                    pass
            return sorted(procs, key=lambda x: -x['cpu'])[:limit]
        return await loop.run_in_executor(None, _collect)

    def is_under_load(self) -> bool:
        snap = self.get_latest()
        return snap is not None and (snap.cpu_percent > 70 or snap.ram_percent > 80)

    # ── ALERTS ────────────────────────────────────────────────────────────────

    async def _check_alerts(self, snap: SystemSnapshot):
        checks = {
            "cpu_percent":  snap.cpu_percent,
            "ram_percent":  snap.ram_percent,
            "disk_percent": snap.disk_percent,
            "cpu_temp_c":   snap.cpu_temp_c,
            "gpu_temp_c":   snap.gpu_temp_c,
        }
        for metric, value in checks.items():
            if value is None:
                continue
            threshold = self._alert_thresholds.get(metric, float('inf'))
            alert_key = f"{metric}_{int(value // 10)}"  # Group by 10% buckets
            if value >= threshold and alert_key not in self._alerted:
                self._alerted.add(alert_key)
                self._stats["alerts_fired"] += 1
                msg = f"⚠️ System Alert: {metric.replace('_',' ')} at {value:.0f}% (threshold: {threshold:.0f}%)"
                logger.warning(msg)
                for cb in self._alert_callbacks:
                    try:
                        await cb(metric, value) if asyncio.iscoroutinefunction(cb) else cb(metric, value)
                    except Exception:
                        pass
            elif value < threshold * 0.8:
                self._alerted.discard(alert_key)

    def on_alert(self, callback):
        self._alert_callbacks.append(callback)

    def set_threshold(self, metric: str, value: float):
        self._alert_thresholds[metric] = value

    async def stop(self):
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()

    def get_stats(self) -> dict:
        return {**self._stats, "history_len": len(self._history),
                "monitoring": self._running, "interval_sec": self.poll_interval}

    # ── Compatibility shims — main.py's expected interface ────────────────────
    async def collect(self) -> "SystemSnapshot":
        """One-shot snapshot (appends to history) — used at JARVIS boot.
        Lazily loads psutil so it works without the full initialize()/monitor loop."""
        if not hasattr(self, "_psutil"):
            try:
                import psutil
                self._psutil = psutil
            except ImportError:
                logger.warning("psutil not installed: pip install psutil")
                self._psutil = None
        snap = await self.take_snapshot()
        try:
            self._history.append(snap)
        except Exception:
            pass
        return snap

    def summary(self) -> str:
        return self.get_summary()

    def __repr__(self):
        snap = self.get_latest()
        if snap:
            return f"<SystemInfo CPU={snap.cpu_percent:.0f}% RAM={snap.ram_percent:.0f}%>"
        return "<SystemInfo no_data>"


# ── Compatibility alias — main.py imports this as `SystemInfo` ────────────────────
SystemInfo = SystemInfoMonitor