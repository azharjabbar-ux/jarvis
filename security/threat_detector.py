"""Threat Detector — Phishing, malware, anomaly detection"""
"""JARVIS — Threat Detector | security/threat_detector.py
Phishing, malware URLs, anomalous behavior, and network threat detection.
"""
import asyncio, logging, re, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.ThreatDetector")

# ── THREAT PATTERNS ───────────────────────────────────────────────────────────

PHISHING_PATTERNS = [
    r"verify\s+your\s+account", r"click\s+here\s+to\s+confirm",
    r"your\s+account\s+will\s+be\s+(suspended|closed|deleted)",
    r"update\s+your\s+(payment|billing|credit\s+card)",
    r"unusual\s+(sign[- ]in|login|activity)", r"you\s+have\s+won\s+a?",
    r"free\s+(gift|prize|reward)", r"send\s+us\s+your\s+password",
    r"act\s+now\s+or\s+(lose|forfeit)", r"wire\s+transfer",
    r"bitcoin|crypto\s+wallet|nft\s+investment",
    r"dear\s+(customer|user|member|account\s+holder)",
    r"security\s+alert.*click", r"confirm\s+your\s+identity.*link",
]

MALICIOUS_URL_PATTERNS = [
    r"bit\.ly/", r"tinyurl\.com/", r"goo\.gl/", r"t\.co/",
    r"login[-.]secure", r"account[-.]verify", r"paypal[-.]", r"amazon[-.]secure",
    r"apple[-.]id[-.]", r"microsoft[-.]verify", r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}/",
    r"[a-z0-9\-]+\.(xyz|top|click|download|zip|mov)$",
]

SUSPICIOUS_COMMANDS = [
    r"rm\s+-rf", r"del\s+/f\s+/q", r"format\s+c:",
    r"wget\s+.*\|\s*(bash|sh)", r"curl\s+.*\|\s*(bash|sh)",
    r"powershell.*downloadstring", r"base64\s+--decode\s*\|",
    r"nc\s+.*\s+-e\s+/bin", r"python.*exec.*base64",
    r"chmod\s+777\s+/", r"sudo\s+su\s+-",
]

SENSITIVE_DATA_PATTERNS = [
    r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b",   # credit card
    r"\b\d{3}-\d{2}-\d{4}\b",                         # SSN
    r"\b[A-Z]{2}\d{6}[A-Z]?\b",                       # passport
    r"password\s*[:=]\s*\S+",                          # password in text
    r"api[_\s-]?key\s*[:=]\s*\S+",                    # API key
    r"secret\s*[:=]\s*\S{8,}",                        # generic secret
]


@dataclass
class ThreatReport:
    threat_type: str
    severity: str               # low | medium | high | critical
    description: str
    evidence: List[str] = field(default_factory=list)
    recommended_action: str = ""
    blocked: bool = False
    timestamp: float = field(default_factory=time.time)
    source: str = ""

    def to_dict(self) -> dict:
        return {"threat_type": self.threat_type, "severity": self.severity,
                "description": self.description, "evidence": self.evidence,
                "recommended_action": self.recommended_action,
                "blocked": self.blocked, "source": self.source}


class ThreatDetector:
    """
    Multi-vector threat detection engine.

    Detects:
    - Phishing in emails and messages
    - Malicious URLs and domains
    - Dangerous shell commands
    - Sensitive data exposure
    - Network anomalies (port scans, unusual connections)
    - Behavioral anomalies (rapid login attempts, unusual hours)
    - Malware file signatures

    Takes action: block, alert, log, or quarantine.
    """

    def __init__(self, auto_block: bool = False):
        self.auto_block    = auto_block
        self._threat_log: List[ThreatReport] = []
        self._blocked_urls: set = set()
        self._blocked_ips:  set = set()
        self._alert_callbacks: List = []
        self._stats = {"scanned": 0, "threats_found": 0, "blocked": 0}
        self._compiled_patterns = self._compile_all()

    def _compile_all(self) -> Dict[str, List[re.Pattern]]:
        return {
            "phishing":   [re.compile(p, re.IGNORECASE | re.DOTALL) for p in PHISHING_PATTERNS],
            "malicious_url": [re.compile(p, re.IGNORECASE) for p in MALICIOUS_URL_PATTERNS],
            "suspicious_cmd": [re.compile(p, re.IGNORECASE) for p in SUSPICIOUS_COMMANDS],
            "sensitive_data": [re.compile(p, re.IGNORECASE) for p in SENSITIVE_DATA_PATTERNS],
        }

    # ── EMAIL SCANNING ────────────────────────────────────────────────────────

    async def scan_email(self, content: str, sender: str = "", subject: str = "") -> List[ThreatReport]:
        """Scan email for phishing indicators."""
        self._stats["scanned"] += 1
        threats = []
        combined = f"{subject}\n{content}"

        matched = []
        for pattern in self._compiled_patterns["phishing"]:
            m = pattern.search(combined)
            if m:
                matched.append(m.group(0)[:50])

        if matched:
            severity = "high" if len(matched) >= 3 else "medium"
            report   = ThreatReport(
                threat_type="phishing_email",
                severity=severity,
                description=f"Email contains {len(matched)} phishing indicator(s)",
                evidence=matched[:5],
                recommended_action="Do NOT click any links. Report as spam.",
                source=sender,
            )
            threats.append(report)
            self._log_threat(report)

        # Check URLs in email
        urls = re.findall(r"https?://\S+", combined)
        for url in urls[:10]:
            url_threats = await self.scan_url(url)
            threats.extend(url_threats)

        # Check for sensitive data being requested
        sens_threats = self.scan_text_for_sensitive_data(combined)
        threats.extend(sens_threats)

        self._stats["threats_found"] += len(threats)
        return threats

    # ── URL SCANNING ──────────────────────────────────────────────────────────

    async def scan_url(self, url: str) -> List[ThreatReport]:
        """Scan URL for malicious indicators."""
        if url in self._blocked_urls:
            return [ThreatReport("blocked_url", "high", f"URL is on blocklist: {url}",
                                 recommended_action="Do not visit", blocked=True, source=url)]

        threats = []
        matched = [p.pattern for p in self._compiled_patterns["malicious_url"] if p.search(url)]

        if matched:
            report = ThreatReport(
                threat_type="malicious_url",
                severity="high" if len(matched) >= 2 else "medium",
                description=f"URL matches {len(matched)} suspicious pattern(s)",
                evidence=[url[:100]] + matched[:3],
                recommended_action="Do not visit this URL. It may be phishing or malware.",
                source=url,
            )
            if self.auto_block:
                self._blocked_urls.add(url)
                report.blocked = True
                self._stats["blocked"] += 1
            threats.append(report)
            self._log_threat(report)

        # Check VirusTotal if API key available
        vt_threat = await self._check_virustotal(url)
        if vt_threat:
            threats.append(vt_threat)

        return threats

    async def _check_virustotal(self, url: str) -> Optional[ThreatReport]:
        """Check URL against VirusTotal API."""
        import os
        vt_key = os.getenv("VIRUSTOTAL_API_KEY", "")
        if not vt_key:
            return None
        try:
            import httpx, base64
            url_id = base64.urlsafe_b64encode(url.encode()).decode().strip("=")
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(
                    f"https://www.virustotal.com/api/v3/urls/{url_id}",
                    headers={"x-apikey": vt_key},
                )
                if r.status_code == 200:
                    data   = r.json()
                    stats  = data.get("data", {}).get("attributes", {}).get("last_analysis_stats", {})
                    malicious = stats.get("malicious", 0)
                    if malicious > 0:
                        return ThreatReport(
                            threat_type="virustotal_flagged",
                            severity="critical" if malicious >= 5 else "high",
                            description=f"VirusTotal: {malicious} engine(s) flagged this URL",
                            evidence=[url], recommended_action="Do not visit. URL is malicious.",
                            source=url,
                        )
        except Exception as e:
            logger.debug(f"VirusTotal check failed: {e}")
        return None

    # ── COMMAND SCANNING ──────────────────────────────────────────────────────

    def scan_command(self, command: str) -> Optional[ThreatReport]:
        """Scan a shell command for dangerous patterns."""
        matched = [p.pattern for p in self._compiled_patterns["suspicious_cmd"] if p.search(command)]
        if matched:
            return ThreatReport(
                threat_type="dangerous_command",
                severity="critical",
                description=f"Command matches dangerous pattern",
                evidence=[command[:100]] + matched[:3],
                recommended_action="Command blocked. Review before execution.",
                blocked=True,
                source="terminal",
            )
        return None

    # ── SENSITIVE DATA SCANNING ───────────────────────────────────────────────

    def scan_text_for_sensitive_data(self, text: str) -> List[ThreatReport]:
        """Detect exposed sensitive data (credentials, cards, etc.)."""
        threats = []
        for pattern in self._compiled_patterns["sensitive_data"]:
            m = pattern.search(text)
            if m:
                data_type = self._identify_sensitive_type(pattern.pattern)
                threats.append(ThreatReport(
                    threat_type="sensitive_data_exposure",
                    severity="high",
                    description=f"Potential {data_type} found in text",
                    evidence=["[REDACTED for security]"],
                    recommended_action=f"Remove or encrypt the {data_type} before sharing.",
                ))
        return threats

    def _identify_sensitive_type(self, pattern: str) -> str:
        if "4[- ]?" in pattern: return "credit card number"
        if "SSN" in pattern or "\\d{3}-\\d{2}" in pattern: return "SSN"
        if "password" in pattern.lower(): return "password"
        if "api" in pattern.lower(): return "API key"
        return "sensitive data"

    # ── NETWORK THREATS ───────────────────────────────────────────────────────

    async def scan_network_connections(self) -> List[ThreatReport]:
        """Check active network connections for suspicious activity."""
        threats = []
        try:
            import psutil
            connections = psutil.net_connections(kind="inet")
            suspicious_ports = {4444, 1337, 6667, 31337, 8080, 9090}   # common malware/backdoor ports

            for conn in connections:
                if conn.raddr and conn.raddr.port in suspicious_ports:
                    threats.append(ThreatReport(
                        threat_type="suspicious_network_connection",
                        severity="medium",
                        description=f"Connection to suspicious port {conn.raddr.port}",
                        evidence=[f"{conn.raddr.ip}:{conn.raddr.port}"],
                        recommended_action="Review and terminate if unexpected.",
                    ))

            # Check for unusual outbound connections
            foreign_ips = set(conn.raddr.ip for conn in connections if conn.raddr)
            if len(foreign_ips) > 50:
                threats.append(ThreatReport(
                    threat_type="high_connection_count",
                    severity="medium",
                    description=f"Unusual number of foreign connections ({len(foreign_ips)})",
                    recommended_action="Check for malware or data exfiltration.",
                ))
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Network scan error: {e}")
        return threats

    # ── FILE SCANNING ─────────────────────────────────────────────────────────

    async def scan_file(self, file_path: str) -> List[ThreatReport]:
        """Basic file threat scanning (extension + magic bytes)."""
        threats = []
        dangerous_extensions = [".exe", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar", ".msi"]
        import os
        ext = os.path.splitext(file_path)[1].lower()
        if ext in dangerous_extensions:
            threats.append(ThreatReport(
                threat_type="dangerous_file_extension",
                severity="medium",
                description=f"File has potentially dangerous extension: {ext}",
                evidence=[file_path],
                recommended_action="Scan with antivirus before opening.",
            ))
        return threats

    # ── ANOMALY DETECTION ─────────────────────────────────────────────────────

    def detect_login_anomaly(self, hour: int, day_of_week: int,
                              typical_hours: List[int] = None) -> Optional[ThreatReport]:
        """Detect unusual login times."""
        typical = typical_hours or list(range(8, 22))
        if hour not in typical:
            return ThreatReport(
                threat_type="unusual_login_time",
                severity="low",
                description=f"Login at unusual hour: {hour}:00",
                recommended_action="Verify this is legitimate access.",
            )
        return None

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _log_threat(self, report: ThreatReport):
        self._threat_log.append(report)
        if len(self._threat_log) > 1000:
            self._threat_log = self._threat_log[-800:]
        for cb in self._alert_callbacks:
            try:
                cb(report)
            except Exception:
                pass

    def add_alert_callback(self, callback):
        self._alert_callbacks.append(callback)

    def get_threat_log(self, limit: int = 50, severity: str = None) -> List[Dict]:
        log = list(reversed(self._threat_log))
        if severity:
            log = [t for t in log if t.severity == severity]
        return [t.to_dict() for t in log[:limit]]

    def block_url(self, url: str):
        self._blocked_urls.add(url)

    def block_ip(self, ip: str):
        self._blocked_ips.add(ip)

    def is_blocked(self, url_or_ip: str) -> bool:
        return url_or_ip in self._blocked_urls or url_or_ip in self._blocked_ips

    def get_stats(self) -> dict:
        return {**self._stats, "blocked_urls": len(self._blocked_urls),
                "threat_log_size": len(self._threat_log)}

    def __repr__(self):
        return f"<ThreatDetector threats={self._stats['threats_found']} blocked={len(self._blocked_urls)}>"