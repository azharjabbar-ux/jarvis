"""Helpers — Shared utility functions across all modules"""
"""JARVIS — Helpers | utils/helpers.py
Common utility functions used across all JARVIS modules.
"""
import asyncio, hashlib, json, logging, os, re, time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union
logger = logging.getLogger("JARVIS.Helpers")


# ── STRING UTILITIES ──────────────────────────────────────────────────────────

def truncate(text: str, max_len: int = 100, suffix: str = "...") -> str:
    return text[:max_len - len(suffix)] + suffix if len(text) > max_len else text

def clean_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.replace('\r', ' ').replace('\n', ' ')).strip()

def slugify(text: str) -> str:
    return re.sub(r'[^\w\s-]', '', text).strip().lower().replace(' ', '-')

def camel_to_snake(name: str) -> str:
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()

def extract_numbers(text: str) -> List[float]:
    return [float(n) for n in re.findall(r'-?\d+(?:\.\d+)?', text)]

def mask_sensitive(text: str) -> str:
    """Mask API keys, passwords, and email addresses in text."""
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    text = re.sub(r'\b[A-Za-z0-9]{32,}\b', '[TOKEN]', text)
    text = re.sub(r'(?i)(password|api_key|secret)["\s:=]+[^\s,}"]+', r'\1=[HIDDEN]', text)
    return text

def word_count(text: str) -> int:
    return len(text.split())

def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)   # Rough approximation: 4 chars per token

def extract_code_blocks(text: str) -> List[Tuple[str, str]]:
    """Extract (language, code) from markdown code blocks."""
    pattern = r"```(\w*)\n([\s\S]*?)```"
    return re.findall(pattern, text)

def strip_markdown(text: str) -> str:
    text = re.sub(r'```[\s\S]*?```', '', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'`(.+?)`', r'\1', text)
    text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*[-*]\s+', '', text, flags=re.MULTILINE)
    return text.strip()


# ── TIME UTILITIES ────────────────────────────────────────────────────────────

def human_time_delta(seconds: float) -> str:
    if seconds < 60:      return f"{int(seconds)}s"
    if seconds < 3600:    return f"{int(seconds//60)}m {int(seconds%60)}s"
    if seconds < 86400:   return f"{int(seconds//3600)}h {int((seconds%3600)//60)}m"
    days = int(seconds // 86400)
    return f"{days}d {int((seconds % 86400) // 3600)}h"

def human_timestamp(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

def time_of_day(hour: int = None) -> str:
    hour = hour if hour is not None else datetime.now().hour
    if 5 <= hour < 12:  return "morning"
    if 12 <= hour < 17: return "afternoon"
    if 17 <= hour < 21: return "evening"
    return "night"

def is_work_hours(start: int = 9, end: int = 18) -> bool:
    now  = datetime.now()
    return now.weekday() < 5 and start <= now.hour < end

def parse_time_expression(text: str) -> Optional[datetime]:
    """Parse time expressions like 'tomorrow', 'in 2 hours', 'next Monday'."""
    text  = text.lower().strip()
    now   = datetime.now()
    if "now" in text:        return now
    if "tomorrow" in text:   return (now + timedelta(days=1)).replace(hour=9, minute=0)
    if "tonight" in text:    return now.replace(hour=20, minute=0)
    m = re.search(r'in\s+(\d+)\s+(minute|hour|day|week)', text)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = {"minute": timedelta(minutes=n), "hour": timedelta(hours=n),
                  "day": timedelta(days=n), "week": timedelta(weeks=n)}
        return now + delta.get(unit, timedelta(hours=n))
    # Try HH:MM
    m = re.search(r'(\d{1,2}):(\d{2})\s*(am|pm)?', text)
    if m:
        h, mn = int(m.group(1)), int(m.group(2))
        ampm = m.group(3)
        if ampm == "pm" and h < 12: h += 12
        return now.replace(hour=h, minute=mn, second=0, microsecond=0)
    return None


# ── DATA UTILITIES ────────────────────────────────────────────────────────────

def flatten_dict(d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def deep_merge(base: Dict, override: Dict) -> Dict:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

def safe_json_loads(text: str, default: Any = None) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default

def chunk_list(lst: List, chunk_size: int) -> List[List]:
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

def unique_list(lst: List) -> List:
    seen, result = set(), []
    for item in lst:
        key = str(item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result

def human_size(size_bytes: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"

def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))

def percentage(part: float, total: float, decimals: int = 1) -> float:
    return round(part / max(1, total) * 100, decimals)

def hash_string(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# ── ASYNC UTILITIES ───────────────────────────────────────────────────────────

async def retry_async(func, max_retries: int = 3, delay: float = 1.0,
                       backoff: float = 2.0, exceptions=(Exception,)):
    """Retry an async function with exponential backoff."""
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return await func()
        except exceptions as e:
            last_exc = e
            if attempt < max_retries:
                await asyncio.sleep(delay * (backoff ** attempt))
    raise last_exc

async def run_with_timeout(coro, timeout_sec: float, default=None):
    try:
        return await asyncio.wait_for(coro, timeout=timeout_sec)
    except asyncio.TimeoutError:
        return default

def run_sync(coro):
    """Run an async coroutine from sync code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ── FILE UTILITIES ────────────────────────────────────────────────────────────

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def safe_write(path: str, content: str, encoding: str = "utf-8") -> bool:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding=encoding) as f:
            f.write(content)
        return True
    except Exception as e:
        logger.error(f"Safe write failed: {e}")
        return False

def safe_read(path: str, default: str = "", encoding: str = "utf-8") -> str:
    try:
        with open(path, encoding=encoding, errors="replace") as f:
            return f.read()
    except Exception:
        return default

def get_file_age_hours(path: str) -> float:
    if not os.path.exists(path):
        return float('inf')
    return (time.time() - os.path.getmtime(path)) / 3600


# ── NATURAL LANGUAGE HELPERS ──────────────────────────────────────────────────

def pluralize(word: str, count: int) -> str:
    if count == 1:
        return f"1 {word}"
    irregular = {"person": "people", "child": "children", "mouse": "mice"}
    plural    = irregular.get(word, word + ("es" if word.endswith(("s","x","z","ch","sh")) else "s"))
    return f"{count} {plural}"

def list_to_sentence(items: List[str], connector: str = "and") -> str:
    if not items:    return ""
    if len(items) == 1: return items[0]
    if len(items) == 2: return f"{items[0]} {connector} {items[1]}"
    return ", ".join(items[:-1]) + f", {connector} {items[-1]}"

def ordinal(n: int) -> str:
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    if 11 <= n % 100 <= 13:
        suffix = "th"
    return f"{n}{suffix}"