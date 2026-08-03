"""API Clients — Reusable HTTP clients for all external APIs"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — API CLIENTS                                      ║
║                utils/api_clients.py                                          ║
║                                                                              ║
║  Centralized, reusable async HTTP clients for all external APIs.            ║
║  Built-in retry, rate limiting, auth management, and response caching.      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio, hashlib, json, logging, os, time
from typing import Any, Dict, List, Optional, Tuple
logger = logging.getLogger("JARVIS.APIClients")


class RateLimiter:
    """Token bucket rate limiter."""
    def __init__(self, calls_per_minute: int):
        self._max        = calls_per_minute
        self._calls: List[float] = []

    async def acquire(self):
        now    = time.time()
        cutoff = now - 60
        self._calls = [t for t in self._calls if t > cutoff]
        if len(self._calls) >= self._max:
            sleep_time = self._calls[0] - cutoff
            await asyncio.sleep(sleep_time + 0.1)
        self._calls.append(time.time())


class ResponseCache:
    """Simple TTL-based response cache."""
    def __init__(self, ttl_sec: float = 300):
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._ttl   = ttl_sec

    def get(self, key: str) -> Optional[Any]:
        if key in self._cache:
            ts, value = self._cache[key]
            if time.time() - ts < self._ttl:
                return value
            del self._cache[key]
        return None

    def set(self, key: str, value: Any):
        self._cache[key] = (time.time(), value)
        # Prune old entries
        if len(self._cache) > 500:
            now     = time.time()
            self._cache = {k: v for k, v in self._cache.items() if now - v[0] < self._ttl}

    def cache_key(self, *args) -> str:
        return hashlib.md5(json.dumps(args, sort_keys=True).encode()).hexdigest()


class BaseAPIClient:
    """Base async HTTP client with retry, rate limiting, caching."""

    def __init__(self, base_url: str = "", api_key: str = "",
                  timeout: float = 10.0, calls_per_minute: int = 60,
                  cache_ttl: float = 300):
        self.base_url    = base_url.rstrip("/")
        self.api_key     = api_key
        self.timeout     = timeout
        self._limiter    = RateLimiter(calls_per_minute)
        self._cache      = ResponseCache(ttl_sec=cache_ttl)
        self._session    = None
        self._stats = {"requests": 0, "cache_hits": 0, "errors": 0, "retries": 0}

    async def get(self, endpoint: str, params: Dict = None, cached: bool = True,
                   headers: Dict = None) -> Optional[Dict]:
        cache_key = self._cache.cache_key("GET", endpoint, params)
        if cached:
            hit = self._cache.get(cache_key)
            if hit is not None:
                self._stats["cache_hits"] += 1
                return hit
        result = await self._request("GET", endpoint, params=params, headers=headers)
        if result and cached:
            self._cache.set(cache_key, result)
        return result

    async def post(self, endpoint: str, json_data: Dict = None,
                    data: Dict = None, headers: Dict = None) -> Optional[Dict]:
        return await self._request("POST", endpoint, json_data=json_data,
                                    data=data, headers=headers)

    async def _request(self, method: str, endpoint: str, params=None,
                        json_data=None, data=None, headers=None,
                        retries: int = 3) -> Optional[Dict]:
        try:
            import httpx
        except ImportError:
            logger.error("httpx not installed: pip install httpx")
            return None

        await self._limiter.acquire()
        url   = f"{self.base_url}/{endpoint.lstrip('/')}" if endpoint else self.base_url
        hdrs  = self._default_headers()
        if headers:
            hdrs.update(headers)

        self._stats["requests"] += 1
        for attempt in range(retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    r = await client.request(
                        method, url, params=params, json=json_data,
                        data=data, headers=hdrs,
                    )
                    r.raise_for_status()
                    return r.json()
            except Exception as e:
                self._stats["errors"] += 1
                if attempt < retries:
                    self._stats["retries"] += 1
                    await asyncio.sleep(2 ** attempt)
                else:
                    logger.debug(f"API {method} {url} failed: {e}")
        return None

    def _default_headers(self) -> Dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def get_stats(self) -> dict:
        return {**self._stats, "cache_size": len(self._cache._cache)}


# ── WEATHER CLIENT ────────────────────────────────────────────────────────────

class WeatherClient(BaseAPIClient):
    def __init__(self):
        super().__init__(
            base_url="https://api.openweathermap.org/data/2.5",
            api_key=os.getenv("OPENWEATHER_API_KEY", ""),
            cache_ttl=600, calls_per_minute=60,
        )
        self._units = "imperial" if "US" in (os.getenv("LOCALE", "") or "") else "metric"

    async def current(self, city: str) -> Optional[Dict]:
        return await self.get("weather", params={"q": city, "appid": self.api_key, "units": self._units})

    async def forecast(self, city: str, days: int = 5) -> Optional[Dict]:
        return await self.get("forecast", params={"q": city, "appid": self.api_key,
                                                    "units": self._units, "cnt": days * 8})


# ── NEWS CLIENT ───────────────────────────────────────────────────────────────

class NewsClient(BaseAPIClient):
    def __init__(self):
        super().__init__(
            base_url="https://newsapi.org/v2",
            api_key=os.getenv("NEWS_API_KEY", ""),
            cache_ttl=900, calls_per_minute=30,
        )

    async def top_headlines(self, country: str = "in", category: str = "",
                             query: str = "", page_size: int = 10) -> Optional[Dict]:
        params = {"apiKey": self.api_key, "country": country, "pageSize": page_size}
        if category: params["category"] = category
        if query:    params["q"] = query
        return await self.get("top-headlines", params=params, cached=True)

    async def everything(self, query: str, page_size: int = 10,
                          sort_by: str = "publishedAt") -> Optional[Dict]:
        return await self.get("everything", params={"apiKey": self.api_key, "q": query,
                                                     "pageSize": page_size, "sortBy": sort_by})


# ── GOOGLE CALENDAR CLIENT ────────────────────────────────────────────────────

class GoogleCalendarClient(BaseAPIClient):
    def __init__(self):
        super().__init__(
            base_url="https://www.googleapis.com/calendar/v3",
            calls_per_minute=100, cache_ttl=60,
        )
        self._access_token = os.getenv("GOOGLE_ACCESS_TOKEN", "")

    def _default_headers(self) -> Dict:
        return {"Authorization": f"Bearer {self._access_token}"}

    async def list_events(self, calendar_id: str = "primary",
                           time_min: str = None, max_results: int = 10) -> Optional[Dict]:
        if not time_min:
            from datetime import datetime, timezone
            time_min = datetime.now(timezone.utc).isoformat()
        return await self.get(f"calendars/{calendar_id}/events",
                               params={"timeMin": time_min, "maxResults": max_results,
                                       "singleEvents": True, "orderBy": "startTime"})

    async def create_event(self, calendar_id: str, event: Dict) -> Optional[Dict]:
        return await self.post(f"calendars/{calendar_id}/events", json_data=event)


# ── GMAIL CLIENT ──────────────────────────────────────────────────────────────

class GmailClient(BaseAPIClient):
    def __init__(self):
        super().__init__(
            base_url="https://gmail.googleapis.com/gmail/v1",
            calls_per_minute=100, cache_ttl=30,
        )
        self._access_token = os.getenv("GOOGLE_ACCESS_TOKEN", "")

    def _default_headers(self) -> Dict:
        return {"Authorization": f"Bearer {self._access_token}"}

    async def list_messages(self, user_id: str = "me", query: str = "",
                             max_results: int = 10) -> Optional[Dict]:
        params = {"maxResults": max_results}
        if query: params["q"] = query
        return await self.get(f"users/{user_id}/messages", params=params, cached=False)

    async def send_message(self, user_id: str, raw_message: str) -> Optional[Dict]:
        import base64
        body = {"raw": base64.urlsafe_b64encode(raw_message.encode()).decode()}
        return await self.post(f"users/{user_id}/messages/send", json_data=body)


# ── GITHUB CLIENT ─────────────────────────────────────────────────────────────

class GitHubClient(BaseAPIClient):
    def __init__(self):
        super().__init__(
            base_url="https://api.github.com",
            api_key=os.getenv("GITHUB_TOKEN", ""),
            cache_ttl=300, calls_per_minute=60,
        )

    def _default_headers(self) -> Dict:
        return {"Authorization": f"token {self.api_key}",
                "Accept": "application/vnd.github.v3+json"}

    async def get_repos(self, username: str = None) -> Optional[Dict]:
        endpoint = f"users/{username}/repos" if username else "user/repos"
        return await self.get(endpoint, params={"per_page": 30, "sort": "updated"})

    async def create_issue(self, owner: str, repo: str, title: str,
                            body: str = "") -> Optional[Dict]:
        return await self.post(f"repos/{owner}/{repo}/issues",
                                json_data={"title": title, "body": body})

    async def search_code(self, query: str) -> Optional[Dict]:
        return await self.get("search/code", params={"q": query})


# ── FACTORY ───────────────────────────────────────────────────────────────────

_clients: Dict[str, BaseAPIClient] = {}

def get_client(name: str) -> Optional[BaseAPIClient]:
    global _clients
    if name not in _clients:
        factories = {
            "weather":   WeatherClient,
            "news":      NewsClient,
            "calendar":  GoogleCalendarClient,
            "gmail":     GmailClient,
            "github":    GitHubClient,
        }
        factory = factories.get(name)
        if factory:
            _clients[name] = factory()
    return _clients.get(name)