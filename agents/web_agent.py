"""Web Agent — Browser automation, scraping, form-filling"""
"""JARVIS — Web Agent | agents/web_agent.py
Browser automation, web scraping, form filling, downloads, price tracking.
"""
import asyncio, logging, os
from typing import Any, Dict, List
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.WebAgent")


class WebAgent(BaseAgent):
    name = "web"
    description = "Browser automation, scraping, form filling, downloads"
    supported_actions = ["web_open", "web_fill_form", "web_download",
                         "web_scrape", "web_search_open", "web_screenshot",
                         "web_click", "web_type", "web_get_text"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._browser     = None
        self._page        = None
        self._headless    = os.getenv("BROWSER_HEADLESS", "false").lower() == "true"

    async def initialize(self):
        await super().initialize()
        logger.info("WebAgent ready (browser launches on first use)")

    async def _ensure_browser(self):
        if self._browser is None:
            try:
                from playwright.async_api import async_playwright
                pw = await async_playwright().start()
                self._browser = await pw.chromium.launch(headless=self._headless)
                context = await self._browser.new_context()
                self._page = await context.new_page()
                logger.info("Playwright browser launched ✅")
            except ImportError:
                raise Exception("Playwright not installed. Run: pip install playwright && playwright install")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "web_open":         self._open_url,
            "web_fill_form":    self._fill_form,
            "web_download":     self._download_file,
            "web_scrape":       self._scrape_page,
            "web_search_open":  self._search_and_open,
            "web_screenshot":   self._web_screenshot,
            "web_click":        self._click_element,
            "web_type":         self._type_text,
            "web_get_text":     self._get_page_text,
        }
        return await dispatch[action](payload)

    async def _open_url(self, payload: Dict) -> Dict:
        url = payload.get("url", payload.get("query", ""))
        if not url.startswith("http"):
            url = "https://" + url
        try:
            await self._ensure_browser()
            await self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
            title = await self._page.title()
            return self.ok(text=f"✅ Opened: {title}\n🔗 {url}", data={"url": url, "title": title})
        except Exception as e:
            # Fallback: open in system browser
            import webbrowser
            webbrowser.open(url)
            return self.ok(text=f"✅ Opened in browser: {url}", data={"url": url})

    async def _fill_form(self, payload: Dict) -> Dict:
        form_data = payload.get("form_data", {})
        url       = payload.get("url", "")
        if not await self.check_permission("web_fill_form", "medium"):
            return self.fail("Permission denied for form filling")
        try:
            await self._ensure_browser()
            if url:
                await self._page.goto(url, wait_until="networkidle", timeout=30000)
            filled = []
            for selector, value in form_data.items():
                try:
                    await self._page.fill(selector, str(value))
                    filled.append(selector)
                except Exception as e:
                    logger.warning(f"Could not fill {selector}: {e}")
            return self.ok(text=f"✅ Filled {len(filled)} form fields", data={"filled": filled})
        except Exception as e:
            return self.fail(str(e))

    async def _download_file(self, payload: Dict) -> Dict:
        url      = payload.get("url", "")
        save_dir = payload.get("save_dir", os.path.expanduser("~/Downloads"))
        filename = payload.get("filename", url.split("/")[-1] or "download")
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, filename)
        try:
            import httpx
            async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
                async with client.stream("GET", url) as r:
                    with open(filepath, "wb") as f:
                        async for chunk in r.aiter_bytes(chunk_size=8192):
                            f.write(chunk)
            size = os.path.getsize(filepath)
            return self.ok(
                text=f"✅ Downloaded: {filename} ({size // 1024} KB)\nSaved to: {filepath}",
                data={"path": filepath, "size": size},
            )
        except Exception as e:
            return self.fail(f"Download failed: {e}")

    async def _scrape_page(self, payload: Dict) -> Dict:
        url      = payload.get("url", payload.get("query", ""))
        selector = payload.get("selector", "body")
        if not url.startswith("http"):
            url = "https://" + url
        try:
            import httpx
            from bs4 import BeautifulSoup
            async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
                r    = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                soup = BeautifulSoup(r.text, "lxml")
                for tag in soup(["script", "style", "nav", "footer", "ads"]):
                    tag.decompose()
                text = soup.get_text(separator="\n", strip=True)[:5000]
            return self.ok(text=text, data={"url": url, "length": len(text)})
        except Exception as e:
            return self.fail(f"Scrape failed: {e}")

    async def _search_and_open(self, payload: Dict) -> Dict:
        query = payload.get("query", "")
        url   = f"https://www.google.com/search?q={query.replace(' ', '+')}"
        try:
            import webbrowser
            webbrowser.open(url)
            return self.ok(text=f"✅ Searching Google for: {query}", data={"url": url})
        except Exception as e:
            return self.fail(str(e))

    async def _web_screenshot(self, payload: Dict) -> Dict:
        url       = payload.get("url", "")
        save_path = payload.get("save_path", f"data/creative/web_{int(__import__('time').time())}.png")
        try:
            await self._ensure_browser()
            if url:
                await self._page.goto(url, wait_until="networkidle", timeout=30000)
            await self._page.screenshot(path=save_path, full_page=payload.get("full_page", False))
            return self.ok(text=f"✅ Web screenshot saved: {save_path}", data={"path": save_path})
        except Exception as e:
            return self.fail(str(e))

    async def _click_element(self, payload: Dict) -> Dict:
        selector = payload.get("selector", payload.get("query", ""))
        try:
            await self._ensure_browser()
            await self._page.click(selector, timeout=10000)
            return self.ok(text=f"✅ Clicked: {selector}")
        except Exception as e:
            return self.fail(f"Click failed: {e}")

    async def _type_text(self, payload: Dict) -> Dict:
        selector = payload.get("selector", "")
        text     = payload.get("text", payload.get("query", ""))
        try:
            await self._ensure_browser()
            await self._page.fill(selector, text)
            return self.ok(text=f"✅ Typed into {selector}")
        except Exception as e:
            return self.fail(f"Type failed: {e}")

    async def _get_page_text(self, payload: Dict) -> Dict:
        try:
            await self._ensure_browser()
            text = await self._page.inner_text("body")
            return self.ok(text=text[:3000], data={"length": len(text)})
        except Exception as e:
            return self.fail(str(e))

    async def shutdown(self):
        if self._browser:
            try:
                await self._browser.close()
            except Exception:
                pass
        await super().shutdown()