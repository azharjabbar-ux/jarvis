"""Browser Controller — Selenium/Playwright web automation"""
"""JARVIS — Browser Controller | automation/browser_controller.py
Full Playwright-based browser automation with smart element detection.
"""
import asyncio, logging, os, time
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.BrowserController")


class BrowserController:
    """Playwright-based browser automation for Chrome/Firefox/Edge."""

    def __init__(self, headless: bool = False, browser_type: str = "chromium"):
        self.headless     = headless
        self.browser_type = browser_type
        self._playwright  = None
        self._browser     = None
        self._context     = None
        self._page        = None
        self._stats = {"navigations": 0, "clicks": 0, "forms_filled": 0, "screenshots": 0}

    async def initialize(self):
        try:
            from playwright.async_api import async_playwright
            self._playwright = await async_playwright().start()
            browser_launcher = getattr(self._playwright, self.browser_type)
            self._browser    = await browser_launcher.launch(headless=self.headless,
                args=["--start-maximized"] if not self.headless else [])
            self._context    = await self._browser.new_context(viewport=None)
            self._page       = await self._context.new_page()
            logger.info(f"BrowserController ready | {self.browser_type} headless={self.headless}")
        except ImportError:
            logger.warning("playwright not installed — run: pip install playwright && playwright install")

    async def _ensure_page(self):
        if not self._page:
            await self.initialize()

    async def navigate(self, url: str, wait_for: str = "networkidle") -> Dict:
        await self._ensure_page()
        if not url.startswith("http"):
            url = "https://" + url
        self._stats["navigations"] += 1
        try:
            await self._page.goto(url, wait_until=wait_for, timeout=30000)
            title = await self._page.title()
            return {"success": True, "text": f"✅ Navigated to: {title}", "url": url, "title": title}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def click(self, selector: str, timeout: int = 10000) -> Dict:
        await self._ensure_page()
        self._stats["clicks"] += 1
        try:
            await self._page.click(selector, timeout=timeout)
            return {"success": True, "text": f"✅ Clicked: {selector}"}
        except Exception as e:
            # Try by text
            try:
                await self._page.get_by_text(selector).first.click(timeout=timeout)
                return {"success": True, "text": f"✅ Clicked text: {selector}"}
            except Exception:
                return {"success": False, "text": f"Click failed: {e}"}

    async def fill_form(self, fields: Dict[str, str], submit: bool = False) -> Dict:
        await self._ensure_page()
        self._stats["forms_filled"] += 1
        filled = []
        for selector, value in fields.items():
            try:
                await self._page.fill(selector, value, timeout=5000)
                filled.append(selector)
            except Exception as e:
                logger.debug(f"Could not fill {selector}: {e}")
        if submit:
            try:
                await self._page.keyboard.press("Enter")
            except Exception:
                pass
        return {"success": len(filled) > 0, "text": f"✅ Filled {len(filled)} fields",
                "filled": filled}

    async def get_text(self, selector: str = "body") -> str:
        await self._ensure_page()
        try:
            return await self._page.inner_text(selector)
        except Exception:
            return ""

    async def screenshot(self, path: str = None, full_page: bool = False) -> str:
        await self._ensure_page()
        self._stats["screenshots"] += 1
        path = path or f"data/temp/browser_{int(time.time())}.png"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        await self._page.screenshot(path=path, full_page=full_page)
        return path

    async def execute_js(self, script: str) -> Any:
        await self._ensure_page()
        return await self._page.evaluate(script)

    async def get_current_url(self) -> str:
        await self._ensure_page()
        return self._page.url if self._page else ""

    async def new_tab(self, url: str = "") -> Dict:
        await self._ensure_page()
        self._page = await self._context.new_page()
        if url:
            return await self.navigate(url)
        return {"success": True, "text": "✅ New tab opened"}

    async def close_tab(self) -> Dict:
        if self._page:
            await self._page.close()
            pages = self._context.pages
            self._page = pages[-1] if pages else None
        return {"success": True, "text": "✅ Tab closed"}

    async def scroll(self, direction: str = "down", amount: int = 3) -> Dict:
        await self._ensure_page()
        delta = 300 * amount
        if direction == "up":
            delta = -delta
        await self._page.mouse.wheel(0, delta)
        return {"success": True, "text": f"✅ Scrolled {direction}"}

    async def wait_for_element(self, selector: str, timeout: int = 10000) -> bool:
        await self._ensure_page()
        try:
            await self._page.wait_for_selector(selector, timeout=timeout)
            return True
        except Exception:
            return False

    async def download_file(self, url: str, save_dir: str = "~/Downloads") -> Dict:
        save_dir = os.path.expanduser(save_dir)
        os.makedirs(save_dir, exist_ok=True)
        await self._ensure_page()
        try:
            async with self._page.expect_download() as dl_info:
                await self._page.goto(url)
            download  = await dl_info.value
            filename  = download.suggested_filename
            save_path = os.path.join(save_dir, filename)
            await download.save_as(save_path)
            return {"success": True, "text": f"✅ Downloaded: {filename}", "path": save_path}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def shutdown(self):
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    def get_stats(self) -> dict:
        return {**self._stats, "browser": self.browser_type}

    def __repr__(self):
        return f"<BrowserController {self.browser_type} navs={self._stats['navigations']}>"