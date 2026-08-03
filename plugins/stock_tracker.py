"""Stock Tracker — Real-time price alerts and portfolio"""
"""JARVIS — Stock Tracker Plugin | plugins/stock_tracker.py
Real-time stock prices, portfolio tracking, alerts, and market news.
"""
import asyncio, json, logging, os, time
from typing import Any, Dict, List
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.StockTracker")


class StockTrackerPlugin(BasePlugin):
    name        = "stock_tracker"
    version     = "2.0.0"
    description = "Real-time stocks, portfolio tracking, price alerts, market news"
    author      = "JARVIS Core"
    requires    = ["yfinance", "httpx"]

    def __init__(self):
        super().__init__()
        self._av_key    = os.getenv("ALPHA_VANTAGE_API_KEY", "")
        self._portfolio: Dict[str, float] = {}   # symbol → shares
        self._alerts: Dict[str, Dict]     = {}   # symbol → {above: price, below: price}
        self._portfolio_file = "data/finance/portfolio.json"
        self._cache: Dict = {}
        self._cache_ttl   = 60   # 1 minute

    async def initialize(self) -> bool:
        self._load_portfolio()
        logger.info(f"StockTracker ready | portfolio={len(self._portfolio)} symbols ✅")
        return True   # yfinance works without API key for basic data

    def get_commands(self) -> List[str]:
        return ["stock price", "share price", "market", "how is the market",
                "portfolio", "my stocks", "stock alert", "buy stock", "sell stock",
                "market news", "stock chart", "earnings", "dividend", "52-week high"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        handlers = {
            "get_price":      self._get_price,
            "get_multiple":   self._get_multiple,
            "portfolio":      self._get_portfolio,
            "set_alert":      self._set_alert,
            "check_alerts":   self._check_alerts,
            "market_overview": self._market_overview,
            "company_info":   self._company_info,
            "news":           self._get_news,
            "handle_command": self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            return await handler(payload)
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text    = payload.get("text", "").lower()
        symbols = self._extract_symbols(text)
        if "portfolio" in text or "my stocks" in text:
            return await self._get_portfolio(payload)
        if "market" in text and "news" not in text:
            return await self._market_overview(payload)
        if "news" in text:
            return await self._get_news({"symbol": symbols[0] if symbols else "MARKET"})
        if symbols:
            if len(symbols) > 1:
                return await self._get_multiple({"symbols": symbols})
            return await self._get_price({"symbol": symbols[0]})
        return self.fail("Please specify a stock symbol (e.g., 'AAPL', 'TSLA')")

    async def _get_price(self, payload: Dict) -> Dict:
        symbol = payload.get("symbol", payload.get("query", "AAPL")).upper().split()[0]
        cached = self._get_cache(symbol)
        if cached:
            return cached
        try:
            import yfinance as yf
            loop   = asyncio.get_event_loop()
            ticker = await loop.run_in_executor(None, lambda: yf.Ticker(symbol))
            info   = await loop.run_in_executor(None, lambda: ticker.info)
            price  = info.get("currentPrice") or info.get("regularMarketPrice", 0)
            change = info.get("regularMarketChangePercent", 0)
            prev   = info.get("previousClose", price)
            hi52   = info.get("fiftyTwoWeekHigh", 0)
            lo52   = info.get("fiftyTwoWeekLow", 0)
            pe     = info.get("trailingPE", 0)
            cap    = info.get("marketCap", 0)
            name   = info.get("longName", symbol)
            arrow  = "📈" if change >= 0 else "📉"
            sign   = "+" if change >= 0 else ""
            cap_str = f"${cap/1e9:.1f}B" if cap > 1e9 else f"${cap/1e6:.0f}M" if cap > 1e6 else "N/A"
            text_out = (
                f"{arrow} **{name} ({symbol})**\n"
                f"Price: **${price:.2f}** | Change: {sign}{change:.2f}%\n"
                f"52W: ${lo52:.2f} – ${hi52:.2f} | P/E: {pe:.1f} | Cap: {cap_str}"
            )
            result = self.ok(text_out, {
                "symbol": symbol, "price": price, "change_pct": round(change, 2),
                "52w_high": hi52, "52w_low": lo52, "pe": pe, "market_cap": cap,
            })
            self._set_cache(symbol, result)
            # Check alerts
            await self._check_symbol_alert(symbol, price)
            return result
        except ImportError:
            return self.fail("yfinance not installed: pip install yfinance")
        except Exception as e:
            return self.fail(f"Stock data unavailable for {symbol}: {e}")

    async def _get_multiple(self, payload: Dict) -> Dict:
        symbols = payload.get("symbols", [])
        if not symbols:
            return self.fail("No symbols provided")
        results = await asyncio.gather(*[self._get_price({"symbol": s}) for s in symbols[:10]])
        lines   = [r.get("text", "") for r in results if r.get("success")]
        return self.ok("\n\n".join(lines), {"count": len(lines)})

    async def _get_portfolio(self, payload: Dict) -> Dict:
        if not self._portfolio:
            return self.ok("📊 Your portfolio is empty. Add stocks with 'add X shares of SYMBOL'",
                           {"total_value": 0, "holdings": []})
        total  = 0.0
        lines  = ["**📊 Your Portfolio:**"]
        for symbol, shares in self._portfolio.items():
            price_result = await self._get_price({"symbol": symbol})
            if price_result.get("success"):
                price  = price_result["data"]["price"]
                change = price_result["data"]["change_pct"]
                value  = price * shares
                total += value
                arrow  = "📈" if change >= 0 else "📉"
                lines.append(f"{arrow} {symbol}: {shares} shares × ${price:.2f} = ${value:.2f} ({change:+.1f}%)")
        lines.append(f"\n**Total Value: ${total:.2f}**")
        return self.ok("\n".join(lines), {"total_value": round(total, 2), "holdings": list(self._portfolio.keys())})

    async def _market_overview(self, payload: Dict) -> Dict:
        indices = {"^GSPC": "S&P 500", "^DJI": "Dow Jones", "^IXIC": "NASDAQ", "^RUT": "Russell 2000"}
        lines   = ["**📊 Market Overview:**"]
        try:
            import yfinance as yf
            loop = asyncio.get_event_loop()
            for ticker_sym, name in indices.items():
                try:
                    ticker = await loop.run_in_executor(None, lambda s=ticker_sym: yf.Ticker(s))
                    info   = await loop.run_in_executor(None, lambda t=ticker: t.info)
                    price  = info.get("regularMarketPrice", 0)
                    change = info.get("regularMarketChangePercent", 0)
                    arrow  = "📈" if change >= 0 else "📉"
                    lines.append(f"{arrow} {name}: {price:,.2f} ({change:+.2f}%)")
                except Exception:
                    pass
            return self.ok("\n".join(lines), {"indices": list(indices.values())})
        except ImportError:
            return self.fail("yfinance not installed")

    async def _set_alert(self, payload: Dict) -> Dict:
        symbol = payload.get("symbol", "").upper()
        above  = float(payload.get("above", 0))
        below  = float(payload.get("below", 0))
        if not symbol:
            return self.fail("No symbol specified for alert")
        self._alerts[symbol] = {"above": above, "below": below}
        conditions = []
        if above:
            conditions.append(f"above ${above:.2f}")
        if below:
            conditions.append(f"below ${below:.2f}")
        return self.ok(f"🔔 Alert set for {symbol}: {' or '.join(conditions)}")

    async def _check_alerts(self, payload: Dict) -> Dict:
        triggered = []
        for symbol, thresholds in self._alerts.items():
            price_result = await self._get_price({"symbol": symbol})
            if price_result.get("success"):
                price = price_result["data"]["price"]
                await self._check_symbol_alert(symbol, price)
        return self.ok(f"✅ Checked {len(self._alerts)} alert(s)")

    async def _check_symbol_alert(self, symbol: str, price: float):
        thresholds = self._alerts.get(symbol, {})
        if thresholds.get("above") and price > thresholds["above"]:
            logger.info(f"🔔 Alert: {symbol} above ${thresholds['above']:.2f} (current: ${price:.2f})")
        if thresholds.get("below") and price < thresholds["below"]:
            logger.info(f"🔔 Alert: {symbol} below ${thresholds['below']:.2f} (current: ${price:.2f})")

    async def _company_info(self, payload: Dict) -> Dict:
        symbol = payload.get("symbol", "").upper()
        try:
            import yfinance as yf
            loop   = asyncio.get_event_loop()
            ticker = await loop.run_in_executor(None, lambda: yf.Ticker(symbol))
            info   = await loop.run_in_executor(None, lambda: ticker.info)
            name   = info.get("longName", symbol)
            sector = info.get("sector", "N/A")
            industry = info.get("industry", "N/A")
            summary  = (info.get("longBusinessSummary", "") or "")[:300]
            employees = info.get("fullTimeEmployees", 0)
            text = (f"**{name} ({symbol})**\n"
                    f"Sector: {sector} | Industry: {industry}\n"
                    f"Employees: {employees:,}\n\n{summary}...")
            return self.ok(text, {"name": name, "sector": sector, "industry": industry})
        except Exception as e:
            return self.fail(str(e))

    async def _get_news(self, payload: Dict) -> Dict:
        symbol = payload.get("symbol", "MARKET")
        try:
            import yfinance as yf
            loop   = asyncio.get_event_loop()
            ticker = await loop.run_in_executor(None, lambda: yf.Ticker(symbol if symbol != "MARKET" else "SPY"))
            news   = await loop.run_in_executor(None, lambda: ticker.news)
            if not news:
                return self.ok("No recent news found")
            lines  = [f"📰 **{n.get('title', '')}**" for n in news[:5]]
            return self.ok("\n".join(lines), {"count": len(lines)})
        except Exception as e:
            return self.fail(str(e))

    def _extract_symbols(self, text: str) -> List[str]:
        import re
        return [m.upper() for m in re.findall(r'\b[A-Z]{1,5}\b', text.upper())
                if m not in {"I", "A", "THE", "IS", "ARE", "WAS", "FOR", "AND", "MY"}]

    def add_to_portfolio(self, symbol: str, shares: float):
        self._portfolio[symbol.upper()] = self._portfolio.get(symbol.upper(), 0) + shares
        self._save_portfolio()

    def remove_from_portfolio(self, symbol: str):
        self._portfolio.pop(symbol.upper(), None)
        self._save_portfolio()

    def _save_portfolio(self):
        os.makedirs(os.path.dirname(self._portfolio_file), exist_ok=True)
        with open(self._portfolio_file, "w") as f:
            json.dump(self._portfolio, f)

    def _load_portfolio(self):
        if os.path.exists(self._portfolio_file):
            try:
                with open(self._portfolio_file) as f:
                    self._portfolio = json.load(f)
            except Exception:
                pass

    def _get_cache(self, key: str):
        e = self._cache.get(key)
        if e and (time.time() - e["ts"]) < self._cache_ttl:
            return e["data"]
        return None

    def _set_cache(self, key: str, data: Dict):
        self._cache[key] = {"ts": time.time(), "data": data}