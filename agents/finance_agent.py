"""Finance Agent — Expense tracking, budgets, invoice OCR"""
"""JARVIS — Finance Agent | agents/finance_agent.py
Expense tracking, budget management, invoice OCR, financial reports, stocks.
"""
import asyncio, json, logging, os, time
from datetime import datetime, date
from typing import Any, Dict, List
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.FinanceAgent")

REPORT_PROMPT = """Analyze these expenses and provide a financial summary:
{expenses}
Currency: {currency}
Month: {month}
Provide: total spent, by-category breakdown, top expenses, budget status, savings tips."""


class FinanceAgent(BaseAgent):
    name = "finance"
    description = "Expense tracking, budgets, invoices, financial reports, stocks"
    supported_actions = ["finance_track", "finance_budget", "finance_report",
                         "finance_stock", "invoice_scan", "finance_summary", "set_budget"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._currency     = os.getenv("CURRENCY", "USD")
        self._monthly_budget = float(os.getenv("MONTHLY_BUDGET", "0"))
        self._expenses_file  = "data/finance/expenses.json"
        self._expenses: List[Dict] = self._load_expenses()
        self._budgets: Dict[str, float] = {}

    def _load_expenses(self) -> List[Dict]:
        try:
            os.makedirs("data/finance", exist_ok=True)
            if os.path.exists(self._expenses_file):
                with open(self._expenses_file) as f:
                    return json.load(f)
        except Exception:
            pass
        return []

    def _save_expenses(self):
        try:
            with open(self._expenses_file, "w") as f:
                json.dump(self._expenses, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save expenses: {e}")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "finance_track":  self._track_expense,
            "finance_budget": self._check_budget,
            "finance_report": self._generate_report,
            "finance_stock":  self._get_stock,
            "invoice_scan":   self._scan_invoice,
            "finance_summary": self._quick_summary,
            "set_budget":     self._set_budget,
        }
        return await dispatch[action](payload)

    async def _track_expense(self, payload: Dict) -> Dict:
        amount   = float(payload.get("amount", 0))
        category = payload.get("category", self._auto_categorize(payload.get("query", "")))
        desc     = payload.get("query", payload.get("description", ""))
        if not amount:
            return self.fail("No amount specified. Example: 'Track $45 for lunch'")
        expense = {
            "id": str(len(self._expenses) + 1),
            "amount": amount,
            "category": category,
            "description": desc,
            "date": date.today().isoformat(),
            "currency": self._currency,
        }
        self._expenses.append(expense)
        self._save_expenses()
        month_total = sum(e["amount"] for e in self._expenses if e["date"].startswith(date.today().strftime("%Y-%m")))
        msg = f"✅ Expense tracked: {self._currency} {amount:.2f} — {category}\nMonthly total: {self._currency} {month_total:.2f}"
        if self._monthly_budget > 0:
            pct = (month_total / self._monthly_budget) * 100
            msg += f" ({pct:.0f}% of budget)"
            if pct > 90:
                msg += "\n⚠️ You're close to your monthly budget limit!"
        return self.ok(text=msg, data={"expense": expense, "monthly_total": month_total})

    async def _check_budget(self, payload: Dict) -> Dict:
        period = payload.get("period", "month")
        month  = date.today().strftime("%Y-%m")
        expenses = [e for e in self._expenses if e["date"].startswith(month)]
        total    = sum(e["amount"] for e in expenses)
        by_cat   = {}
        for e in expenses:
            cat = e.get("category", "Other")
            by_cat[cat] = by_cat.get(cat, 0) + e["amount"]
        lines = [f"  {cat}: {self._currency} {amt:.2f}" for cat, amt in sorted(by_cat.items(), key=lambda x: -x[1])]
        msg = f"**Budget Status — {month}**\n\nTotal spent: {self._currency} {total:.2f}"
        if self._monthly_budget > 0:
            remaining = self._monthly_budget - total
            pct = (total / self._monthly_budget) * 100
            msg += f" / {self._currency} {self._monthly_budget:.2f} ({pct:.1f}%)\nRemaining: {self._currency} {remaining:.2f}"
        msg += f"\n\n**By Category:**\n" + "\n".join(lines)
        return self.ok(text=msg, data={"total": total, "by_category": by_cat, "budget": self._monthly_budget})

    async def _generate_report(self, payload: Dict) -> Dict:
        month    = payload.get("month", date.today().strftime("%Y-%m"))
        expenses = [e for e in self._expenses if e["date"].startswith(month)]
        if not expenses:
            return self.ok(text=f"No expenses found for {month}")
        exp_str  = json.dumps(expenses, indent=2)
        prompt   = REPORT_PROMPT.format(expenses=exp_str, currency=self._currency, month=month)
        report   = await self.llm_complete(prompt, max_tokens=800)
        return self.ok(text=report, data={"month": month, "count": len(expenses)})

    async def _get_stock(self, payload: Dict) -> Dict:
        symbol = payload.get("symbol", payload.get("query", "AAPL")).upper().split()[0]
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            info   = ticker.info
            price  = info.get("currentPrice") or info.get("regularMarketPrice", 0)
            change = info.get("regularMarketChangePercent", 0)
            name   = info.get("longName", symbol)
            arrow  = "📈" if change >= 0 else "📉"
            return self.ok(
                text=f"{arrow} **{name} ({symbol})**\nPrice: ${price:.2f} | Change: {change:+.2f}%",
                data={"symbol": symbol, "price": price, "change": change},
            )
        except ImportError:
            return self.fail("yfinance not installed. Run: pip install yfinance")
        except Exception as e:
            return self.fail(f"Stock lookup failed: {e}")

    async def _scan_invoice(self, payload: Dict) -> Dict:
        image_path = payload.get("image_path", payload.get("file_path", ""))
        if not image_path or not os.path.exists(image_path):
            return self.fail("No valid image path provided for invoice scan")
        try:
            import pytesseract
            from PIL import Image
            text    = pytesseract.image_to_string(Image.open(image_path))
            prompt  = f"Extract from this invoice text: total amount, vendor, date, line items.\nInvoice:\n{text}"
            parsed  = await self.llm_complete(prompt, max_tokens=400)
            return self.ok(text=f"**Invoice Extracted:**\n{parsed}", data={"raw_text": text[:500]})
        except ImportError:
            return self.fail("pytesseract or Pillow not installed")
        except Exception as e:
            return self.fail(f"Invoice scan failed: {e}")

    async def _quick_summary(self, payload: Dict) -> Dict:
        return await self._check_budget(payload)

    async def _set_budget(self, payload: Dict) -> Dict:
        amount   = float(payload.get("amount", 0))
        category = payload.get("category", "monthly")
        self._monthly_budget = amount
        return self.ok(text=f"✅ {category.capitalize()} budget set to {self._currency} {amount:.2f}")

    def _auto_categorize(self, description: str) -> str:
        desc = description.lower()
        if any(w in desc for w in ["food", "lunch", "dinner", "restaurant", "pizza", "coffee"]):
            return "Food"
        if any(w in desc for w in ["uber", "taxi", "bus", "train", "fuel", "gas"]):
            return "Transport"
        if any(w in desc for w in ["netflix", "spotify", "movie", "game"]):
            return "Entertainment"
        if any(w in desc for w in ["electric", "water", "internet", "phone", "rent"]):
            return "Utilities"
        if any(w in desc for w in ["doctor", "medicine", "pharmacy", "gym"]):
            return "Health"
        if any(w in desc for w in ["course", "book", "udemy", "school"]):
            return "Education"
        return "Other"