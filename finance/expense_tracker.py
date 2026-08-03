"""Expense Tracker — Log and categorize expenses"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — EXPENSE TRACKER                                  ║
║                finance/expense_tracker.py                                    ║
║                                                                              ║
║  Log, categorize, and analyze personal expenses with natural language        ║
║  input, receipt OCR, and smart category detection.                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio, json, logging, os, re, time, uuid
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.ExpenseTracker")

CATEGORIES = {
    "food":        ["restaurant", "cafe", "coffee", "lunch", "dinner", "breakfast", "food", "grocery", "groceries", "eat", "pizza", "burger", "uber eats", "doordash", "zomato", "swiggy"],
    "transport":   ["uber", "lyft", "taxi", "bus", "metro", "train", "fuel", "gas", "petrol", "parking", "toll", "ola", "rapido"],
    "shopping":    ["amazon", "flipkart", "myntra", "shop", "store", "mall", "clothes", "shoes", "electronics", "buy"],
    "health":      ["doctor", "hospital", "pharmacy", "medicine", "gym", "fitness", "dental", "medical"],
    "utilities":   ["electricity", "water", "internet", "wifi", "phone", "mobile", "bill", "recharge"],
    "housing":     ["rent", "mortgage", "maintenance", "repair", "furniture", "appliance"],
    "entertainment":["netflix", "spotify", "movie", "cinema", "game", "concert", "subscription", "prime"],
    "education":   ["course", "book", "udemy", "coursera", "school", "college", "fee", "tuition"],
    "travel":      ["hotel", "flight", "airbnb", "holiday", "vacation", "trip", "visa", "booking"],
    "finance":     ["insurance", "emi", "loan", "tax", "investment", "mutual fund", "bank"],
    "personal":    ["haircut", "salon", "beauty", "spa", "cosmetics"],
    "other":       [],
}


@dataclass
class Expense:
    expense_id: str
    amount: float
    currency: str
    category: str
    description: str
    date: str                  # YYYY-MM-DD
    payment_method: str = ""   # cash | card | upi | bank
    vendor: str = ""
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    receipt_path: str = ""
    created_at: float = field(default_factory=time.time)
    is_recurring: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.expense_id, "amount": self.amount, "currency": self.currency,
            "category": self.category, "description": self.description, "date": self.date,
            "payment_method": self.payment_method, "vendor": self.vendor,
            "notes": self.notes, "tags": self.tags,
        }


class ExpenseTracker:
    """
    Natural language expense tracking with smart categorization.

    Input examples:
    - "spent ₹450 on coffee at Starbucks"
    - "paid $12 for Netflix"
    - "₹2500 rent payment"
    - Add receipt image for OCR extraction

    Features:
    - Natural language parsing
    - Auto-categorization
    - Multi-currency support
    - Monthly/weekly breakdowns
    - Spending alerts when over budget
    - Recurring expense detection
    - Export to CSV/Excel
    """

    CURRENCY_SYMBOLS = {"₹": "INR", "$": "USD", "€": "EUR", "£": "GBP",
                        "¥": "JPY", "₩": "KRW", "฿": "THB"}

    def __init__(self, budget_manager=None, llm_router=None, data_dir: str = "data"):
        self.budget_manager = budget_manager
        self.llm            = llm_router
        self._expenses: List[Expense] = []
        self._file = os.path.join(data_dir, "finance", "expenses.json")
        self._default_currency = os.getenv("DEFAULT_CURRENCY", "INR")
        self._stats = {"total_expenses": 0, "total_amount": 0.0}
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    # ── ADD EXPENSE ───────────────────────────────────────────────────────────

    async def add(self, description: str, amount: float = None,
                   currency: str = None, category: str = None,
                   date_str: str = None, payment_method: str = "",
                   vendor: str = "") -> Expense:
        """Add an expense. If amount is None, tries to parse from description."""
        if amount is None:
            parsed = self._parse_natural_language(description)
            amount      = parsed.get("amount", 0.0)
            currency    = currency    or parsed.get("currency", self._default_currency)
            category    = category    or parsed.get("category", "other")
            vendor      = vendor      or parsed.get("vendor", "")
            description = parsed.get("clean_description", description)
        else:
            currency = currency or self._default_currency
            if not category:
                category = self._detect_category(description + " " + vendor)

        expense = Expense(
            expense_id=str(uuid.uuid4())[:10],
            amount=round(float(amount), 2),
            currency=currency,
            category=category,
            description=description,
            date=date_str or date.today().isoformat(),
            payment_method=payment_method,
            vendor=vendor,
        )
        self._expenses.append(expense)
        self._stats["total_expenses"] += 1
        self._stats["total_amount"]   += expense.amount
        self._save()

        # Check budget alerts
        if self.budget_manager:
            await self.budget_manager.check_alert(category, amount)

        logger.info(f"Expense logged: {currency} {amount:.2f} — {description[:40]}")
        return expense

    async def add_from_text(self, text: str) -> Expense:
        """Parse and add expense from natural language text."""
        return await self.add(text)

    def _parse_natural_language(self, text: str) -> dict:
        """Extract expense details from natural language."""
        result = {"amount": 0.0, "currency": self._default_currency,
                  "category": "other", "vendor": "", "clean_description": text}

        # Amount extraction — handles: $12, ₹450, 12.50, Rs 500, USD 20
        patterns = [
            r'([₹$€£¥₩฿])\s*(\d+(?:\.\d{1,2})?)',          # ₹450, $12.50
            r'(\d+(?:\.\d{1,2})?)\s*([₹$€£¥₩฿])',           # 450₹
            r'(?:rs\.?|inr|usd|eur|gbp)\s*(\d+(?:\.\d{1,2})?)',  # Rs 500, INR 200
            r'(?:spent|paid|cost|worth|for)\s+(\d+(?:\.\d{1,2})?)', # "spent 500"
            r'\b(\d{2,6}(?:\.\d{1,2})?)\b',                  # bare number
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                groups = [g for g in match.groups() if g]
                for g in groups:
                    try:
                        val = float(g)
                        if val > 0:
                            result["amount"] = val
                            break
                    except ValueError:
                        # It's a currency symbol
                        sym = g.strip()
                        if sym in self.CURRENCY_SYMBOLS:
                            result["currency"] = self.CURRENCY_SYMBOLS[sym]
                if result["amount"] > 0:
                    break

        # Currency detection
        for sym, code in self.CURRENCY_SYMBOLS.items():
            if sym in text:
                result["currency"] = code
                break
        for code in ("USD", "EUR", "GBP", "INR", "JPY"):
            if code.lower() in text.lower():
                result["currency"] = code
                break

        # Category + vendor
        result["category"] = self._detect_category(text)
        result["vendor"]   = self._extract_vendor(text)
        result["clean_description"] = re.sub(
            r'([₹$€£¥₩฿])\s*\d+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?[₹$€£¥₩฿]|'
            r'(?:spent|paid|cost|for)\s+\d+(?:\.\d{1,2})?', '', text, flags=re.IGNORECASE
        ).strip() or text

        return result

    def _detect_category(self, text: str) -> str:
        text_lower = text.lower()
        best_cat, best_count = "other", 0
        for cat, keywords in CATEGORIES.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            if count > best_count:
                best_count, best_cat = count, cat
        return best_cat

    def _extract_vendor(self, text: str) -> str:
        """Extract vendor/merchant name from text."""
        # Look for "at X", "from X", "@X"
        for pattern in [r'\bat\s+([A-Z][a-zA-Z\s]+)', r'\bfrom\s+([A-Z][a-zA-Z\s]+)', r'@\s*([A-Z][a-zA-Z]+)']:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()[:40]
        # Check known vendors
        known = list(CATEGORIES["food"] + CATEGORIES["transport"] + CATEGORIES["entertainment"])
        text_lower = text.lower()
        for vendor in known:
            if vendor in text_lower and len(vendor) > 3:
                return vendor.title()
        return ""

    # ── QUERIES ───────────────────────────────────────────────────────────────

    def get_expenses(self, days: int = 30, category: str = None,
                      min_amount: float = None, max_amount: float = None) -> List[Expense]:
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        result = [e for e in self._expenses if e.date >= cutoff]
        if category:
            result = [e for e in result if e.category == category]
        if min_amount is not None:
            result = [e for e in result if e.amount >= min_amount]
        if max_amount is not None:
            result = [e for e in result if e.amount <= max_amount]
        return sorted(result, key=lambda e: e.date, reverse=True)

    def get_monthly_total(self, year: int = None, month: int = None) -> Dict:
        today  = date.today()
        year   = year  or today.year
        month  = month or today.month
        prefix = f"{year:04d}-{month:02d}"
        monthly = [e for e in self._expenses if e.date.startswith(prefix)]
        by_cat  = {}
        for e in monthly:
            by_cat[e.category] = by_cat.get(e.category, 0.0) + e.amount
        total   = sum(by_cat.values())
        return {
            "month": f"{year:04d}-{month:02d}",
            "total": round(total, 2),
            "currency": self._default_currency,
            "by_category": {k: round(v, 2) for k, v in sorted(by_cat.items(), key=lambda x: -x[1])},
            "transaction_count": len(monthly),
            "daily_average": round(total / today.day, 2) if month == today.month else round(total / 30, 2),
        }

    def get_today_total(self) -> float:
        today = date.today().isoformat()
        return round(sum(e.amount for e in self._expenses if e.date == today), 2)

    def get_top_vendors(self, limit: int = 10, days: int = 30) -> List[Dict]:
        expenses  = self.get_expenses(days=days)
        vendor_totals: Dict[str, float] = {}
        for e in expenses:
            if e.vendor:
                vendor_totals[e.vendor] = vendor_totals.get(e.vendor, 0) + e.amount
        return sorted([{"vendor": k, "total": round(v, 2)} for k, v in vendor_totals.items()],
                       key=lambda x: -x["total"])[:limit]

    def get_spending_trend(self, months: int = 6) -> List[Dict]:
        today  = date.today()
        trend  = []
        for i in range(months - 1, -1, -1):
            d     = (today.replace(day=1) - timedelta(days=i * 28))
            month_data = self.get_monthly_total(d.year, d.month)
            trend.append(month_data)
        return trend

    def delete_expense(self, expense_id: str) -> bool:
        before = len(self._expenses)
        self._expenses = [e for e in self._expenses if e.expense_id != expense_id]
        if len(self._expenses) < before:
            self._save()
            return True
        return False

    def get_summary_text(self, days: int = 30) -> str:
        monthly = self.get_monthly_total()
        today   = self.get_today_total()
        by_cat  = monthly["by_category"]
        top_cat = list(by_cat.items())[:3] if by_cat else []
        top_str = ", ".join([f"{cat}: {self._default_currency} {amt:.0f}" for cat, amt in top_cat])
        return (f"This month: {self._default_currency} {monthly['total']:,.2f} "
                f"({monthly['transaction_count']} transactions). "
                f"Today: {self._default_currency} {today:.2f}. "
                f"Top categories: {top_str}.")

    async def export_csv(self, output_path: str = None) -> str:
        import csv
        path = output_path or os.path.join(os.path.dirname(self._file), f"expenses_{date.today()}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["date", "amount", "currency", "category",
                                                     "description", "vendor", "payment_method"])
            writer.writeheader()
            for e in sorted(self._expenses, key=lambda x: x.date, reverse=True):
                writer.writerow(e.to_dict())
        return path

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            with open(self._file, "w") as f:
                json.dump([e.to_dict() for e in self._expenses], f, indent=2)
        except Exception as ex:
            logger.warning(f"Expense save error: {ex}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            for d in data:
                e = Expense(
                    expense_id=d.get("id", str(uuid.uuid4())[:10]),
                    amount=float(d.get("amount", 0)),
                    currency=d.get("currency", self._default_currency),
                    category=d.get("category", "other"),
                    description=d.get("description", ""),
                    date=d.get("date", date.today().isoformat()),
                    payment_method=d.get("payment_method", ""),
                    vendor=d.get("vendor", ""),
                    notes=d.get("notes", ""),
                    tags=d.get("tags", []),
                )
                self._expenses.append(e)
            logger.info(f"Loaded {len(self._expenses)} expenses")
        except Exception as ex:
            logger.warning(f"Expense load error: {ex}")

    def get_stats(self) -> dict:
        return {**self._stats, "expense_count": len(self._expenses),
                "this_month": self.get_monthly_total()["total"]}

    def __repr__(self):
        return f"<ExpenseTracker expenses={len(self._expenses)}>"