"""Financial Report — Generate monthly spending reports"""
"""JARVIS — Financial Report | finance/financial_report.py
Generate comprehensive financial reports: monthly, quarterly, annual, net worth.
"""
import asyncio, json, logging, os, time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.FinancialReport")


class FinancialReportGenerator:
    """
    Generates rich financial reports from expense and budget data.

    Report types:
    - Monthly summary (spending, budget usage, savings)
    - Category deep-dive (trends, anomalies)
    - Quarterly review (3-month comparison)
    - Annual overview (year-in-review)
    - Net worth snapshot
    - Custom date range

    Outputs:
    - Text summary (for JARVIS speech)
    - HTML report (browser display)
    - JSON (for dashboard widgets)
    """

    def __init__(self, expense_tracker=None, budget_manager=None,
                  llm_router=None, data_dir: str = "data"):
        self.expenses = expense_tracker
        self.budgets  = budget_manager
        self.llm      = llm_router
        self._output_dir = os.path.join(data_dir, "finance", "reports")
        self._assets: Dict[str, float] = {}       # asset_name → value
        self._liabilities: Dict[str, float] = {}  # liability_name → amount
        self._income_sources: List[Dict] = []
        self._report_file = os.path.join(data_dir, "finance", "net_worth.json")
        os.makedirs(self._output_dir, exist_ok=True)
        self._load_net_worth()

    # ── MONTHLY REPORT ────────────────────────────────────────────────────────

    async def monthly_report(self, year: int = None, month: int = None,
                               output_format: str = "text") -> Dict:
        """Generate a complete monthly financial report."""
        today = date.today()
        year  = year  or today.year
        month = month or today.month

        report = {"period": f"{year:04d}-{month:02d}", "generated": today.isoformat()}

        # Spending data
        if self.expenses:
            monthly = self.expenses.get_monthly_total(year, month)
            report["spending"] = monthly
            report["top_vendors"]   = self.expenses.get_top_vendors(limit=5, days=30)
            report["daily_average"] = monthly.get("daily_average", 0)

        # Budget performance
        if self.budgets:
            budget_summary = self.budgets.get_budget_summary()
            report["budget"] = budget_summary
            projections      = self.budgets.get_projection()
            report["projections"] = projections

        # Savings progress
        if self.budgets:
            report["savings_goals"] = self.budgets.get_savings_goals()

        # Income vs Expense (if income tracked)
        total_income = sum(s.get("monthly_amount", 0) for s in self._income_sources)
        total_spent  = report.get("spending", {}).get("total", 0)
        report["income"]       = total_income
        report["net_savings"]  = round(total_income - total_spent, 2)
        report["savings_rate"] = round((total_income - total_spent) / max(1, total_income) * 100, 1) if total_income > 0 else 0

        # AI insights
        if self.llm:
            report["insights"] = await self._generate_insights(report)

        if output_format == "html":
            report["html_path"] = await self._render_html(report, "monthly")
        elif output_format == "text":
            report["text_summary"] = self._generate_text_summary(report)

        return report

    async def quarterly_report(self, quarter: int = None, year: int = None) -> Dict:
        """Generate a 3-month comparative report."""
        today   = date.today()
        year    = year or today.year
        quarter = quarter or ((today.month - 1) // 3 + 1)
        months  = [(year, (quarter - 1) * 3 + i + 1) for i in range(3)]

        monthly_data = []
        if self.expenses:
            for y, m in months:
                if m <= 12:
                    monthly_data.append(self.expenses.get_monthly_total(y, m))

        totals     = [d.get("total", 0) for d in monthly_data]
        avg_spend  = sum(totals) / max(1, len([t for t in totals if t > 0]))
        trend      = "up" if len(totals) >= 2 and totals[-1] > totals[0] else "down"

        return {
            "quarter": f"Q{quarter} {year}",
            "monthly_totals": monthly_data,
            "total_spent": round(sum(totals), 2),
            "average_monthly": round(avg_spend, 2),
            "spending_trend": trend,
            "text_summary": self._generate_quarterly_text(monthly_data, quarter, year),
        }

    def _generate_text_summary(self, report: Dict) -> str:
        """Generate spoken-friendly text summary."""
        period   = report.get("period", "")
        spending = report.get("spending", {})
        total    = spending.get("total", 0)
        currency = spending.get("currency", "INR")
        savings  = report.get("net_savings", 0)
        savings_rate = report.get("savings_rate", 0)
        top_cat  = list(spending.get("by_category", {}).items())[:3] if spending else []
        top_str  = ", ".join([f"{c.replace('_',' ')}: {currency} {round(a):.0f}" for c, a in top_cat])
        budget   = report.get("budget", {})
        over_b   = budget.get("over_budget_categories", [])

        lines = [f"Financial summary for {period}."]
        lines.append(f"Total spending: {currency} {total:,.0f}.")
        if top_str:
            lines.append(f"Top categories: {top_str}.")
        if savings > 0:
            lines.append(f"Net savings: {currency} {savings:,.0f} ({savings_rate:.0f}% savings rate).")
        if over_b:
            lines.append(f"Over budget in: {', '.join(over_b)}.")
        insights = report.get("insights", "")
        if insights:
            lines.append(insights)
        return " ".join(lines)

    def _generate_quarterly_text(self, monthly_data: List[Dict], quarter: int, year: int) -> str:
        totals = [d.get("total", 0) for d in monthly_data]
        avg    = sum(totals) / max(1, len([t for t in totals if t > 0]))
        currency = monthly_data[0].get("currency", "INR") if monthly_data else "INR"
        return (f"Q{quarter} {year} summary: Total {currency} {sum(totals):,.0f}. "
                f"Monthly average: {currency} {avg:,.0f}. "
                f"{'Spending increased' if len(totals) >= 2 and totals[-1] > totals[0] else 'Spending decreased'} over the quarter.")

    async def _generate_insights(self, report: Dict) -> str:
        if not self.llm:
            return ""
        spending = report.get("spending", {})
        budget   = report.get("budget", {})
        prompt   = f"""Provide 2-3 brief, actionable financial insights based on:
Spending: {json.dumps(spending.get('by_category', {}), indent=0)}
Budget status: {', '.join(budget.get('over_budget_categories', [])) or 'all within budget'}
Savings rate: {report.get('savings_rate', 0):.0f}%

Keep it to 2-3 sentences, practical and specific. No preamble."""
        return await self.llm.complete(prompt, max_tokens=200, temperature=0.4)

    async def _render_html(self, report: Dict, report_type: str) -> str:
        """Render report as HTML file."""
        fname = f"report_{report_type}_{report.get('period', 'unknown')}_{int(time.time())}.html"
        path  = os.path.join(self._output_dir, fname)
        spending = report.get("spending", {})
        by_cat   = spending.get("by_category", {})
        currency = spending.get("currency", "INR")

        cat_rows = "".join([
            f"<tr><td>{c.replace('_',' ').title()}</td><td>{currency} {a:,.2f}</td>"
            f"<td>{spending.get('total',1) and round(a/spending.get('total',1)*100,1):.1f}%</td></tr>"
            for c, a in sorted(by_cat.items(), key=lambda x: -x[1])
        ])

        html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Financial Report {report.get('period','')}</title>
<style>
body{{font-family:Arial,sans-serif;max-width:900px;margin:30px auto;padding:0 20px;color:#333}}
h1{{color:#1a237e;border-bottom:3px solid #1a237e;padding-bottom:10px}}
h2{{color:#283593;margin-top:25px}}
.card{{background:#f5f5f5;border-radius:8px;padding:15px;margin:10px 0;border-left:4px solid #1a237e}}
.metric{{display:inline-block;background:#fff;border:1px solid #ddd;border-radius:8px;padding:15px 20px;margin:8px;text-align:center;min-width:140px}}
.metric-value{{font-size:24px;font-weight:bold;color:#1a237e}}
.metric-label{{font-size:12px;color:#666;margin-top:5px}}
table{{width:100%;border-collapse:collapse;margin:15px 0}}
th{{background:#1a237e;color:white;padding:10px;text-align:left}}
td{{padding:8px;border-bottom:1px solid #eee}}
tr:hover td{{background:#f0f4ff}}
.good{{color:#2e7d32}}.warning{{color:#f57f17}}.over{{color:#c62828}}
.insights{{background:#e8f5e9;border-radius:8px;padding:15px;margin:15px 0;border-left:4px solid #2e7d32}}
</style></head><body>
<h1>📊 Financial Report — {report.get('period','')}</h1>
<div>
  <div class="metric"><div class="metric-value">{currency} {spending.get('total',0):,.0f}</div><div class="metric-label">Total Spent</div></div>
  <div class="metric"><div class="metric-value {('good' if report.get('net_savings',0)>=0 else 'over')}">{currency} {report.get('net_savings',0):,.0f}</div><div class="metric-label">Net Savings</div></div>
  <div class="metric"><div class="metric-value">{report.get('savings_rate',0):.0f}%</div><div class="metric-label">Savings Rate</div></div>
  <div class="metric"><div class="metric-value">{spending.get('transaction_count',0)}</div><div class="metric-label">Transactions</div></div>
</div>
<h2>Spending by Category</h2>
<table><tr><th>Category</th><th>Amount</th><th>% of Total</th></tr>{cat_rows}</table>
{"<div class='insights'><strong>💡 Insights:</strong><p>" + report.get('insights','') + "</p></div>" if report.get('insights') else ""}
<p style="color:#999;font-size:12px;margin-top:30px">Generated by JARVIS • {date.today().isoformat()}</p>
</body></html>"""

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path

    # ── NET WORTH ─────────────────────────────────────────────────────────────

    def update_asset(self, name: str, value: float):
        self._assets[name] = value
        self._save_net_worth()

    def update_liability(self, name: str, amount: float):
        self._liabilities[name] = amount
        self._save_net_worth()

    def add_income_source(self, name: str, monthly_amount: float, type_: str = "salary"):
        self._income_sources.append({"name": name, "monthly_amount": monthly_amount, "type": type_})
        self._save_net_worth()

    def get_net_worth(self) -> Dict:
        total_assets      = sum(self._assets.values())
        total_liabilities = sum(self._liabilities.values())
        net_worth         = total_assets - total_liabilities
        total_income      = sum(s["monthly_amount"] for s in self._income_sources)
        return {
            "net_worth": round(net_worth, 2),
            "total_assets": round(total_assets, 2),
            "total_liabilities": round(total_liabilities, 2),
            "assets": self._assets,
            "liabilities": self._liabilities,
            "monthly_income": round(total_income, 2),
            "income_sources": self._income_sources,
            "debt_to_asset_ratio": round(total_liabilities / max(1, total_assets), 3),
        }

    def _save_net_worth(self):
        try:
            os.makedirs(os.path.dirname(self._report_file), exist_ok=True)
            with open(self._report_file, "w") as f:
                json.dump({"assets": self._assets, "liabilities": self._liabilities,
                           "income_sources": self._income_sources}, f, indent=2)
        except Exception as e:
            logger.warning(f"Net worth save error: {e}")

    def _load_net_worth(self):
        if not os.path.exists(self._report_file):
            return
        try:
            with open(self._report_file) as f:
                data = json.load(f)
            self._assets         = data.get("assets", {})
            self._liabilities    = data.get("liabilities", {})
            self._income_sources = data.get("income_sources", [])
        except Exception as e:
            logger.warning(f"Net worth load error: {e}")

    def get_stats(self) -> dict:
        return {"assets": len(self._assets), "liabilities": len(self._liabilities),
                "income_sources": len(self._income_sources)}

    def __repr__(self):
        return f"<FinancialReportGenerator assets={len(self._assets)}>"