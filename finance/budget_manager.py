"""Budget Manager — Set budgets and alert on overspend"""
"""JARVIS — Budget Manager | finance/budget_manager.py
Set budgets per category, track progress, fire alerts, and suggest adjustments.
"""
import asyncio, json, logging, os, time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.BudgetManager")


@dataclass
class Budget:
    category: str
    monthly_limit: float
    currency: str = "INR"
    alert_threshold: float = 0.80    # Alert when 80% spent
    spent: float = 0.0
    month: str = field(default_factory=lambda: date.today().strftime("%Y-%m"))
    created_at: float = field(default_factory=time.time)

    @property
    def remaining(self) -> float:
        return max(0.0, self.monthly_limit - self.spent)

    @property
    def usage_pct(self) -> float:
        return min(100.0, self.spent / max(0.01, self.monthly_limit) * 100)

    @property
    def is_over_budget(self) -> bool:
        return self.spent > self.monthly_limit

    @property
    def status(self) -> str:
        pct = self.usage_pct
        if pct >= 100: return "over_budget"
        if pct >= self.alert_threshold * 100: return "warning"
        if pct >= 50: return "on_track"
        return "good"

    def to_dict(self) -> dict:
        return {"category": self.category, "limit": self.monthly_limit,
                "spent": round(self.spent, 2), "remaining": round(self.remaining, 2),
                "usage_pct": round(self.usage_pct, 1), "status": self.status,
                "currency": self.currency}


class BudgetManager:
    """Budget tracking with alerts, projections, and savings recommendations."""

    def __init__(self, notification_manager=None, data_dir: str = "data"):
        self.notif_manager  = notification_manager
        self._budgets: Dict[str, Budget] = {}
        self._alerts_fired: set = set()
        self._savings_goals: List[Dict] = []
        self._file = os.path.join(data_dir, "finance", "budgets.json")
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    def set_budget(self, category: str, monthly_limit: float,
                    currency: str = None, alert_at: float = 0.80) -> Budget:
        currency = currency or os.getenv("DEFAULT_CURRENCY", "INR")
        current  = self._budgets.get(category)
        month    = date.today().strftime("%Y-%m")
        spent    = current.spent if current and current.month == month else 0.0
        budget   = Budget(category=category, monthly_limit=monthly_limit,
                          currency=currency, alert_threshold=alert_at,
                          spent=spent, month=month)
        self._budgets[category] = budget
        self._save()
        logger.info(f"Budget set: {category} = {currency} {monthly_limit:.0f}/month")
        return budget

    def set_budgets_bulk(self, budget_dict: Dict[str, float]) -> List[Budget]:
        return [self.set_budget(cat, amount) for cat, amount in budget_dict.items()]

    async def record_spending(self, category: str, amount: float) -> Optional[str]:
        """Record spending against a budget category. Returns alert message if triggered."""
        month = date.today().strftime("%Y-%m")
        if category not in self._budgets:
            return None
        budget = self._budgets[category]
        if budget.month != month:
            budget.spent = 0.0
            budget.month = month
            self._alerts_fired.discard(f"{category}_{month}_warn")
            self._alerts_fired.discard(f"{category}_{month}_over")
        budget.spent += amount
        self._save()
        return await self.check_alert(category, amount)

    async def check_alert(self, category: str, new_amount: float = 0) -> Optional[str]:
        """Check if any budget threshold is exceeded and fire alerts."""
        budget = self._budgets.get(category)
        if not budget:
            return None

        month     = date.today().strftime("%Y-%m")
        warn_key  = f"{category}_{month}_warn"
        over_key  = f"{category}_{month}_over"
        alert_msg = None

        if budget.is_over_budget and over_key not in self._alerts_fired:
            self._alerts_fired.add(over_key)
            alert_msg = (f"⚠️ OVER BUDGET: {category.title()} budget exceeded! "
                         f"Spent {budget.currency} {budget.spent:.0f} / {budget.monthly_limit:.0f}")
            if self.notif_manager:
                self.notif_manager.notify(title="Budget Alert", message=alert_msg, urgency="high")
            logger.warning(alert_msg)

        elif budget.usage_pct >= budget.alert_threshold * 100 and warn_key not in self._alerts_fired:
            self._alerts_fired.add(warn_key)
            alert_msg = (f"💰 Budget Warning: {category.title()} at {budget.usage_pct:.0f}%. "
                         f"{budget.currency} {budget.remaining:.0f} remaining this month.")
            if self.notif_manager:
                self.notif_manager.notify(title="Budget Warning", message=alert_msg, urgency="normal")

        return alert_msg

    def update_from_expenses(self, expenses: List[Any]):
        """Sync budget spending from expense list."""
        month = date.today().strftime("%Y-%m")
        for budget in self._budgets.values():
            if budget.month != month:
                budget.spent = 0.0
                budget.month = month
        for expense in expenses:
            if expense.date.startswith(month):
                cat = expense.category
                if cat in self._budgets:
                    self._budgets[cat].spent += expense.amount
        self._save()

    def get_budget_summary(self) -> Dict:
        total_budget = sum(b.monthly_limit for b in self._budgets.values())
        total_spent  = sum(b.spent for b in self._budgets.values())
        over_budget  = [b.category for b in self._budgets.values() if b.is_over_budget]
        near_limit   = [b.category for b in self._budgets.values()
                        if b.usage_pct >= b.alert_threshold * 100 and not b.is_over_budget]
        currency = list(self._budgets.values())[0].currency if self._budgets else "INR"
        return {
            "total_budget": round(total_budget, 2),
            "total_spent":  round(total_spent, 2),
            "total_remaining": round(total_budget - total_spent, 2),
            "overall_usage_pct": round(total_spent / max(0.01, total_budget) * 100, 1),
            "over_budget_categories": over_budget,
            "warning_categories": near_limit,
            "currency": currency,
            "categories": [b.to_dict() for b in sorted(self._budgets.values(),
                                                         key=lambda b: -b.usage_pct)],
        }

    def get_projection(self, category: str = None) -> Dict:
        """Project end-of-month spending based on current pace."""
        today    = date.today()
        day      = today.day
        days_in_month = 30
        scale    = days_in_month / max(1, day)
        results  = {}
        budgets  = [self._budgets[category]] if category and category in self._budgets \
                   else list(self._budgets.values())
        for b in budgets:
            projected = b.spent * scale
            results[b.category] = {
                "current":    round(b.spent, 2),
                "projected":  round(projected, 2),
                "budget":     b.monthly_limit,
                "on_track":   projected <= b.monthly_limit,
                "surplus_deficit": round(b.monthly_limit - projected, 2),
            }
        return results

    def add_savings_goal(self, name: str, target: float, deadline: str,
                          currency: str = None) -> Dict:
        goal = {"id": str(len(self._savings_goals) + 1), "name": name,
                "target": target, "saved": 0.0,
                "deadline": deadline, "currency": currency or os.getenv("DEFAULT_CURRENCY","INR"),
                "created": date.today().isoformat()}
        self._savings_goals.append(goal)
        self._save()
        return goal

    def update_savings(self, goal_id: str, amount: float) -> Optional[Dict]:
        for goal in self._savings_goals:
            if goal["id"] == goal_id:
                goal["saved"] = round(goal.get("saved", 0) + amount, 2)
                goal["progress_pct"] = round(goal["saved"] / max(0.01, goal["target"]) * 100, 1)
                self._save()
                return goal
        return None

    def get_savings_goals(self) -> List[Dict]:
        for goal in self._savings_goals:
            goal["progress_pct"] = round(goal.get("saved", 0) / max(0.01, goal["target"]) * 100, 1)
            try:
                deadline = date.fromisoformat(goal["deadline"])
                days_left = (deadline - date.today()).days
                goal["days_remaining"] = max(0, days_left)
                needed   = goal["target"] - goal.get("saved", 0)
                goal["daily_saving_needed"] = round(needed / max(1, days_left), 2) if days_left > 0 else 0
            except Exception:
                pass
        return self._savings_goals

    def _save(self):
        try:
            with open(self._file, "w") as f:
                json.dump({
                    "budgets": {k: v.to_dict() for k, v in self._budgets.items()},
                    "savings_goals": self._savings_goals,
                }, f, indent=2)
        except Exception as e:
            logger.warning(f"Budget save error: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            for cat, bd in data.get("budgets", {}).items():
                self._budgets[cat] = Budget(
                    category=cat, monthly_limit=bd.get("limit", 0),
                    currency=bd.get("currency", "INR"),
                    spent=bd.get("spent", 0),
                    month=bd.get("month", date.today().strftime("%Y-%m")),
                )
            self._savings_goals = data.get("savings_goals", [])
        except Exception as e:
            logger.warning(f"Budget load error: {e}")

    def get_stats(self) -> dict:
        return {"budgets": len(self._budgets),
                "savings_goals": len(self._savings_goals),
                "over_budget": sum(1 for b in self._budgets.values() if b.is_over_budget)}

    def __repr__(self):
        return f"<BudgetManager budgets={len(self._budgets)}>"