"""Progress Tracker — Track skill improvement over time"""
"""JARVIS — Progress Tracker | learning/progress_tracker.py
Unified learning analytics: streaks, retention, goals, and growth reports.
"""
import asyncio, json, logging, os, time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.ProgressTracker")


@dataclass
class DailyActivity:
    date: str                              # YYYY-MM-DD
    minutes_studied: float = 0.0
    cards_reviewed: int = 0
    cards_correct: int = 0
    quizzes_taken: int = 0
    quiz_accuracy: float = 0.0
    topics_studied: List[str] = field(default_factory=list)
    milestones_completed: int = 0
    xp_earned: int = 0

    def to_dict(self) -> dict:
        return {
            "date": self.date, "minutes": round(self.minutes_studied, 1),
            "cards": self.cards_reviewed, "accuracy": round(self.quiz_accuracy, 1),
            "xp": self.xp_earned, "milestones": self.milestones_completed,
        }


class ProgressTracker:
    """
    Unified learning progress analytics and gamification engine.

    Tracks:
    - Daily study streaks (like Duolingo)
    - Total XP + level progression
    - Retention curves per topic
    - Goal completion rates
    - Weekly/monthly progress reports
    - Skill growth over time

    Gamification:
    - XP for every review, quiz, and milestone
    - Level system (1-100 based on total XP)
    - Streak rewards
    - Achievement badges
    - Weekly challenges
    """

    XP_TABLE = {
        "card_review_correct": 5, "card_review_fail": 1,
        "quiz_question_correct": 15, "quiz_completed": 50,
        "milestone_completed": 200, "streak_day": 10,
        "new_skill_added": 20, "daily_goal_met": 30,
    }

    LEVEL_THRESHOLDS = [0, 100, 250, 500, 850, 1300, 1850, 2500, 3250, 4100,
                         5000, 6100, 7400, 8900, 10600, 12500, 14600, 17000,
                         19700, 22700, 26000]  # XP needed for each level

    ACHIEVEMENTS = {
        "first_card":       {"title": "Card Shark 🃏",       "desc": "Reviewed your first flashcard"},
        "streak_7":         {"title": "Week Warrior 🗓️",     "desc": "7-day study streak"},
        "streak_30":        {"title": "Month Master 📅",     "desc": "30-day study streak"},
        "perfect_quiz":     {"title": "Quiz Ace 🎯",         "desc": "Got 100% on a quiz"},
        "100_cards":        {"title": "Century Club 💯",     "desc": "Reviewed 100 flashcards"},
        "1000_cards":       {"title": "Card Master 🏆",      "desc": "Reviewed 1000 flashcards"},
        "first_milestone":  {"title": "On Your Way 🚀",      "desc": "Completed first milestone"},
        "10_milestones":    {"title": "Milestone Crusher ⚡", "desc": "Completed 10 milestones"},
        "level_10":         {"title": "Rising Star ⭐",      "desc": "Reached level 10"},
        "level_25":         {"title": "Expert Learner 🎓",   "desc": "Reached level 25"},
    }

    def __init__(self, flashcard_engine=None, quiz_generator=None,
                  skill_mapper=None, data_dir: str = "data"):
        self.flashcard_engine = flashcard_engine
        self.quiz_generator   = quiz_generator
        self.skill_mapper     = skill_mapper
        self._activity: Dict[str, DailyActivity] = {}
        self._total_xp: int   = 0
        self._level: int      = 1
        self._streak: int     = 0
        self._longest_streak: int = 0
        self._last_activity_date: Optional[str] = None
        self._earned_achievements: List[str] = []
        self._goals: List[Dict] = []
        self._file = os.path.join(data_dir, "learning", "progress.json")
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    # ── XP & LEVELS ───────────────────────────────────────────────────────────

    def award_xp(self, event: str, count: int = 1) -> int:
        """Award XP for a learning event."""
        xp_per  = self.XP_TABLE.get(event, 0)
        xp_total = xp_per * count
        self._total_xp += xp_total

        old_level = self._level
        self._level = self._compute_level(self._total_xp)

        today = self._today()
        if today not in self._activity:
            self._activity[today] = DailyActivity(date=today)
        self._activity[today].xp_earned += xp_total

        if self._level > old_level:
            logger.info(f"🎉 Level up! {old_level} → {self._level}")
            self._check_level_achievements()

        self._save()
        return xp_total

    def _compute_level(self, xp: int) -> int:
        level = 1
        for i, threshold in enumerate(self.LEVEL_THRESHOLDS):
            if xp >= threshold:
                level = i + 1
        return min(level, 100)

    def get_xp_for_next_level(self) -> int:
        if self._level >= len(self.LEVEL_THRESHOLDS):
            return 0
        return self.LEVEL_THRESHOLDS[self._level] - self._total_xp

    # ── STREAKS ───────────────────────────────────────────────────────────────

    def update_streak(self) -> int:
        """Update streak based on today's activity."""
        today     = self._today()
        yesterday = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")

        if self._last_activity_date == yesterday:
            self._streak += 1
        elif self._last_activity_date != today:
            if self._last_activity_date and self._last_activity_date < yesterday:
                self._streak = 1   # Streak broken
            elif not self._last_activity_date:
                self._streak = 1

        self._longest_streak = max(self._longest_streak, self._streak)
        self._last_activity_date = today
        self.award_xp("streak_day")

        # Streak milestones
        if self._streak == 7:
            self._unlock_achievement("streak_7")
        elif self._streak == 30:
            self._unlock_achievement("streak_30")

        self._save()
        return self._streak

    # ── ACTIVITY LOGGING ──────────────────────────────────────────────────────

    def log_card_review(self, correct: bool, topic: str = ""):
        today = self._today()
        if today not in self._activity:
            self._activity[today] = DailyActivity(date=today)
        act = self._activity[today]
        act.cards_reviewed += 1
        if correct:
            act.cards_correct += 1
        if topic and topic not in act.topics_studied:
            act.topics_studied.append(topic)

        event = "card_review_correct" if correct else "card_review_fail"
        self.award_xp(event)

        # Achievements
        total_reviews = sum(a.cards_reviewed for a in self._activity.values())
        if total_reviews == 1:
            self._unlock_achievement("first_card")
        elif total_reviews == 100:
            self._unlock_achievement("100_cards")
        elif total_reviews == 1000:
            self._unlock_achievement("1000_cards")

    def log_quiz_completed(self, accuracy_pct: float, question_count: int, topic: str = ""):
        today = self._today()
        if today not in self._activity:
            self._activity[today] = DailyActivity(date=today)
        act = self._activity[today]
        act.quizzes_taken  += 1
        act.quiz_accuracy   = accuracy_pct
        if topic and topic not in act.topics_studied:
            act.topics_studied.append(topic)
        self.award_xp("quiz_completed")
        self.award_xp("quiz_question_correct", int(question_count * accuracy_pct / 100))
        if accuracy_pct >= 100:
            self._unlock_achievement("perfect_quiz")

    def log_milestone_completed(self, milestone_title: str):
        today = self._today()
        if today not in self._activity:
            self._activity[today] = DailyActivity(date=today)
        self._activity[today].milestones_completed += 1
        self.award_xp("milestone_completed")
        total = sum(a.milestones_completed for a in self._activity.values())
        if total == 1:
            self._unlock_achievement("first_milestone")
        elif total == 10:
            self._unlock_achievement("10_milestones")

    def log_study_time(self, minutes: float, topic: str = ""):
        today = self._today()
        if today not in self._activity:
            self._activity[today] = DailyActivity(date=today)
        self._activity[today].minutes_studied += minutes

    # ── REPORTS ───────────────────────────────────────────────────────────────

    def get_today_summary(self) -> Dict:
        today = self._today()
        act   = self._activity.get(today, DailyActivity(date=today))
        return {
            "date": today, "xp_today": act.xp_earned,
            "cards_reviewed": act.cards_reviewed,
            "accuracy": round(act.cards_correct / max(1, act.cards_reviewed) * 100, 1),
            "quizzes": act.quizzes_taken, "minutes": round(act.minutes_studied, 1),
            "topics": act.topics_studied, "milestones": act.milestones_completed,
            "streak": self._streak, "total_xp": self._total_xp, "level": self._level,
        }

    def get_weekly_report(self) -> Dict:
        today = date.today()
        days  = [(today - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(6, -1, -1)]
        week_data = []
        for d in days:
            act = self._activity.get(d, DailyActivity(date=d))
            week_data.append(act.to_dict())

        total_xp      = sum(a["xp"] for a in week_data)
        total_cards    = sum(a["cards"] for a in week_data)
        total_minutes  = sum(a["minutes"] for a in week_data)
        active_days    = sum(1 for a in week_data if a["xp"] > 0)
        return {
            "week": f"{days[0]} to {days[-1]}",
            "total_xp": total_xp, "total_cards": total_cards,
            "total_hours": round(total_minutes / 60, 1),
            "active_days": active_days,
            "daily_data": week_data,
            "streak": self._streak,
            "avg_daily_xp": round(total_xp / 7, 0),
        }

    def get_full_profile(self) -> Dict:
        total_cards    = sum(a.cards_reviewed for a in self._activity.values())
        total_correct  = sum(a.cards_correct  for a in self._activity.values())
        total_quizzes  = sum(a.quizzes_taken  for a in self._activity.values())
        total_minutes  = sum(a.minutes_studied for a in self._activity.values())
        total_milestones = sum(a.milestones_completed for a in self._activity.values())
        active_days    = len([a for a in self._activity.values() if a.xp_earned > 0])
        return {
            "level": self._level, "total_xp": self._total_xp,
            "xp_to_next": self.get_xp_for_next_level(),
            "current_streak": self._streak,
            "longest_streak": self._longest_streak,
            "active_days": active_days,
            "total_cards_reviewed": total_cards,
            "overall_accuracy": round(total_correct / max(1, total_cards) * 100, 1),
            "total_quizzes": total_quizzes,
            "total_study_hours": round(total_minutes / 60, 1),
            "total_milestones": total_milestones,
            "achievements": [self.ACHIEVEMENTS[a]["title"] for a in self._earned_achievements],
            "achievements_count": len(self._earned_achievements),
        }

    def get_retention_by_topic(self) -> Dict[str, float]:
        """Calculate retention rate per topic from flashcard data."""
        if not self.flashcard_engine:
            return {}
        decks = self.flashcard_engine._cards.values()
        topic_stats: Dict[str, List] = {}
        for card in decks:
            t = card.topic or card.deck
            topic_stats.setdefault(t, []).append(card.retention_rate)
        return {t: round(sum(v)/len(v), 2) for t, v in topic_stats.items()}

    # ── GOALS ─────────────────────────────────────────────────────────────────

    def set_daily_goal(self, xp_target: int = 50, cards_target: int = 20,
                        minutes_target: float = 30):
        self._goals = [
            {"type": "xp",      "target": xp_target,      "label": f"Earn {xp_target} XP"},
            {"type": "cards",   "target": cards_target,   "label": f"Review {cards_target} cards"},
            {"type": "minutes", "target": minutes_target, "label": f"Study {minutes_target:.0f} min"},
        ]
        self._save()

    def check_daily_goals(self) -> List[Dict]:
        today = self._activity.get(self._today(), DailyActivity(date=self._today()))
        results = []
        for goal in self._goals:
            current = {
                "xp":      today.xp_earned,
                "cards":   today.cards_reviewed,
                "minutes": today.minutes_studied,
            }.get(goal["type"], 0)
            pct = min(100, int(current / max(1, goal["target"]) * 100))
            results.append({
                "label": goal["label"], "current": current,
                "target": goal["target"], "pct": pct, "done": pct >= 100,
            })
        return results

    # ── ACHIEVEMENTS ──────────────────────────────────────────────────────────

    def _unlock_achievement(self, achievement_id: str):
        if achievement_id not in self._earned_achievements:
            self._earned_achievements.append(achievement_id)
            info = self.ACHIEVEMENTS.get(achievement_id, {})
            logger.info(f"🏆 Achievement unlocked: {info.get('title', achievement_id)}")
            self._save()

    def _check_level_achievements(self):
        if self._level >= 10:
            self._unlock_achievement("level_10")
        if self._level >= 25:
            self._unlock_achievement("level_25")

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            data = {
                "total_xp": self._total_xp, "level": self._level,
                "streak": self._streak, "longest_streak": self._longest_streak,
                "last_activity": self._last_activity_date,
                "achievements": self._earned_achievements, "goals": self._goals,
                "activity": {d: a.to_dict() for d, a in self._activity.items()},
            }
            with open(self._file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Progress save error: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            self._total_xp              = data.get("total_xp", 0)
            self._level                 = data.get("level", 1)
            self._streak                = data.get("streak", 0)
            self._longest_streak        = data.get("longest_streak", 0)
            self._last_activity_date    = data.get("last_activity")
            self._earned_achievements   = data.get("achievements", [])
            self._goals                 = data.get("goals", [])
            for d, a_data in data.get("activity", {}).items():
                act = DailyActivity(
                    date=d,
                    minutes_studied=a_data.get("minutes", 0),
                    cards_reviewed=a_data.get("cards", 0),
                    xp_earned=a_data.get("xp", 0),
                    milestones_completed=a_data.get("milestones", 0),
                )
                self._activity[d] = act
            logger.info(f"Progress loaded: level={self._level} xp={self._total_xp} streak={self._streak}")
        except Exception as e:
            logger.warning(f"Progress load error: {e}")

    def _today(self) -> str:
        return date.today().strftime("%Y-%m-%d")

    def get_stats(self) -> dict:
        return {"level": self._level, "xp": self._total_xp, "streak": self._streak,
                "achievements": len(self._earned_achievements), "days_tracked": len(self._activity)}

    def __repr__(self):
        return f"<ProgressTracker level={self._level} xp={self._total_xp} streak={self._streak}>"