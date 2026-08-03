"""Learning Path — Suggest courses, videos, books"""
"""JARVIS — Learning Path | learning/learning_path.py
AI-generated personalized learning paths with milestones, resources, and pacing.
"""
import asyncio, json, logging, os, time, uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.LearningPath")


@dataclass
class Milestone:
    milestone_id: str
    title: str
    description: str
    skills: List[str] = field(default_factory=list)
    resources: List[Dict] = field(default_factory=list)   # {type, title, url, duration_hr}
    estimated_hours: float = 5.0
    order: int = 0
    completed: bool = False
    completed_at: Optional[float] = None
    quiz_topic: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.milestone_id, "title": self.title,
            "description": self.description, "skills": self.skills,
            "resources": self.resources, "estimated_hours": self.estimated_hours,
            "order": self.order, "completed": self.completed,
        }


@dataclass
class LearningPath:
    path_id: str
    goal: str
    current_level: str
    target_level: str
    milestones: List[Milestone] = field(default_factory=list)
    total_hours: float = 0.0
    daily_hours: float = 1.0
    current_milestone: int = 0
    created_at: float = field(default_factory=time.time)
    target_completion: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    progress_pct: float = 0.0

    def get_next_milestone(self) -> Optional[Milestone]:
        pending = [m for m in self.milestones if not m.completed]
        return pending[0] if pending else None

    def complete_milestone(self, milestone_id: str) -> bool:
        for m in self.milestones:
            if m.milestone_id == milestone_id:
                m.completed    = True
                m.completed_at = time.time()
                self.progress_pct = sum(1 for ms in self.milestones if ms.completed) / max(1, len(self.milestones)) * 100
                return True
        return False

    def days_to_complete(self) -> float:
        remaining = sum(m.estimated_hours for m in self.milestones if not m.completed)
        return remaining / max(0.1, self.daily_hours)

    def to_dict(self) -> dict:
        return {
            "path_id": self.path_id, "goal": self.goal,
            "current_level": self.current_level, "target_level": self.target_level,
            "total_hours": self.total_hours, "daily_hours": self.daily_hours,
            "progress_pct": round(self.progress_pct, 1),
            "days_remaining": round(self.days_to_complete(), 0),
            "milestones_total": len(self.milestones),
            "milestones_done": sum(1 for m in self.milestones if m.completed),
            "milestones": [m.to_dict() for m in self.milestones],
        }


LEARNING_PATH_PROMPT = """Create a detailed personalized learning path.

Goal: {goal}
Current Level: {current_level}
Target Level: {target_level}
Daily Time Available: {daily_hours} hours/day
Learning Style: {style}
Deadline Preference: {deadline}
Background: {background}

Create a comprehensive, ordered learning path with 5-8 milestones.

Return ONLY valid JSON (no markdown):
{{
  "total_hours": 80,
  "recommended_daily_hours": 1.5,
  "milestones": [
    {{
      "title": "Milestone title",
      "description": "What you'll learn and why it matters",
      "skills": ["skill1", "skill2"],
      "estimated_hours": 12,
      "resources": [
        {{"type": "course|book|video|practice|doc", "title": "Resource name", "url": "", "duration_hr": 5}},
        {{"type": "practice", "title": "Project: Build X", "url": "", "duration_hr": 4}}
      ],
      "quiz_topic": "topic to quiz on completion"
    }}
  ],
  "success_metrics": ["what success looks like"],
  "common_pitfalls": ["mistakes to avoid"]
}}"""


class LearningPathEngine:
    """
    Personalized learning path creator and tracker.

    Features:
    - LLM-generated paths for any skill/goal
    - Milestone-based progress tracking
    - Resource recommendations (courses, books, videos, projects)
    - Daily schedule generator
    - Adaptive pacing (adjust based on actual progress)
    - Integration with SkillMapper and FlashcardEngine
    - Completion certificates / summaries
    """

    def __init__(self, llm_router=None, skill_mapper=None, data_dir: str = "data"):
        self.llm          = llm_router
        self.skill_mapper = skill_mapper
        self._paths: Dict[str, LearningPath] = {}
        self._file = os.path.join(data_dir, "learning", "paths.json")
        self._stats = {"paths_created": 0, "milestones_completed": 0}
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    async def create_path(
        self,
        goal: str,
        current_level: str = "beginner",
        target_level: str = "intermediate",
        daily_hours: float = 1.0,
        learning_style: str = "mixed",
        deadline_months: int = 3,
        background: str = "",
    ) -> LearningPath:
        """Generate a personalized learning path using LLM."""
        if not self.llm:
            return self._create_placeholder_path(goal, current_level, target_level)

        deadline = f"{deadline_months} months"
        prompt   = LEARNING_PATH_PROMPT.format(
            goal=goal, current_level=current_level, target_level=target_level,
            daily_hours=daily_hours, style=learning_style,
            deadline=deadline, background=background or "not specified",
        )
        result = await self.llm.complete(prompt, max_tokens=2500, temperature=0.5)

        import re
        try:
            match = re.search(r'\{[\s\S]*\}', result)
            data  = json.loads(match.group() if match else result)
        except Exception as e:
            logger.warning(f"Path parse error: {e}")
            return self._create_placeholder_path(goal, current_level, target_level)

        milestones = []
        for i, m_data in enumerate(data.get("milestones", [])):
            milestone = Milestone(
                milestone_id=str(uuid.uuid4())[:8],
                title=m_data.get("title", f"Step {i+1}"),
                description=m_data.get("description", ""),
                skills=m_data.get("skills", []),
                resources=m_data.get("resources", []),
                estimated_hours=float(m_data.get("estimated_hours", 5)),
                order=i,
                quiz_topic=m_data.get("quiz_topic", goal),
            )
            milestones.append(milestone)

        total_hours = float(data.get("total_hours", sum(m.estimated_hours for m in milestones)))
        target_date = time.time() + total_hours / max(0.1, daily_hours) * 86400

        path = LearningPath(
            path_id=str(uuid.uuid4())[:8],
            goal=goal, current_level=current_level, target_level=target_level,
            milestones=milestones, total_hours=total_hours,
            daily_hours=data.get("recommended_daily_hours", daily_hours),
            target_completion=target_date,
        )
        self._paths[path.path_id] = path
        self._stats["paths_created"] += 1
        self._save()
        logger.info(f"Learning path created: {goal} | {len(milestones)} milestones | {total_hours:.0f}h")
        return path

    def _create_placeholder_path(self, goal: str, current_level: str, target_level: str) -> LearningPath:
        milestones = [
            Milestone(str(uuid.uuid4())[:8], f"Foundation: {goal}", f"Build core understanding of {goal}",
                      estimated_hours=10, order=0),
            Milestone(str(uuid.uuid4())[:8], f"Practice: {goal}", f"Apply {goal} in hands-on projects",
                      estimated_hours=15, order=1),
            Milestone(str(uuid.uuid4())[:8], f"Advanced: {goal}", f"Master advanced concepts in {goal}",
                      estimated_hours=20, order=2),
        ]
        path = LearningPath(
            path_id=str(uuid.uuid4())[:8],
            goal=goal, current_level=current_level, target_level=target_level,
            milestones=milestones, total_hours=45,
        )
        self._paths[path.path_id] = path
        self._save()
        return path

    async def complete_milestone(self, path_id: str, milestone_id: str) -> Dict:
        path = self._paths.get(path_id)
        if not path:
            return {"error": "Path not found"}
        success = path.complete_milestone(milestone_id)
        if success:
            self._stats["milestones_completed"] += 1
            self._save()
            next_m = path.get_next_milestone()
            return {
                "success": True,
                "progress_pct": path.progress_pct,
                "days_remaining": round(path.days_to_complete()),
                "next_milestone": next_m.to_dict() if next_m else None,
                "completed": path.progress_pct >= 100,
            }
        return {"error": "Milestone not found"}

    def get_today_plan(self, path_id: str) -> Dict:
        path = self._paths.get(path_id)
        if not path:
            return {}
        next_m = path.get_next_milestone()
        if not next_m:
            return {"message": "All milestones complete! 🎉"}
        daily_hours = path.daily_hours
        resources   = [r for r in next_m.resources if r.get("duration_hr", 0) <= daily_hours][:2]
        return {
            "milestone": next_m.title,
            "today_resources": resources,
            "daily_hours": daily_hours,
            "milestone_progress": "In progress",
        }

    def get_path(self, path_id: str) -> Optional[LearningPath]:
        return self._paths.get(path_id)

    def list_paths(self) -> List[Dict]:
        return [p.to_dict() for p in sorted(self._paths.values(), key=lambda p: -p.created_at)]

    def _save(self):
        try:
            with open(self._file, "w") as f:
                json.dump({pid: p.to_dict() for pid, p in self._paths.items()}, f, indent=2)
        except Exception as e:
            logger.warning(f"Path save error: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            for pid, pd in data.items():
                milestones = [
                    Milestone(
                        milestone_id=m.get("id", str(uuid.uuid4())[:8]),
                        title=m.get("title", ""),
                        description=m.get("description", ""),
                        skills=m.get("skills", []),
                        resources=m.get("resources", []),
                        estimated_hours=m.get("estimated_hours", 5),
                        order=m.get("order", 0),
                        completed=m.get("completed", False),
                    )
                    for m in pd.get("milestones", [])
                ]
                path = LearningPath(
                    path_id=pd.get("path_id", pid),
                    goal=pd.get("goal", ""),
                    current_level=pd.get("current_level", "beginner"),
                    target_level=pd.get("target_level", "intermediate"),
                    milestones=milestones,
                    total_hours=pd.get("total_hours", 0),
                    daily_hours=pd.get("daily_hours", 1.0),
                    progress_pct=pd.get("progress_pct", 0.0),
                )
                self._paths[pid] = path
        except Exception as e:
            logger.warning(f"Path load error: {e}")

    def get_stats(self) -> dict:
        return {**self._stats, "total_paths": len(self._paths)}

    def __repr__(self):
        return f"<LearningPathEngine paths={len(self._paths)}>"