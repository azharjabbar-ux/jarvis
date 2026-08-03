"""Skill Mapper — Map and visualize user skill levels"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — SKILL MAPPER                                     ║
║                learning/skill_mapper.py                                      ║
║                                                                              ║
║  Maps user knowledge across domains. Tracks skill levels, gaps,             ║
║  dependencies, and growth trajectory with a visual competency graph.        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("JARVIS.SkillMapper")


SKILL_LEVELS = {
    0: "Unknown",
    1: "Novice",
    2: "Beginner",
    3: "Intermediate",
    4: "Advanced",
    5: "Expert",
}

# Pre-built skill trees for major domains
SKILL_TREES = {
    "python": {
        "variables_types":    {"level": 1, "depends_on": []},
        "control_flow":       {"level": 1, "depends_on": ["variables_types"]},
        "functions":          {"level": 2, "depends_on": ["control_flow"]},
        "oop":                {"level": 3, "depends_on": ["functions"]},
        "decorators":         {"level": 4, "depends_on": ["oop", "functions"]},
        "generators":         {"level": 4, "depends_on": ["functions"]},
        "async_await":        {"level": 4, "depends_on": ["functions"]},
        "type_hints":         {"level": 3, "depends_on": ["functions"]},
        "testing":            {"level": 3, "depends_on": ["functions"]},
        "data_structures":    {"level": 3, "depends_on": ["control_flow"]},
        "file_io":            {"level": 2, "depends_on": ["functions"]},
        "error_handling":     {"level": 2, "depends_on": ["functions"]},
        "standard_library":   {"level": 3, "depends_on": ["functions"]},
        "virtual_envs":       {"level": 2, "depends_on": ["variables_types"]},
        "packaging":          {"level": 4, "depends_on": ["virtual_envs", "oop"]},
        "metaclasses":        {"level": 5, "depends_on": ["oop", "decorators"]},
        "descriptors":        {"level": 5, "depends_on": ["oop"]},
    },
    "machine_learning": {
        "statistics_basics":  {"level": 1, "depends_on": []},
        "linear_algebra":     {"level": 2, "depends_on": ["statistics_basics"]},
        "calculus":           {"level": 2, "depends_on": ["statistics_basics"]},
        "numpy_pandas":       {"level": 2, "depends_on": ["statistics_basics"]},
        "data_preprocessing": {"level": 2, "depends_on": ["numpy_pandas"]},
        "supervised_learning":{"level": 3, "depends_on": ["statistics_basics", "numpy_pandas"]},
        "unsupervised_learning":{"level": 3, "depends_on": ["supervised_learning"]},
        "model_evaluation":   {"level": 3, "depends_on": ["supervised_learning"]},
        "feature_engineering":{"level": 4, "depends_on": ["data_preprocessing", "supervised_learning"]},
        "neural_networks":    {"level": 4, "depends_on": ["linear_algebra", "calculus", "supervised_learning"]},
        "deep_learning":      {"level": 4, "depends_on": ["neural_networks"]},
        "nlp_basics":         {"level": 4, "depends_on": ["deep_learning"]},
        "transformers":       {"level": 5, "depends_on": ["nlp_basics", "deep_learning"]},
        "rl_basics":          {"level": 5, "depends_on": ["neural_networks"]},
        "mlops":              {"level": 4, "depends_on": ["model_evaluation"]},
    },
    "web_development": {
        "html_basics":        {"level": 1, "depends_on": []},
        "css_basics":         {"level": 1, "depends_on": ["html_basics"]},
        "javascript_basics":  {"level": 2, "depends_on": ["html_basics"]},
        "dom_manipulation":   {"level": 2, "depends_on": ["javascript_basics"]},
        "responsive_design":  {"level": 2, "depends_on": ["css_basics"]},
        "javascript_advanced":{"level": 3, "depends_on": ["javascript_basics"]},
        "react_basics":       {"level": 3, "depends_on": ["javascript_advanced"]},
        "state_management":   {"level": 4, "depends_on": ["react_basics"]},
        "api_integration":    {"level": 3, "depends_on": ["javascript_advanced"]},
        "css_frameworks":     {"level": 2, "depends_on": ["css_basics"]},
        "typescript":         {"level": 3, "depends_on": ["javascript_advanced"]},
        "testing_frontend":   {"level": 3, "depends_on": ["react_basics"]},
        "performance_opt":    {"level": 4, "depends_on": ["react_basics", "javascript_advanced"]},
        "web_security":       {"level": 4, "depends_on": ["api_integration"]},
        "ssr_ssg":            {"level": 4, "depends_on": ["react_basics", "api_integration"]},
    },
    "data_science": {
        "excel_basics":       {"level": 1, "depends_on": []},
        "sql_basics":         {"level": 1, "depends_on": []},
        "statistics":         {"level": 2, "depends_on": ["excel_basics"]},
        "python_basics":      {"level": 2, "depends_on": []},
        "data_visualization": {"level": 2, "depends_on": ["python_basics", "statistics"]},
        "sql_advanced":       {"level": 3, "depends_on": ["sql_basics"]},
        "pandas":             {"level": 3, "depends_on": ["python_basics", "statistics"]},
        "data_cleaning":      {"level": 3, "depends_on": ["pandas"]},
        "exploratory_analysis":{"level": 3, "depends_on": ["data_visualization", "pandas"]},
        "hypothesis_testing": {"level": 3, "depends_on": ["statistics"]},
        "regression_analysis":{"level": 4, "depends_on": ["statistics", "pandas"]},
        "ml_models":          {"level": 4, "depends_on": ["regression_analysis"]},
        "big_data_tools":     {"level": 4, "depends_on": ["sql_advanced", "pandas"]},
        "dashboards":         {"level": 3, "depends_on": ["data_visualization"]},
        "storytelling":       {"level": 4, "depends_on": ["exploratory_analysis", "dashboards"]},
    },
}


@dataclass
class Skill:
    name: str
    domain: str
    level: int = 0                      # 0-5
    confidence: float = 0.5             # 0-1
    last_assessed: Optional[float] = None
    practice_count: int = 0
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)   # proof of competency
    created_at: float = field(default_factory=time.time)

    @property
    def level_name(self) -> str:
        return SKILL_LEVELS.get(self.level, "Unknown")

    def is_stale(self, days: int = 90) -> bool:
        if not self.last_assessed:
            return True
        return (time.time() - self.last_assessed) > days * 86400

    def to_dict(self) -> dict:
        return {
            "name": self.name, "domain": self.domain, "level": self.level,
            "level_name": self.level_name, "confidence": round(self.confidence, 2),
            "last_assessed": self.last_assessed, "practice_count": self.practice_count,
            "notes": self.notes, "tags": self.tags, "is_stale": self.is_stale(),
        }


class SkillMapper:
    """
    Personal skill competency tracker and knowledge gap analyzer.

    Features:
    - Track skill levels across 10+ domains
    - Pre-built skill trees with dependency graphs
    - Automatic gap detection (prerequisites not met)
    - Growth trajectory visualization
    - LLM-powered skill assessment via questions
    - Recommendations: what to learn next
    - Export skill map as diagram
    - Import from GitHub, LinkedIn, or CV text
    """

    def __init__(self, memory_manager=None, llm_router=None, data_dir: str = "data"):
        self.memory   = memory_manager
        self.llm      = llm_router
        self._skills: Dict[str, Skill] = {}             # "domain.skill_name" → Skill
        self._domains: Set[str] = set()
        self._file    = os.path.join(data_dir, "learning", "skill_map.json")
        self._stats   = {"assessments": 0, "skills_added": 0, "levels_up": 0}
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    # ── SKILL MANAGEMENT ──────────────────────────────────────────────────────

    def add_skill(self, name: str, domain: str, level: int = 0,
                  confidence: float = 0.5, notes: str = "") -> Skill:
        key   = f"{domain}.{name}"
        skill = Skill(name=name, domain=domain, level=level,
                      confidence=confidence, notes=notes,
                      last_assessed=time.time() if level > 0 else None)
        self._skills[key] = skill
        self._domains.add(domain)
        self._stats["skills_added"] += 1
        self._save()
        logger.debug(f"Skill added: {domain}/{name} level={level}")
        return skill

    def update_skill(self, name: str, domain: str, new_level: int,
                     confidence: float = None, evidence: str = "") -> bool:
        key   = f"{domain}.{name}"
        skill = self._skills.get(key)
        if not skill:
            self.add_skill(name, domain, new_level)
            return True
        old_level = skill.level
        skill.level         = max(0, min(5, new_level))
        skill.last_assessed = time.time()
        skill.practice_count += 1
        if confidence is not None:
            skill.confidence = confidence
        if evidence:
            skill.evidence.append(evidence)
            if len(skill.evidence) > 10:
                skill.evidence = skill.evidence[-8:]
        if new_level > old_level:
            self._stats["levels_up"] += 1
            logger.info(f"Level up! {domain}/{name}: {old_level} → {new_level}")
        self._save()
        return True

    def get_skill(self, name: str, domain: str) -> Optional[Skill]:
        return self._skills.get(f"{domain}.{name}")

    def get_domain_skills(self, domain: str) -> List[Skill]:
        return [s for k, s in self._skills.items() if s.domain == domain]

    # ── GAP ANALYSIS ──────────────────────────────────────────────────────────

    def find_skill_gaps(self, domain: str) -> List[Dict]:
        """Find skills in the domain tree that user hasn't mastered yet."""
        tree   = SKILL_TREES.get(domain, {})
        gaps   = []
        for skill_name, meta in tree.items():
            key   = f"{domain}.{skill_name}"
            skill = self._skills.get(key)
            current_level = skill.level if skill else 0
            required_level = meta["level"]
            if current_level < required_level:
                # Check if prerequisites are met
                prereqs_met = all(
                    (self._skills.get(f"{domain}.{p}", Skill("", "", 0)).level >= tree.get(p, {}).get("level", 1))
                    for p in meta.get("depends_on", [])
                )
                gaps.append({
                    "skill": skill_name,
                    "current_level": current_level,
                    "current_level_name": SKILL_LEVELS[current_level],
                    "required_level": required_level,
                    "required_level_name": SKILL_LEVELS[required_level],
                    "gap_size": required_level - current_level,
                    "prereqs_met": prereqs_met,
                    "prerequisites": meta.get("depends_on", []),
                    "ready_to_learn": prereqs_met and current_level < required_level,
                })
        # Sort: ready-to-learn first, then by gap size
        gaps.sort(key=lambda x: (-x["ready_to_learn"], x["required_level"] - x["current_level"]))
        return gaps

    def get_next_skills(self, domain: str, limit: int = 5) -> List[Dict]:
        """Return the top N skills to learn next in a domain."""
        gaps  = self.find_skill_gaps(domain)
        ready = [g for g in gaps if g["ready_to_learn"]]
        return ready[:limit]

    def get_prerequisites(self, skill_name: str, domain: str) -> List[str]:
        """Get all prerequisite skills (recursive)."""
        tree = SKILL_TREES.get(domain, {})
        if skill_name not in tree:
            return []
        direct = tree[skill_name].get("depends_on", [])
        all_prereqs = list(direct)
        for prereq in direct:
            all_prereqs.extend(self.get_prerequisites(prereq, domain))
        return list(dict.fromkeys(all_prereqs))   # deduplicated, order preserved

    # ── ASSESSMENT ────────────────────────────────────────────────────────────

    async def assess_skill_with_llm(self, skill_name: str, domain: str) -> Dict:
        """Use LLM to assess skill level through targeted questions."""
        if not self.llm:
            return {"error": "LLM not available for assessment"}

        self._stats["assessments"] += 1
        prompt = f"""Create a 3-question adaptive skill assessment for: {skill_name} in {domain}

Questions should:
- Start at Intermediate level
- Cover practical application, not just theory
- Be answerable in 1-3 sentences each

Format as JSON:
{{
  "questions": [
    {{"q": "question text", "level": 3, "topic": "sub-topic"}},
    ...
  ],
  "skill": "{skill_name}",
  "domain": "{domain}"
}}

JSON only, no markdown:"""

        result = await self.llm.complete(prompt, max_tokens=500, temperature=0.3)
        try:
            import re
            match = re.search(r'\{[\s\S]*\}', result)
            if match:
                data = json.loads(match.group())
                return data
        except Exception as e:
            logger.warning(f"Assessment parse error: {e}")
        return {"questions": [], "skill": skill_name, "domain": domain}

    async def infer_level_from_answers(self, skill: str, domain: str,
                                        qa_pairs: List[Tuple[str, str]]) -> int:
        """Use LLM to infer skill level from question-answer pairs."""
        if not self.llm:
            return 2   # Default to beginner

        qa_text = "\n".join([f"Q: {q}\nA: {a}" for q, a in qa_pairs])
        prompt  = f"""Based on these answers about {skill} ({domain}), rate the skill level 1-5:

{qa_text}

Scale: 1=Novice, 2=Beginner, 3=Intermediate, 4=Advanced, 5=Expert

Respond with JSON only: {{"level": N, "reasoning": "brief explanation", "confidence": 0.0-1.0}}"""

        result = await self.llm.complete(prompt, max_tokens=200, temperature=0.2)
        try:
            import re
            match = re.search(r'\{[\s\S]*\}', result)
            if match:
                data  = json.loads(match.group())
                level = int(data.get("level", 2))
                conf  = float(data.get("confidence", 0.7))
                self.update_skill(skill, domain, level, confidence=conf)
                return level
        except Exception:
            pass
        return 2

    # ── ANALYTICS ─────────────────────────────────────────────────────────────

    def get_domain_summary(self, domain: str) -> Dict:
        skills = self.get_domain_skills(domain)
        if not skills:
            return {"domain": domain, "skills_tracked": 0}
        avg_level  = sum(s.level for s in skills) / len(skills)
        tree_size  = len(SKILL_TREES.get(domain, {}))
        coverage   = len(skills) / max(1, tree_size)
        stale_count = sum(1 for s in skills if s.is_stale())
        level_dist  = {v: sum(1 for s in skills if s.level == k) for k, v in SKILL_LEVELS.items()}
        return {
            "domain": domain, "skills_tracked": len(skills),
            "avg_level": round(avg_level, 2), "avg_level_name": SKILL_LEVELS[round(avg_level)],
            "tree_coverage_pct": round(coverage * 100, 1),
            "stale_skills": stale_count, "level_distribution": level_dist,
            "tree_size": tree_size,
        }

    def get_overall_profile(self) -> Dict:
        domains  = {}
        for domain in self._domains:
            summary = self.get_domain_summary(domain)
            if summary["skills_tracked"] > 0:
                domains[domain] = summary
        total_skills  = len(self._skills)
        expert_skills = sum(1 for s in self._skills.values() if s.level == 5)
        return {
            "total_skills": total_skills, "domains": len(domains),
            "expert_skills": expert_skills,
            "strongest_domain": max(domains, key=lambda d: domains[d]["avg_level"]) if domains else None,
            "domain_summaries": domains,
        }

    def get_learning_recommendations(self, limit: int = 5) -> List[Dict]:
        """Return top skill-learning recommendations across all domains."""
        recommendations = []
        for domain in self._domains:
            next_skills = self.get_next_skills(domain, limit=3)
            for skill_info in next_skills:
                skill_info["domain"] = domain
                recommendations.append(skill_info)
        # Sort by ready-to-learn + smallest gap (easiest wins)
        recommendations.sort(key=lambda x: (not x["ready_to_learn"], x["gap_size"]))
        return recommendations[:limit]

    def import_from_text(self, text: str, domain: str = "general") -> int:
        """Parse skill mentions from CV/bio/LinkedIn text."""
        # Simple keyword extraction
        added = 0
        text_lower = text.lower()
        for domain_name, tree in SKILL_TREES.items():
            for skill_name in tree:
                if skill_name.replace("_", " ") in text_lower or skill_name in text_lower:
                    if not self.get_skill(skill_name, domain_name):
                        self.add_skill(skill_name, domain_name, level=3, confidence=0.5)
                        added += 1
        return added

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            data = {
                "skills":  {k: v.to_dict() for k, v in self._skills.items()},
                "domains": list(self._domains),
            }
            with open(self._file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"SkillMapper save error: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            for key, s_dict in data.get("skills", {}).items():
                parts = key.split(".", 1)
                if len(parts) == 2:
                    skill = Skill(
                        name=s_dict.get("name", parts[1]),
                        domain=s_dict.get("domain", parts[0]),
                        level=s_dict.get("level", 0),
                        confidence=s_dict.get("confidence", 0.5),
                        last_assessed=s_dict.get("last_assessed"),
                        practice_count=s_dict.get("practice_count", 0),
                        notes=s_dict.get("notes", ""),
                        tags=s_dict.get("tags", []),
                    )
                    self._skills[key] = skill
            self._domains = set(data.get("domains", []))
            logger.info(f"SkillMapper: loaded {len(self._skills)} skills")
        except Exception as e:
            logger.warning(f"SkillMapper load error: {e}")

    def get_stats(self) -> dict:
        return {**self._stats, "total_skills": len(self._skills),
                "domains": list(self._domains)}

    def __repr__(self):
        return f"<SkillMapper skills={len(self._skills)} domains={len(self._domains)}>"