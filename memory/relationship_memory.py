"""Relationship Memory — Friends, family, colleagues profiles"""
"""JARVIS — Relationship Memory | memory/relationship_memory.py
Stores profiles of people the user knows: friends, family, colleagues.
"""
import asyncio, json, logging, os, time, uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.RelationshipMemory")


@dataclass
class PersonProfile:
    person_id: str
    name: str
    relationship: str = "contact"   # friend|family|colleague|manager|client|other
    email: str = ""
    phone: str = ""
    birthday: str = ""              # MM-DD
    employer: str = ""
    role: str = ""
    notes: str = ""
    interests: List[str] = field(default_factory=list)
    interaction_count: int = 0
    last_interaction: Optional[float] = None
    sentiment: str = "neutral"      # positive|neutral|negative
    tags: List[str] = field(default_factory=list)
    facts: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def days_since_contact(self) -> Optional[int]:
        if not self.last_interaction:
            return None
        return int((time.time() - self.last_interaction) / 86400)

    def to_dict(self) -> dict:
        return {
            "person_id": self.person_id, "name": self.name,
            "relationship": self.relationship, "email": self.email,
            "phone": self.phone, "birthday": self.birthday,
            "employer": self.employer, "role": self.role,
            "notes": self.notes, "interests": self.interests,
            "interaction_count": self.interaction_count,
            "last_interaction": self.last_interaction,
            "sentiment": self.sentiment, "tags": self.tags,
            "facts": self.facts, "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PersonProfile":
        p = cls(person_id=d["person_id"], name=d["name"])
        for k in ["relationship","email","phone","birthday","employer","role",
                  "notes","interests","interaction_count","last_interaction",
                  "sentiment","tags","facts","created_at","metadata"]:
            if k in d:
                setattr(p, k, d[k])
        return p


class RelationshipMemory:
    """
    Stores and retrieves profiles of people the user interacts with.

    Features:
    - Add/update person profiles
    - Search by name, relationship, tag
    - Track interaction history
    - Birthday reminders
    - Relationship health score (based on recency)
    - Store facts/notes about individuals
    """

    def __init__(self, data_dir: str = "data"):
        self._file = os.path.join(data_dir, "memory_store", "relationships.json")
        self._people: Dict[str, PersonProfile] = {}
        self._lock  = asyncio.Lock()
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    async def initialize(self):
        logger.info(f"RelationshipMemory ready | {len(self._people)} contacts")

    # ── ADD / UPDATE ──────────────────────────────────────────────────────────

    async def add_person(
        self,
        name: str,
        relationship: str = "contact",
        email: str = "",
        phone: str = "",
        birthday: str = "",
        notes: str = "",
        interests: List[str] = None,
        facts: List[str] = None,
    ) -> PersonProfile:
        # Check for existing by name
        existing = await self.find_by_name(name)
        if existing:
            return await self.update_person(existing.person_id, notes=notes, interests=interests or [])

        async with self._lock:
            person = PersonProfile(
                person_id=str(uuid.uuid4()),
                name=name, relationship=relationship,
                email=email, phone=phone, birthday=birthday,
                notes=notes, interests=interests or [],
                facts=facts or [],
            )
            self._people[person.person_id] = person
            self._save()
            logger.info(f"Added contact: {name} ({relationship})")
            return person

    async def update_person(self, person_id: str, **updates) -> Optional[PersonProfile]:
        async with self._lock:
            person = self._people.get(person_id)
            if not person:
                return None
            for key, val in updates.items():
                if key == "interests" and isinstance(val, list):
                    person.interests = list(set(person.interests + val))
                elif key == "facts" and isinstance(val, list):
                    person.facts = list(set(person.facts + val))
                elif key == "notes" and val:
                    person.notes = (person.notes + "\n" + val).strip()
                elif hasattr(person, key):
                    setattr(person, key, val)
            self._save()
            return person

    async def log_interaction(self, person_id: str, note: str = "", sentiment: str = "neutral"):
        async with self._lock:
            person = self._people.get(person_id)
            if person:
                person.interaction_count += 1
                person.last_interaction  = time.time()
                person.sentiment         = sentiment
                if note:
                    person.facts.append(f"[{_today()}] {note}")
                self._save()

    async def add_fact(self, person_id: str, fact: str):
        async with self._lock:
            person = self._people.get(person_id)
            if person:
                person.facts.append(f"[{_today()}] {fact}")
                if len(person.facts) > 100:
                    person.facts = person.facts[-80:]
                self._save()

    # ── SEARCH ────────────────────────────────────────────────────────────────

    async def find_by_name(self, name: str) -> Optional[PersonProfile]:
        name_lower = name.lower()
        for person in self._people.values():
            if name_lower in person.name.lower():
                return person
        return None

    async def find_by_email(self, email: str) -> Optional[PersonProfile]:
        for person in self._people.values():
            if person.email.lower() == email.lower():
                return person
        return None

    def get_by_relationship(self, relationship: str) -> List[PersonProfile]:
        return [p for p in self._people.values() if p.relationship == relationship]

    def get_all(self) -> List[PersonProfile]:
        return sorted(self._people.values(), key=lambda p: p.name)

    def search(self, query: str) -> List[PersonProfile]:
        q = query.lower()
        return [
            p for p in self._people.values()
            if q in p.name.lower() or q in p.notes.lower()
               or q in p.role.lower() or any(q in f.lower() for f in p.facts)
        ]

    # ── REMINDERS ─────────────────────────────────────────────────────────────

    def get_birthday_reminders(self, days_ahead: int = 7) -> List[Dict]:
        """Return people with birthdays in the next N days."""
        from datetime import datetime, timedelta
        today   = datetime.now()
        results = []
        for person in self._people.values():
            if not person.birthday:
                continue
            try:
                month, day = map(int, person.birthday.split("-"))
                bday = datetime(today.year, month, day)
                if bday < today:
                    bday = datetime(today.year + 1, month, day)
                days_until = (bday - today).days
                if days_until <= days_ahead:
                    results.append({
                        "name": person.name,
                        "birthday": person.birthday,
                        "days_until": days_until,
                        "relationship": person.relationship,
                    })
            except Exception:
                pass
        return sorted(results, key=lambda x: x["days_until"])

    def get_neglected_contacts(self, days_threshold: int = 30) -> List[PersonProfile]:
        """Contacts not interacted with for N+ days (high-sentiment friends/family only)."""
        return [
            p for p in self._people.values()
            if p.relationship in ("friend", "family")
            and p.sentiment == "positive"
            and p.days_since_contact() is not None
            and p.days_since_contact() >= days_threshold
        ]

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            with open(self._file, "w") as f:
                json.dump([p.to_dict() for p in self._people.values()], f, indent=2)
        except Exception as e:
            logger.warning(f"Relationship save failed: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                for d in json.load(f):
                    p = PersonProfile.from_dict(d)
                    self._people[p.person_id] = p
        except Exception as e:
            logger.warning(f"Relationship load failed: {e}")

    def get_stats(self) -> dict:
        by_rel = {}
        for p in self._people.values():
            by_rel[p.relationship] = by_rel.get(p.relationship, 0) + 1
        return {"total": len(self._people), "by_relationship": by_rel}

    def __repr__(self):
        return f"<RelationshipMemory people={len(self._people)}>"


def _today() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d")