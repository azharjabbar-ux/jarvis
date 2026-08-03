"""Long-Term Memory — Preferences, goals, interests (Vector DB)"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — LONG TERM MEMORY                                 ║
║                memory/long_term.py                                           ║
║                                                                              ║
║  Persistent vector-based memory using ChromaDB (local) or Pinecone           ║
║  (cloud). Stores preferences, interests, goals, facts about the user.        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.LongTermMemory")


@dataclass
class MemoryEntry:
    """A single long-term memory entry."""
    memory_id: str
    content: str                       # Human-readable content
    source: str = "system"             # Which agent/module stored this
    category: str = "general"         # preference | goal | fact | habit | experience
    importance: float = 0.5           # 0.0–1.0
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    embedding: Optional[List[float]] = None

    def to_dict(self) -> dict:
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "source": self.source,
            "category": self.category,
            "importance": self.importance,
            "tags": self.tags,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "access_count": self.access_count,
        }


class LongTermMemory:
    """
    Persistent semantic memory using vector embeddings.

    Backends supported (in priority order):
    1. ChromaDB  — local, no API key needed
    2. Pinecone  — cloud, needs PINECONE_API_KEY
    3. JSON file — pure fallback, no dependencies

    Capabilities:
    - Store memories with embeddings
    - Semantic similarity search
    - Category-filtered retrieval
    - Importance-weighted ranking
    - Automatic deduplication
    - Memory aging (reduce importance over time)
    """

    def __init__(
        self,
        persist_dir: str = "data/vectordb",
        collection_name: str = "jarvis_memory",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.persist_dir      = persist_dir
        self.collection_name  = collection_name
        self.embedding_model  = embedding_model
        self._backend         = None
        self._collection      = None
        self._embedder        = None
        self._fallback_store: Dict[str, MemoryEntry] = {}
        self._fallback_file   = os.path.join(persist_dir, "long_term_fallback.json")
        self._stats = {"stored": 0, "searched": 0, "hits": 0}
        os.makedirs(persist_dir, exist_ok=True)

    async def initialize(self):
        """Try backends in order: ChromaDB → Pinecone → JSON fallback."""
        if await self._init_chroma():
            self._backend = "chroma"
        elif await self._init_pinecone():
            self._backend = "pinecone"
        else:
            self._backend = "json"
            self._load_fallback()
        await self._init_embedder()
        logger.info(f"LongTermMemory initialized | backend={self._backend}")

    async def _init_chroma(self) -> bool:
        try:
            import chromadb
            from chromadb.config import Settings
            client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("ChromaDB connected ✅")
            return True
        except ImportError:
            logger.info("ChromaDB not available")
            return False
        except Exception as e:
            logger.warning(f"ChromaDB init failed: {e}")
            return False

    async def _init_pinecone(self) -> bool:
        api_key = os.getenv("PINECONE_API_KEY", "")
        if not api_key:
            return False
        try:
            from pinecone import Pinecone, ServerlessSpec
            pc = Pinecone(api_key=api_key)
            index_name = os.getenv("PINECONE_INDEX", "jarvis-memory")
            if index_name not in [i.name for i in pc.list_indexes()]:
                pc.create_index(
                    name=index_name, dimension=384,
                    spec=ServerlessSpec(cloud="aws", region=os.getenv("PINECONE_ENV", "us-east-1")),
                )
            self._pinecone_index = pc.Index(index_name)
            logger.info("Pinecone connected ✅")
            return True
        except Exception as e:
            logger.warning(f"Pinecone init failed: {e}")
            return False

    async def _init_embedder(self):
        try:
            from sentence_transformers import SentenceTransformer
            loop = asyncio.get_event_loop()
            self._embedder = await loop.run_in_executor(
                None, lambda: SentenceTransformer(self.embedding_model)
            )
            logger.info(f"Embedder loaded: {self.embedding_model} ✅")
        except ImportError:
            logger.warning("sentence-transformers not available — using keyword search fallback")

    # ── STORE ─────────────────────────────────────────────────────────────────

    async def store(
        self,
        content: str,
        source: str = "system",
        category: str = "general",
        importance: float = 0.5,
        tags: List[str] = None,
        metadata: Dict[str, Any] = None,
        memory_id: str = None,
    ) -> str:
        """Store a memory. Returns memory_id."""
        memory_id = memory_id or str(uuid.uuid4())
        entry = MemoryEntry(
            memory_id=memory_id,
            content=content,
            source=source,
            category=category,
            importance=importance,
            tags=tags or [],
            metadata=metadata or {},
        )

        # Deduplicate: skip if very similar content exists
        if await self._is_duplicate(content):
            logger.debug(f"Duplicate memory skipped: {content[:50]}")
            return memory_id

        embedding = await self._embed(content)
        entry.embedding = embedding

        if self._backend == "chroma":
            await self._chroma_store(entry, embedding)
        elif self._backend == "pinecone":
            await self._pinecone_store(entry, embedding)
        else:
            self._fallback_store[memory_id] = entry
            self._save_fallback()

        self._stats["stored"] += 1
        logger.debug(f"Stored memory [{category}]: {content[:60]}")
        return memory_id

    async def _chroma_store(self, entry: MemoryEntry, embedding: List[float]):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: self._collection.upsert(
            ids=[entry.memory_id],
            embeddings=[embedding] if embedding else None,
            documents=[entry.content],
            metadatas=[{
                "source": entry.source,
                "category": entry.category,
                "importance": entry.importance,
                "tags": json.dumps(entry.tags),
                "created_at": entry.created_at,
            }],
        ))

    async def _pinecone_store(self, entry: MemoryEntry, embedding: List[float]):
        if not embedding:
            return
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: self._pinecone_index.upsert(vectors=[{
            "id": entry.memory_id,
            "values": embedding,
            "metadata": {**entry.to_dict(), "content": entry.content},
        }]))

    # ── SEARCH ────────────────────────────────────────────────────────────────

    async def search(
        self,
        query: str,
        limit: int = 5,
        category: str = None,
        min_importance: float = 0.0,
    ) -> List[MemoryEntry]:
        """Semantic similarity search. Returns top-k matching memories."""
        self._stats["searched"] += 1
        embedding = await self._embed(query)

        if self._backend == "chroma" and self._collection:
            return await self._chroma_search(query, embedding, limit, category, min_importance)
        elif self._backend == "pinecone":
            return await self._pinecone_search(embedding, limit, category)
        else:
            return self._fallback_search(query, limit, category, min_importance)

    async def _chroma_search(
        self, query: str, embedding: List[float],
        limit: int, category: str, min_importance: float
    ) -> List[MemoryEntry]:
        try:
            where = {}
            if category:
                where["category"] = category
            if min_importance > 0:
                where["importance"] = {"$gte": min_importance}

            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(None, lambda: self._collection.query(
                query_embeddings=[embedding] if embedding else None,
                query_texts=[query] if not embedding else None,
                n_results=min(limit, max(1, self._collection.count())),
                where=where if where else None,
            ))

            entries = []
            for i, doc in enumerate(results.get("documents", [[]])[0]):
                meta = results.get("metadatas", [[]])[0][i] if results.get("metadatas") else {}
                entries.append(MemoryEntry(
                    memory_id=results.get("ids", [[]])[0][i],
                    content=doc,
                    source=meta.get("source", ""),
                    category=meta.get("category", "general"),
                    importance=float(meta.get("importance", 0.5)),
                    tags=json.loads(meta.get("tags", "[]")),
                    created_at=float(meta.get("created_at", time.time())),
                ))
            self._stats["hits"] += len(entries)
            return entries
        except Exception as e:
            logger.warning(f"ChromaDB search error: {e}")
            return []

    async def _pinecone_search(
        self, embedding: List[float], limit: int, category: str
    ) -> List[MemoryEntry]:
        try:
            filter_ = {"category": category} if category else None
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(None, lambda: self._pinecone_index.query(
                vector=embedding, top_k=limit, include_metadata=True, filter=filter_
            ))
            return [
                MemoryEntry(
                    memory_id=m["id"],
                    content=m["metadata"].get("content", ""),
                    category=m["metadata"].get("category", "general"),
                    importance=float(m.get("score", 0.5)),
                )
                for m in results.get("matches", [])
            ]
        except Exception as e:
            logger.warning(f"Pinecone search error: {e}")
            return []

    def _fallback_search(
        self, query: str, limit: int, category: str, min_importance: float
    ) -> List[MemoryEntry]:
        """Simple keyword search for JSON fallback backend."""
        query_lower = query.lower()
        scored = []
        for entry in self._fallback_store.values():
            if category and entry.category != category:
                continue
            if entry.importance < min_importance:
                continue
            score = sum(1 for word in query_lower.split() if word in entry.content.lower())
            if score > 0:
                scored.append((score * entry.importance, entry))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored[:limit]]

    # ── RETRIEVE / UPDATE ─────────────────────────────────────────────────────

    async def get(self, key: str) -> Optional[Any]:
        """Retrieve by exact key (metadata lookup)."""
        results = await self.search(key, limit=1)
        return results[0].content if results else None

    async def delete(self, memory_id: str):
        """Remove a memory entry."""
        if self._backend == "chroma" and self._collection:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: self._collection.delete(ids=[memory_id]))
        elif self._backend == "json":
            self._fallback_store.pop(memory_id, None)
            self._save_fallback()

    async def update_importance(self, memory_id: str, new_importance: float):
        """Boost or reduce importance of a stored memory."""
        if self._backend == "json":
            entry = self._fallback_store.get(memory_id)
            if entry:
                entry.importance = max(0.0, min(1.0, new_importance))
                self._save_fallback()

    def count(self) -> int:
        if self._backend == "chroma" and self._collection:
            try:
                return self._collection.count()
            except Exception:
                pass
        return len(self._fallback_store)

    # ── EMBEDDING ─────────────────────────────────────────────────────────────

    async def _embed(self, text: str) -> Optional[List[float]]:
        if not self._embedder:
            return None
        try:
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                None, lambda: self._embedder.encode(text, normalize_embeddings=True).tolist()
            )
            return embedding
        except Exception as e:
            logger.debug(f"Embedding failed: {e}")
            return None

    async def _is_duplicate(self, content: str, threshold: float = 0.95) -> bool:
        """Check if very similar content already exists."""
        results = await self.search(content, limit=1)
        if results:
            # Simple length-based similarity check as quick heuristic
            existing = results[0].content
            shorter  = min(len(existing), len(content))
            if shorter > 0:
                overlap = sum(a == b for a, b in zip(existing[:shorter], content[:shorter]))
                if overlap / shorter > threshold:
                    return True
        return False

    # ── FALLBACK JSON ─────────────────────────────────────────────────────────

    def _load_fallback(self):
        if os.path.exists(self._fallback_file):
            try:
                with open(self._fallback_file) as f:
                    data = json.load(f)
                for item in data:
                    entry = MemoryEntry(**{k: v for k, v in item.items() if k != "embedding"})
                    self._fallback_store[entry.memory_id] = entry
                logger.info(f"Loaded {len(self._fallback_store)} memories from JSON fallback")
            except Exception as e:
                logger.warning(f"Could not load fallback memory: {e}")

    def _save_fallback(self):
        try:
            with open(self._fallback_file, "w") as f:
                json.dump([e.to_dict() for e in self._fallback_store.values()], f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save fallback memory: {e}")

    # ── STATS ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend, "total_entries": self.count()}

    def __repr__(self):
        return f"<LongTermMemory backend={self._backend} entries={self.count()}>"