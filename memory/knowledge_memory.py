"""Knowledge Memory — Documents, research, notes"""
"""JARVIS — Knowledge Memory | memory/knowledge_memory.py
Stores documents, research notes, summaries, web pages. Chunked + indexed.
"""
import asyncio, hashlib, json, logging, os, time, uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.KnowledgeMemory")


@dataclass
class KnowledgeDocument:
    doc_id: str
    title: str
    content: str
    source: str = ""             # URL, file path, or agent name
    doc_type: str = "text"       # text | pdf | url | note | research
    tags: List[str] = field(default_factory=list)
    chunks: List[str] = field(default_factory=list)
    summary: str = ""
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def content_hash(self) -> str:
        return hashlib.md5(self.content.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id, "title": self.title,
            "content": self.content[:500] + "...",
            "source": self.source, "doc_type": self.doc_type,
            "tags": self.tags, "summary": self.summary,
            "created_at": self.created_at, "access_count": self.access_count,
        }


class KnowledgeMemory:
    """
    Document and research knowledge store.

    Features:
    - Store documents with chunking for large content
    - Full-text and tag-based search
    - Auto-summarization via LLM hook
    - Deduplication by content hash
    - Access tracking
    - JSON persistence with index file
    """

    def __init__(self, data_dir: str = "data", chunk_size: int = 500):
        self._store_dir   = os.path.join(data_dir, "memory_store", "knowledge")
        self._index_file  = os.path.join(self._store_dir, "index.json")
        self._chunk_size  = chunk_size
        self._index: Dict[str, dict]               = {}
        self._docs: Dict[str, KnowledgeDocument]   = {}
        self._lock = asyncio.Lock()
        os.makedirs(self._store_dir, exist_ok=True)
        self._load_index()

    async def initialize(self):
        logger.info(f"KnowledgeMemory ready | {len(self._index)} documents indexed")

    # ── STORE ─────────────────────────────────────────────────────────────────

    async def store_document(
        self,
        title: str,
        content: str,
        source: str = "",
        doc_type: str = "text",
        tags: List[str] = None,
        summary: str = "",
    ) -> str:
        """Store a document. Returns doc_id."""
        # Dedup by content hash
        content_hash = hashlib.md5(content.encode()).hexdigest()
        for doc_id, meta in self._index.items():
            if meta.get("hash") == content_hash:
                logger.debug(f"Duplicate document skipped: {title}")
                return doc_id

        doc_id = str(uuid.uuid4())
        chunks = self._chunk_text(content)

        doc = KnowledgeDocument(
            doc_id=doc_id, title=title, content=content,
            source=source, doc_type=doc_type, tags=tags or [],
            chunks=chunks, summary=summary,
        )

        # Save document file
        doc_file = os.path.join(self._store_dir, f"{doc_id}.json")
        with open(doc_file, "w") as f:
            json.dump({
                "doc_id": doc_id, "title": title, "content": content,
                "source": source, "doc_type": doc_type, "tags": tags or [],
                "chunks": chunks, "summary": summary, "created_at": doc.created_at,
                "access_count": 0, "metadata": {},
            }, f, indent=2)

        # Update index
        self._index[doc_id] = {
            "title": title, "source": source, "doc_type": doc_type,
            "tags": tags or [], "summary": summary[:200],
            "hash": content_hash, "created_at": doc.created_at,
            "chunk_count": len(chunks),
        }
        self._save_index()
        self._docs[doc_id] = doc
        logger.info(f"Stored document: {title[:50]} ({len(chunks)} chunks)")
        return doc_id

    async def store_note(self, title: str, content: str, tags: List[str] = None) -> str:
        return await self.store_document(title, content, doc_type="note", tags=tags)

    async def store_research(self, title: str, content: str, source: str = "") -> str:
        return await self.store_document(title, content, source=source, doc_type="research")

    # ── SEARCH ────────────────────────────────────────────────────────────────

    async def search(
        self,
        query: str,
        limit: int = 5,
        doc_type: str = None,
        tags: List[str] = None,
    ) -> List[KnowledgeDocument]:
        """Full-text search across all stored documents."""
        query_lower = query.lower()
        scored      = []

        for doc_id, meta in self._index.items():
            if doc_type and meta.get("doc_type") != doc_type:
                continue
            if tags and not any(t in meta.get("tags", []) for t in tags):
                continue

            score = 0
            for word in query_lower.split():
                if word in meta.get("title", "").lower():
                    score += 3
                if word in meta.get("summary", "").lower():
                    score += 2
                if any(word in tag.lower() for tag in meta.get("tags", [])):
                    score += 1

            if score > 0:
                doc = await self._load_doc(doc_id)
                if doc:
                    # Check content too
                    content_score = sum(2 for word in query_lower.split() if word in doc.content.lower())
                    scored.append((score + content_score, doc))

        scored.sort(key=lambda x: -x[0])
        results = [doc for _, doc in scored[:limit]]

        # Update access stats
        for doc in results:
            doc.access_count += 1
            doc.last_accessed = time.time()

        return results

    async def search_by_tag(self, tag: str, limit: int = 10) -> List[Dict]:
        return [
            {**meta, "doc_id": doc_id}
            for doc_id, meta in self._index.items()
            if tag.lower() in [t.lower() for t in meta.get("tags", [])]
        ][:limit]

    async def get_document(self, doc_id: str) -> Optional[KnowledgeDocument]:
        return await self._load_doc(doc_id)

    async def get_recent(self, limit: int = 10) -> List[Dict]:
        sorted_docs = sorted(self._index.items(), key=lambda x: x[1].get("created_at", 0), reverse=True)
        return [{**meta, "doc_id": doc_id} for doc_id, meta in sorted_docs[:limit]]

    async def delete_document(self, doc_id: str) -> bool:
        async with self._lock:
            if doc_id not in self._index:
                return False
            doc_file = os.path.join(self._store_dir, f"{doc_id}.json")
            if os.path.exists(doc_file):
                os.remove(doc_file)
            del self._index[doc_id]
            self._docs.pop(doc_id, None)
            self._save_index()
            return True

    # ── CHUNK RETRIEVAL ───────────────────────────────────────────────────────

    async def get_relevant_chunks(self, query: str, limit: int = 5) -> List[str]:
        """Return most relevant text chunks across all documents."""
        docs    = await self.search(query, limit=3)
        chunks  = []
        q_lower = query.lower()
        for doc in docs:
            for chunk in doc.chunks:
                score = sum(1 for word in q_lower.split() if word in chunk.lower())
                if score > 0:
                    chunks.append((score, chunk))
        chunks.sort(key=lambda x: -x[0])
        return [c for _, c in chunks[:limit]]

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> List[str]:
        words  = text.split()
        chunks = []
        current = []
        for word in words:
            current.append(word)
            if len(" ".join(current)) >= self._chunk_size:
                chunks.append(" ".join(current))
                current = current[-20:]   # overlap last 20 words
        if current:
            chunks.append(" ".join(current))
        return chunks

    async def _load_doc(self, doc_id: str) -> Optional[KnowledgeDocument]:
        if doc_id in self._docs:
            return self._docs[doc_id]
        doc_file = os.path.join(self._store_dir, f"{doc_id}.json")
        if not os.path.exists(doc_file):
            return None
        try:
            with open(doc_file) as f:
                data = json.load(f)
            doc = KnowledgeDocument(
                doc_id=data["doc_id"], title=data["title"],
                content=data.get("content", ""), source=data.get("source", ""),
                doc_type=data.get("doc_type", "text"), tags=data.get("tags", []),
                chunks=data.get("chunks", []), summary=data.get("summary", ""),
                created_at=data.get("created_at", time.time()),
                access_count=data.get("access_count", 0),
            )
            self._docs[doc_id] = doc
            return doc
        except Exception as e:
            logger.warning(f"Could not load doc {doc_id}: {e}")
            return None

    def _save_index(self):
        try:
            with open(self._index_file, "w") as f:
                json.dump(self._index, f, indent=2)
        except Exception as e:
            logger.warning(f"Index save failed: {e}")

    def _load_index(self):
        if not os.path.exists(self._index_file):
            return
        try:
            with open(self._index_file) as f:
                self._index = json.load(f)
        except Exception as e:
            logger.warning(f"Index load failed: {e}")

    def get_stats(self) -> dict:
        total_chunks = sum(m.get("chunk_count", 0) for m in self._index.values())
        by_type = {}
        for meta in self._index.values():
            t = meta.get("doc_type", "text")
            by_type[t] = by_type.get(t, 0) + 1
        return {"total_docs": len(self._index), "total_chunks": total_chunks, "by_type": by_type}

    def __repr__(self):
        return f"<KnowledgeMemory docs={len(self._index)}>"