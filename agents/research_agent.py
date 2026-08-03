"""Research Agent — Deep web search, summarize papers, fact-check"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — RESEARCH AGENT                                   ║
║                agents/research_agent.py                                      ║
║                                                                              ║
║  Deep web research, document summarization, news aggregation,                ║
║  fact verification, Wikipedia lookup, arXiv paper search.                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import time
from typing import Any, Dict, List
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.ResearchAgent")

SUMMARIZE_PROMPT = """Summarize the following content clearly and concisely.
Focus on: key facts, main arguments, important data, conclusions.
Length: {length} summary.

Content:
{content}"""

RESEARCH_PROMPT = """You are a research assistant. Answer this question with accurate, detailed information:

Question: {query}

Provide:
1. Direct answer
2. Key facts and context
3. Multiple perspectives if relevant
4. Sources/references if known
5. Any important caveats"""

FACT_CHECK_PROMPT = """Fact-check this claim carefully:

Claim: {claim}

Analyze:
1. Is it true, false, partially true, or unverifiable?
2. Evidence supporting or refuting it
3. Important nuances or context
4. Confidence level (high/medium/low)"""


class ResearchAgent(BaseAgent):
    """
    Research and information retrieval agent.

    Actions: research_topic, summarize_doc, find_news, fact_check,
             search_web, search_wikipedia, search_arxiv, search_youtube
    """

    name = "research"
    description = "Deep web research, summarization, news, fact-checking"
    supported_actions = [
        "research_topic", "summarize_doc", "find_news", "fact_check",
        "search_web", "search_wikipedia", "search_arxiv", "search_youtube",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._serpapi_key = os.getenv("SERPAPI_KEY", "")
        self._google_key  = os.getenv("GOOGLE_SEARCH_API_KEY", "")
        self._google_cse  = os.getenv("GOOGLE_CSE_ID", "")
        self._cache: Dict[str, Dict] = {}
        self._cache_ttl = int(os.getenv("RESEARCH_CACHE_TTL", "1800"))

    async def initialize(self):
        await super().initialize()
        logger.info(f"ResearchAgent ready | search={'✅' if self._serpapi_key or self._google_key else '⚠️ LLM-only'}")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        handlers = {
            "research_topic":   self._research_topic,
            "summarize_doc":    self._summarize_document,
            "find_news":        self._find_news,
            "fact_check":       self._fact_check,
            "search_web":       self._search_web,
            "search_wikipedia": self._search_wikipedia,
            "search_arxiv":     self._search_arxiv,
            "search_youtube":   self._search_youtube,
        }
        handler = handlers.get(action)
        if not handler:
            raise NotImplementedError(f"Action {action} not implemented")
        return await handler(payload)

    # ── RESEARCH TOPIC ────────────────────────────────────────────────────────

    async def _research_topic(self, payload: Dict) -> Dict:
        query = payload.get("query", "")
        depth = payload.get("depth", "standard")   # quick | standard | deep

        # Check cache
        cached = self._get_cache(query)
        if cached:
            return self.ok(text=cached["text"], data=cached)

        # Try web search first
        web_results = await self._do_web_search(query)

        # Synthesize with LLM
        if web_results:
            context = "\n\n".join([
                f"[{r.get('title','')}]\n{r.get('snippet','')}"
                for r in web_results[:5]
            ])
            prompt = f"""Research question: {query}

Web search results:
{context}

Provide a comprehensive, well-structured answer based on these sources.
Include key facts, context, and any important nuances."""
        else:
            prompt = RESEARCH_PROMPT.format(query=query)

        max_tokens = {"quick": 400, "standard": 800, "deep": 1500}.get(depth, 800)
        answer = await self.llm_complete(prompt, max_tokens=max_tokens)

        result_data = {
            "text": answer,
            "query": query,
            "sources": web_results[:5] if web_results else [],
            "depth": depth,
        }
        self._set_cache(query, result_data)
        await self.remember(f"research.{query[:40]}", result_data)

        return self.ok(text=answer, data=result_data)

    # ── SUMMARIZE DOCUMENT ────────────────────────────────────────────────────

    async def _summarize_document(self, payload: Dict) -> Dict:
        content = payload.get("content", payload.get("text", ""))
        url     = payload.get("url", "")
        length  = payload.get("length", "concise")  # brief | concise | detailed

        if not content and url:
            content = await self._fetch_url(url)

        if not content:
            return self.fail("No content provided to summarize")

        # Chunk large docs
        if len(content) > 12000:
            chunks = self._chunk_text(content, 4000)
            summaries = []
            for chunk in chunks[:4]:
                s = await self.llm_complete(
                    SUMMARIZE_PROMPT.format(length="brief", content=chunk), max_tokens=300
                )
                summaries.append(s)
            content = "\n\n".join(summaries)

        summary = await self.llm_complete(
            SUMMARIZE_PROMPT.format(length=length, content=content), max_tokens=800
        )
        return self.ok(
            text=summary,
            data={"summary": summary, "source_url": url, "original_length": len(content)},
        )

    # ── FIND NEWS ─────────────────────────────────────────────────────────────

    async def _find_news(self, payload: Dict) -> Dict:
        topic   = payload.get("query", "latest news")
        sources = payload.get("sources", ["bbc", "reuters", "techcrunch"])

        news_results = await self._do_web_search(f"{topic} news today", search_type="news")

        if news_results:
            headlines = []
            for item in news_results[:8]:
                headlines.append(f"• **{item.get('title','')}**\n  {item.get('snippet','')} — {item.get('source','')}")
            news_text = "\n\n".join(headlines)
            summary_prompt = f"Summarize these news headlines about '{topic}' into a 3-4 sentence briefing:\n\n{news_text}"
            briefing = await self.llm_complete(summary_prompt, max_tokens=300)
            return self.ok(
                text=f"**News Briefing: {topic}**\n\n{briefing}\n\n**Headlines:**\n{news_text}",
                data={"briefing": briefing, "headlines": news_results[:8]},
            )

        # LLM fallback
        prompt = f"Give me a summary of recent news about: {topic}. Note that your knowledge has a cutoff date."
        result = await self.llm_complete(prompt, max_tokens=500)
        return self.ok(text=result, data={"query": topic})

    # ── FACT CHECK ────────────────────────────────────────────────────────────

    async def _fact_check(self, payload: Dict) -> Dict:
        claim = payload.get("query", payload.get("claim", ""))

        # Search for evidence
        evidence = await self._do_web_search(f"fact check: {claim}")
        evidence_text = ""
        if evidence:
            evidence_text = "\n".join([
                f"- {r.get('title','')}: {r.get('snippet','')}"
                for r in evidence[:4]
            ])

        prompt = FACT_CHECK_PROMPT.format(claim=claim)
        if evidence_text:
            prompt += f"\n\nEvidence found:\n{evidence_text}"

        analysis = await self.llm_complete(prompt, max_tokens=800)
        return self.ok(text=analysis, data={"claim": claim, "evidence_count": len(evidence)})

    # ── WEB SEARCH ────────────────────────────────────────────────────────────

    async def _search_web(self, payload: Dict) -> Dict:
        query   = payload.get("query", "")
        results = await self._do_web_search(query)
        if not results:
            return self.ok(text="No search results found.", data={"results": []})
        formatted = "\n\n".join([
            f"**{r.get('title','')}**\n{r.get('snippet','')}\n🔗 {r.get('link','')}"
            for r in results[:6]
        ])
        return self.ok(text=formatted, data={"results": results[:6], "query": query})

    # ── WIKIPEDIA ─────────────────────────────────────────────────────────────

    async def _search_wikipedia(self, payload: Dict) -> Dict:
        query = payload.get("query", "")
        try:
            import wikipedia
            wikipedia.set_lang("en")
            try:
                page = wikipedia.page(query, auto_suggest=True)
                summary = wikipedia.summary(query, sentences=5)
                return self.ok(
                    text=f"**{page.title}**\n\n{summary}\n\n🔗 {page.url}",
                    data={"title": page.title, "summary": summary, "url": page.url},
                )
            except wikipedia.DisambiguationError as e:
                options = e.options[:5]
                return self.ok(
                    text=f"Multiple results for '{query}'. Did you mean: {', '.join(options)}?",
                    data={"disambiguation": options},
                )
        except ImportError:
            prompt = f"Provide a factual Wikipedia-style summary about: {query}"
            result = await self.llm_complete(prompt, max_tokens=600)
            return self.ok(text=result)

    # ── ARXIV ─────────────────────────────────────────────────────────────────

    async def _search_arxiv(self, payload: Dict) -> Dict:
        query    = payload.get("query", "")
        max_res  = int(payload.get("max_results", 5))
        try:
            import arxiv
            search = arxiv.Search(query=query, max_results=max_res,
                                  sort_by=arxiv.SortCriterion.Relevance)
            papers = []
            for result in search.results():
                papers.append({
                    "title": result.title,
                    "authors": [str(a) for a in result.authors[:3]],
                    "abstract": result.summary[:300] + "...",
                    "url": result.entry_id,
                    "published": str(result.published.date()),
                })
            if not papers:
                return self.ok(text=f"No arXiv papers found for: {query}")
            formatted = "\n\n".join([
                f"📄 **{p['title']}**\nAuthors: {', '.join(p['authors'])}\nPublished: {p['published']}\n{p['abstract']}\n🔗 {p['url']}"
                for p in papers
            ])
            return self.ok(text=formatted, data={"papers": papers, "count": len(papers)})
        except ImportError:
            return self.fail("arxiv package not installed. Run: pip install arxiv")

    # ── YOUTUBE SEARCH ────────────────────────────────────────────────────────

    async def _search_youtube(self, payload: Dict) -> Dict:
        query = payload.get("query", "")
        results = await self._do_web_search(f"{query} site:youtube.com")
        if results:
            yt_results = [r for r in results if "youtube.com/watch" in r.get("link", "")][:5]
            formatted = "\n".join([f"▶️ {r['title']}\n   {r['link']}" for r in yt_results])
            return self.ok(text=f"YouTube results for '{query}':\n\n{formatted}", data={"results": yt_results})
        return self.ok(text="No YouTube results found.")

    # ── INTERNAL HELPERS ──────────────────────────────────────────────────────

    async def _do_web_search(self, query: str, search_type: str = "web") -> List[Dict]:
        """Try multiple search backends in order."""
        # Try SerpAPI
        if self._serpapi_key:
            try:
                return await self._serpapi_search(query, search_type)
            except Exception as e:
                logger.warning(f"SerpAPI failed: {e}")

        # Try Google Custom Search
        if self._google_key and self._google_cse:
            try:
                return await self._google_custom_search(query)
            except Exception as e:
                logger.warning(f"Google CSE failed: {e}")

        # Try DuckDuckGo (free, no key needed)
        try:
            return await self._duckduckgo_search(query)
        except Exception as e:
            logger.warning(f"DuckDuckGo failed: {e}")

        return []

    async def _serpapi_search(self, query: str, search_type: str) -> List[Dict]:
        import httpx
        params = {
            "q": query, "api_key": self._serpapi_key,
            "num": 8, "tbm": "nws" if search_type == "news" else "",
        }
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get("https://serpapi.com/search", params=params)
            data = r.json()
            return data.get("organic_results", data.get("news_results", []))

    async def _google_custom_search(self, query: str) -> List[Dict]:
        import httpx
        params = {"key": self._google_key, "cx": self._google_cse, "q": query, "num": 8}
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get("https://www.googleapis.com/customsearch/v1", params=params)
            items = r.json().get("items", [])
            return [{"title": i.get("title"), "snippet": i.get("snippet"), "link": i.get("link")} for i in items]

    async def _duckduckgo_search(self, query: str) -> List[Dict]:
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=8))
            return [{"title": r.get("title"), "snippet": r.get("body"), "link": r.get("href")} for r in results]
        except ImportError:
            return []

    async def _fetch_url(self, url: str) -> str:
        """Fetch web page content."""
        try:
            import httpx
            from bs4 import BeautifulSoup
            async with httpx.AsyncClient(timeout=15) as client:
                r = await client.get(url, follow_redirects=True)
                soup = BeautifulSoup(r.text, "lxml")
                for tag in soup(["script", "style", "nav", "footer"]):
                    tag.decompose()
                return soup.get_text(separator="\n", strip=True)[:8000]
        except Exception as e:
            logger.warning(f"URL fetch failed: {e}")
            return ""

    def _chunk_text(self, text: str, chunk_size: int) -> List[str]:
        words = text.split()
        chunks = []
        current = []
        for word in words:
            current.append(word)
            if len(" ".join(current)) >= chunk_size:
                chunks.append(" ".join(current))
                current = []
        if current:
            chunks.append(" ".join(current))
        return chunks

    def _get_cache(self, key: str) -> Dict:
        entry = self._cache.get(key)
        if entry and (time.time() - entry["ts"]) < self._cache_ttl:
            return entry["data"]
        return None

    def _set_cache(self, key: str, data: Dict):
        self._cache[key] = {"ts": time.time(), "data": data}
        if len(self._cache) > 200:
            oldest = min(self._cache, key=lambda k: self._cache[k]["ts"])
            del self._cache[oldest]