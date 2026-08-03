"""Diagram Generator — Code/architecture to diagram"""
"""JARVIS — Diagram Generator | creative/diagram_generator.py
Generate architecture, flowchart, ER, sequence, and mindmap diagrams from code or text.
"""
import asyncio, logging, os, re, time
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.DiagramGenerator")


DIAGRAM_TYPES = {
    "flowchart":    "flowchart diagram",
    "sequence":     "sequence diagram",
    "class":        "class diagram",
    "er":           "entity relationship diagram",
    "architecture": "system architecture diagram",
    "mindmap":      "mind map",
    "gantt":        "gantt chart",
    "state":        "state machine diagram",
    "network":      "network topology diagram",
    "usecase":      "use case diagram",
}


class DiagramGenerator:
    """
    Automated diagram generation from text descriptions or source code.

    Output formats:
    - Mermaid.js (renders in markdown, GitHub, Notion)
    - PlantUML (enterprise-grade diagrams)
    - DOT/Graphviz (complex graphs)
    - SVG (scalable vector graphics)
    - PNG (via rendering service)

    Features:
    - Code → class/sequence/architecture diagram
    - Text description → flowchart or mindmap
    - Database schema → ER diagram
    - API spec → sequence diagram
    - Natural language → any diagram type
    - Auto-detect best diagram type for content
    """

    def __init__(self, llm_router=None, output_dir: str = "data/creative/diagrams"):
        self.llm        = llm_router
        self.output_dir = output_dir
        self._stats     = {"generated": 0, "errors": 0}
        os.makedirs(output_dir, exist_ok=True)

    # ── MAIN GENERATE ─────────────────────────────────────────────────────────

    async def generate(
        self,
        content: str,
        diagram_type: str   = "auto",
        output_format: str  = "mermaid",    # mermaid | plantuml | dot | svg
        title: str          = "",
        save: bool          = True,
    ) -> Dict:
        """
        Generate a diagram from text description or code.

        Args:
            content:      Description or code to diagram
            diagram_type: "flowchart", "sequence", "class", "er", "architecture",
                          "mindmap", "gantt", "state", "auto"
            output_format: "mermaid" | "plantuml" | "dot" | "svg"
            title:        Diagram title
            save:         Save to file

        Returns:
            {code, format, path, preview_url}
        """
        self._stats["generated"] += 1

        # Auto-detect diagram type
        if diagram_type == "auto":
            diagram_type = self._detect_type(content)

        # Generate diagram code
        if output_format == "mermaid":
            code = await self._generate_mermaid(content, diagram_type, title)
        elif output_format == "plantuml":
            code = await self._generate_plantuml(content, diagram_type, title)
        elif output_format == "dot":
            code = await self._generate_dot(content, title)
        else:
            code = await self._generate_mermaid(content, diagram_type, title)

        if not code:
            self._stats["errors"] += 1
            return {"success": False, "error": "Failed to generate diagram code"}

        # Save
        result = {"success": True, "code": code, "format": output_format,
                  "diagram_type": diagram_type, "path": ""}

        if save:
            path = self._save_diagram(code, output_format, title)
            result["path"] = path

        # Add preview URL for Mermaid
        if output_format == "mermaid":
            import base64
            encoded = base64.urlsafe_b64encode(code.encode()).decode()
            result["preview_url"] = f"https://mermaid.live/view#{encoded}"

        logger.info(f"Diagram generated: {diagram_type} ({output_format})")
        return result

    # ── MERMAID GENERATION ────────────────────────────────────────────────────

    async def _generate_mermaid(self, content: str, diagram_type: str, title: str) -> str:
        if not self.llm:
            return self._default_mermaid(diagram_type)

        type_syntax = {
            "flowchart":    "Use: flowchart TD or LR, nodes with [], {}, (()), --> arrows, labels",
            "sequence":     "Use: sequenceDiagram, participant, ->>:, Note over",
            "class":        "Use: classDiagram, class Name { +attr type }, --|> inheritance",
            "er":           "Use: erDiagram, ENTITY ||--o{ ENTITY : 'relationship'",
            "mindmap":      "Use: mindmap, root((Central)), indented nodes with ::icon()",
            "gantt":        "Use: gantt, dateFormat YYYY-MM-DD, section, task :id, date, duration",
            "state":        "Use: stateDiagram-v2, [*] --> State, State --> State: event",
            "architecture": "Use: graph LR, subgraph clusters, styled nodes",
        }

        syntax_hint = type_syntax.get(diagram_type, "Use appropriate Mermaid syntax")
        title_str   = f"title: {title}\n" if title else ""

        prompt = f"""Generate a Mermaid.js {diagram_type} diagram for this content.
{syntax_hint}

Content to diagram:
{content[:3000]}

Rules:
- Return ONLY valid Mermaid code (no markdown fences, no explanation)
- Start with the diagram type keyword (flowchart, sequenceDiagram, classDiagram, etc.)
- Use clear, concise labels
- Keep it readable — max 20 nodes for complex diagrams
- Use proper Mermaid syntax

{title_str}Mermaid code:"""

        result = await self.llm.complete(prompt, max_tokens=1500, temperature=0.3)

        # Clean up common LLM artifacts
        result = result.strip()
        result = re.sub(r'^```(?:mermaid)?\n?', '', result)
        result = re.sub(r'\n?```$', '', result)
        return result.strip()

    # ── PLANTUML GENERATION ───────────────────────────────────────────────────

    async def _generate_plantuml(self, content: str, diagram_type: str, title: str) -> str:
        if not self.llm:
            return "@startuml\nnote : No LLM available\n@enduml"

        prompt = f"""Generate PlantUML {diagram_type} diagram code.
Content: {content[:3000]}

Return ONLY valid PlantUML code starting with @startuml and ending with @enduml.
{"title " + title if title else ""}"""

        result = await self.llm.complete(prompt, max_tokens=1500, temperature=0.3)
        result = result.strip()
        if not result.startswith("@startuml"):
            result = f"@startuml\n{result}\n@enduml"
        return result

    # ── DOT/GRAPHVIZ GENERATION ───────────────────────────────────────────────

    async def _generate_dot(self, content: str, title: str) -> str:
        if not self.llm:
            return f'digraph G {{\n  label="{title}"\n  A -> B\n}}'

        prompt = f"""Generate Graphviz DOT language code for this content.
Content: {content[:2000]}
Title: {title or 'Diagram'}

Return ONLY valid DOT code. Use clear node labels."""

        result = await self.llm.complete(prompt, max_tokens=1000, temperature=0.3)
        return result.strip()

    # ── CODE-SPECIFIC DIAGRAMS ────────────────────────────────────────────────

    async def code_to_class_diagram(self, code: str) -> Dict:
        """Generate class diagram from Python/Java/TypeScript code."""
        return await self.generate(code, diagram_type="class", output_format="mermaid",
                                    title="Class Diagram")

    async def code_to_flowchart(self, code: str, function_name: str = "") -> Dict:
        """Convert code logic to flowchart."""
        content = f"Function: {function_name}\n\n{code}" if function_name else code
        return await self.generate(content, diagram_type="flowchart", output_format="mermaid")

    async def api_to_sequence(self, api_description: str) -> Dict:
        """Generate sequence diagram from API/system description."""
        return await self.generate(api_description, diagram_type="sequence", output_format="mermaid")

    async def text_to_mindmap(self, text: str, topic: str = "") -> Dict:
        """Convert notes/text to mindmap."""
        content = f"Central topic: {topic}\n\n{text}" if topic else text
        return await self.generate(content, diagram_type="mindmap", output_format="mermaid",
                                    title=topic)

    async def schema_to_er(self, schema: str) -> Dict:
        """Convert database schema or model descriptions to ER diagram."""
        return await self.generate(schema, diagram_type="er", output_format="mermaid",
                                    title="Entity Relationship Diagram")

    # ── SVG RENDERING ─────────────────────────────────────────────────────────

    async def render_to_svg(self, mermaid_code: str) -> Optional[str]:
        """Render Mermaid code to SVG via CLI or API."""
        # Try mmdc CLI
        try:
            import subprocess, tempfile
            with tempfile.NamedTemporaryFile(mode="w", suffix=".mmd", delete=False) as f:
                f.write(mermaid_code)
                mmd_path = f.name
            svg_path = mmd_path.replace(".mmd", ".svg")
            result   = subprocess.run(
                ["mmdc", "-i", mmd_path, "-o", svg_path],
                capture_output=True, timeout=30,
            )
            if result.returncode == 0 and os.path.exists(svg_path):
                return svg_path
        except FileNotFoundError:
            pass   # mmdc not installed
        except Exception as e:
            logger.debug(f"SVG render error: {e}")
        return None

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _detect_type(self, content: str) -> str:
        """Auto-detect best diagram type from content."""
        content_lower = content.lower()
        if any(k in content_lower for k in ["class ", "def ", "method", "inherit", "extends"]):
            return "class"
        if any(k in content_lower for k in ["request", "response", "api", "client", "server", "calls"]):
            return "sequence"
        if any(k in content_lower for k in ["table", "foreign key", "entity", "primary key", "database"]):
            return "er"
        if any(k in content_lower for k in ["if ", "else", "loop", "switch", "decision", "process"]):
            return "flowchart"
        if any(k in content_lower for k in ["state", "transition", "idle", "active", "pending"]):
            return "state"
        if any(k in content_lower for k in ["service", "microservice", "architecture", "component", "system"]):
            return "architecture"
        return "flowchart"

    def _default_mermaid(self, diagram_type: str) -> str:
        defaults = {
            "flowchart":   "flowchart TD\n  A[Start] --> B{Decision}\n  B -->|Yes| C[Action]\n  B -->|No| D[End]",
            "sequence":    "sequenceDiagram\n  Client->>Server: Request\n  Server-->>Client: Response",
            "class":       "classDiagram\n  class Animal {\n    +name: string\n    +speak() void\n  }",
            "mindmap":     "mindmap\n  root((Topic))\n    Branch 1\n      Sub 1\n    Branch 2",
        }
        return defaults.get(diagram_type, "flowchart TD\n  A --> B")

    def _save_diagram(self, code: str, fmt: str, title: str = "") -> str:
        ext      = {"mermaid": ".mmd", "plantuml": ".puml", "dot": ".dot", "svg": ".svg"}.get(fmt, ".txt")
        safe_t   = re.sub(r'[^\w\s-]', '', title or "diagram").strip().replace(' ', '_')
        filename = f"{safe_t}_{int(time.time())}{ext}" if safe_t else f"diagram_{int(time.time())}{ext}"
        path     = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        return path

    def get_stats(self) -> dict:
        return {**self._stats, "output_dir": self.output_dir}

    def __repr__(self):
        return f"<DiagramGenerator generated={self._stats['generated']}>"