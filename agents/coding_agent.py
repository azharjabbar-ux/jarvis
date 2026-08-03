"""Coding Agent — Write, debug, test, explain code, push to GitHub"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — CODING AGENT                                     ║
║                agents/coding_agent.py                                        ║
║                                                                              ║
║  Writes, debugs, explains, reviews, tests code, and pushes to GitHub.        ║
║  Supports 10+ languages. Integrates with VS Code, Git, and terminal.         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.CodingAgent")

SUPPORTED_LANGUAGES = {
    "python": {"ext": ".py", "run": "python3", "fmt": "black", "lint": "flake8"},
    "javascript": {"ext": ".js", "run": "node", "fmt": "prettier", "lint": "eslint"},
    "typescript": {"ext": ".ts", "run": "ts-node", "fmt": "prettier", "lint": "tslint"},
    "rust": {"ext": ".rs", "run": "rustc", "fmt": "rustfmt", "lint": "clippy"},
    "go": {"ext": ".go", "run": "go run", "fmt": "gofmt", "lint": "golint"},
    "java": {"ext": ".java", "run": "javac", "fmt": "google-java-format", "lint": "checkstyle"},
    "cpp": {"ext": ".cpp", "run": "g++", "fmt": "clang-format", "lint": "cppcheck"},
    "bash": {"ext": ".sh", "run": "bash", "fmt": "", "lint": "shellcheck"},
    "sql": {"ext": ".sql", "run": "", "fmt": "sqlformat", "lint": ""},
    "html": {"ext": ".html", "run": "", "fmt": "prettier", "lint": "htmlhint"},
}

CODE_WRITE_PROMPT = """You are an expert software engineer. Write clean, production-ready {language} code.

Task: {task}

Requirements:
- Follow best practices and design patterns
- Include proper error handling
- Add clear docstrings/comments
- Make it modular and reusable
- Include example usage if appropriate

Return ONLY the code, no markdown fences unless it's a multi-file response."""

DEBUG_PROMPT = """You are an expert debugger. Analyze this {language} code and fix all bugs.

Code:
{code}

Error/Issue:
{error}

Return:
1. Root cause analysis
2. Fixed code
3. Explanation of what was wrong"""

REVIEW_PROMPT = """You are a senior code reviewer. Review this {language} code.

Code:
{code}

Provide:
1. Overall quality score (1-10)
2. Issues found (bugs, security, performance, style)
3. Specific improvements with examples
4. Best practices not followed"""

EXPLAIN_PROMPT = """Explain this {language} code clearly for someone {level}.

Code:
{code}

Cover: what it does, how it works, key concepts used, potential issues."""

TEST_PROMPT = """Write comprehensive {framework} tests for this {language} code.

Code:
{code}

Include:
- Unit tests for each function/method
- Edge cases and error conditions
- Mock/fixture setup
- Clear test descriptions"""


class CodingAgent(BaseAgent):
    """
    Full-stack coding assistant agent.

    Actions: code_write, code_debug, code_explain, code_review,
             code_test, code_github, code_run, code_format, code_refactor
    """

    name = "coding"
    description = "Writes, debugs, explains, reviews, and tests code in 10+ languages"
    supported_actions = [
        "code_write", "code_debug", "code_explain", "code_review",
        "code_test", "code_github", "code_run", "code_format",
        "code_refactor", "code_optimize",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._github_token = os.getenv("GITHUB_TOKEN", "")
        self._github_username = os.getenv("GITHUB_USERNAME", "")
        self._default_repo = os.getenv("DEFAULT_GITHUB_REPO", "")

    async def initialize(self):
        await super().initialize()
        logger.info(f"CodingAgent ready | github={'✅' if self._github_token else '❌'}")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        handlers = {
            "code_write":    self._write_code,
            "code_debug":    self._debug_code,
            "code_explain":  self._explain_code,
            "code_review":   self._review_code,
            "code_test":     self._generate_tests,
            "code_github":   self._github_operations,
            "code_run":      self._run_code,
            "code_format":   self._format_code,
            "code_refactor": self._refactor_code,
            "code_optimize": self._optimize_code,
        }
        handler = handlers.get(action)
        if not handler:
            raise NotImplementedError(f"Action {action} not implemented")
        return await handler(payload)

    # ── WRITE CODE ────────────────────────────────────────────────────────────

    async def _write_code(self, payload: Dict) -> Dict:
        task    = payload.get("query", payload.get("task", ""))
        lang    = self._detect_language(payload.get("language", ""), task)
        context = payload.get("context", "")

        prompt = CODE_WRITE_PROMPT.format(language=lang, task=task)
        if context:
            prompt += f"\n\nAdditional context:\n{context}"

        code = await self.llm_complete(prompt, max_tokens=2000)
        code = self._clean_code_block(code)

        # Auto-save if path given
        save_path = payload.get("save_path", "")
        if save_path:
            await self._save_to_file(code, save_path)

        await self.remember(f"code.{lang}.{task[:30]}", {"code": code, "language": lang})

        return self.ok(
            text=f"Here's the {lang} code:\n\n```{lang}\n{code}\n```",
            data={"code": code, "language": lang, "saved_to": save_path or None},
        )

    # ── DEBUG CODE ────────────────────────────────────────────────────────────

    async def _debug_code(self, payload: Dict) -> Dict:
        code  = payload.get("code", payload.get("quoted", [""])[0] if payload.get("quoted") else "")
        error = payload.get("error", payload.get("query", ""))
        lang  = self._detect_language(payload.get("language", ""), code)

        if not code:
            # Try reading from clipboard or active file
            code = await self._get_code_from_context(payload)

        prompt = DEBUG_PROMPT.format(language=lang, code=code, error=error)
        result = await self.llm_complete(prompt, max_tokens=2000)

        return self.ok(
            text=result,
            data={"language": lang, "original_code": code, "error": error},
        )

    # ── EXPLAIN CODE ──────────────────────────────────────────────────────────

    async def _explain_code(self, payload: Dict) -> Dict:
        code  = payload.get("code", "")
        lang  = self._detect_language(payload.get("language", ""), code)
        level = payload.get("level", "an intermediate developer")

        if not code:
            code = await self._get_code_from_context(payload)

        prompt = EXPLAIN_PROMPT.format(language=lang, code=code, level=level)
        explanation = await self.llm_complete(prompt, max_tokens=1500)

        return self.ok(text=explanation, data={"language": lang})

    # ── REVIEW CODE ───────────────────────────────────────────────────────────

    async def _review_code(self, payload: Dict) -> Dict:
        code = payload.get("code", "")
        lang = self._detect_language(payload.get("language", ""), code)

        if not code:
            code = await self._get_code_from_context(payload)

        prompt = REVIEW_PROMPT.format(language=lang, code=code)
        review = await self.llm_complete(prompt, max_tokens=2000)

        # Also run static linter if available
        lint_results = await self._run_linter(code, lang)

        full_result = review
        if lint_results:
            full_result += f"\n\n**Linter Output:**\n```\n{lint_results}\n```"

        return self.ok(text=full_result, data={"language": lang, "lint": lint_results})

    # ── GENERATE TESTS ────────────────────────────────────────────────────────

    async def _generate_tests(self, payload: Dict) -> Dict:
        code      = payload.get("code", "")
        lang      = self._detect_language(payload.get("language", "python"), code)
        framework = {"python": "pytest", "javascript": "jest", "typescript": "jest",
                     "java": "JUnit", "go": "testing"}.get(lang, "unittest")

        if not code:
            code = await self._get_code_from_context(payload)

        prompt = TEST_PROMPT.format(framework=framework, language=lang, code=code)
        tests = await self.llm_complete(prompt, max_tokens=2000)
        tests = self._clean_code_block(tests)

        return self.ok(
            text=f"Generated {framework} tests:\n\n```{lang}\n{tests}\n```",
            data={"tests": tests, "framework": framework, "language": lang},
        )

    # ── GITHUB OPERATIONS ─────────────────────────────────────────────────────

    async def _github_operations(self, payload: Dict) -> Dict:
        operation = payload.get("operation", "push")
        repo      = payload.get("repo", self._default_repo)
        message   = payload.get("message", "JARVIS: auto commit")
        branch    = payload.get("branch", "main")

        if not self._github_token:
            return self.fail("GitHub token not configured. Add GITHUB_TOKEN to .env")

        if operation == "push":
            return await self._git_push(repo, message, branch)
        elif operation == "create_pr":
            return await self._create_pull_request(repo, payload)
        elif operation == "clone":
            return await self._git_clone(repo)
        elif operation == "status":
            return await self._git_status()
        else:
            return self.fail(f"Unknown git operation: {operation}")

    async def _git_push(self, repo: str, message: str, branch: str) -> Dict:
        """Run git add, commit, push."""
        if not await self.check_permission("code_github", "medium"):
            return self.fail("Permission denied for GitHub push")
        try:
            cmds = [
                ["git", "add", "-A"],
                ["git", "commit", "-m", message],
                ["git", "push", "origin", branch],
            ]
            outputs = []
            for cmd in cmds:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                outputs.append(result.stdout or result.stderr)
                if result.returncode != 0 and "nothing to commit" not in result.stderr:
                    return self.fail(f"Git command failed: {result.stderr}")
            return self.ok(
                text=f"✅ Pushed to {repo}/{branch} with message: '{message}'",
                data={"output": "\n".join(outputs)},
            )
        except Exception as e:
            return self.fail(f"Git push failed: {e}")

    async def _create_pull_request(self, repo: str, payload: Dict) -> Dict:
        title = payload.get("title", "JARVIS auto PR")
        body  = payload.get("body", "Created by JARVIS")
        head  = payload.get("head", "feature")
        base  = payload.get("base", "main")
        try:
            import httpx
            async with httpx.AsyncClient() as client:
                r = await client.post(
                    f"https://api.github.com/repos/{self._github_username}/{repo}/pulls",
                    headers={"Authorization": f"token {self._github_token}"},
                    json={"title": title, "body": body, "head": head, "base": base},
                )
                if r.status_code == 201:
                    pr_url = r.json().get("html_url", "")
                    return self.ok(text=f"Pull request created: {pr_url}", data={"url": pr_url})
                return self.fail(f"PR creation failed: {r.text}")
        except Exception as e:
            return self.fail(f"PR creation error: {e}")

    async def _git_clone(self, repo: str) -> Dict:
        try:
            url = f"https://github.com/{self._github_username}/{repo}.git"
            result = subprocess.run(["git", "clone", url], capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                return self.ok(text=f"✅ Cloned {repo} successfully")
            return self.fail(result.stderr)
        except Exception as e:
            return self.fail(str(e))

    async def _git_status(self) -> Dict:
        try:
            result = subprocess.run(["git", "status"], capture_output=True, text=True, timeout=10)
            return self.ok(text=result.stdout, data={"status": result.stdout})
        except Exception as e:
            return self.fail(str(e))

    # ── RUN CODE ──────────────────────────────────────────────────────────────

    async def _run_code(self, payload: Dict) -> Dict:
        code = payload.get("code", "")
        lang = self._detect_language(payload.get("language", "python"), code)

        if not await self.check_permission("code_run", "medium"):
            return self.fail("Permission denied to execute code")

        lang_info = SUPPORTED_LANGUAGES.get(lang)
        if not lang_info or not lang_info["run"]:
            return self.fail(f"Cannot run {lang} directly")

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=lang_info["ext"], delete=False
            ) as f:
                f.write(code)
                tmp_path = f.name

            cmd = lang_info["run"].split() + [tmp_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            os.unlink(tmp_path)

            output = result.stdout or result.stderr
            success = result.returncode == 0
            return self.ok(
                text=f"{'✅ Output' if success else '❌ Error'}:\n```\n{output}\n```",
                data={"output": output, "returncode": result.returncode},
            ) if success else self.fail(f"Runtime error:\n{output}")
        except subprocess.TimeoutExpired:
            return self.fail("Code execution timed out (30s limit)")
        except Exception as e:
            return self.fail(str(e))

    # ── FORMAT CODE ───────────────────────────────────────────────────────────

    async def _format_code(self, payload: Dict) -> Dict:
        code = payload.get("code", "")
        lang = self._detect_language(payload.get("language", "python"), code)

        if lang == "python":
            try:
                import black
                formatted = black.format_str(code, mode=black.Mode())
                return self.ok(
                    text=f"Formatted Python code:\n\n```python\n{formatted}\n```",
                    data={"code": formatted},
                )
            except Exception as e:
                return self.fail(f"Formatting failed: {e}")

        # LLM-based formatting for other languages
        prompt = f"Format and clean up this {lang} code. Return only the formatted code:\n\n{code}"
        formatted = await self.llm_complete(prompt, max_tokens=2000)
        return self.ok(
            text=f"Formatted {lang} code:\n\n```{lang}\n{self._clean_code_block(formatted)}\n```",
            data={"code": self._clean_code_block(formatted)},
        )

    # ── REFACTOR / OPTIMIZE ───────────────────────────────────────────────────

    async def _refactor_code(self, payload: Dict) -> Dict:
        code = payload.get("code", "")
        lang = self._detect_language(payload.get("language", "python"), code)
        goal = payload.get("goal", "improve readability and maintainability")

        prompt = f"""Refactor this {lang} code to {goal}.
Maintain the same functionality but improve the structure.
Code:\n{code}\n\nReturn the refactored code with a brief explanation."""
        result = await self.llm_complete(prompt, max_tokens=2000)
        return self.ok(text=result, data={"language": lang})

    async def _optimize_code(self, payload: Dict) -> Dict:
        code = payload.get("code", "")
        lang = self._detect_language(payload.get("language", "python"), code)
        target = payload.get("target", "performance")

        prompt = f"""Optimize this {lang} code for {target}.
Identify bottlenecks and provide faster/more efficient version.
Code:\n{code}\n\nReturn optimized code with performance notes."""
        result = await self.llm_complete(prompt, max_tokens=2000)
        return self.ok(text=result, data={"language": lang, "target": target})

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _detect_language(self, hint: str, code: str) -> str:
        if hint and hint.lower() in SUPPORTED_LANGUAGES:
            return hint.lower()
        code_lower = (code or "").lower()
        if "def " in code_lower or "import " in code_lower or "print(" in code_lower:
            return "python"
        if "function " in code_lower or "const " in code_lower or "console.log" in code_lower:
            return "javascript"
        if "fn " in code_lower or "let mut" in code_lower:
            return "rust"
        if "package main" in code_lower or "func main" in code_lower:
            return "go"
        return "python"

    def _clean_code_block(self, text: str) -> str:
        """Strip markdown code fences if LLM wrapped output."""
        text = re.sub(r"^```[\w]*\n", "", text.strip())
        text = re.sub(r"\n```$", "", text)
        return text.strip()

    async def _get_code_from_context(self, payload: Dict) -> str:
        """Try to get code from clipboard, payload text, or memory."""
        if payload.get("code"):
            return payload["code"]
        if payload.get("query"):
            return payload["query"]
        # Try clipboard
        try:
            import pyperclip
            clip = pyperclip.paste()
            if clip and len(clip) > 20:
                return clip
        except Exception:
            pass
        return ""

    async def _save_to_file(self, code: str, path: str):
        """Save code to a file."""
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(code, encoding="utf-8")
            logger.info(f"Code saved to {path}")
        except Exception as e:
            logger.warning(f"Could not save to {path}: {e}")

    async def _run_linter(self, code: str, lang: str) -> str:
        """Run language-specific linter, return output string."""
        if lang != "python":
            return ""
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                f.write(code)
                tmp = f.name
            result = subprocess.run(["flake8", tmp, "--max-line-length=100"],
                                    capture_output=True, text=True, timeout=10)
            os.unlink(tmp)
            return result.stdout.strip() or "No linting issues found."
        except FileNotFoundError:
            return ""
        except Exception:
            return ""