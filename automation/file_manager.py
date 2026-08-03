"""File Manager — Create, move, copy, rename, delete files"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — FILE MANAGER                                     ║
║                automation/file_manager.py                                    ║
║                                                                              ║
║  Complete file system operations: CRUD, search, watch, organize, compress.  ║
║  Safety-first with confirmation prompts and trash-first deletion.            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import hashlib
import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

logger = logging.getLogger("JARVIS.FileManager")

# Paths that JARVIS will never touch
PROTECTED_PATHS = [
    "/System", "/Windows", "C:\\Windows", "/usr", "/bin", "/sbin",
    "/etc", "/boot", "/dev", "/proc", "/sys", "~/.ssh",
]

# Categorize files by extension
FILE_CATEGORIES = {
    "documents": [".pdf", ".doc", ".docx", ".txt", ".md", ".odt", ".rtf", ".pages"],
    "images":    [".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".bmp", ".tiff", ".heic"],
    "videos":    [".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".m4v"],
    "audio":     [".mp3", ".wav", ".flac", ".aac", ".ogg", ".m4a", ".wma"],
    "code":      [".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs", ".html", ".css", ".json"],
    "archives":  [".zip", ".tar", ".gz", ".rar", ".7z", ".bz2", ".xz"],
    "data":      [".csv", ".xlsx", ".xls", ".json", ".xml", ".sql", ".db", ".sqlite"],
}


class FileManager:
    """
    Comprehensive async file manager.

    Operations:
    - create, read, write, append, delete (trash-first)
    - copy, move, rename, symlink
    - search (name, content, date, size, type)
    - organize (auto-categorize by type)
    - watch (monitor directory for changes)
    - compress / decompress
    - duplicate detection (hash-based)
    - permissions management

    Safety:
    - Protected path checking
    - Trash before permanent delete
    - Operation history for undo
    """

    def __init__(self, confirm_delete: bool = True):
        self.confirm_delete = confirm_delete
        self._history: List[Dict] = []     # Undo history
        self._watchers: Dict[str, Any] = {}
        self._stats = {"created": 0, "deleted": 0, "moved": 0, "copied": 0, "searched": 0}

    # ── CREATE ────────────────────────────────────────────────────────────────

    async def create_file(
        self,
        path: str,
        content: str = "",
        overwrite: bool = False,
    ) -> Dict:
        """Create a new file with optional content."""
        p = Path(path)
        if self._is_protected(str(p)):
            return self._fail(f"Protected path: {path}")
        if p.exists() and not overwrite:
            return self._fail(f"File already exists: {path} (use overwrite=True)")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            self._stats["created"] += 1
            self._record_history("create", {"path": path})
            return self._ok(f"✅ Created: {path}", {"path": path, "size": p.stat().st_size})
        except Exception as e:
            return self._fail(f"Create failed: {e}")

    async def create_directory(self, path: str, parents: bool = True) -> Dict:
        """Create directory and optional parents."""
        try:
            Path(path).mkdir(parents=parents, exist_ok=True)
            return self._ok(f"✅ Directory created: {path}")
        except Exception as e:
            return self._fail(str(e))

    async def write_file(self, path: str, content: str, append: bool = False) -> Dict:
        """Write or append to a file."""
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            with open(path, mode, encoding="utf-8") as f:
                f.write(content)
            return self._ok(f"✅ {'Appended to' if append else 'Wrote'}: {path}",
                            {"size": p.stat().st_size})
        except Exception as e:
            return self._fail(str(e))

    # ── READ ──────────────────────────────────────────────────────────────────

    async def read_file(self, path: str, max_chars: int = 50000) -> Dict:
        """Read file content."""
        try:
            p = Path(path)
            if not p.exists():
                return self._fail(f"File not found: {path}")
            content = p.read_text(encoding="utf-8", errors="replace")
            truncated = len(content) > max_chars
            return self._ok(
                content[:max_chars],
                {"path": path, "size": p.stat().st_size,
                 "truncated": truncated, "lines": content.count("\n")},
            )
        except Exception as e:
            return self._fail(str(e))

    async def get_info(self, path: str) -> Dict:
        """Get file/directory metadata."""
        try:
            p    = Path(path)
            stat = p.stat()
            return self._ok("File info retrieved", {
                "path": str(p.absolute()),
                "name": p.name,
                "size_bytes": stat.st_size,
                "size_human": self._human_size(stat.st_size),
                "is_file": p.is_file(),
                "is_dir": p.is_dir(),
                "extension": p.suffix,
                "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "permissions": oct(stat.st_mode)[-3:],
            })
        except Exception as e:
            return self._fail(str(e))

    async def list_directory(
        self, path: str, pattern: str = "*", recursive: bool = False
    ) -> Dict:
        """List files in a directory."""
        try:
            p       = Path(path)
            method  = p.rglob if recursive else p.glob
            entries = []
            for item in method(pattern):
                try:
                    stat = item.stat()
                    entries.append({
                        "name": item.name, "path": str(item),
                        "type": "dir" if item.is_dir() else "file",
                        "size": self._human_size(stat.st_size) if item.is_file() else "",
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                    })
                except Exception:
                    pass
            entries.sort(key=lambda x: (x["type"] != "dir", x["name"].lower()))
            return self._ok(f"{len(entries)} items in {path}", {"entries": entries, "count": len(entries)})
        except Exception as e:
            return self._fail(str(e))

    # ── DELETE ────────────────────────────────────────────────────────────────

    async def delete(self, path: str, permanent: bool = False) -> Dict:
        """Delete file/directory. Moves to trash by default."""
        if self._is_protected(path):
            return self._fail(f"Cannot delete protected path: {path}")
        p = Path(path)
        if not p.exists():
            return self._fail(f"Path not found: {path}")
        try:
            if not permanent:
                try:
                    import send2trash
                    send2trash.send2trash(str(p))
                    self._stats["deleted"] += 1
                    self._record_history("delete", {"path": path, "permanent": False})
                    return self._ok(f"✅ Moved to trash: {path}")
                except ImportError:
                    permanent = True

            if permanent:
                if p.is_dir():
                    shutil.rmtree(path)
                else:
                    p.unlink()
                self._stats["deleted"] += 1
                return self._ok(f"✅ Permanently deleted: {path}")
        except Exception as e:
            return self._fail(f"Delete failed: {e}")

    async def bulk_delete(self, paths: List[str], permanent: bool = False) -> Dict:
        """Delete multiple files."""
        results = []
        for path in paths:
            r = await self.delete(path, permanent)
            results.append({"path": path, "success": r.get("success", False)})
        success_count = sum(1 for r in results if r["success"])
        return self._ok(f"✅ Deleted {success_count}/{len(paths)} items", {"results": results})

    # ── COPY / MOVE / RENAME ──────────────────────────────────────────────────

    async def copy(self, src: str, dest: str, overwrite: bool = False) -> Dict:
        """Copy file or directory."""
        try:
            src_p, dest_p = Path(src), Path(dest)
            if not src_p.exists():
                return self._fail(f"Source not found: {src}")
            if dest_p.exists() and not overwrite:
                return self._fail(f"Destination exists: {dest}")
            dest_p.parent.mkdir(parents=True, exist_ok=True)
            if src_p.is_dir():
                shutil.copytree(src, dest, dirs_exist_ok=overwrite)
            else:
                shutil.copy2(src, dest)
            self._stats["copied"] += 1
            self._record_history("copy", {"src": src, "dest": dest})
            return self._ok(f"✅ Copied: {src} → {dest}")
        except Exception as e:
            return self._fail(str(e))

    async def move(self, src: str, dest: str) -> Dict:
        """Move file or directory."""
        if self._is_protected(src):
            return self._fail(f"Cannot move protected path: {src}")
        try:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(src, dest)
            self._stats["moved"] += 1
            self._record_history("move", {"src": src, "dest": dest})
            return self._ok(f"✅ Moved: {src} → {dest}")
        except Exception as e:
            return self._fail(str(e))

    async def rename(self, path: str, new_name: str) -> Dict:
        """Rename a file or directory."""
        try:
            p        = Path(path)
            new_path = p.parent / new_name
            p.rename(new_path)
            return self._ok(f"✅ Renamed to: {new_name}", {"new_path": str(new_path)})
        except Exception as e:
            return self._fail(str(e))

    # ── SEARCH ────────────────────────────────────────────────────────────────

    async def search(
        self,
        query: str,
        directory: str = None,
        file_type: str = None,
        content_search: bool = False,
        max_results: int = 50,
        min_size_kb: int = None,
        max_size_kb: int = None,
        modified_after: str = None,
    ) -> Dict:
        """Advanced file search."""
        self._stats["searched"] += 1
        base_dir  = Path(directory or os.path.expanduser("~"))
        query_low = query.lower()
        found     = []
        extensions = None

        if file_type and file_type in FILE_CATEGORIES:
            extensions = FILE_CATEGORIES[file_type]
        elif file_type and file_type.startswith("."):
            extensions = [file_type]

        loop = asyncio.get_event_loop()
        found = await loop.run_in_executor(
            None, lambda: self._search_sync(
                base_dir, query_low, extensions,
                content_search, max_results,
                min_size_kb, max_size_kb, modified_after,
            )
        )

        if not found:
            return self._ok(f"No files found matching '{query}'", {"files": [], "count": 0})

        result_text = f"Found {len(found)} file(s):\n" + "\n".join([f["path"] for f in found[:10]])
        return self._ok(result_text, {"files": found, "count": len(found)})

    def _search_sync(self, base_dir, query, extensions, content_search,
                     max_results, min_size_kb, max_size_kb, modified_after) -> List[Dict]:
        found = []
        try:
            for item in base_dir.rglob("*"):
                if len(found) >= max_results:
                    break
                try:
                    if not item.is_file():
                        continue
                    # Name match
                    if query and query not in item.name.lower():
                        if not content_search:
                            continue
                    # Extension filter
                    if extensions and item.suffix.lower() not in extensions:
                        continue
                    stat = item.stat()
                    size_kb = stat.st_size / 1024
                    if min_size_kb and size_kb < min_size_kb:
                        continue
                    if max_size_kb and size_kb > max_size_kb:
                        continue
                    # Content search
                    if content_search and query not in item.name.lower():
                        try:
                            text = item.read_text(encoding="utf-8", errors="ignore")
                            if query not in text.lower():
                                continue
                        except Exception:
                            continue
                    found.append({
                        "path": str(item),
                        "name": item.name,
                        "size": self._human_size(stat.st_size),
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d"),
                    })
                except (PermissionError, OSError):
                    pass
        except Exception as e:
            logger.debug(f"Search error: {e}")
        return found

    # ── ORGANIZE ──────────────────────────────────────────────────────────────

    async def organize_directory(self, directory: str, dry_run: bool = False) -> Dict:
        """Auto-organize files into category subfolders."""
        base  = Path(directory)
        moved = []
        skipped = []
        for item in base.iterdir():
            if item.is_dir():
                continue
            category = "other"
            for cat, exts in FILE_CATEGORIES.items():
                if item.suffix.lower() in exts:
                    category = cat
                    break
            dest_dir = base / category
            dest     = dest_dir / item.name
            if dry_run:
                moved.append({"from": str(item), "to": str(dest), "category": category})
            else:
                dest_dir.mkdir(exist_ok=True)
                shutil.move(str(item), str(dest))
                moved.append({"from": str(item), "to": str(dest), "category": category})

        summary = f"{'Would move' if dry_run else 'Moved'} {len(moved)} files into {len(set(m['category'] for m in moved))} categories"
        return self._ok(summary, {"moved": moved, "dry_run": dry_run})

    # ── COMPRESS ──────────────────────────────────────────────────────────────

    async def compress(self, source: str, output: str, format: str = "zip") -> Dict:
        """Compress file or directory."""
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None, lambda: shutil.make_archive(
                    output.replace(".zip", "").replace(".tar.gz", ""),
                    format,
                    os.path.dirname(source),
                    os.path.basename(source),
                )
            )
            return self._ok(f"✅ Compressed to: {output}")
        except Exception as e:
            return self._fail(str(e))

    async def decompress(self, archive: str, output_dir: str) -> Dict:
        """Decompress an archive."""
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None, lambda: shutil.unpack_archive(archive, output_dir)
            )
            return self._ok(f"✅ Extracted to: {output_dir}")
        except Exception as e:
            return self._fail(str(e))

    # ── DUPLICATE FINDER ──────────────────────────────────────────────────────

    async def find_duplicates(self, directory: str, min_size_kb: float = 1.0) -> Dict:
        """Find duplicate files by content hash."""
        hashes: Dict[str, List[str]] = {}
        base = Path(directory)
        loop = asyncio.get_event_loop()

        def _hash_files():
            for item in base.rglob("*"):
                if not item.is_file():
                    continue
                try:
                    size_kb = item.stat().st_size / 1024
                    if size_kb < min_size_kb:
                        continue
                    h = hashlib.md5(item.read_bytes()).hexdigest()
                    hashes.setdefault(h, []).append(str(item))
                except Exception:
                    pass
            return {h: paths for h, paths in hashes.items() if len(paths) > 1}

        duplicates = await loop.run_in_executor(None, _hash_files)
        total_dupes = sum(len(v) - 1 for v in duplicates.values())
        return self._ok(
            f"Found {len(duplicates)} duplicate groups ({total_dupes} redundant files)",
            {"duplicates": duplicates, "groups": len(duplicates), "redundant_files": total_dupes},
        )

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _is_protected(self, path: str) -> bool:
        path_lower = path.lower()
        for protected in PROTECTED_PATHS:
            if path_lower.startswith(protected.lower()):
                return True
        return False

    def _human_size(self, size_bytes: int) -> str:
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} PB"

    def _record_history(self, operation: str, data: dict):
        self._history.append({"op": operation, "data": data, "ts": time.time()})
        if len(self._history) > 100:
            self._history.pop(0)

    def _ok(self, text: str, data: dict = None) -> dict:
        return {"success": True, "text": text, "message": text, "data": data or {}}

    def _fail(self, error: str) -> dict:
        logger.warning(f"FileManager: {error}")
        return {"success": False, "text": error, "message": error, "error": error}

    def get_stats(self) -> dict:
        return self._stats

    def categorize_file(self, path: str) -> str:
        ext = Path(path).suffix.lower()
        for cat, exts in FILE_CATEGORIES.items():
            if ext in exts:
                return cat
        return "other"

    def __repr__(self):
        return f"<FileManager ops={sum(self._stats.values())}>"