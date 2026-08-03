"""Word Controller — Automate document editing"""
"""JARVIS — Word Controller | automation/app_specific/word_controller.py
Read, write, format Word documents via python-docx and COM automation.
"""
import asyncio, logging, os, platform
from typing import Any, Dict, List
logger = logging.getLogger("JARVIS.WordController")


class WordController:
    """Automates Microsoft Word / LibreOffice Writer via python-docx."""

    async def open_file(self, path: str) -> Dict:
        try:
            import subprocess
            if platform.system() == "Windows":
                subprocess.Popen(["start", "", path], shell=True)
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["libreoffice", "--writer", path])
            return {"success": True, "text": f"✅ Opened: {path}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def read_document(self, path: str) -> Dict:
        try:
            from docx import Document
            doc   = Document(path)
            text  = "\n".join([p.text for p in doc.paragraphs])
            return {"success": True, "text": text[:5000], "data": {"paragraphs": len(doc.paragraphs), "chars": len(text)}}
        except ImportError:
            return {"success": False, "text": "python-docx not installed: pip install python-docx"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def create_document(self, path: str, content: str, title: str = "", headings: List[str] = None) -> Dict:
        try:
            from docx import Document
            doc = Document()
            if title:
                doc.add_heading(title, level=0)
            if headings:
                for heading in headings:
                    doc.add_heading(heading, level=1)
            for paragraph in content.split("\n"):
                if paragraph.strip():
                    doc.add_paragraph(paragraph)
            doc.save(path)
            return {"success": True, "text": f"✅ Document created: {path}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def append_text(self, path: str, text: str) -> Dict:
        try:
            from docx import Document
            doc = Document(path) if os.path.exists(path) else __import__("docx").Document()
            doc.add_paragraph(text)
            doc.save(path)
            return {"success": True, "text": f"✅ Appended to: {path}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def search_and_replace(self, path: str, find: str, replace: str) -> Dict:
        try:
            from docx import Document
            doc   = Document(path)
            count = 0
            for para in doc.paragraphs:
                if find in para.text:
                    for run in para.runs:
                        if find in run.text:
                            run.text = run.text.replace(find, replace)
                            count += 1
            doc.save(path)
            return {"success": True, "text": f"✅ Replaced {count} occurrence(s) of '{find}'"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def convert_to_pdf(self, path: str, output_path: str = None) -> Dict:
        output = output_path or path.replace(".docx", ".pdf")
        try:
            import subprocess
            subprocess.run(["libreoffice", "--headless", "--convert-to", "pdf", path,
                            "--outdir", os.path.dirname(output)], capture_output=True, timeout=30)
            return {"success": True, "text": f"✅ Converted to PDF: {output}"}
        except Exception as e:
            return {"success": False, "text": str(e)}