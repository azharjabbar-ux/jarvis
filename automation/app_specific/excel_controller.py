"""Excel Controller — Automate spreadsheet operations"""
"""JARVIS — Excel Controller | automation/app_specific/excel_controller.py
Read, write, format Excel files via openpyxl and xlwings.
"""
import asyncio, logging, os
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.ExcelController")


class ExcelController:
    """Automates Excel via openpyxl (file-level) and xlwings (live Excel app)."""

    async def open_file(self, path: str) -> Dict:
        try:
            import subprocess, platform
            if platform.system() == "Windows":
                subprocess.Popen(["start", "", path], shell=True)
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["libreoffice", "--calc", path])
            return {"success": True, "text": f"✅ Opened: {path}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def read_sheet(self, path: str, sheet: str = None, max_rows: int = 100) -> Dict:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, data_only=True)
            ws = wb[sheet] if sheet else wb.active
            data = []
            for row in ws.iter_rows(max_row=max_rows, values_only=True):
                data.append(list(row))
            return {"success": True, "text": f"Read {len(data)} rows from {ws.title}",
                    "data": {"rows": data, "sheet": ws.title, "columns": len(data[0]) if data else 0}}
        except ImportError:
            return {"success": False, "text": "openpyxl not installed: pip install openpyxl"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def write_cell(self, path: str, cell: str, value: Any, sheet: str = None) -> Dict:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path) if os.path.exists(path) else openpyxl.Workbook()
            ws = wb[sheet] if sheet else wb.active
            ws[cell] = value
            wb.save(path)
            return {"success": True, "text": f"✅ Written '{value}' to {cell}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def create_sheet(self, path: str, data: List[List], sheet_name: str = "Sheet1",
                           headers: List[str] = None) -> Dict:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path) if os.path.exists(path) else openpyxl.Workbook()
            ws = wb.create_sheet(sheet_name) if sheet_name not in wb.sheetnames else wb[sheet_name]
            if headers:
                ws.append(headers)
            for row in data:
                ws.append(row)
            wb.save(path)
            return {"success": True, "text": f"✅ Created sheet '{sheet_name}' with {len(data)} rows"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def get_formula_result(self, path: str, cell: str, sheet: str = None) -> Dict:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, data_only=True)
            ws = wb[sheet] if sheet else wb.active
            value = ws[cell].value
            return {"success": True, "text": f"{cell} = {value}", "data": {"cell": cell, "value": value}}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def apply_formula(self, path: str, cell: str, formula: str, sheet: str = None) -> Dict:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path)
            ws = wb[sheet] if sheet else wb.active
            ws[cell] = formula
            wb.save(path)
            return {"success": True, "text": f"✅ Formula applied: {cell} = {formula}"}
        except Exception as e:
            return {"success": False, "text": str(e)}