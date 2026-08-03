"""VS Code Controller — Open files, run code, manage extensions"""
"""JARVIS — VS Code Controller | automation/app_specific/vscode_controller.py
Open files, run code, manage extensions, toggle terminal via VS Code CLI and GUI.
"""
import asyncio, logging, os, subprocess
from typing import Any, Dict, List
logger = logging.getLogger("JARVIS.VSCodeController")


class VSCodeController:
    """Automates VS Code via CLI (code command) and keyboard shortcuts."""

    async def open_file(self, path: str) -> Dict:
        try:
            subprocess.Popen(["code", path])
            return {"success": True, "text": f"✅ Opened in VS Code: {path}"}
        except FileNotFoundError:
            return {"success": False, "text": "VS Code CLI not found. Install: 'code' command in PATH"}

    async def open_folder(self, path: str) -> Dict:
        try:
            subprocess.Popen(["code", path])
            return {"success": True, "text": f"✅ Opened folder in VS Code: {path}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def open_new_window(self) -> Dict:
        try:
            subprocess.Popen(["code", "--new-window"])
            return {"success": True, "text": "✅ New VS Code window opened"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def run_command(self, command: str) -> Dict:
        """Execute a VS Code command via CLI."""
        try:
            result = subprocess.run(["code", "--command", command], capture_output=True, text=True)
            return {"success": result.returncode == 0, "text": result.stdout or f"✅ Command: {command}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def install_extension(self, extension_id: str) -> Dict:
        try:
            result = subprocess.run(["code", "--install-extension", extension_id],
                                    capture_output=True, text=True, timeout=60)
            return {"success": result.returncode == 0, "text": result.stdout or f"✅ Installed: {extension_id}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def list_extensions(self) -> List[str]:
        try:
            result = subprocess.run(["code", "--list-extensions"], capture_output=True, text=True)
            return result.stdout.strip().split("\n") if result.stdout else []
        except Exception:
            return []

    async def toggle_terminal(self) -> Dict:
        """Toggle integrated terminal with hotkey."""
        try:
            import pyautogui
            pyautogui.hotkey("ctrl", "`")
            return {"success": True, "text": "✅ Terminal toggled"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def format_document(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("shift", "alt", "f")
        return {"success": True, "text": "✅ Document formatted"}

    async def go_to_file(self, filename: str) -> Dict:
        import pyautogui, time
        pyautogui.hotkey("ctrl", "p")
        time.sleep(0.3)
        pyautogui.typewrite(filename, interval=0.05)
        return {"success": True, "text": f"✅ Searching for: {filename}"}

    async def run_active_file(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("ctrl", "f5")
        return {"success": True, "text": "✅ Running active file"}

    async def get_workspace_info(self) -> Dict:
        cwd = os.getcwd()
        py_files = list(os.path.join(r, f) for r, _, files in os.walk(cwd) for f in files if f.endswith(".py"))[:10]
        return {"success": True, "text": f"Workspace: {cwd}", "data": {"cwd": cwd, "py_files": py_files}}