"""Create a Windows desktop shortcut for the ZAI Gateway Manager.

Default target:
    pythonw.exe <repo>/gui/main.py
placed at the user's Desktop (OneDrive-redirected desktops are detected).

Uses pywin32 (win32com) if available; otherwise falls back to a PowerShell
WScript.Shell one-liner. No-op with a clear message on non-Windows.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
MAIN = GUI_DIR / "main.py"
ICON = GUI_DIR / "assets" / "icon.ico"
SHORTCUT_NAME = "ZAI Gateway Manager.lnk"


def _pythonw() -> str:
    exe = Path(sys.executable)
    candidate = exe.with_name("pythonw.exe")
    return str(candidate if candidate.is_file() else exe)


def _known_desktop() -> "Path | None":
    """Return the OS Desktop folder via the Windows known-folder API (ctypes)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import byref, c_wchar_p

        # FOLDERID_Desktop GUID
        guid = (ctypes.c_byte * 16)()
        if ctypes.windll.ole32.CLSIDFromString(
            "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}", byref(guid)
        ) != 0:
            return None
        ptr = c_wchar_p()
        if ctypes.windll.shell32.SHGetKnownFolderPath(byref(guid), 0, 0, byref(ptr)) != 0:
            return None
        value = ptr.value
        ctypes.windll.ole32.CoTaskMemFree(ptr)
        if value:
            p = Path(value)
            return p if p.is_dir() else None
    except Exception:
        return None
    return None

def _desktop_dirs() -> list[Path]:
    """Return candidate Desktop directories (handles OneDrive redirection)."""
    candidates: list[Path] = []
    home = Path.home()
    # Most reliable on Windows: ask the OS for the real Desktop known-folder via
    # SHGetKnownFolderPath. This returns correct Unicode (handles OneDrive
    # redirection AND localized names like "Рабочий стол") regardless of the
    # active console code page.
    shell_desktop = _known_desktop()
    if shell_desktop:
        candidates.append(shell_desktop)
    onedrive = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
    if onedrive:
        candidates.append(Path(onedrive) / "Desktop")
        candidates.append(Path(onedrive) / "Рабочий стол")
    candidates.append(home / "OneDrive" / "Рабочий стол")
    candidates.append(home / "OneDrive" / "Desktop")
    candidates.append(home / "Desktop")
    candidates.append(home / "Рабочий стол")
    # de-dup while preserving order
    seen: set[str] = set()
    unique: list[Path] = []
    for c in candidates:
        key = str(c).lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def _target_desktop() -> Path:
    for d in _desktop_dirs():
        if d.is_dir():
            return d
    # fall back to first candidate and create it
    fallback = _desktop_dirs()[0]
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _create_with_win32(link_path: Path) -> bool:
    try:
        from win32com.client import Dispatch  # type: ignore
    except Exception:
        return False
    try:
        shell = Dispatch("WScript.Shell")
        shortcut = shell.CreateShortCut(str(link_path))
        shortcut.TargetPath = _pythonw()
        shortcut.Arguments = f'"{MAIN}"'
        shortcut.WorkingDirectory = str(GUI_DIR.parent)
        shortcut.WindowStyle = 7  # minimized
        if ICON.is_file():
            shortcut.IconLocation = str(ICON)
        shortcut.Description = "Manage the ZAI Gateway (start/stop, quotas, tray)"
        shortcut.save()
        return True
    except Exception:
        return False


def _create_with_powershell(link_path: Path) -> bool:
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{link_path}'); "
        f"$s.TargetPath = '{_pythonw()}'; "
        f"$s.Arguments = '\"{MAIN}\"'; "
        f"$s.WorkingDirectory = '{GUI_DIR.parent}'; "
        "$s.WindowStyle = 7; "
        + (f"$s.IconLocation = '{ICON}'; " if ICON.is_file() else "")
        + "$s.Description = 'Manage the ZAI Gateway'; "
        "$s.Save()"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            check=True, capture_output=True, text=True,
        )
        return True
    except Exception:
        return False


def create_shortcut() -> Path | None:
    if os.name != "nt":
        print("Shortcut creation is only implemented for Windows.")
        return None
    if not MAIN.is_file():
        print(f"Cannot find entry point: {MAIN}")
        return None

    link_path = _target_desktop() / SHORTCUT_NAME
    if _create_with_win32(link_path) or _create_with_powershell(link_path):
        print(f"Created shortcut: {link_path}")
        print(f"  target : {_pythonw()} \"{MAIN}\"")
        print(f"  icon   : {ICON if ICON.is_file() else '(default)'}")
        return link_path
    print("Failed to create shortcut (win32com and PowerShell both unavailable).")
    return None


if __name__ == "__main__":
    create_shortcut()


