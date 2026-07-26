"""ZAI Gateway Manager — entry point.

Usage:
    pythonw gui/main.py            # launch GUI + tray (Windows, no console)
    python  gui/main.py --hidden   # start minimized to tray
    python  -m gui                 # module form

A single-instance guard prevents a second tray icon if launched twice.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow running as a loose script (python gui/main.py) by ensuring the parent
# of the package directory is importable.
_HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(_HERE.parent))

from PySide6.QtCore import QSharedMemory  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon  # noqa: E402

from gui.app import APP_NAME, AppController  # noqa: E402
from gui.models import Config  # noqa: E402


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ZAI Gateway Manager")
    parser.add_argument(
        "--hidden", action="store_true", help="start minimized to the system tray"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)  # tray keeps the app alive

    # single-instance guard
    guard = QSharedMemory("zai-gateway-manager-singleton")
    if not guard.create(1):
        QMessageBox.information(
            None, APP_NAME, f"{APP_NAME} is already running (check the system tray)."
        )
        return 0

    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.warning(
            None,
            APP_NAME,
            "No system tray detected. The window will still open, but tray "
            "features are unavailable.",
        )

    config = Config.load(_HERE)
    controller = AppController(config)
    controller.run(start_hidden=args.hidden)

    # keep a reference so it is not garbage-collected
    app._zai_controller = controller  # type: ignore[attr-defined]
    app._zai_guard = guard  # type: ignore[attr-defined]
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
