"""无黑框控制台启动星临图志助手（同时作为 PyInstaller 便携版 EXE 入口）。"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from app.paths import APP_DIR, USER_DIR, prepare_user_data

prepare_user_data(USER_DIR, APP_DIR)
LOG_DIR = USER_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

if sys.stdout is None:
    sys.stdout = open(LOG_DIR / "stdout.log", "a", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(LOG_DIR / "stderr.log", "a", encoding="utf-8")

from app.server import main  # noqa: E402

if __name__ == "__main__":
    main()
