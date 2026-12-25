"""
统一路径解析与旧版用户存档无损迁移（兼容源码运行与 PyInstaller 便携版 `_internal` 目录结构）。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

IS_FROZEN: bool = bool(getattr(sys, "frozen", False))

# 只读静态资源根目录：源码态为项目根目录，打包态为 `_internal` (`sys._MEIPASS`)
RESOURCE_DIR: Path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)).resolve()

# 程序安装根目录：打包态为 `星临图志助手.exe` 所在目录（与 `user_data` 同级，在线更新替换 `_internal` 时完整保留 `user_data`）
APP_DIR: Path = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent.parent.resolve()

# 持久化用户数据目录
USER_DIR: Path = APP_DIR / "user_data"

LEGACY_USER_DIR_NAME = "用户数据"


def _copy_if_missing(source: Path, destination: Path) -> bool:
    if destination.exists() or not source.is_file():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        shutil.copyfile(source, temporary)
        try:
            temporary.rename(destination)
        except FileExistsError:
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def migrate_legacy_user_data(source: Path, destination: Path) -> list[Path]:
    """将早期版本散落在程序根目录或「用户数据」目录中的配置、图鉴进度与像素小人缓存无损迁移至 `user_data`。"""
    for folder_name in ("user_data", LEGACY_USER_DIR_NAME):
        portable = source / folder_name
        if portable.is_dir() and portable.resolve() != destination.resolve():
            source = portable
            break
    if source.resolve() == destination.resolve():
        return []

    sprite_dir = source / "auto_dex"
    if not sprite_dir.is_dir():
        sprite_dir = source / "assets" / "pixel_sprites" / "auto_dex"

    pairs: list[tuple[Path, Path]] = [
        (source / "data" / "dex_status.json", destination / "data" / "dex_status.json"),
        (source / "config.json", destination / "config.json"),
    ]
    if sprite_dir.is_dir():
        pairs.extend((p, destination / "auto_dex" / p.name) for p in sprite_dir.glob("NO_*.png"))

    return [dst for src, dst in pairs if _copy_if_missing(src, dst)]


def prepare_user_data(user_dir: Path = USER_DIR, app_dir: Path = APP_DIR) -> None:
    """确保 `user_data` 目录就绪，并在首次升级时无损迁移旧版数据。"""
    user_dir.mkdir(parents=True, exist_ok=True)
    if not (user_dir / "config.json").is_file() and not (user_dir / "data" / "dex_status.json").is_file():
        migrate_legacy_user_data(app_dir, user_dir)
