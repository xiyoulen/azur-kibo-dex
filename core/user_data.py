"""独立的便携用户目录与旧版存档迁移。"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

RESOURCE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else RESOURCE_DIR
USER_DIR = APP_DIR / "user_data"
LEGACY_USER_DIR_NAME = "用户数据"


def load_user_config(config_path: Path | None = None) -> dict:
    """加载用户配置并补齐 default_config.json 中的新增默认字段，兼容旧版迁移配置。"""
    default_path = RESOURCE_DIR / "data" / "default_config.json"
    defaults: dict = json.loads(default_path.read_text(encoding="utf-8")) if default_path.is_file() else {}
    target = config_path or (USER_DIR / "config.json")
    user_cfg: dict = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    merged = {**defaults, **user_cfg}
    merged["hotkeys"] = {**defaults.get("hotkeys", {}), **(user_cfg.get("hotkeys") or {})}
    return merged


def _copy_if_missing(source: Path, destination: Path) -> bool:
    if destination.exists() or not source.is_file():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        shutil.copyfile(source, temporary)
        try:
            # Windows 上原子重命名，目标已经存在时不会覆盖。
            temporary.rename(destination)
        except FileExistsError:
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def migrate_user_data(source: Path, destination: Path) -> list[Path]:
    """接收旧版程序目录、便携目录或直接选中的 user_data / 旧版「用户数据」目录。"""
    for folder_name in ("user_data", LEGACY_USER_DIR_NAME):
        portable = source / folder_name
        if portable.is_dir() and portable.resolve() != destination.resolve():
            source = portable
            break
    sprite_dir = source / "auto_dex"
    if not sprite_dir.is_dir():
        sprite_dir = source / "assets" / "pixel_sprites" / "auto_dex"
    files = [
        (source / "data" / "dex_status.json", destination / "data" / "dex_status.json"),
        *((path, destination / "auto_dex" / path.name) for path in sprite_dir.glob("NO_*.png")),
        (source / "config.json", destination / "config.json"),
    ]
    return [target for origin, target in files if _copy_if_missing(origin, target)]


def prepare_user_data() -> None:
    # 仅首次切换目录时读旧版文件，之后以 user_data 中的存档为准。
    if not (USER_DIR / "config.json").is_file():
        migrate_user_data(APP_DIR, USER_DIR)
        _copy_if_missing(RESOURCE_DIR / "data" / "default_config.json", USER_DIR / "config.json")
