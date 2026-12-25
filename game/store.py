"""
线程安全的增量断点图鉴/小屋进度持久化存储。

核心特性：
1. 图鉴扫描支持「扫完一只立即原子落盘」（`upsert_record(..., flush=True)`），中途急停或重启零进度丢失，下次支持断点续扫；
2. 完全兼容 1.0.x 既有 `user_data/data/dex_status.json` 数据结构，支持无缝在线热更新。
"""
from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

from game.catalog import KiboMeta, fallback_sort_key

logger = logging.getLogger("azur.store")


@dataclass
class FarmCandidate:
    meta: KiboMeta
    current_casts: int
    goal_casts: int
    needed_runs: int
    box_pages: list[int]


class ProgressStore:
    """管理 `user_data/data/dex_status.json` 与用户配置 `user_data/config.json`。"""

    def __init__(self, status_path: Path) -> None:
        self.path = status_path
        self._lock = threading.RLock()
        self.dex_scan_completed: bool = False
        self.last_scan_at: str = ""
        self.last_warehouse_scan_at: str = ""
        self.records: dict[str, dict] = {}
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.path.is_file():
                return
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.dex_scan_completed = bool(data.get("dex_scan_completed", False))
                self.last_scan_at = str(data.get("last_scan_at", ""))
                self.last_warehouse_scan_at = str(data.get("last_warehouse_scan_at") or "")
                raw_recs = data.get("records", {})
                self.records = {str(k).upper(): dict(v) for k, v in raw_recs.items()}
            except Exception as exc:
                logger.warning("加载图鉴缓存失败，使用空记录: %s", exc)
                self.dex_scan_completed = False
                self.last_warehouse_scan_at = ""
                self.records = {}

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            ordered_keys = sorted(self.records.keys(), key=fallback_sort_key)
            payload = {
                "dex_scan_completed": self.dex_scan_completed,
                "last_scan_at": self.last_scan_at,
                "last_warehouse_scan_at": self.last_warehouse_scan_at,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "records": {k: self.records[k] for k in ordered_keys},
            }
            tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False)
            tmp_path = Path(tmp.name)
            try:
                with tmp:
                    json.dump(payload, tmp, ensure_ascii=False, indent=2)
                tmp_path.replace(self.path)
            finally:
                tmp_path.unlink(missing_ok=True)

    def has_valid_cache(self, all_kibos: list[KiboMeta]) -> bool:
        with self._lock:
            if not self.dex_scan_completed or not self.records:
                return False
            if self.last_scan_at == "手动编辑":
                return True
            matched = sum(1 for km in all_kibos if km.no in self.records)
            return matched >= max(1, len(all_kibos) - 12)

    def upsert_record(
        self,
        no: str,
        name: str,
        owned: bool,
        *,
        is_completed: bool = False,
        current_casts: int = 0,
        displayed_target: int = 50,
        missing_in_box: Optional[bool] = None,
        reward_progress: Optional[dict[str, str]] = None,
        box_pages: Optional[list[int]] = None,
        flush: bool = False,
    ) -> None:
        with self._lock:
            key = str(no).upper()
            prev = self.records.get(key, {})
            missing_flag = bool(prev.get("missing_in_box", False)) if missing_in_box is None else bool(missing_in_box)
            rec: dict = {
                "no": key,
                "name": name or prev.get("name", ""),
                "owned": bool(owned),
                "is_completed": bool(is_completed),
                "current_casts": int(current_casts),
                "displayed_target": int(displayed_target),
                "missing_in_box": missing_flag,
            }
            if owned:
                merged_rewards = {**prev.get("reward_progress", {}), **(reward_progress or {})}
                if merged_rewards:
                    rec["reward_progress"] = merged_rewards
            pages_src = prev.get("box_pages") if box_pages is None else box_pages
            if owned and not missing_flag and pages_src:
                cleaned = sorted({int(p) for p in pages_src if int(p) > 0})
                if cleaned:
                    rec["box_pages"] = cleaned
            self.records[key] = rec
            if flush:
                self.save()

    def increment_cast(self, no: str, *, goal_casts: int = 50, flush: bool = True) -> int:
        with self._lock:
            key = str(no).upper()
            rec = self.records.get(key)
            if rec is None:
                return 0
            cur = int(rec.get("current_casts", 0)) + 1
            rec["current_casts"] = cur
            if cur >= goal_casts:
                rec["missing_in_box"] = False
            if cur >= max(50, goal_casts):
                rec["is_completed"] = True
                rec["missing_in_box"] = False
            if flush:
                self.save()
            return cur

    @staticmethod
    def is_record_completed(rec: dict, target_casts: int, *, auto_higher_tier: bool = False) -> bool:
        disp_tgt = int(rec.get("displayed_target", 50))
        goal = max(target_casts, disp_tgt) if auto_higher_tier else target_casts
        curr = int(rec.get("current_casts", 0))
        if curr >= goal:
            return True
        return bool(rec.get("is_completed", False)) and disp_tgt >= goal

    def get_pending_candidates(
        self,
        all_kibos: list[KiboMeta],
        *,
        target_casts: int = 50,
        auto_higher_tier: bool = False,
        extra_runs: int = 0,
        exclude_nos: Optional[set[str]] = None,
    ) -> list[FarmCandidate]:
        """返回所有已拥有、不在小屋暂缺列表、且尚未刷满目标次数的待刷奇波列表。"""
        excl = exclude_nos or set()
        out: list[FarmCandidate] = []
        with self._lock:
            for km in all_kibos:
                if km.no in excl:
                    continue
                rec = self.records.get(km.no)
                if not rec or not rec.get("owned", False) or rec.get("missing_in_box", False):
                    continue
                if self.is_record_completed(rec, target_casts, auto_higher_tier=auto_higher_tier):
                    continue
                disp_tgt = int(rec.get("displayed_target", 50))
                goal = max(target_casts, disp_tgt) if auto_higher_tier else target_casts
                curr = int(rec.get("current_casts", 0))
                if curr >= goal:
                    continue
                pages = sorted({int(p) for p in (rec.get("box_pages") or ()) if int(p) > 0})
                out.append(
                    FarmCandidate(
                        meta=km,
                        current_casts=curr,
                        goal_casts=goal,
                        needed_runs=max(1, goal - curr + extra_runs),
                        box_pages=pages,
                    )
                )
        return out

    def reset_missing_flags(self, target_casts: int = 50, *, auto_higher_tier: bool = False) -> int:
        """清除所有「小屋暂缺」标记，仅将未刷满的已拥有奇波计入返回数量（同时静默清理已刷满进化奇波残留的旧暂缺标记）。"""
        cleared_uncompleted = 0
        dirty = False
        with self._lock:
            for rec in self.records.values():
                if not rec.get("missing_in_box"):
                    continue
                rec["missing_in_box"] = False
                dirty = True
                if rec.get("owned") and not self.is_record_completed(
                    rec, target_casts, auto_higher_tier=auto_higher_tier
                ):
                    cleared_uncompleted += 1
            if dirty:
                self.save()
        return cleared_uncompleted

    def clear_all(self) -> int:
        """清空全部本地图鉴与小屋扫描缓存记录（保留奇波像素模板缓存），适合切换游戏账号后重扫。"""
        with self._lock:
            count = len(self.records)
            self.records.clear()
            self.dex_scan_completed = False
            self.last_scan_at = ""
            self.last_warehouse_scan_at = ""
            self.save()
            return count


def import_progress_readonly(src_user_dir: Path, dst_user_dir: Path, *, overwrite: bool = False) -> dict[str, int]:
    """只读导入旧目录 `user_data` 的图鉴进度和 `auto_dex` 像素缓存至目标 `user_data`（不修改源目录任何文件）。"""
    copied_status = 0
    copied_sprites = 0
    src_status = src_user_dir / "data" / "dex_status.json"
    dst_status = dst_user_dir / "data" / "dex_status.json"
    if src_status.is_file() and (overwrite or not dst_status.is_file()):
        dst_status.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_status, dst_status)
        copied_status = 1

    src_auto = src_user_dir / "auto_dex"
    dst_auto = dst_user_dir / "auto_dex"
    if src_auto.is_dir():
        dst_auto.mkdir(parents=True, exist_ok=True)
        for png in src_auto.glob("NO_*.png"):
            target = dst_auto / png.name
            if overwrite or not target.is_file():
                shutil.copy2(png, target)
                copied_sprites += 1

    return {"status_imported": copied_status, "sprites_imported": copied_sprites}


import_v1_progress_readonly = import_progress_readonly
