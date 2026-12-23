"""管理图鉴和小屋扫描、预设编队及副本技能刷取流程。"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Optional

import cv2
import numpy as np

from core.capture import GameCapture
from core.input_ctrl import EmergencyStopException, InputController
from core.vision import (
    QUICK_TEAM_CHARACTER_POINTS, QUICK_TEAM_LEVEL_POINTS, QUICK_TEAM_PET_POINTS, TEAM_LIST_BUTTON_ROI, TEAM_QUICK_BUTTON_ROI,
    DexSkillProgress, KiboMeta, ScreenState, VisionEngine,
)

logger = logging.getLogger("azur_kibo_bot")
TEAM_PRESET_NAMES = dict(enumerate((f"第{n}小队" for n in "一二三四五六七八九十"), 1))
DUNGEON_BRANCH = "塑流圜影"
DUNGEON_STAGE = f"{DUNGEON_BRANCH} I"
PAGE_TRANSITION_TIMEOUT = 10.0
SCENE_LOAD_TIMEOUT = 35.0
_NON_RECOVERABLE_ERROR_HINTS = (
    "目标编队正在使用",
    "max_kibo_boxes",
    "无法捕获游戏窗口",
    "连续三次进场未确认",
    "显示名字",
    "未能确认出战预设已勾选",
    "请检查该关卡是否已解锁",
)
QUICK_TEAM_PANEL_DISMISS_POINTS = ((2180, 150), (2300, 175), (2180, 218))
DexCropResult = tuple[DexSkillProgress | str | None, Optional[np.ndarray]]
SubmitDexCrop = Callable[[np.ndarray, np.ndarray, Optional[np.ndarray]], Future[DexCropResult]]


@dataclass
class KiboFarmTask:
    meta: KiboMeta
    current_casts: int
    goal_casts: int
    needed_runs: int


@dataclass
class WarehouseScanKibo:
    slot: int
    box: int
    point: tuple[int, int]
    occupied: set[int]
    sprite: np.ndarray


class DungeonResultsReached(Exception):
    """战斗已结束，当前副本操作应交给结算流程。"""


class DungeonDefeatReached(DungeonResultsReached):
    pass


class PartyMemberDown(Exception):
    pass


class DexCatalogStore:
    """持久化保存全部奇波的获取状态、技能释放次数进度及仓库实体暂缺标记 (data/dex_status.json)。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.dex_scan_completed: bool = False
        self.last_scan_at: str = ""
        self.last_warehouse_scan_at: str = ""
        # key = NO.编号大写 (如 "1", "4", "11A")
        # 每条记录保存图鉴进度及小屋暂缺标记。
        self.records: dict[str, dict] = {}
        self.load()

    def has_valid_cache(self, all_kibos: list[KiboMeta]) -> bool:
        """检查扫描缓存是否覆盖当前图鉴；手动录入的名单可以只包含部分奇波。"""
        if not self.dex_scan_completed or not self.records:
            return False
        return self.last_scan_at == "手动编辑" or all(km.no in self.records for km in all_kibos)

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.dex_scan_completed = bool(data.get("dex_scan_completed", False))
            self.last_scan_at = str(data.get("last_scan_at", ""))
            self.last_warehouse_scan_at = str(data.get("last_warehouse_scan_at") or "")
            raw_recs = data.get("records", {})
            self.records = {str(k).upper(): dict(v) for k, v in raw_recs.items()}
            for record in self.records.values():
                record.pop("pasture_only", None)
        except Exception as exc:
            logger.warning("读取图鉴缓存失败，使用空记录。错误=%s", exc)
            self.dex_scan_completed = False
            self.last_warehouse_scan_at = ""
            self.records = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ordered_keys = sorted(self.records.keys(), key=VisionEngine._fallback_sort_key)
        payload = {
            "dex_scan_completed": self.dex_scan_completed,
            "last_scan_at": self.last_scan_at,
            "last_warehouse_scan_at": self.last_warehouse_scan_at,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "records": {k: self.records[k] for k in ordered_keys},
        }
        output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False)
        temp_path = Path(output.name)
        try:
            with output:
                json.dump(payload, output, ensure_ascii=False, indent=2)
            temp_path.replace(self.path)
        finally:
            temp_path.unlink(missing_ok=True)

    def upsert_record(
        self,
        no: str,
        name: str,
        owned: bool,
        is_completed: bool = False,
        current_casts: int = 0,
        displayed_target: int = 50,
        missing_in_box: Optional[bool] = None,
        reward_progress: Optional[dict[str, str]] = None,
        box_pages: Optional[list[int]] = None,
    ) -> None:
        key = no.upper()
        prev = self.records.get(key, {})
        missing_flag = prev.get("missing_in_box", False) if missing_in_box is None else bool(missing_in_box)
        self.records[key] = {
            "no": key,
            "name": name or prev.get("name", ""),
            "owned": bool(owned),
            "is_completed": bool(is_completed),
            "current_casts": int(current_casts),
            "displayed_target": int(displayed_target),
            "missing_in_box": missing_flag,
        }
        if owned and (rewards := {**prev.get("reward_progress", {}), **(reward_progress or {})}):
            self.records[key]["reward_progress"] = rewards
        pages_src = prev.get("box_pages") if box_pages is None else box_pages
        if owned and not missing_flag and pages_src:
            cleaned = sorted({int(p) for p in pages_src if int(p) > 0})
            if cleaned:
                self.records[key]["box_pages"] = cleaned

    @staticmethod
    def is_record_completed(rec: dict, target_casts: int, *, auto_higher_tier: bool = False) -> bool:
        """按当前目标次数判断是否达标；仅当记录本身已达对应档位（如金底 50 次）时才沿用 is_completed。"""
        disp_tgt = int(rec.get("displayed_target", 50))
        goal = max(target_casts, disp_tgt) if auto_higher_tier else target_casts
        curr = int(rec.get("current_casts", 0))
        if curr >= goal:
            return True
        return bool(rec.get("is_completed", False)) and disp_tgt >= goal

    def get_pending_tasks(
        self,
        all_kibos: list[KiboMeta],
        target_casts: int,
        auto_higher_tier: bool,
        extra_runs: int,
        limit: int = 3,
        exclude_nos: set[str] | None = None,
    ) -> list[KiboFarmTask]:
        """按图鉴编号从本地缓存筛选已获取且未达标的奇波。"""
        excl = exclude_nos or set()
        picked: list[KiboFarmTask] = []
        for km in all_kibos:
            if km.no in excl:
                continue
            rec = self.records.get(km.no)
            if not rec:
                continue
            if not rec.get("owned", False):
                continue
            if rec.get("missing_in_box"):
                continue
            if self.is_record_completed(rec, target_casts, auto_higher_tier=auto_higher_tier):
                continue

            disp_tgt = int(rec.get("displayed_target", 30))
            goal = max(target_casts, disp_tgt) if auto_higher_tier else target_casts
            curr = int(rec.get("current_casts", 0))
            if curr >= goal:
                continue

            rem = max(1, goal - curr + extra_runs)
            picked.append(
                KiboFarmTask(
                    meta=km,
                    current_casts=curr,
                    goal_casts=goal,
                    needed_runs=rem,
                )
            )
            if len(picked) >= limit:
                break
        return picked


class AzurKiboBot:
    def __init__(
        self,
        root_dir: Path,
        config: dict,
        dry_run: bool = False,
        status_callback: Optional[Callable[[dict], None]] = None,
        stop_event: Optional[threading.Event] = None,
        user_dir: Path | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.auto_sprite_dir = user_dir / "auto_dex" if user_dir is not None else None
        self.cfg = config
        self.status_callback = status_callback
        self.stop_event = stop_event
        self.capture = GameCapture(config["window_titles"])
        hum = config.get("humanize", {})
        hotkeys = config.get("hotkeys", {})
        self.ctrl = InputController(
            capture=self.capture,
            stop_keys=hotkeys.get("emergency_stop", ["F10"]),
            key_hold_min=float(hum.get("key_hold_min_sec", 0.055)),
            key_hold_max=float(hum.get("key_hold_max_sec", 0.125)),
            dry_run=dry_run,
            stop_event=self.stop_event,
        )

        self.vision = VisionEngine(root_dir, abort_checker=self.ctrl.check_stop, auto_sprite_dir=self.auto_sprite_dir)
        self.dex_store = DexCatalogStore((user_dir or root_dir) / "data" / "dex_status.json")
        self._last_equip_page = 1
        self._skipped_equip_pages: set[tuple[str, int]] = set()

        self.reload_config(config)

    def reload_config(self, config: dict) -> None:
        self.cfg = config
        hotkeys = config.get("hotkeys", {})
        self.ctrl.update_stop_keys(hotkeys.get("emergency_stop", ["F10"]))

        self.hk_team = hotkeys.get("open_team", "l")
        self.hk_dismount = hotkeys.get("dismount", "t")
        self.hk_skill = hotkeys.get("kibo_skill", "q")
        self.hk_chars = [
            hotkeys.get("char_1", "1"),
            hotkeys.get("char_2", "2"),
            hotkeys.get("char_3", "3"),
        ]
        self.hk_forward = hotkeys.get("move_forward", "w")
        self.hk_sprint = hotkeys.get("sprint", "shift")
        self.hk_esc = hotkeys.get("pause_or_back", "esc")

        self.target_casts = int(config.get("target_skill_casts", 50))
        self.auto_higher_tier = bool(config.get("auto_use_displayed_tier_if_higher", False))
        self.extra_runs = int(config.get("extra_safety_runs", 0))
        self.max_kibo_boxes = int(config.get("max_kibo_boxes", 60))
        self.kibo_box_start = int(config.get("kibo_box_start", 0) or 0)
        self.kibo_box_end = int(config.get("kibo_box_end", 0) or 0)
        self.max_dex_pages = int(config.get("max_dex_pages", 16))

    def _emit_status(
        self,
        phase: str,
        detail: str = "",
        current_batch: list[KiboFarmTask] | None = None,
        run_idx: int = 0,
        total_runs: int = 0,
    ) -> None:
        if self.status_callback is None:
            return
        payload = {
            "phase": phase,
            "detail": detail,
            "run_idx": run_idx,
            "total_runs": total_runs,
        }
        if current_batch is not None:
            payload["current_batch"] = [
                {
                    "no": t.meta.no,
                    "name": t.meta.name,
                    "element": t.meta.element,
                    "current_casts": t.current_casts,
                    "goal_casts": t.goal_casts,
                    "needed_runs": t.needed_runs,
                }
                for t in current_batch
            ]
        try:
            self.status_callback(payload)
        except Exception:
            pass

    # -------------------- 通用辅助方法 --------------------

    def grab_frame(self) -> np.ndarray:
        self.ctrl.check_stop()
        for _ in range(10):
            frame, _ = self.capture.grab()
            if frame is not None:
                return frame
            logger.warning("抓图失败，1 秒后重试。")
            self.ctrl.sleep(1.0)
        raise RuntimeError("无法捕获游戏窗口，请确认游戏已启动且未最小化。")

    def wait_for_states(
        self, targets: set[ScreenState], timeout: float = 12.0, poll: float = 0.07, *,
        ready: Callable[[ScreenState, np.ndarray], bool] | None = None,
    ) -> tuple[Optional[ScreenState], np.ndarray]:
        deadline = time.perf_counter() + timeout
        while True:
            last_frame = self.grab_frame()
            st = self.vision.detect_screen_state(last_frame)
            if st in targets and (ready is None or ready(st, last_frame)):
                return st, last_frame
            if time.perf_counter() >= deadline:
                return None, last_frame
            self.ctrl.sleep(poll * random.uniform(0.85, 1.15))

    def return_to_overworld(self, max_steps: int = 10) -> None:
        settled_non_unknown = {s for s in ScreenState if s != ScreenState.UNKNOWN}
        frame = self.grab_frame()
        st = self.vision.detect_screen_state(frame)
        for _ in range(max_steps):
            if st == ScreenState.UNKNOWN:
                st, frame = self.wait_for_states(settled_non_unknown, timeout=SCENE_LOAD_TIMEOUT, poll=0.15)
                if st is None:
                    raise RuntimeError("等待游戏画面恢复超时，未能返回大世界。")
            if st == ScreenState.OVERWORLD:
                return
            if st == ScreenState.DUNGEON_RESULTS:
                self._return_from_dungeon_results()
            elif st == ScreenState.DUNGEON_DEFEAT:
                self._handle_dungeon_defeat(retry=False)
            else:
                def back(_: np.ndarray) -> None:
                    if st == ScreenState.TEAM_EXIT_DIALOG:
                        ocr_txt = "".join(t[2] for t in self.vision.ocr_roi(frame, (1040, 680, 1520, 760)))
                        btn_x = 1281 if "开始挑战" in ocr_txt else 1677
                        self.ctrl.click_ref(btn_x, 882, post_delay=0.32, box_w=170, box_h=38)
                    elif st == ScreenState.DUNGEON_PAUSE:
                        self.ctrl.click_ref(708, 979, post_delay=0.80, box_w=38, box_h=38)
                    else:
                        self.ctrl.press_key(self.hk_esc, post_delay=0.45)

                step_timeout = SCENE_LOAD_TIMEOUT if st == ScreenState.DUNGEON_PAUSE else PAGE_TRANSITION_TIMEOUT
                st, frame = self._run_one_way_transition(
                    frame, st, settled_non_unknown - {st}, back, timeout=step_timeout,
                )
                if st is None:
                    raise RuntimeError("退出当前页面后，未能确认已返回上一页。")
                continue
            frame = self.grab_frame()
            st = self.vision.detect_screen_state(frame)
        if st != ScreenState.OVERWORLD:
            raise RuntimeError("已尝试逐级返回，仍未到达大世界。")

    def _ensure_esc_menu_open(
        self,
        *,
        first_post_delay: float = 0.80,
        first_wait: float = 3.0,
        max_attempts: int = 3,
        error: str = "未能打开 Esc 菜单。",
    ) -> np.ndarray:
        """按下 Esc 并确认进入主菜单，若首次按键被吞且仍在可操作大世界则自动补按重试。"""
        self.ctrl.press_key(self.hk_esc, post_delay=first_post_delay)
        st, frame = self.wait_for_states({ScreenState.ESC_MENU}, timeout=first_wait)
        if st == ScreenState.ESC_MENU:
            return frame

        capture = getattr(self, "capture", None)
        for attempt in range(2, max_attempts + 1):
            cur_st = self.vision.detect_screen_state(frame)
            if cur_st == ScreenState.ESC_MENU:
                return frame
            if cur_st == ScreenState.UNKNOWN:
                st, frame = self.wait_for_states(
                    {ScreenState.ESC_MENU, ScreenState.OVERWORLD}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.10,
                )
                if st == ScreenState.ESC_MENU:
                    return frame
                cur_st = st
            if cur_st != ScreenState.OVERWORLD:
                break
            logger.info("按 Esc 打开主菜单尚未确认，补按重试。下次尝试=%d/%d", attempt, max_attempts)
            if capture is not None:
                capture.ensure_foreground()
            self.ctrl.press_key(self.hk_esc, post_delay=0.55)
            st, frame = self.wait_for_states({ScreenState.ESC_MENU}, timeout=3.0, poll=0.08)
            if st == ScreenState.ESC_MENU:
                return frame

        raise RuntimeError(error)

    def _wait_for_control(
        self, frame: np.ndarray, source: ScreenState,
        locate: Callable[[np.ndarray], tuple[int, int] | None], error: str,
    ) -> tuple[int, int]:
        point = locate(frame)
        if point is not None:
            return point

        def ready(_: ScreenState, current: np.ndarray) -> bool:
            nonlocal point
            point = locate(current)
            return point is not None

        state, _ = self.wait_for_states({source}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.15, ready=ready)
        if state != source or point is None:
            raise RuntimeError(error)
        return point

    # -------------------- 图鉴扫描：前台抓图与后台 OCR 并行 --------------------

    def open_dex_grid_from_first_page(self) -> np.ndarray:
        """从主菜单重新打开图鉴，使列表回到首页。"""
        self.capture.ensure_foreground()
        frame = self.grab_frame()
        st = self.vision.detect_screen_state(frame)
        logger.info("图鉴扫描入口。界面=%s", st.value)

        # 从图鉴内部重新进入前，先返回大世界。
        if st != ScreenState.ESC_MENU:
            if st != ScreenState.OVERWORLD:
                self.return_to_overworld()

            st_now: Optional[ScreenState] = None
            for esc_try in range(3):
                # 菜单可能延迟出现。重试 Esc 前先核对当前界面。
                chk_fr = self.grab_frame()
                chk_st = self.vision.detect_screen_state(chk_fr)
                if chk_st == ScreenState.ESC_MENU:
                    st_now, frame = ScreenState.ESC_MENU, chk_fr
                    break
                if chk_st == ScreenState.UNKNOWN:
                    st_wait, chk_fr = self.wait_for_states(
                        {ScreenState.ESC_MENU, ScreenState.OVERWORLD}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.10,
                    )
                    if st_wait == ScreenState.ESC_MENU:
                        st_now, frame = ScreenState.ESC_MENU, chk_fr
                        break
                    chk_st = st_wait
                if chk_st != ScreenState.OVERWORLD:
                    break

                self.capture.ensure_foreground()
                self.ctrl.press_key(self.hk_esc, post_delay=0.48)
                st_now, frame = self.wait_for_states({ScreenState.ESC_MENU}, timeout=3.0, poll=0.06)
                if st_now == ScreenState.ESC_MENU:
                    break
                if esc_try < 2:
                    logger.info("打开主菜单尚未确认。下次尝试=%d/3", esc_try + 2)
                    self.ctrl.sleep(0.35)

            if st_now != ScreenState.ESC_MENU:
                raise RuntimeError("按 Esc 未能打开主菜单，请检查游戏是否处于可操控状态。")

        logger.info("打开星临图志列表。")
        st_now, frame = self._run_one_way_transition(
            frame, ScreenState.ESC_MENU, {ScreenState.DEX_GRID},
            lambda current: self.ctrl.click_ref(
                *self._locate_esc_menu_button(current, "esc_menu_dex_btn", (800, 1180, 2450, 1420), (1790, 1297)),
                jitter=False, post_delay=0.30,
            ),
            timeout=PAGE_TRANSITION_TIMEOUT,
        )
        if st_now != ScreenState.DEX_GRID:
            raise RuntimeError("未能进入「星临图志」列表页。")
        # 等待图鉴卡片入场动画稳定（约0.28s）
        self.ctrl.sleep(0.28)
        return self.grab_frame()

    def _wait_dex_detail_settled(self, base_frame: np.ndarray, max_wait: float = 0.32) -> np.ndarray:
        """根据标题和卡片条的像素差分判断画面是否稳定。"""
        prev = base_frame
        deadline = time.perf_counter() + max_wait
        while time.perf_counter() < deadline:
            self.ctrl.sleep(0.02)
            cur = self.grab_frame()
            if self.vision.detect_screen_state(cur) != ScreenState.DEX_DETAIL:
                continue
            t_diff = float(
                cv2.absdiff(cur[295:372:2, 90:560:2], prev[295:372:2, 90:560:2]).mean()
            )
            s_diff = float(
                cv2.absdiff(cur[1168:1345:3, 490:2090:3], prev[1168:1345:3, 490:2090:3]).mean()
            )
            prev = cur
            if t_diff < 1.6 and s_diff < 2.0:
                return cur
        return prev

    def _wait_dex_title_changed(
        self, last_title_gray: np.ndarray, timeout: float = 1.35
    ) -> tuple[bool, np.ndarray]:
        """等待详情标题切换，并复核稳定后的画面。"""
        deadline = time.perf_counter() + timeout
        frame = self.grab_frame()
        while time.perf_counter() < deadline:
            cur_gray = cv2.cvtColor(frame[292:376, 85:605], cv2.COLOR_BGR2GRAY)
            diff = float(np.abs(cur_gray.astype(np.int16) - last_title_gray.astype(np.int16)).mean())
            if diff > 2.8 and self.vision.detect_screen_state(frame) == ScreenState.DEX_DETAIL:
                frame = self._wait_dex_detail_settled(frame, max_wait=0.45)
                settled_title = cv2.cvtColor(frame[292:376, 85:605], cv2.COLOR_BGR2GRAY)
                if float(np.abs(settled_title.astype(np.int16) - last_title_gray.astype(np.int16)).mean()) > 2.8:
                    return True, frame
            self.ctrl.sleep(0.036)
            frame = self.grab_frame()
        return False, frame

    def _read_valid_dex_title_number(self, title_crop: np.ndarray) -> str:
        number, _ = self.vision.read_dex_crop_title(title_crop)
        known = self.vision.kibos_by_no
        return number if number in known or VisionEngine.is_dex_number_after_catalog(number, known) else ""

    def _switch_dex_detail_card(
        self, previous_title: np.ndarray, previous_gray: np.ndarray, selected_x: int | None,
        target_x: int, *, include_right_edge: bool,
    ) -> tuple[np.ndarray | None, str]:
        previous_no: str | None = None
        click_x: int | None = target_x
        for attempt, timeout in enumerate((1.35, 2.0, 5.0), start=1):
            if click_x is not None:
                self.ctrl.click_ref(click_x, 1275, jitter=False, post_delay=0.10, box_w=46, box_h=56)
            visually_changed, frame = self._wait_dex_title_changed(previous_gray, timeout=timeout)
            click_x = None
            if self.vision.detect_screen_state(frame) != ScreenState.DEX_DETAIL:
                st_rec, rec_fr = self.wait_for_states({ScreenState.DEX_DETAIL}, timeout=2.0, poll=0.08)
                if st_rec != ScreenState.DEX_DETAIL:
                    continue
                frame = rec_fr

            current_x, candidates = self.vision.inspect_dex_detail_bottom_strip(
                frame, include_right_edge=include_right_edge,
            )
            selection_moved = (
                current_x is not None and (selected_x is None or abs(current_x - selected_x) >= 75)
            )
            if visually_changed and selection_moved and abs(current_x - target_x) <= 75:
                return frame, ""

            if not visually_changed:
                frame = self._wait_dex_detail_settled(frame, max_wait=0.45)
                current_x, candidates = self.vision.inspect_dex_detail_bottom_strip(
                    frame, include_right_edge=include_right_edge,
                )
            if previous_no is None:
                previous_no = self._read_valid_dex_title_number(previous_title)
            current_no = self._read_valid_dex_title_number(frame[292:376, 85:605])
            if previous_no and current_no and (
                VisionEngine._fallback_sort_key(current_no) > VisionEngine._fallback_sort_key(previous_no)
            ):
                logger.info("图鉴切换已通过编号复核。原编号=NO.%s 当前编号=NO.%s", previous_no, current_no)
                return frame, current_no

            same_selection = current_x == selected_x or (
                current_x is not None and selected_x is not None and abs(current_x - selected_x) <= 30
            )
            still_old_card = (
                (bool(previous_no) and bool(current_no) and current_no == previous_no)
                or (not visually_changed and (not current_no or not previous_no))
            )
            if same_selection and still_old_card:
                click_x = next((x for x in candidates if abs(x - target_x) <= 65), target_x)
            logger.info(
                "图鉴详情切换尚未确认。尝试=%d/3 原编号=%s 当前编号=%s 原选框=%s 当前选框=%s",
                attempt, previous_no or "未识别", current_no or "未识别", selected_x, current_x,
            )
        return None, ""

    def _click_grid_card_into_detail(
        self, cx: int, cy: int, max_attempts: int = 3
    ) -> Optional[np.ndarray]:
        """点击图鉴卡片，只有原卡片仍可见时才补点。"""

        def still_on_card(frame: np.ndarray) -> bool:
            return self.vision.detect_screen_state(frame) == ScreenState.DEX_GRID and any(
                (x, y) == (cx, cy) for _, _, x, y, _ in self.vision.find_unlocked_dex_grid_slots_fast(frame)
            )

        for attempt in range(1, max_attempts + 1):
            self.ctrl.click_ref(cx, cy, jitter=False, post_delay=0.12)
            st_det, det_fr = self.wait_for_states({ScreenState.DEX_DETAIL}, timeout=0.75, poll=0.05)
            if st_det == ScreenState.DEX_DETAIL:
                return det_fr

            # 转场和最后一次尝试仍保留 2.6 秒的总检测窗口。
            if attempt == max_attempts or not still_on_card(det_fr):
                st_det, det_fr = self.wait_for_states({ScreenState.DEX_DETAIL}, timeout=1.85, poll=0.05)
                if st_det == ScreenState.DEX_DETAIL:
                    return det_fr
                if not still_on_card(det_fr):
                    return None

            if attempt < max_attempts:
                logger.info(
                    "打开图鉴详情尚未确认。卡片坐标=(%d, %d) 下次尝试=%d/%d",
                    cx,
                    cy,
                    attempt + 1,
                    max_attempts,
                )

        return None

    @staticmethod
    def _strip_same_position_edge_score(strip_before: np.ndarray, strip_after: np.ndarray) -> float:
        """
        基于全条 Sobel 边缘图的局部零位移 (±40px) 归一化互相关得分：
          - 过滤掉每 221px 重复出现的米色卡框底色周期性假匹配（不同奇波即使金框与青色角标排布完全一致，立绘与 NO.数字边缘得分也仅 ~0.35-0.50）；
          - 同时对 Unity 触底橡皮筋回弹残余偏移 (±40px) 与半透明背景晃动完全鲁棒（真正滑到底回弹归位时得分高达 ~0.95-0.99）。
        """
        def _edge_mag(bgr: np.ndarray) -> np.ndarray:
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            return cv2.magnitude(gx, gy)

        eb = _edge_mag(strip_before)
        ea = _edge_mag(strip_after)
        tpl = ea[6:-6, 40:-40]
        return float(cv2.matchTemplate(eb, tpl, cv2.TM_CCOEFF_NORMED).max())

    def _capture_dex_crops_foreground(self, submit_crop: SubmitDexCrop) -> list[Future[DexCropResult]]:
        """沿详情页卡片条抓图，把每张裁剪图交给后台识别。"""
        frame = self.open_dex_grid_from_first_page()
        first_slot: Optional[tuple[int, int, int, int, float]] = None

        for _ in range(self.max_dex_pages):
            unlocked_grid = self.vision.find_unlocked_dex_grid_slots_fast(frame)
            if unlocked_grid:
                first_slot = unlocked_grid[0]
                break
            advanced, frame = self._advance_dex_grid(frame)
            if not advanced:
                break
        else:
            raise RuntimeError("达到图鉴网格翻页上限，尚未确认末页。")

        if first_slot is None:
            logger.warning("图鉴列表未识别到已解锁卡片。")
            return []

        _, _, fx, fy, _ = first_slot
        self._emit_status("扫描星临图志", "正在打开第一只奇波的详情。")
        det_entry = self._click_grid_card_into_detail(fx, fy, max_attempts=3)
        if det_entry is None:
            state, det_entry = self.wait_for_states({ScreenState.DEX_DETAIL}, timeout=2.0, poll=0.07)
            if state != ScreenState.DEX_DETAIL:
                raise RuntimeError("未能确认首张奇波的详情页，已停止扫描并保留原图鉴记录。")
            logger.info("首张图鉴详情在追加等待后显示。")

        frame = self._wait_dex_detail_settled(det_entry, max_wait=0.30)
        captured: list[Future[DexCropResult]] = []
        recent_titles: list[tuple[np.ndarray, np.ndarray]] = []

        def _record_current(fr: np.ndarray, verified_no: str = "") -> tuple[np.ndarray, np.ndarray]:
            g_cx, _ = self.vision.inspect_dex_detail_bottom_strip(fr)
            t_crop, r1_crop, sp_crop = self.vision.extract_dex_detail_crops(fr, gold_cx=g_cx)
            t_gray = cv2.cvtColor(t_crop, cv2.COLOR_BGR2GRAY)
            # 过滤未获取黑影页（左上角无 NO.xxx 文字标题，Sobel 横向梯度极低 < 3.5）
            sobel_gx = float(np.abs(cv2.Sobel(t_gray, cv2.CV_32F, 1, 0, ksize=3)).mean())
            if sobel_gx < 3.5 and not verified_no:
                return t_gray, t_crop
            # 首帧的过场纹理也可能通过边缘检测。切到下一只之前先确认编号已经出现。
            if not captured:
                verified_no = self._read_valid_dex_title_number(t_crop)
                if not verified_no:
                    return t_gray, t_crop
            thumb = cv2.resize(t_gray, (130, 24), interpolation=cv2.INTER_AREA).astype(np.int16)
            for old_thumb, old_title in recent_titles:
                if float(np.abs(thumb - old_thumb).mean()) >= 2.2:
                    continue
                verified_no = verified_no or self._read_valid_dex_title_number(t_crop)
                old_no = self._read_valid_dex_title_number(old_title)
                if not verified_no or not old_no or verified_no == old_no:
                    return t_gray, t_crop
            captured.append(submit_crop(t_crop, r1_crop, sp_crop))
            recent_titles.append((thumb, t_crop))
            if len(recent_titles) > 10:
                recent_titles.pop(0)
            self._emit_status("扫描星临图志", f"已查看 {len(captured)} 个奇波条目。")
            return t_gray, t_crop

        for _ in range(4):
            if self.vision.detect_screen_state(frame) == ScreenState.DEX_DETAIL:
                last_title_gray, last_title_crop = _record_current(frame)
                if captured:
                    break
            self.ctrl.sleep(0.12)
            frame = self._wait_dex_detail_settled(self.grab_frame(), max_wait=0.35)
        else:
            raise RuntimeError("首张奇波详情尚未稳定或标题未显示，已保留原图鉴记录。")
        at_right_end = False
        checked_crops = 0
        previous_appended_no: str | None = None

        for _ in range(max(300, len(self.vision.kibos_by_no) + 150)):
            self.ctrl.check_stop()
            while checked_crops < len(captured) and captured[checked_crops].done():
                job = captured[checked_crops]
                checked_crops += 1
                result = job.result()[0]
                if (
                    isinstance(result, str) and previous_appended_no is not None
                    and VisionEngine._fallback_sort_key(previous_appended_no) < VisionEngine._fallback_sort_key(result)
                ):
                    for later_job in captured[checked_crops:]:
                        later_job.cancel()
                    logger.info("已确认图鉴新增编号位于末尾。编号=NO.%s、NO.%s", previous_appended_no, result)
                    return captured[:checked_crops]
                previous_appended_no = result if isinstance(result, str) else None
            if self.vision.detect_screen_state(frame) != ScreenState.DEX_DETAIL:
                state, frame = self.wait_for_states(
                    {ScreenState.DEX_DETAIL}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.10,
                )
                if state != ScreenState.DEX_DETAIL:
                    raise RuntimeError(f"图鉴详情页持续不可用，已抓拍 {len(captured)} 张，已保留原图鉴记录。")

            gold_cx, unlocked_xs = self.vision.inspect_dex_detail_bottom_strip(
                frame, include_right_edge=at_right_end
            )
            base_min_x = (gold_cx + 105) if (gold_cx is not None) else 0
            next_xs = [cx for cx in unlocked_xs if cx > base_min_x]

            if next_xs:
                frame, verified_no = self._switch_dex_detail_card(
                    last_title_crop, last_title_gray, gold_cx, next_xs[0], include_right_edge=at_right_end,
                )
                if frame is not None:
                    last_title_gray, last_title_crop = _record_current(frame, verified_no)
                    continue

                for job in captured:
                    job.cancel()
                raise RuntimeError(f"详情页底部卡片多次点击后仍未切换，已抓拍 {len(captured)} 张，已保留原图鉴记录。")

            if at_right_end:
                logger.info("图鉴卡片条到达末尾。采集条目=%d", len(captured))
                return captured

            # 将已扫描的选中卡保留在视口左侧，作为下一批卡片的定位参照。
            # 选中卡位于左侧或不可见时，按固定距离移动卡片条。
            if gold_cx is not None and gold_cx >= 820:
                desired_dx = min(1300, max(420, gold_cx - 610))
            else:
                desired_dx = 1050
            for drag_start_x in (1940, 1830):
                strip_before = frame[1178:1308, 480:2110].copy()
                drag_end_x = max(620, drag_start_x - desired_dx)
                self.ctrl.drag_carousel_no_fling_ref(drag_start_x, 1275, drag_end_x, 1275, post_delay=0.06)
                frame = self._wait_dex_detail_settled(self.grab_frame(), max_wait=0.45)
                strip_after = frame[1178:1308, 480:2110]
                if self._strip_same_position_edge_score(strip_before, strip_after) < 0.86:
                    break
            else:
                # 两次拖动均回到原位，再检查右边缘尚未抓拍的卡片。
                at_right_end = True

        raise RuntimeError(f"达到图鉴卡片条扫描上限，已抓拍 {len(captured)} 张，尚未确认末尾。")

    def _advance_dex_grid(self, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        return self._turn_visible_grid(
            frame, ScreenState.DEX_GRID, lambda view: view[200:1280:4, 200:2360:4],
            lambda: self.ctrl.click_ref(2472, 718, jitter=False, post_delay=0.35, box_w=28, box_h=36),
            lambda _: True, error="图鉴网格翻页后画面未稳定，已保留原图鉴记录。",
        )

    def _turn_visible_grid(
        self, frame: np.ndarray, screen: ScreenState, grid: Callable[[np.ndarray], np.ndarray],
        click: Callable[[], None], can_retry: Callable[[np.ndarray], bool], *,
        error: str, ready: Callable[[np.ndarray], bool] | None = None,
    ) -> tuple[bool, np.ndarray]:
        original = grid(frame)
        click()
        started = time.perf_counter()
        deadline = started + PAGE_TRANSITION_TIMEOUT
        retry_at = started + 2.6
        retried = False
        previous = None
        while True:
            frame = self.grab_frame()
            on_grid = self.vision.detect_screen_state(frame) == screen and (ready is None or ready(frame))
            current = grid(frame) if on_grid else None
            stable = current is not None and previous is not None and cv2.absdiff(current, previous).mean() < 1.0
            changed = stable and cv2.absdiff(current, original).mean() >= 2.0
            if changed:
                return True, frame
            now = time.perf_counter()
            if now >= deadline:
                if stable:
                    return False, frame
                raise RuntimeError(error)
            if stable and not retried and now >= retry_at and can_retry(frame):
                click()
                retried = True
                previous = None
                continue
            previous = current
            self.ctrl.sleep(0.12)

    def scan_full_dex_catalog(
        self, skip_known_completed: bool = True, restore_window_before_ocr: bool = False
    ) -> dict[str, int]:
        """边抓图边识别，整轮校验通过后保存图鉴记录。"""
        self.ctrl.arm_hotkeys()
        self._emit_status("扫描星临图志", "正在打开图鉴。")
        logger.info("开始扫描星临图志。")
        t_start = time.perf_counter()

        def parse_crop(
            title_crop: np.ndarray, records_crop: np.ndarray, sprite_crop: Optional[np.ndarray]
        ) -> DexCropResult:
            self.ctrl.check_stop()
            return self.vision.parse_captured_dex_crops(title_crop, records_crop), sprite_crop

        ocr_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dex-ocr")

        def submit_crop(
            title_crop: np.ndarray, records_crop: np.ndarray, sprite_crop: Optional[np.ndarray]
        ) -> Future[DexCropResult]:
            return ocr_worker.submit(parse_crop, title_crop, records_crop, sprite_crop)

        try:
            captured = self._capture_dex_crops_foreground(submit_crop)
            t_sweep = time.perf_counter() - t_start
            # 截图完成后退出图鉴，识别任务继续处理已提交的截图。
            self.return_to_overworld()
            if restore_window_before_ocr:
                self.capture.restore_console_window()

            total_crops = len(captured)
            processed = sum(job.done() for job in captured)
            logger.info("图鉴采集结束。采集耗时=%.1f 秒 识别进度=%d/%d", t_sweep, processed, total_crops)
            self._emit_status("核对图鉴记录", f"正在核对本次查看的 {total_crops} 个条目。")

            owned_seen_nos: set[str] = set()
            appended_nos: set[str] = set()
            sprite_crops: dict[str, np.ndarray] = {}
            completed_count = 0
            pending_count = 0
            staged_store = deepcopy(self.dex_store)

            for idx, job in enumerate(captured, start=1):
                self.ctrl.check_stop()
                prog, sprite_crop = job.result()
                if isinstance(prog, str):
                    if VisionEngine.is_dex_number_after_catalog(prog, self.vision.kibos_by_no) and prog not in appended_nos:
                        appended_nos.add(prog)
                        logger.info("跳过未收录的末尾条目。序号=%d 编号=NO.%s", idx, prog)
                    else:
                        logger.warning("未收录的图鉴编号无法确认。序号=%d 编号=NO.%s", idx, prog)
                    continue
                if prog is None or not prog.no:
                    logger.warning("图鉴截图缺少有效编号。序号=%d", idx)
                    continue

                no_key = prog.no.upper()
                meta = self.vision.kibos_by_no.get(no_key)
                if meta is None:
                    logger.warning("图鉴编号不在本地词表中。序号=%d 编号=NO.%s", idx, no_key)
                    continue
                if appended_nos:
                    raise RuntimeError("图鉴中未收录的编号之后又出现已收录条目，已保留上次的图鉴记录。")
                if no_key in owned_seen_nos:
                    logger.warning("图鉴编号重复。序号=%d 编号=NO.%s", idx, no_key)
                    continue
                owned_seen_nos.add(no_key)
                if sprite_crop is not None:
                    sprite_crops[no_key] = sprite_crop

                k_name = meta.name
                done_flag = prog.is_completed or (prog.current_casts >= self.target_casts and not self.auto_higher_tier)

                staged_store.upsert_record(
                    no=no_key,
                    name=k_name,
                    owned=True,
                    is_completed=prog.is_completed,
                    current_casts=prog.current_casts,
                    displayed_target=prog.displayed_target,
                    reward_progress=prog.reward_progress,
                )
                if done_flag:
                    completed_count += 1
                    logger.info("图鉴技能记录。编号=NO.%s 名称=%s 已释放=%d 状态=已达标", no_key, k_name, prog.current_casts)
                else:
                    pending_count += 1
                    logger.info(
                        "图鉴技能记录。编号=NO.%s 名称=%s 已释放=%d 目标=%d 状态=待达标",
                        no_key, k_name, prog.current_casts, self.target_casts,
                    )

                if idx % 4 == 0 or idx == total_crops:
                    self._emit_status(
                        "核对图鉴记录", f"已核对 {idx} / {total_crops} 个条目。",
                    )

            validated = len(owned_seen_nos) + len(appended_nos)
            if validated != total_crops:
                raise RuntimeError(f"图鉴截图仅成功识别 {validated} / {total_crops} 张，已保留上次的图鉴记录。")

            # 对未出现在本次点亮截图中的奇波标记为未获取 (owned=False)
            effective_incremental = skip_known_completed and staged_store.dex_scan_completed
            unowned_count = 0
            for km in self.vision.all_kibos:
                if km.no in owned_seen_nos:
                    continue
                prev_rec = staged_store.records.get(km.no)
                if effective_incremental and prev_rec and prev_rec.get("owned"):
                    # 增量模式下保留既有已获取记录并计入统计
                    if staged_store.is_record_completed(
                        prev_rec, self.target_casts, auto_higher_tier=self.auto_higher_tier
                    ):
                        completed_count += 1
                    else:
                        pending_count += 1
                else:
                    unowned_count += 1
                    staged_store.upsert_record(
                        no=km.no,
                        name=km.name,
                        owned=False,
                        is_completed=False,
                        current_casts=0,
                        displayed_target=self.target_casts,
                        missing_in_box=False,
                    )

            owned_total = completed_count + pending_count
            staged_store.dex_scan_completed = True
            staged_store.last_scan_at = time.strftime("%Y-%m-%d %H:%M:%S")
            for no, sprite_crop in sprite_crops.items():
                self.ctrl.check_stop()
                self.vision.cache_auto_pixel_template_from_patch(sprite_crop, no)
            self.ctrl.check_stop()
            staged_store.save()
            self.dex_store = staged_store

            logger.info(
                "图鉴扫描完成。耗时=%.1f 秒 已获取=%d 已达标=%d 待达标=%d 未获取=%d 末尾未收录=%d",
                time.perf_counter() - t_start,
                owned_total,
                completed_count,
                pending_count,
                unowned_count,
                len(appended_nos),
            )
            return {
                "scanned": len(self.vision.all_kibos),
                "owned": owned_total,
                "unowned": unowned_count,
                "completed": completed_count,
                "pending": pending_count,
                "unregistered_tail": len(appended_nos),
            }
        finally:
            ocr_worker.shutdown(wait=True, cancel_futures=True)

    def _open_team_overview(self) -> np.ndarray:
        self.return_to_overworld()
        logger.info("打开编队。按键=%s", self.hk_team.upper())
        self.ctrl.press_key(self.hk_team, post_delay=0.25)
        frame = self.grab_frame()
        if self.vision.is_team_blocked_by_flight(frame) or (
            self.vision.detect_screen_state(frame) == ScreenState.OVERWORLD and self.vision.is_flying_mount_hud(frame)
        ):
            self._emit_status("退出骑乘", "飞行中无法改变编队，正在下坐骑…")
            logger.info("飞行状态下无法打开编队，尝试退出骑乘。按键=%s", self.hk_dismount.upper())
            self.ctrl.press_key(self.hk_dismount, hold=0.08, post_delay=0.28)
            started_dismount = time.perf_counter()
            deadline = started_dismount + 6.5
            dismount_retried = False
            for attempt in range(2):
                while True:
                    frame = self.grab_frame()
                    if (
                        self.vision.detect_screen_state(frame) == ScreenState.OVERWORLD
                        and not self.vision.is_flying_mount_hud(frame)
                        and not self.vision.is_team_blocked_by_flight(frame)
                    ):
                        break
                    now = time.perf_counter()
                    if now >= deadline:
                        raise RuntimeError("已尝试退出骑乘，但尚未确认可以打开编队。")
                    if not dismount_retried and now >= started_dismount + 2.2:
                        logger.info("退出骑乘按键尚未生效，补按重试。按键=%s", self.hk_dismount.upper())
                        self.ctrl.press_key(self.hk_dismount, hold=0.08, post_delay=0.28)
                        dismount_retried = True
                        continue
                    self.ctrl.sleep(0.12)
                self.ctrl.press_key(self.hk_team, post_delay=0.40)
                if attempt == 1 or not self.vision.is_team_blocked_by_flight(self.grab_frame()):
                    break
        st, frame = self.wait_for_states({ScreenState.TEAM_OVERVIEW}, timeout=4.0)
        if st != ScreenState.TEAM_OVERVIEW and self.vision.detect_screen_state(frame) == ScreenState.OVERWORLD:
            if not self.vision.is_flying_mount_hud(frame):
                logger.info("打开编队按键未响应，补按一次。按键=%s", self.hk_team.upper())
                self.ctrl.press_key(self.hk_team, post_delay=0.35)
                st, frame = self.wait_for_states({ScreenState.TEAM_OVERVIEW}, timeout=4.5)
        if st != ScreenState.TEAM_OVERVIEW:
            if self.vision.detect_screen_state(frame) != ScreenState.ESC_MENU:
                frame = self._ensure_esc_menu_open(
                    first_post_delay=0.8,
                    first_wait=3.0,
                    error="未能打开 Esc 菜单中的编队入口。",
                )
            st, frame = self._run_one_way_transition(
                frame, ScreenState.ESC_MENU, {ScreenState.TEAM_OVERVIEW},
                lambda _: self.ctrl.click_ref(1795, 60, jitter=False, post_delay=1.1),
                timeout=PAGE_TRANSITION_TIMEOUT,
            )
            if st != ScreenState.TEAM_OVERVIEW:
                raise RuntimeError("未能打开编队界面。")

        return frame

    def _switch_to_preset_team(self, frame: np.ndarray) -> np.ndarray:
        target_num = int(self.cfg.get("team_preset_number", 10))
        target_name = self.cfg.get("team_preset_name") or TEAM_PRESET_NAMES[target_num]

        def team_number(frame: np.ndarray) -> int | None:
            header = "".join(self.vision.get_current_team_header(frame).split())
            for number, name in TEAM_PRESET_NAMES.items():
                if name in header:
                    return number
            if target_name and "".join(target_name.split()) in header:
                return target_num
            numbers = {int(value) for value in re.findall(r"(?<!\d)\d{1,2}(?!\d)", header)} & TEAM_PRESET_NAMES.keys()
            return numbers.pop() if len(numbers) == 1 else None

        initial = team_number(frame)
        if initial is None:
            hdr_deadline = time.perf_counter() + 1.8
            while initial is None and time.perf_counter() < hdr_deadline:
                self.ctrl.sleep(0.12)
                cand = self.grab_frame()
                if self.vision.detect_screen_state(cand) == ScreenState.TEAM_OVERVIEW:
                    frame = cand
                    initial = team_number(frame)
        if initial == target_num:
            return frame

        def locate_list(current: np.ndarray) -> tuple[int, int] | None:
            score, point = self.vision.match_ui_template(current, "team_list_icon", TEAM_LIST_BUTTON_ROI)
            return point if score > 0.80 else None

        button = self._wait_for_control(
            frame, ScreenState.TEAM_OVERVIEW, locate_list, "未找到右上角的预设编队列表按钮。",
        )
        state, frame = self._run_one_way_transition(
            frame, ScreenState.TEAM_OVERVIEW, {ScreenState.TEAM_PRESET_LIST},
            lambda _: self.ctrl.click_ref(*button, jitter=False, post_delay=0.35),
            timeout=PAGE_TRANSITION_TIMEOUT,
        )
        if state != ScreenState.TEAM_PRESET_LIST:
            raise RuntimeError("未能打开编队总览的预设列表。")

        row, frame = self._find_preset_row(frame, ScreenState.TEAM_PRESET_LIST, target_num)
        self.ctrl.click_ref(570, row, jitter=False, post_delay=0.42)

        deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
        recheck_at = time.perf_counter() + 2.6
        attempts = 1
        previous = None
        while True:
            frame = self.grab_frame()
            state = self.vision.detect_screen_state(frame)
            observed = team_number(frame) if state in {ScreenState.TEAM_OVERVIEW, ScreenState.TEAM_PRESET_LIST} else None
            if state == ScreenState.TEAM_OVERVIEW and observed == target_num:
                return frame
            now = time.perf_counter()
            status = (state, observed)
            if status == previous and observed is not None:
                if state == ScreenState.TEAM_OVERVIEW and (observed != initial or now >= recheck_at):
                    break
                if state == ScreenState.TEAM_PRESET_LIST and observed == target_num:
                    state, frame = self._run_one_way_transition(
                        frame, ScreenState.TEAM_PRESET_LIST, {ScreenState.TEAM_OVERVIEW},
                        lambda _: self.ctrl.click_ref(*button, jitter=False, post_delay=0.32),
                        timeout=PAGE_TRANSITION_TIMEOUT,
                        target_ready=lambda _, current: team_number(current) == target_num,
                    )
                    if state == ScreenState.TEAM_OVERVIEW:
                        return frame
                    break
                if (state == ScreenState.TEAM_PRESET_LIST and observed != target_num
                        and (initial is None or observed == initial) and now >= recheck_at and attempts < 3):
                    current_row = self.vision.read_team_preset_rows(frame).get(target_num)
                    if current_row is not None and now < deadline:
                        row = current_row
                        self.ctrl.click_ref(570, current_row, jitter=False, post_delay=0.42)
                        attempts += 1
                        recheck_at = now + 2.6
                        previous = None
                        continue
            if now >= deadline:
                break
            previous = status
            self.ctrl.sleep(0.14)
        if state == ScreenState.TEAM_OVERVIEW and (current := team_number(frame)) is not None:
            logger.info("通过编队箭头校正预设队伍。当前=%d 目标=%d", current, target_num)
            for _ in range(abs(target_num - current)):
                step = 1 if target_num > current else -1
                expected = current + step
                frame = self._step_preset_team(current, expected, team_number)
                if frame is None:
                    break
                current = expected
                if current == target_num:
                    return frame
        raise RuntimeError(f"点击后未能跳转到 {target_name}。请检查该队伍是否正在使用。")

    def _step_preset_team(
        self, current: int, expected: int, read_number: Callable[[np.ndarray], int | None],
    ) -> np.ndarray | None:
        arrow = 2405 if expected > current else 155
        self.ctrl.click_ref(arrow, 725, jitter=False, post_delay=0.38)
        started = time.perf_counter()
        deadline = started + PAGE_TRANSITION_TIMEOUT
        retry_at = started + 2.6
        attempts = 1
        previous = None
        while True:
            frame = self.grab_frame()
            observed = read_number(frame) if self.vision.detect_screen_state(frame) == ScreenState.TEAM_OVERVIEW else None
            if observed == expected:
                return frame
            now = time.perf_counter()
            if now >= deadline or (observed == previous and observed not in (None, current)):
                return None
            if observed == previous == current and now >= retry_at and attempts < 3:
                self.ctrl.click_ref(arrow, 725, jitter=False, post_delay=0.38)
                attempts += 1
                retry_at = now + 2.6
                previous = None
                continue
            previous = observed
            self.ctrl.sleep(0.12)

    def _find_preset_row(self, frame: np.ndarray, screen: ScreenState, target_num: int) -> tuple[int, np.ndarray]:
        rows: dict[int, int] = {}

        def rows_visible(_: ScreenState, current: np.ndarray) -> bool:
            nonlocal rows
            rows = self.vision.read_team_preset_rows(current)
            return bool(rows)

        for _ in range(10):
            self.ctrl.check_stop()
            if not rows_visible(screen, frame):
                state, frame = self.wait_for_states(
                    {screen}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.15, ready=rows_visible,
                )
                if state != screen:
                    raise RuntimeError("未等到预设编队列表完整显示。")
            if target_num in rows:
                return rows[target_num], frame
            start, end = (385, 925) if target_num < min(rows) else (925, 385)
            self.ctrl.drag_ref(570, start, 570, end, post_delay=0.36)
            # 等待 Unity ScrollRect 惯性彻底刹停再抓帧定位行坐标，避免点击时列表仍在滑动导致误点邻行或仅刹停未选中
            self.ctrl.sleep(0.35)
            frame = self.grab_frame()
            if self.vision.detect_screen_state(frame) != screen:
                state, frame = self.wait_for_states({screen}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.15)
                if state != screen:
                    raise RuntimeError("查找目标小队时预设列表已关闭。")
        raise RuntimeError(f"预设编队列表中未找到第 {target_num} 小队。")

    def _open_team_kibo_slot(self, slot_idx: int) -> np.ndarray:
        targets = {ScreenState.TEAM_SLOT_VIEW, ScreenState.KIBO_BOX_GRID}
        error = f"点击编队第 {slot_idx + 1} 号奇波槽位未能进入奇波更换页。"
        frame = self.grab_frame()

        def click_empty(current: np.ndarray) -> None:
            point = self._wait_for_control(
                current, ScreenState.TEAM_OVERVIEW,
                lambda view: self.vision.find_team_empty_kibo(view, slot_idx), error,
            )
            self.ctrl.click_ref(*point, post_delay=0.70, jitter=False, box_w=52, box_h=52)

        state, frame = self._run_one_way_transition(
            frame, ScreenState.TEAM_OVERVIEW, targets, click_empty, timeout=PAGE_TRANSITION_TIMEOUT,
        )
        if state not in targets:
            raise RuntimeError(error)
        return frame

    def _confirm_kibo_box_number(
        self, frame: np.ndarray, *, quick: bool = False, allowed: set[int] | None = None
    ) -> tuple[int, np.ndarray]:
        screen = ScreenState.TEAM_QUICK if quick else ScreenState.KIBO_BOX_GRID
        layout = {"quick": True} if quick else {}
        previous = None
        observed = None
        deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
        observed = self.vision.read_kibo_box_number(frame, **layout)
        while True:
            if observed is not None and previous == observed and (allowed is None or observed in allowed):
                return observed, frame
            if time.perf_counter() >= deadline:
                break
            previous = observed
            self.ctrl.sleep(0.12)
            frame = self.grab_frame()
            observed = (
                self.vision.read_kibo_box_number(frame, **layout)
                if self.vision.detect_screen_state(frame) == screen else None
            )
        goal = f"（预期 {', '.join(map(str, sorted(allowed)))}）" if allowed else ""
        actual = str(observed) if observed is not None else "无有效编号"
        raise RuntimeError(f"未能连续确认奇波小屋编号{goal}，最后读到 {actual}，已停止翻页。")

    def _turn_kibo_box_page(
        self, frame: np.ndarray, number: int, step: int, *, quick: bool = False, verified: bool = False,
    ) -> Optional[np.ndarray]:
        expected = number + step
        x = (185 if step < 0 else 2374) if quick else (100 if step < 0 else 2460)
        screen = ScreenState.TEAM_QUICK if quick else ScreenState.KIBO_BOX_GRID
        layout = {"quick": True} if quick else {}
        state, frame = self.wait_for_states({screen}, timeout=PAGE_TRANSITION_TIMEOUT)
        if state != screen:
            raise RuntimeError("翻页前已退出奇波小屋。")
        # 连扫时上一页结束已确认过编号，新帧一致就直接翻；读数变化仍需复核。
        if verified and self.vision.read_kibo_box_number(frame, **layout) == number:
            observed = number
        else:
            observed, frame = self._confirm_kibo_box_number(frame, quick=quick, allowed={number, expected})
        if observed == expected:
            return frame
        if step < 0 and not self.vision.has_previous_kibo_box(frame, **layout):
            return None
        had_next = step > 0 and self.vision.has_next_kibo_box(frame, **layout)
        click_delay = 0.10 if quick else 0.35
        self.ctrl.click_ref(x, 892, jitter=False, post_delay=0.04 if verified else click_delay)
        start = time.perf_counter()
        deadline = start + PAGE_TRANSITION_TIMEOUT
        retry_at = start + 2.6
        attempts = 1
        previous = None
        while True:
            frame = self.grab_frame()
            observed = (
                self.vision.read_kibo_box_number(frame, **layout)
                if self.vision.detect_screen_state(frame) == screen else None
            )
            if observed == expected and previous == expected:
                return frame
            now = time.perf_counter()
            if now >= deadline:
                break
            if now >= retry_at and observed == previous == number:
                has_next = step > 0 and self.vision.has_next_kibo_box(frame, **layout)
                if step > 0 and not had_next and not has_next:
                    return None
                had_next = had_next or has_next
                if attempts < 3 and (step < 0 or has_next):
                    self.ctrl.click_ref(x, 892, jitter=False, post_delay=click_delay)
                    attempts += 1
                    retry_at = now + 2.6
                    previous = None
                    continue
            previous = observed
            self.ctrl.sleep(0.04 if verified else 0.08)
        if step > 0 and observed == number and not had_next and not self.vision.has_next_kibo_box(frame, **layout):
            return None
        raise RuntimeError(f"无法确认从奇波小屋 {number} 翻到 {expected}（最后读到 {observed}），已停止翻页。")

    def _open_kibo_box_page(self, slot_idx: int, target_page: int) -> np.ndarray:
        frame = self._open_team_kibo_slot(slot_idx)
        st = self.vision.detect_screen_state(frame)

        if st == ScreenState.TEAM_SLOT_VIEW:
            def locate_expand(current: np.ndarray) -> tuple[int, int] | None:
                score, arrow = self.vision.match_ui_template(
                    current, "kibo_box_expand_btn", (2110, 1250, 2235, 1360),
                )
                return arrow if score >= 0.78 else None

            def click_expand(current: np.ndarray) -> None:
                arrow = self._wait_for_control(
                    current, ScreenState.TEAM_SLOT_VIEW, locate_expand, "未找到右下角展开小屋的箭头。",
                )
                self.ctrl.click_ref(*arrow, jitter=False, post_delay=0.40)

            st, frame = self._run_one_way_transition(
                frame, ScreenState.TEAM_SLOT_VIEW, {ScreenState.KIBO_BOX_GRID}, click_expand,
                timeout=PAGE_TRANSITION_TIMEOUT,
            )
            if st != ScreenState.KIBO_BOX_GRID:
                raise RuntimeError("点击右下角箭头后，小屋没有展开。")

        box_number, frame = self._confirm_kibo_box_number(frame)
        while box_number != target_page:
            step = 1 if box_number < target_page else -1
            if step < 0 and target_page == 1 and not self.vision.has_previous_kibo_box(frame, quick=False):
                return frame
            next_frame = self._turn_kibo_box_page(frame, box_number, step=step)
            if next_frame is None:
                raise RuntimeError(f"未能打开奇波小屋 {target_page} 号。")
            frame = next_frame
            box_number += step
        return frame

    def _wait_for_kibo_box_grid(
        self, frame: np.ndarray, box_number: int, *, quick: bool = True, dismiss_panel: bool = False,
    ) -> np.ndarray:
        started = time.perf_counter()
        deadline = started + PAGE_TRANSITION_TIMEOUT
        next_dismiss = started + 0.6
        dismiss_points = iter(QUICK_TEAM_PANEL_DISMISS_POINTS[1:])
        dismiss_point = next(dismiss_points, None) if dismiss_panel else None
        previous = None
        while True:
            self.ctrl.check_stop()
            edges = self.vision.read_kibo_box_grid_edges(frame)
            if edges is not None and previous is not None:
                changed = (np.abs(edges - previous) > 20).mean(axis=(1, 2))
                if changed.max() <= 0.09 and self.vision.read_kibo_box_number(frame, quick=quick) == box_number:
                    return frame
            now = time.perf_counter()
            if now >= deadline:
                if not dismiss_panel and self.vision.read_kibo_box_number(frame, quick=quick) == box_number:
                    self.ctrl.sleep(0.15)
                    settled = self.grab_frame()
                    diff = np.abs(settled[700:1160, 350:2230].astype(np.int16) - frame[700:1160, 350:2230].astype(np.int16))
                    if (diff > 18).mean() <= 0.03 and self.vision.read_kibo_box_number(settled, quick=quick) == box_number:
                        logger.info("第 %d 页小屋存在低对比度空槽，已确认画面稳定并继续。", box_number)
                        return settled
                if dismiss_panel:
                    raise RuntimeError(f"装备后第 {box_number} 页小屋仍未完整显示，已停止且未确认编队。")
                raise RuntimeError(f"第 {box_number} 页小屋未能完整显示，已停止扫描，保留上次记录。")
            if dismiss_point is not None and now >= next_dismiss:
                if self.vision.detect_screen_state(frame) == ScreenState.TEAM_QUICK:
                    logger.info("装备后的小屋仍未完整显示，补点留白关闭信息面板。小屋=%d", box_number)
                    self.ctrl.click_ref(*dismiss_point, jitter=False, post_delay=0.25)
                    dismiss_point = next(dismiss_points, None)
                    next_dismiss = now + 0.9
                    previous = None
                    frame = self.grab_frame()
                    continue
            previous = edges
            self.ctrl.sleep(0.08)
            frame = self.grab_frame()

    def _find_warehouse_scan_entrance(self, frame: np.ndarray) -> int | None:
        for slot in range(3):
            if self.vision.find_team_empty_kibo(frame, slot) is not None:
                return slot
        return None

    def _enable_kibo_box_names(self, frame: np.ndarray, page: int, *, quick: bool) -> np.ndarray:
        """接收已稳定的小屋画面，连续读到关闭状态后才操作开关。"""
        if self.vision.read_kibo_box_names_toggle(frame, quick=quick) is True:
            return frame
        screen = ScreenState.TEAM_QUICK if quick else ScreenState.KIBO_BOX_GRID
        point = (723, 1350) if quick else (1009, 1302)
        layout = {"quick": True} if quick else {}
        retry_at = time.perf_counter()
        deadline = retry_at + PAGE_TRANSITION_TIMEOUT
        previous_off = False
        attempts = 0
        while True:
            mode = None
            if (self.vision.detect_screen_state(frame) == screen
                    and self.vision.read_kibo_box_number(frame, **layout) == page):
                mode = self.vision.read_kibo_box_names_toggle(frame, quick=quick)
            if mode is True:
                return self._wait_for_kibo_box_grid(frame, page, quick=quick)
            now = time.perf_counter()
            if now >= deadline:
                raise RuntimeError(f"未能确认第 {page} 页奇波小屋已显示名字，请检查「显示名字」开关。")
            if mode is False and previous_off and now >= retry_at and attempts < 3:
                self.ctrl.click_ref(*point, jitter=False, post_delay=0.35)
                attempts += 1
                retry_at = now + 2.6
                previous_off = False
            else:
                previous_off = mode is False
                self.ctrl.sleep(0.15)
            frame = self.grab_frame()

    def _quick_team_exit_ready(self, state: ScreenState, current: np.ndarray) -> bool:
        if state == ScreenState.OVERWORLD:
            return True
        score, _ = self.vision.match_ui_template(current, "team_quick_btn", TEAM_QUICK_BUTTON_ROI)
        return score > 0.78

    def _leave_quick_team(self, frame: np.ndarray, *, confirm: bool) -> tuple[ScreenState, np.ndarray]:
        point = (2278, 1330) if confirm else (2491, 60)
        state, frame = self._run_one_way_transition(
            frame, ScreenState.TEAM_QUICK, {ScreenState.TEAM_OVERVIEW, ScreenState.OVERWORLD},
            lambda _: self.ctrl.click_ref(*point, jitter=False, post_delay=0.54 if confirm else 0.46),
            timeout=PAGE_TRANSITION_TIMEOUT, target_ready=self._quick_team_exit_ready,
        )
        if state is None:
            raise RuntimeError("退出快捷编队后，未等到编队总览的按钮完整显示。")
        return state, frame

    def _leave_warehouse_quick_team(self, frame: np.ndarray, *, confirm: bool) -> np.ndarray:
        def wait_for_overview(current: np.ndarray) -> np.ndarray:
            if self._quick_team_exit_ready(ScreenState.TEAM_OVERVIEW, current):
                return current
            state, current = self.wait_for_states(
                {ScreenState.TEAM_OVERVIEW}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.15,
                ready=self._quick_team_exit_ready,
            )
            if state is None:
                raise RuntimeError("未等到目标小队的编队总览完整显示。")
            return current

        state, frame = self._leave_quick_team(frame, confirm=confirm)
        reopened = state == ScreenState.OVERWORLD
        if reopened:
            frame = wait_for_overview(self._open_team_overview())
        if confirm or reopened:
            frame = wait_for_overview(self._switch_to_preset_team(frame))
        return frame

    @staticmethod
    def _warehouse_card_sprite(frame: np.ndarray, point: tuple[int, int], padding: int = 0) -> np.ndarray:
        x, y = point
        crop = frame[y - 34 - padding:y + 25 + padding, x - 42 - padding:x + 43 + padding]
        return cv2.Canny(crop, 55, 145)

    def _prepare_warehouse_scan_kibo(self, frame: np.ndarray) -> tuple[np.ndarray, WarehouseScanKibo | None]:
        occupied = self.vision.read_quick_team_occupied_slots(frame)
        multi_card_slots: list[tuple[int, int, set[tuple[int, int]]]] = []

        def _try_detach(
            cur_frame: np.ndarray, slot: int, box: int, cards: set[tuple[int, int]],
        ) -> tuple[np.ndarray, WarehouseScanKibo | None]:
            expected = occupied - {slot}
            for point in sorted(cards, key=lambda xy: (xy[1], xy[0])):
                # 同页有多只已装备奇波时，点到其他槽位暗卡可能先互换位置，最多点击同一暗卡 2 次确认卸下。
                for click_round in range(2 if len(cards) > 1 else 1):
                    self.ctrl.click_ref(*point, jitter=False, post_delay=0.45)
                    started = time.perf_counter()
                    deadline = started + (3.2 if len(cards) > 1 and click_round == 0 else PAGE_TRANSITION_TIMEOUT)
                    retried = False
                    previous = None
                    while True:
                        cur_frame = self._quick_team_frame()
                        after = self.vision.read_quick_team_occupied_slots(cur_frame)
                        dark = self.vision.read_quick_team_equipped_cards(cur_frame)
                        status = (after, dark)
                        if previous == status and after == expected and point not in dark:
                            if self.vision.read_kibo_box_number(cur_frame, quick=True) != box:
                                return cur_frame, None
                            sprite = self._warehouse_card_sprite(cur_frame, point)
                            if np.count_nonzero(sprite) < 40:
                                return cur_frame, None
                            return cur_frame, WarehouseScanKibo(slot, box, point, occupied, sprite)
                        now = time.perf_counter()
                        if now >= deadline:
                            break
                        if (len(cards) == 1 and not retried and now >= started + 2.6 and previous == status
                                and after == occupied and dark == {point}
                                and self.vision.read_kibo_box_number(cur_frame, quick=True) == box):
                            self.ctrl.click_ref(*point, jitter=False, post_delay=0.45)
                            retried = True
                            previous = None
                            continue
                        previous = status
                        self.ctrl.sleep(0.15)
                if len(cards) == 1:
                    return cur_frame, None
            return cur_frame, None

        for slot in sorted(occupied):
            frame = self._select_quick_team_slot(frame, slot, reopen=True)
            box, frame = self._confirm_kibo_box_number(frame, quick=True)
            cards = self.vision.read_quick_team_equipped_cards(frame)
            if len(cards) == 1:
                return _try_detach(frame, slot, box, cards)
            if len(cards) > 1:
                multi_card_slots.append((slot, box, cards))

        # 全部已装备奇波恰好在同一页小屋时（如刚刷完一组），仍主动暂卸其中 1 只以从角色旁奇波页进入全页小屋。
        for slot, box, _ in multi_card_slots:
            frame = self._select_quick_team_slot(frame, slot, reopen=True)
            box, frame = self._confirm_kibo_box_number(frame, quick=True)
            cards = self.vision.read_quick_team_equipped_cards(frame)
            if not cards:
                continue
            frame, saved = _try_detach(frame, slot, box, cards)
            if saved is not None:
                return frame, saved
        return frame, None

    def _restore_warehouse_scan_kibo(self, saved: WarehouseScanKibo) -> None:
        self.ctrl.check_stop()
        self._emit_status("恢复编队", "正在装回扫描前的奇波。")
        frame = self._switch_to_preset_team(self._open_team_overview())
        frame = self._open_quick_team(frame, allow_active=False)
        expected_before = saved.occupied - {saved.slot}
        occupied = self.vision.read_quick_team_occupied_slots(frame)
        if occupied not in (saved.occupied, expected_before):
            settle_deadline = time.perf_counter() + 3.0
            while time.perf_counter() < settle_deadline:
                self.ctrl.sleep(0.15)
                frame = self._quick_team_frame()
                occupied = self.vision.read_quick_team_occupied_slots(frame)
                if occupied in (saved.occupied, expected_before):
                    break
        if occupied == saved.occupied:
            self._leave_warehouse_quick_team(frame, confirm=False)
            return
        if occupied != expected_before:
            raise RuntimeError("编队槽位已变化，无法恢复扫描前的奇波。")
        frame = self._select_quick_team_slot(frame, saved.slot)
        frame = self._move_quick_team_to_page(frame, saved.box)
        frame = self._wait_for_kibo_box_grid(frame, saved.box)
        region = self._warehouse_card_sprite(frame, saved.point, padding=5)
        score = cv2.matchTemplate(region, saved.sprite, cv2.TM_CCOEFF_NORMED).max()
        if score < 0.65 or saved.point in self.vision.read_quick_team_equipped_cards(frame):
            raise RuntimeError(f"无法确认第 {saved.box} 页的原奇波，请手动恢复第 {saved.slot + 1} 个奇波位。")
        self.ctrl.click_ref(*saved.point, jitter=False, post_delay=0.35)
        started = time.perf_counter()
        deadline = started + PAGE_TRANSITION_TIMEOUT
        dismiss_points = iter(QUICK_TEAM_PANEL_DISMISS_POINTS)
        dismiss = next(dismiss_points)
        next_dismiss = started
        retry_click_at = started + 2.6
        click_retries = 0
        while True:
            now = time.perf_counter()
            if now >= deadline:
                break
            if dismiss is not None and now >= next_dismiss:
                self.ctrl.click_ref(*dismiss, jitter=False, post_delay=0.20)
                dismiss = next(dismiss_points, None)
                next_dismiss = now + 0.8
            else:
                self.ctrl.sleep(0.15)
            frame = self._quick_team_frame()
            cur_occupied = self.vision.read_quick_team_occupied_slots(frame)
            cur_dark = self.vision.read_quick_team_equipped_cards(frame)
            if cur_occupied == saved.occupied and saved.point in cur_dark:
                self._leave_warehouse_quick_team(frame, confirm=True)
                self.return_to_overworld()
                return
            if (dismiss is None and click_retries < 2 and now >= retry_click_at
                    and cur_occupied == expected_before and saved.point not in cur_dark
                    and self.vision.read_kibo_box_number(frame, quick=True) == saved.box):
                logger.info("恢复奇波点击尚未生效，补点原卡片。小屋=%d", saved.box)
                self.ctrl.click_ref(*saved.point, jitter=False, post_delay=0.35)
                click_retries += 1
                dismiss_points = iter(QUICK_TEAM_PANEL_DISMISS_POINTS)
                dismiss = next(dismiss_points)
                next_dismiss = now
                retry_click_at = now + 2.6
        raise RuntimeError(f"未能确认原奇波已装回第 {saved.slot + 1} 个位置，请检查编队。")

    @contextmanager
    def _warehouse_scan_screen(self, start_box: int = 1):
        overview = self._switch_to_preset_team(self._open_team_overview())
        entrance = self._find_warehouse_scan_entrance(overview)
        frame = self._open_quick_team(overview, allow_active=False)
        empty_roles, frame = self._confirm_quick_team_character_slots(frame)
        if empty_roles:
            before = self.vision.read_quick_team_occupied_slots(frame)
            frame = self._fill_quick_team_characters(frame, empty=empty_roles)
            after = self.vision.read_quick_team_occupied_slots(frame)
            if not before <= after <= (before | empty_roles):
                raise RuntimeError("补齐角色后编队与预期不符，未确认编队。")
        if empty_roles or entrance is not None:
            overview = self._leave_warehouse_quick_team(frame, confirm=bool(empty_roles))
            entrance = self._find_warehouse_scan_entrance(overview)
            if entrance is not None:
                yield self._open_kibo_box_page(entrance, start_box), False
                self.return_to_overworld()
                return
            frame = self._open_quick_team(overview, allow_active=False)
        frame, saved = self._prepare_warehouse_scan_kibo(frame)
        if saved:
            try:
                frame = self._leave_warehouse_quick_team(frame, confirm=True)
                yield self._open_kibo_box_page(saved.slot, start_box), False
            except (Exception, KeyboardInterrupt):
                try:
                    self._restore_warehouse_scan_kibo(saved)
                except EmergencyStopException:
                    logger.warning("任务已停止，请检查编队第 %d 个奇波位是否需要恢复。", saved.slot + 1)
                    raise
                raise
            self.return_to_overworld()
            return
        overview = self._leave_warehouse_quick_team(frame, confirm=False)
        logger.info("未确认可暂卸的奇波，使用当前小队的快捷编队界面扫描。")
        frame = self._open_quick_team(overview, allow_active=False)
        frame = self._select_quick_team_slot(frame, 0)
        yield self._move_quick_team_to_page(frame, start_box), True
        self._finish_quick_team([])

    def scan_kibo_warehouse(self, start_box: int | None = None, end_box: int | None = None) -> dict[str, int]:
        raw_start = getattr(self, "kibo_box_start", 0) if start_box is None else start_box
        raw_end = getattr(self, "kibo_box_end", 0) if end_box is None else end_box
        effective_start = max(1, int(raw_start or 1))
        effective_end = max(0, int(raw_end or 0))
        if effective_end > 0 and effective_start > effective_end:
            raise ValueError("小屋起始编号不能大于结束编号。")
        full_range = effective_start == 1 and effective_end == 0
        if full_range:
            self._emit_status("扫描奇波小屋", "正在打开奇波小屋。")
        else:
            range_desc = f"第 {effective_start} 屋至第 {effective_end} 屋" if effective_end > 0 else f"第 {effective_start} 屋至最后一屋"
            self._emit_status("扫描奇波小屋", f"正在打开奇波小屋（范围：{range_desc}）。")
        self.capture.ensure_foreground()
        available: set[str] = set()
        available_pages: dict[str, set[int]] = {}
        ambiguous: set[str] = set()
        unreadable = 0
        box_number = effective_start
        scanned_pages = 0
        local = threading.local()
        shared_templates: dict[str, list[np.ndarray]] = {}

        def read_page(snapshot: np.ndarray) -> tuple[set[str], set[str], int]:
            self.ctrl.check_stop()
            if not hasattr(local, "reader"):
                reader = self._new_warehouse_reader()
                # 多个后台识别线程共享同一份只读像素模板缓存，避免重复从磁盘加载 215 张模板拖慢边扫边识别。
                if hasattr(reader, "_inventory_templates") and isinstance(reader._inventory_templates, dict):
                    reader._inventory_templates = shared_templates
                local.reader = reader
            normalized = np.zeros((1440, 2560, 3), dtype=np.uint8)
            normalized[555:1185, 290:2260] = cv2.imdecode(snapshot, cv2.IMREAD_COLOR)
            return local.reader.read_kibo_box_inventory(normalized)

        jobs = []
        workers = max(1, min(3, ((os.cpu_count() or 2) - 1) // 2))
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="warehouse-ocr")
        try:
            screen_ctx = self._warehouse_scan_screen() if effective_start == 1 else self._warehouse_scan_screen(start_box=effective_start)
            with screen_ctx as (frame, quick):
                showing_names = False
                while True:
                    frame = self._wait_for_kibo_box_grid(frame, box_number, quick=quick)
                    if not showing_names:
                        frame = self._enable_kibo_box_names(frame, box_number, quick=quick)
                        showing_names = True
                    written, snapshot = cv2.imencode(".png", frame[555:1185, 290:2260], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if not written:
                        raise RuntimeError(f"无法暂存第 {box_number} 屋的截图。")
                    jobs.append((box_number, pool.submit(read_page, snapshot)))
                    scanned_pages += 1
                    done_pages = sum(task.done() for _, task in jobs)
                    self._emit_status("扫描奇波小屋", f"已查看第 {box_number} 屋（已扫 {scanned_pages} 页，后台已核对 {done_pages} 页）。")
                    if effective_end > 0 and box_number >= effective_end:
                        break
                    next_frame = self._turn_kibo_box_page(frame, box_number, step=1, quick=quick, verified=True)
                    if next_frame is None:
                        break
                    frame = next_frame
                    box_number += 1

            for page_no, job in jobs:
                while not job.done():
                    self._emit_status("核对小屋名单", f"已核对 {sum(task.done() for _, task in jobs)} / {scanned_pages} 页。")
                    self.ctrl.sleep(0.15)
                page_available, page_ambiguous, page_unreadable = job.result()
                if page_unreadable:
                    logger.info("奇波小屋第 %d 屋仍有 %d 个未识别槽位。", page_no, page_unreadable)
                available.update(page_available)
                for found_no in page_available:
                    available_pages.setdefault(found_no, set()).add(page_no)
                ambiguous.update(page_ambiguous)
                unreadable += page_unreadable
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        self.ctrl.check_stop()
        staged_store = deepcopy(self.dex_store)
        kibos_by_no = getattr(self.vision, "kibos_by_no", None)
        if not isinstance(kibos_by_no, dict):
            kibos_by_no = {}
        default_target = int(getattr(self, "target_casts", 50))
        discovered = 0
        for no in sorted(available, key=VisionEngine._fallback_sort_key):
            rec = staged_store.records.get(no)
            if rec is not None and rec.get("owned"):
                continue
            meta = kibos_by_no.get(no)
            if meta is None and rec is None:
                continue
            staged_store.upsert_record(
                no=no,
                name=(meta.name if meta is not None else rec.get("name", "")),
                owned=True,
                is_completed=False,
                current_casts=0,
                displayed_target=default_target,
                missing_in_box=False,
            )
            discovered += 1
            logger.info(
                "小屋扫描发现未记录的新获取奇波，已自动同步为已获取。编号=NO.%s 名称=%s",
                no, meta.name if meta is not None else rec.get("name", ""),
            )
        restored = missing = unresolved = 0
        # 指定了部分小屋范围时，只用识别出的内容更新图鉴，不将未扫到的奇波标为「小屋暂缺」；
        # 全仓扫描时按页数动态放宽容错阈值（如 20 屋允许 <=10 个未识别，30 屋允许 <=15 个），
        block_missing = (
            (not full_range)
            or (unreadable > 0 and scanned_pages <= 3)
            or unreadable > max(6, scanned_pages // 2)
        )
        scanned_end = effective_start + scanned_pages - 1
        for no, rec in staged_store.records.items():
            if not rec.get("owned"):
                continue
            if no in available:
                restored += int(bool(rec.get("missing_in_box")))
                rec["missing_in_box"] = False
                found_pages = available_pages.get(no, set())
                if full_range:
                    rec["box_pages"] = sorted(found_pages)
                else:
                    kept = {
                        int(p) for p in (rec.get("box_pages") or ())
                        if int(p) > 0 and not (effective_start <= int(p) <= scanned_end)
                    }
                    rec["box_pages"] = sorted(kept | found_pages)
            elif no in ambiguous:
                unresolved += 1
            elif block_missing:
                unresolved += 1
            else:
                rec["missing_in_box"] = True
                rec.pop("box_pages", None)
                missing += 1
        if discovered:
            logger.info("本次小屋扫描共自动点亮 %d 只新获取/新进化奇波。", discovered)
        staged_store.last_warehouse_scan_at = time.strftime("%Y-%m-%d %H:%M:%S")
        staged_store.save()
        self.dex_store = staged_store
        self._last_equip_page = 1
        self._skipped_equip_pages = set()
        return {
            "pages": scanned_pages, "restored": restored, "missing": missing,
            "unresolved": unresolved, "unreadable": unreadable,
        }

    def _new_warehouse_reader(self) -> VisionEngine:
        # 独立 OCR 引擎，避免整页识别锁住前台用于翻页核对的 OCR。
        return VisionEngine(self.root_dir, abort_checker=self.ctrl.check_stop, ocr_threads=1,
                            auto_sprite_dir=self.auto_sprite_dir)

    def _open_quick_team(self, frame: np.ndarray, *, allow_active: bool = True) -> np.ndarray:
        def locate_quick(current: np.ndarray) -> tuple[int, int] | None:
            score, button = self.vision.match_ui_template(current, "team_quick_btn", TEAM_QUICK_BUTTON_ROI)
            return button if score > 0.78 else None

        def click_quick(current: np.ndarray) -> None:
            button = self._wait_for_control(
                current, ScreenState.TEAM_OVERVIEW, locate_quick, "未找到队伍总览的快捷编队按钮。",
            )
            if not allow_active and button[0] > 2120:
                raise RuntimeError("目标编队正在使用。换奇波前，请先在游戏中启用另一支探索队伍。")
            self.ctrl.click_ref(*button, jitter=False, post_delay=0.45)

        state, frame = self._run_one_way_transition(
            frame, ScreenState.TEAM_OVERVIEW, {ScreenState.TEAM_QUICK}, click_quick,
            timeout=PAGE_TRANSITION_TIMEOUT,
        )
        if state != ScreenState.TEAM_QUICK:
            raise RuntimeError("点击快捷编队后未能确认已打开。")
        return frame

    def _quick_team_frame(self) -> np.ndarray:
        state, frame = self.wait_for_states({ScreenState.TEAM_QUICK}, timeout=PAGE_TRANSITION_TIMEOUT)
        if state != ScreenState.TEAM_QUICK:
            raise RuntimeError("未能确认快捷编队画面，已停止修改编队。")
        return frame

    def _select_quick_team_slot(self, frame: np.ndarray, slot: int, *, reopen: bool = False) -> np.ndarray:
        def is_selected(frame: np.ndarray) -> bool:
            return self.vision.quick_team_slot_selected(frame, slot) and self.vision.is_quick_team_kibo_picker(frame)

        if not reopen and is_selected(frame):
            return frame
        x, y = QUICK_TEAM_PET_POINTS[slot]
        fixed_points = (QUICK_TEAM_LEVEL_POINTS[slot], (x, y + 30))
        points = ((x, y), *fixed_points) if reopen else (*fixed_points, (x, y))
        for round_idx in range(2):
            for point in points:
                if round_idx > 0:
                    frame = self._quick_team_frame()
                    if is_selected(frame):
                        return frame
                self.ctrl.click_ref(*point, jitter=False, post_delay=0.32)
                deadline = time.perf_counter() + 1.4
                while True:
                    frame = self._quick_team_frame()
                    if is_selected(frame):
                        return frame
                    if time.perf_counter() >= deadline:
                        break
                    self.ctrl.sleep(0.08)
        raise RuntimeError(f"通过第 {slot + 1} 号固定奇波槽未能确认小屋已打开。")

    def _move_quick_team_to_page(self, frame: np.ndarray, target: int) -> np.ndarray:
        page, frame = self._confirm_kibo_box_number(frame, quick=True)
        for _ in range(10):
            if page == target:
                return frame
            step = 1 if page < target else -1
            if step < 0 and not self.vision.has_previous_kibo_box(frame, quick=True):
                if target == 1:
                    return frame
                break
            x = 185 if step < 0 else 2374
            for _ in range(abs(page - target)):
                self.ctrl.click_ref(x, 892, jitter=False, post_delay=0.11)
            self.ctrl.sleep(0.18)
            page, frame = self._confirm_kibo_box_number(self._quick_team_frame(), quick=True)
        if page != target:
            raise RuntimeError(f"快捷编队未能打开第 {target} 号小屋，最后确认在第 {page} 屋。")
        return frame

    def _clear_quick_team(self, frame: np.ndarray) -> np.ndarray:
        occupied = self.vision.read_quick_team_occupied_slots(frame)
        for _ in range(5):
            if not occupied:
                frame = self._quick_team_frame()
                occupied = self.vision.read_quick_team_occupied_slots(frame)
                if not occupied:
                    return frame
            slot = min(occupied)
            frame = self._select_quick_team_slot(frame, slot, reopen=True)
            attempts: dict[tuple[int, int], int] = {}
            for _ in range(6):
                dark = self.vision.read_quick_team_equipped_cards(frame)
                deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
                while not dark and time.perf_counter() < deadline:
                    self.ctrl.sleep(0.15)
                    frame = self._quick_team_frame()
                    dark = self.vision.read_quick_team_equipped_cards(frame)
                candidates = [point for point in dark if attempts.get(point, 0) < 2]
                if not candidates:
                    break
                # 同一张暗卡第一次可能触发互换，保持槽位选中并优先再点它。
                point = min(candidates, key=lambda xy: (-attempts.get(xy, 0), xy[1], xy[0]))
                attempts[point] = attempts.get(point, 0) + 1
                self.ctrl.click_ref(*point, jitter=False, post_delay=0.30)
                frame = self._quick_team_frame()
                after = self.vision.read_quick_team_occupied_slots(frame)
                # 即使首帧看起来没变，也先等更新，避免重点击刚卸下的奇波。
                self.ctrl.sleep(0.32 if after == occupied else 0.14)
                frame = self._quick_team_frame()
                after = self.vision.read_quick_team_occupied_slots(frame)
                occupied = after
                if slot not in occupied:
                    break
            if slot in occupied:
                raise RuntimeError(f"未能确认已卸下第 {slot + 1} 号槽的奇波，已尝试 {sum(attempts.values())} 次暗卡点击，未确认编队。")
        raise RuntimeError("未能确认快捷编队三个槽位已清空，已停止且未确认编队。")

    def _confirm_quick_team_character_slots(self, frame: np.ndarray) -> tuple[set[int], np.ndarray]:
        deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
        while True:
            empty, occupied = self.vision.read_quick_team_character_slots(frame)
            if len(empty) + len(occupied) == len(QUICK_TEAM_CHARACTER_POINTS):
                return empty, frame
            if time.perf_counter() >= deadline:
                raise RuntimeError("暂时看不清队伍中的角色位置，已停止。请检查快捷编队画面。")
            self.ctrl.sleep(0.12)
            frame = self._quick_team_frame()

    def _fill_quick_team_characters(self, frame: np.ndarray, *, empty: set[int] | None = None) -> np.ndarray:
        if empty is None:
            empty, frame = self._confirm_quick_team_character_slots(frame)
        if not empty:
            return frame
        self._emit_status("补齐编队角色", "正在为队伍中的空位添加角色。")
        used: set[tuple[int, int]] = set()
        for slot in sorted(empty):
            point = QUICK_TEAM_CHARACTER_POINTS[slot]
            self.ctrl.click_ref(*point, jitter=False, post_delay=0.32)
            frame = self._quick_team_frame()
            started = time.perf_counter()
            deadline = started + PAGE_TRANSITION_TIMEOUT
            retried = False
            while not self.vision.is_quick_team_character_picker(frame):
                now = time.perf_counter()
                if now >= deadline:
                    raise RuntimeError(f"未打开第 {slot + 1} 号槽的角色列表，未确认编队。")
                if not retried and now >= started + 2.6:
                    observed, occupied = self.vision.read_quick_team_character_slots(frame)
                    if observed == empty and len(observed) + len(occupied) == len(QUICK_TEAM_CHARACTER_POINTS):
                        self.ctrl.click_ref(*point, jitter=False, post_delay=0.32)
                        retried = True
                self.ctrl.sleep(0.12)
                frame = self._quick_team_frame()
            for _ in range(6):
                if not self.vision.has_previous_quick_team_character_page(frame):
                    break
                turned, frame = self._turn_visible_grid(
                    frame, ScreenState.TEAM_QUICK, lambda view: view[624:1017:4, 320:2220:4],
                    lambda: self.ctrl.click_ref(166, 892, jitter=False, post_delay=0.35),
                    self.vision.has_previous_quick_team_character_page,
                    ready=self.vision.is_quick_team_character_picker,
                    error="角色列表翻页后画面未稳定，未确认编队。",
                )
                if not turned:
                    raise RuntimeError("无法确认角色列表已翻到上一页，未确认编队。")
            else:
                raise RuntimeError("未能确认角色列表首页，未确认编队。")

            expected = empty - {slot}
            cards = self.vision.quick_team_character_cards(frame)
            if not cards:
                def cards_visible(_: ScreenState, current: np.ndarray) -> bool:
                    nonlocal cards
                    cards = (
                        self.vision.quick_team_character_cards(current)
                        if self.vision.is_quick_team_character_picker(current) else []
                    )
                    return bool(cards)

                state, frame = self.wait_for_states(
                    {ScreenState.TEAM_QUICK}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.15, ready=cards_visible,
                )
                if state is None:
                    raise RuntimeError(f"未等到第 {slot + 1} 号槽的角色卡片显示，未确认编队。")
            for point in cards:
                if point in used:
                    continue
                self.ctrl.click_ref(*point, jitter=False, post_delay=0.42)
                deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
                settled = 0
                while True:
                    frame = self._quick_team_frame()
                    observed, occupied = self.vision.read_quick_team_character_slots(frame)
                    complete_read = len(observed) + len(occupied) == len(QUICK_TEAM_CHARACTER_POINTS)
                    settled = settled + 1 if complete_read and observed == expected else 0
                    if settled == 2 or time.perf_counter() >= deadline:
                        break
                    self.ctrl.sleep(0.12)
                if settled == 2:
                    empty = observed
                    used.add(point)
                    break
                if not complete_read or observed != empty or not self.vision.is_quick_team_character_picker(frame):
                    logger.warning(
                        "添加角色后未确认槽位。目标槽=%d 预期空位=%s 识别空位=%s 已入队=%s",
                        slot + 1, sorted(s + 1 for s in expected), sorted(s + 1 for s in observed),
                        sorted(s + 1 for s in occupied),
                    )
                    raise RuntimeError(f"未能确认第 {slot + 1} 个位置补齐角色，已停止，请检查快捷编队画面。")
            else:
                raise RuntimeError(f"未找到可填入第 {slot + 1} 号槽的角色，未确认编队。")
        return frame

    def _finish_quick_team(self, equipped: list[KiboFarmTask]) -> list[KiboFarmTask]:
        frame = self._quick_team_frame()
        if equipped:
            expected = set(range(len(equipped)))

            def ready(_: ScreenState, current: np.ndarray) -> bool:
                return self.vision.read_quick_team_occupied_slots(current) == expected

            state, frame = self.wait_for_states(
                {ScreenState.TEAM_QUICK}, timeout=PAGE_TRANSITION_TIMEOUT, poll=0.15, ready=ready,
            )
            if state is None:
                raise RuntimeError("确认前槽位状态发生变化，已停止且未确认编队。")
        state, _ = self._leave_quick_team(frame, confirm=bool(equipped))
        if state == ScreenState.TEAM_OVERVIEW:
            self.return_to_overworld()
        return equipped

    def _pick_equip_start_page(self, pending: list[KiboFarmTask]) -> tuple[int, set[str]]:
        """结合缓存页码与本次挂机上次停靠页，跳过前面已刷满或快捷编队无法直接装备的小屋。"""
        dex_store = getattr(self, "dex_store", None)
        records = getattr(dex_store, "records", None)
        last_page = max(1, int(getattr(self, "_last_equip_page", 1) or 1))
        skipped = getattr(self, "_skipped_equip_pages", set()) or set()
        if not isinstance(records, dict):
            return last_page, set()
        min_page: int | None = None
        pages_by_no: dict[str, list[int]] = {}
        for task in pending:
            rec = records.get(task.meta.no)
            if not isinstance(rec, dict):
                continue
            pages = [
                int(p) for p in (rec.get("box_pages") or ())
                if int(p) > 0 and (task.meta.no, int(p)) not in skipped
            ]
            if pages:
                pages_by_no[task.meta.no] = pages
                # 优先取 >= last_page 的最小页码，延续上一组停靠位置不再回翻前面已查过的小屋
                forward = [p for p in pages if p >= last_page]
                candidate = min(forward) if forward else min(pages)
                if min_page is None or candidate < min_page:
                    min_page = candidate
        if min_page is None:
            return last_page, set()
        expected = {no for no, pages in pages_by_no.items() if min_page in pages}
        return min_page, expected

    def _rescan_and_retry_equip(self) -> list[KiboFarmTask]:
        self._finish_quick_team([])
        self.scan_kibo_warehouse(start_box=1, end_box=0)
        fresh_pending = self.dex_store.get_pending_tasks(
            self.vision.all_kibos,
            target_casts=self.target_casts,
            auto_higher_tier=self.auto_higher_tier,
            extra_runs=self.extra_runs,
            limit=999,
        )
        if not fresh_pending:
            return []
        return self._equip_pending_from_warehouse(fresh_pending, allow_rescan=False)

    def _equip_pending_from_warehouse(
        self,
        pending: list[KiboFarmTask],
        *,
        allow_rescan: bool = True,
    ) -> list[KiboFarmTask]:
        self._emit_status("更换队伍奇波", "正在准备本轮刷技能的奇波。", current_batch=[])
        frame = self._switch_to_preset_team(self._open_team_overview())
        frame = self._open_quick_team(frame, allow_active=False)
        frame = self._fill_quick_team_characters(frame)
        frame = self._clear_quick_team(frame)
        self.ctrl.click_ref(*QUICK_TEAM_PET_POINTS[0], jitter=False, post_delay=0.32)
        frame = self._quick_team_frame()
        if not self.vision.is_quick_team_kibo_picker(frame):
            def picker_visible(_: ScreenState, current: np.ndarray) -> bool:
                return self.vision.is_quick_team_kibo_picker(current)

            state, frame = self.wait_for_states(
                {ScreenState.TEAM_QUICK}, timeout=3.0, poll=0.15, ready=picker_visible,
            )
            if state is None:
                if self.vision.detect_screen_state(frame) == ScreenState.TEAM_QUICK:
                    self.ctrl.click_ref(*QUICK_TEAM_PET_POINTS[0], jitter=False, post_delay=0.32)
                state, frame = self.wait_for_states(
                    {ScreenState.TEAM_QUICK}, timeout=7.0, poll=0.15, ready=picker_visible,
                )
            if state is None:
                raise RuntimeError("点击第 1 号空槽后未能确认奇波小屋已打开。")

        start_page, expected_on_start = self._pick_equip_start_page(pending)
        if start_page > 1:
            logger.info("按缓存页码直达第 %d 屋寻找待刷奇波。", start_page)
        frame = self._move_quick_team_to_page(frame, start_page)
        page = start_page
        first_page = True
        wrapped = False
        remaining = {task.meta.no: task for task in pending}
        equipped: list[KiboFarmTask] = []

        for _ in range(self.max_kibo_boxes):
            frame = self._wait_for_kibo_box_grid(frame, page)
            if first_page:
                frame = self._enable_kibo_box_names(frame, page, quick=True)
                first_page = False
            self._emit_status(
                "更换队伍奇波", f"正在查看小屋第 {page} 页。", current_batch=equipped,
            )
            rejected: set[tuple[str, int, int]] = set()
            matched_on_page: set[str] = set()
            while remaining and len(equipped) < 3:
                self.ctrl.check_stop()
                cards = self.vision.read_kibo_box_cards(frame, set(remaining))
                matched_on_page.update(card[0] for card in cards)
                equipped_cards = self.vision.read_quick_team_equipped_cards(frame)
                card = next((card for card in cards if card not in rejected and (card[1], card[2]) not in equipped_cards), None)
                if card is None:
                    break
                no, x, y = card
                self.ctrl.click_ref(x, y, jitter=False, post_delay=0.35)
                selected = self._quick_team_frame()
                # 装配后可能弹出属性面板，遮住槽位或暗卡。点右上方留白后再识别。
                close_points = iter(QUICK_TEAM_PANEL_DISMISS_POINTS)
                self.ctrl.click_ref(*next(close_points), jitter=False, post_delay=0.22)
                selected = self._quick_team_frame()
                before = set(range(len(equipped)))
                expected = before | {len(equipped)}
                deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
                retry_card_at = time.perf_counter() + 2.6
                card_retried = False
                same_card_seen = False
                close_again_at = time.perf_counter() + 0.15
                close_point = next(close_points, None)
                while True:
                    occupied = self.vision.read_quick_team_occupied_slots(selected)
                    dark = (x, y) in self.vision.read_quick_team_equipped_cards(selected)
                    if occupied == expected and dark:
                        break
                    now = time.perf_counter()
                    if now >= deadline:
                        break
                    if close_point is not None and now >= close_again_at:
                        self.ctrl.click_ref(*close_point, jitter=False, post_delay=0.25)
                        close_point = next(close_points, None)
                        close_again_at = now + 0.9
                    else:
                        if not card_retried and close_point is None and now >= retry_card_at:
                            still_on_card = (
                                occupied == before and not dark
                                and self.vision.detect_screen_state(selected) == ScreenState.TEAM_QUICK
                                and self.vision.read_kibo_box_number(selected, quick=True) == page
                                and card in self.vision.read_kibo_box_cards(selected, {no}, at=(x, y))
                            )
                            if still_on_card and same_card_seen:
                                logger.info("仍在原小屋且原槽位未变化，补点目标奇波。小屋=%d 编号=NO.%s", page, no)
                                self.ctrl.click_ref(x, y, jitter=False, post_delay=0.35)
                                selected = self._quick_team_frame()
                                close_points = iter(QUICK_TEAM_PANEL_DISMISS_POINTS)
                                close_point = next(close_points)
                                close_again_at = now
                                card_retried = True
                                continue
                            same_card_seen = still_on_card
                        self.ctrl.sleep(0.15)
                    selected = self._quick_team_frame()
                if (occupied == before and not dark
                        and self.vision.read_kibo_box_number(selected, quick=True) == page
                        and card in self.vision.read_kibo_box_cards(selected, {no}, at=(x, y))):
                    logger.warning("候选奇波装备未确认，继续查找。小屋=%d 编号=NO.%s", page, no)
                    rejected.add(card)
                    frame = selected
                    continue
                if occupied != expected or not dark:
                    seen = "、".join(str(slot + 1) for slot in sorted(occupied)) or "无"
                    marker = "可见" if dark else "未识别"
                    raise RuntimeError(f"第 {page} 屋 NO.{no} 装备核对失败，预期新增第 {len(equipped)+1} 槽，读到已占用槽 {seen}，目标暗卡{marker}。未确认编队。")

                equipped.append(remaining.pop(no))
                self._last_equip_page = page
                self._emit_status("更换队伍奇波", f"已为 {len(equipped)} 名角色装备奇波。", current_batch=equipped)
                if len(equipped) == 3 or not remaining:
                    return self._finish_quick_team(equipped)
                # 给空槽装备成功后，快捷编队会自动选中下一位角色的奇波槽；若未自动切到小屋列表则主动选中下一槽位。
                if not self.vision.is_quick_team_kibo_picker(selected):
                    selected = self._select_quick_team_slot(selected, len(equipped))
                frame = self._move_quick_team_to_page(selected, page)
                frame = self._wait_for_kibo_box_grid(frame, page, dismiss_panel=True)

            # 本页仍未凑满 3 只时，记录本页未命中的剩余待刷奇波，下次换队不再被这页拉回第 1 页。
            skipped_pages = getattr(self, "_skipped_equip_pages", None)
            if isinstance(skipped_pages, set):
                for rem_no in remaining:
                    if rem_no not in matched_on_page:
                        skipped_pages.add((rem_no, page))

            # 若按缓存直达 start_page (>1) 却完全未命中任何预期奇波，说明用户可能整理过小屋：
            # 触发一次全仓重扫刷新所有奇波的新页码后再直达装备（最多触发一次，防止死循环）。
            if (allow_rescan and not wrapped and page == start_page and start_page > 1
                    and expected_on_start and not (matched_on_page & expected_on_start) and not equipped):
                logger.info(
                    "缓存页码第 %d 屋未找到预期奇波，疑似整理过小屋，自动重扫奇波小屋刷新全部位置。",
                    start_page,
                )
                return self._rescan_and_retry_equip()

            if wrapped and page + 1 >= start_page:
                if not equipped and allow_rescan:
                    logger.info("已遍历全部奇波小屋仍未找到待刷奇波，自动重扫奇波小屋刷新图鉴在仓状态。")
                    return self._rescan_and_retry_equip()
                self._finish_quick_team(equipped)
                self.ctrl.check_stop()
                return equipped

            next_frame = self._turn_kibo_box_page(frame, page, step=1, quick=True)
            if next_frame is not None:
                frame = next_frame
                page += 1
                self._last_equip_page = page
            elif start_page > 1 and not wrapped and remaining and len(equipped) < 3:
                logger.info("已查至最后一屋，回绕至第 1 屋继续检查第 1~%d 屋。", start_page - 1)
                wrapped = True
                frame = self._move_quick_team_to_page(frame, 1)
                page = 1
                self._last_equip_page = 1
            else:
                self._last_equip_page = 1
                if not equipped and allow_rescan:
                    logger.info("已遍历全部奇波小屋仍未找到待刷奇波，自动重扫奇波小屋刷新图鉴在仓状态。")
                    return self._rescan_and_retry_equip()
                self._finish_quick_team(equipped)
                self.ctrl.check_stop()
                return equipped

        try:
            self._finish_quick_team([])
        except Exception:
            pass
        raise RuntimeError(f"已检查 {self.max_kibo_boxes} 个小屋，后面还有小屋，请增大 max_kibo_boxes。")

    # -------------------- 阶段三：进入委托 -> 日渡尘影第一关 -> 选预设编队开战 --------------------

    def _run_one_way_transition(
        self, frame: np.ndarray, source: ScreenState, targets: set[ScreenState],
        action: Callable[[np.ndarray], None], *, timeout: float,
        target_ready: Callable[[ScreenState, np.ndarray], bool] | None = None,
    ) -> tuple[Optional[ScreenState], np.ndarray]:
        """仅用于已确认起点的单向操作。重试前从新画面确认仍在起点。"""
        wait_options = {}
        if target_ready is not None:
            wait_options["ready"] = lambda state, current: state == source or target_ready(state, current)
        deadline = None
        retry_delay = min(3.0, timeout / 2)
        capture = getattr(self, "capture", None)
        for attempt in range(3):
            if attempt > 0 and capture is not None:
                capture.ensure_foreground()
            action(frame)
            now = time.perf_counter()
            if deadline is None:
                deadline = now + timeout
            remaining = deadline - now
            if attempt == 2 or remaining <= retry_delay:
                return self.wait_for_states(targets, timeout=max(0, remaining), poll=0.15, **wait_options)
            state, frame = self.wait_for_states(targets, timeout=retry_delay, **wait_options)
            if state in targets:
                return state, frame
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return None, frame
            state, frame = self.wait_for_states(
                targets | {source}, timeout=remaining, poll=0.15, **wait_options,
            )
            if state != source:
                return state, frame
            if time.perf_counter() >= deadline:
                return None, frame
            logger.info("页面切换后仍在原界面。界面=%s 下次尝试=%d/3", source.value, attempt + 2)
        return None, frame

    def _enter_ridu_from_commissions(self, frame: np.ndarray) -> tuple[ScreenState, np.ndarray]:
        def locate(current: np.ndarray, text: str, roi: tuple[int, int, int, int]) -> tuple[int, int] | None:
            for x, y, label, confidence, _ in self.vision.ocr_roi(current, roi):
                if confidence >= 0.75 and text in "".join(label.split()):
                    return x, y
            return None

        targets = {ScreenState.STAGE_CARDS, ScreenState.RIDU_HUB}
        started = time.perf_counter()
        deadline = started + PAGE_TRANSITION_TIMEOUT
        tab_retry_at = entry_retry_at = started
        tab_attempts = entry_attempts = 0
        previous_tab = previous_entry = None
        while True:
            state = self.vision.detect_screen_state(frame)
            if state in targets:
                return state, frame
            now = time.perf_counter()
            if now >= deadline:
                if entry_attempts:
                    raise RuntimeError("点击「日渡尘影」后未能确认已进入。")
                raise RuntimeError("委托页未能确认「日渡尘影」入口已显示，请检查「星协集会」。")

            entry = tab = None
            if state == ScreenState.COMMISSION_PAGE:
                entry = locate(frame, "日渡尘影", (2060, 650, 2410, 810))
                if entry is None and not entry_attempts:
                    tab = locate(frame, "星协集会", (1340, 1335, 1630, 1425)) or locate(frame, "星协集会", (400, 1310, 2200, 1435))
                if entry is None and tab is None:
                    for roi in ((1150, 560, 2100, 960), (120, 560, 1200, 960)):
                        entry = locate(frame, "日渡尘影", roi)
                        if entry is not None:
                            break
            if (entry is not None and previous_entry is not None and math.dist(entry, previous_entry) <= 8
                    and entry_attempts < 3 and now >= entry_retry_at):
                if 2060 <= entry[0] <= 2410 and 650 <= entry[1] <= 810:
                    click_pt = (2180, 830)
                else:
                    click_pt = (entry[0], min(1260, entry[1] + 90))
                self.ctrl.click_ref(*click_pt, jitter=False, post_delay=0.65, box_w=180, box_h=170)
                if not entry_attempts:
                    deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
                entry_attempts += 1
                entry_retry_at = now + 2.6
                entry = None
            elif (tab is not None and previous_tab is not None and math.dist(tab, previous_tab) <= 4
                  and tab_attempts < 3 and now >= tab_retry_at):
                self.ctrl.click_ref(*tab, jitter=False, post_delay=0.70, box_w=130, box_h=28)
                if not tab_attempts:
                    deadline = time.perf_counter() + PAGE_TRANSITION_TIMEOUT
                tab_attempts += 1
                tab_retry_at = now + 2.6
                tab = None
            else:
                self.ctrl.sleep(0.15)
            previous_tab, previous_entry = tab, entry
            frame = self.grab_frame()

    def enter_dungeon_with_preset_team(self, current_batch: list[KiboFarmTask] | None = None) -> None:
        self._emit_status("进入副本", f"正在前往委托「日渡尘影 · {DUNGEON_STAGE}」...", current_batch=current_batch)
        self.return_to_overworld()
        logger.info("打开主菜单，进入委托。")
        frame = self._ensure_esc_menu_open(
            first_post_delay=0.80,
            first_wait=6.0,
            error="未能打开 Esc 菜单。",
        )

        st, frame = self._run_one_way_transition(
            frame, ScreenState.ESC_MENU, {ScreenState.COMMISSION_PAGE},
            lambda current: self.ctrl.click_ref(
                *self._locate_esc_menu_button(current, "esc_menu_commission_btn", (1400, 960, 2500, 1340), (2262, 1145)),
                post_delay=0.65, box_w=160, box_h=46,
            ),
            timeout=PAGE_TRANSITION_TIMEOUT,
        )
        if st != ScreenState.COMMISSION_PAGE:
            raise RuntimeError("未能进入委托页面。")

        logger.info("打开星协集会的日渡尘影入口。")
        st, frame = self._enter_ridu_from_commissions(frame)

        if st == ScreenState.STAGE_CARDS:
            hdr_txt = " ".join(t for _, _, t, _, _ in self.vision.ocr_roi(frame, (80, 100, 560, 230)))
            if DUNGEON_BRANCH[:2] not in hdr_txt:
                logger.info("返回日渡尘影主页，查找「%s」。", DUNGEON_BRANCH)
                st, frame = self._run_one_way_transition(
                    frame, ScreenState.STAGE_CARDS, {ScreenState.RIDU_HUB},
                    lambda _: self.ctrl.click_ref(2492, 58, post_delay=0.65, box_w=30, box_h=30),
                    timeout=PAGE_TRANSITION_TIMEOUT,
                )

        if st == ScreenState.RIDU_HUB:
            st, frame = self._open_fixed_dungeon_branch()
        if st != ScreenState.STAGE_CARDS:
            raise RuntimeError(f"未能打开「{DUNGEON_STAGE}」，请检查该关卡是否已解锁或当前开放。")

        def locate_stage(current: np.ndarray) -> tuple[int, int] | None:
            # 分左/右两块高分辨率 ROI 扫描，避免整屏 OCR 降采样丢失细罗马数字「I」。
            for roi in ((250, 500, 1200, 1180), (1150, 500, 2350, 1180)):
                for cx, cy, txt, _, _ in self.vision.ocr_roi(current, roi):
                    if self._is_target_stage_title(txt):
                        return cx, cy - 220
            return None

        started = time.perf_counter()
        retry_drag_at = started
        deadline = started + PAGE_TRANSITION_TIMEOUT
        drags = 0
        while locate_stage(frame) is None:
            now = time.perf_counter()
            if now >= deadline:
                raise RuntimeError(f"找不到「{DUNGEON_STAGE}」，请检查该关卡是否已解锁或当前开放。")
            if drags < 3 and now >= retry_drag_at and self.vision.detect_screen_state(frame) == ScreenState.STAGE_CARDS:
                self.ctrl.drag_ref(550, 680, 1950, 680, duration=0.36, post_delay=0.45)
                drags += 1
                retry_drag_at = now + 2.6
            else:
                self.ctrl.sleep(0.15)
            state, frame = self.wait_for_states(
                {ScreenState.STAGE_CARDS}, timeout=max(0, deadline - time.perf_counter()), poll=0.15,
            )
            if state is None:
                raise RuntimeError("查找第一关时未能确认仍在关卡列表。")

        def click_stage(current: np.ndarray) -> None:
            point = self._wait_for_control(
                current, ScreenState.STAGE_CARDS, locate_stage,
                f"找不到「{DUNGEON_STAGE}」，请检查该关卡是否已解锁或当前开放。",
            )
            self.ctrl.click_ref(*point, post_delay=0.65, box_w=150, box_h=240)

        def stage_ready(_: ScreenState, current: np.ndarray) -> bool:
            title, *_ = self.vision.ocr_line(current, (445, 365, 670, 427))
            return self._is_target_stage_title(title) or any(
                self._is_target_stage_title(item[2]) for item in self.vision.ocr_roi(current, (250, 240, 1240, 620))
            )

        st, frame = self._run_one_way_transition(
            frame, ScreenState.STAGE_CARDS, {ScreenState.STAGE_PREP}, click_stage,
            timeout=PAGE_TRANSITION_TIMEOUT, target_ready=stage_ready,
        )
        if st != ScreenState.STAGE_PREP:
            raise RuntimeError(f"未能确认「{DUNGEON_STAGE}」出战准备页，请检查关卡是否已解锁。")

        st, frame = self._run_one_way_transition(
            frame, ScreenState.STAGE_PREP, {ScreenState.STAGE_PRESET_LIST},
            lambda _: self.ctrl.click_ref(1572, 1207, post_delay=0.55, box_w=135, box_h=40),
            timeout=PAGE_TRANSITION_TIMEOUT,
        )
        if st != ScreenState.STAGE_PRESET_LIST:
            raise RuntimeError("未能打开预设编队抽屉。")

        target_num = self._select_stage_preset_team(frame)
        state, frame = self.wait_for_states({ScreenState.STAGE_PREP}, timeout=PAGE_TRANSITION_TIMEOUT, ready=stage_ready)
        if state != ScreenState.STAGE_PREP:
            raise RuntimeError("选择预设小队后未返回出战准备页。")
        logger.info("开始挑战。关卡=%s 预设小队=%d", DUNGEON_STAGE, target_num)
        dungeon_entry_states = {
            ScreenState.DUNGEON_BUFF_BANNER,
            ScreenState.DUNGEON_PRE_COMBAT,
            ScreenState.DUNGEON_COMBAT,
            ScreenState.DUNGEON_RESULTS,
            ScreenState.DUNGEON_DEFEAT,
        }
        state, frame = self._run_one_way_transition(
            frame, ScreenState.STAGE_PREP,
            dungeon_entry_states | {ScreenState.TEAM_EXIT_DIALOG},
            lambda _: self.ctrl.click_ref(2021, 1207, post_delay=0.8, box_w=250, box_h=44), timeout=SCENE_LOAD_TIMEOUT,
        )
        if state == ScreenState.TEAM_EXIT_DIALOG:
            logger.info("检测到「当前编队未满」确认弹窗，点击确认开始挑战。")
            state, _ = self._run_one_way_transition(
                frame, ScreenState.TEAM_EXIT_DIALOG,
                dungeon_entry_states,
                lambda _: self.ctrl.click_ref(1677, 882, post_delay=0.8, box_w=170, box_h=38), timeout=SCENE_LOAD_TIMEOUT,
            )
        if state is None:
            raise RuntimeError("点击开始挑战后未能确认进入副本。")

    def _locate_esc_menu_button(
        self,
        frame: np.ndarray,
        template_name: str,
        roi: tuple[int, int, int, int],
        fallback: tuple[int, int],
    ) -> tuple[int, int]:
        try:
            score, point = self.vision.match_ui_template(frame, template_name, roi)
            if isinstance(score, (int, float)) and score >= 0.72 and point is not None:
                return int(point[0]), int(point[1])
        except Exception:
            pass
        return fallback

    def _open_fixed_dungeon_branch(self) -> tuple[Optional[ScreenState], np.ndarray]:
        # 日渡尘影标题会先于副本卡片和点击区域就位。
        self.ctrl.sleep(0.75)
        state, frame = self.wait_for_states({ScreenState.RIDU_HUB, ScreenState.STAGE_CARDS}, timeout=3.0)
        if state != ScreenState.RIDU_HUB:
            return state, frame

        def click_branch(current: np.ndarray) -> None:
            point = (520, 780)
            try:
                # 先扫左侧经典卡位（命中则点已验证稳定的卡片中心 (520, 780)），再扫居中卡位（适配未解锁限时深渊）。
                for roi in ((180, 420, 1100, 1180), (980, 420, 1700, 1180)):
                    found = False
                    for cx, cy, txt, conf, _ in self.vision.ocr_roi(current, roi):
                        norm = "".join(txt.split()).translate(str.maketrans("圆寰1l|！!Ⅰ", "圜圜IIIIII"))
                        if conf >= 0.60 and DUNGEON_BRANCH[:2] in norm and not re.search(r"[I23456789V]+$", norm):
                            point = (520, 780) if cx < 1050 else (cx, cy)
                            found = True
                            break
                    if found:
                        break
            except Exception:
                pass
            self.ctrl.click_ref(*point, jitter=False, post_delay=0.40)

        return self._run_one_way_transition(
            frame, ScreenState.RIDU_HUB, {ScreenState.STAGE_CARDS},
            click_branch,
            timeout=PAGE_TRANSITION_TIMEOUT,
        )

    @staticmethod
    def _is_target_stage_title(text: str) -> bool:
        normalized = "".join(text.split()).translate(str.maketrans("圆寰1l|！!Ⅰ", "圜圜IIIIII"))
        return normalized == f"{DUNGEON_BRANCH}I"

    def _select_stage_preset_team(self, frame: np.ndarray) -> int:
        target_num = int(self.cfg.get("team_preset_number", 10))
        for attempt in range(3):
            row, frame = self._find_preset_row(frame, ScreenState.STAGE_PRESET_LIST, target_num)
            if self.vision.is_stage_preset_row_selected(frame, row):
                state, _ = self._run_one_way_transition(
                    frame, ScreenState.STAGE_PRESET_LIST, {ScreenState.STAGE_PREP},
                    lambda _: self.ctrl.click_ref(2490, 58, jitter=False, post_delay=0.35),
                    timeout=PAGE_TRANSITION_TIMEOUT,
                )
                if state == ScreenState.STAGE_PREP:
                    return target_num
                break
            if attempt == 2:
                break
            self.ctrl.click_ref(993, row, jitter=False, post_delay=0.55)

            def selection_visible(state: ScreenState, current: np.ndarray) -> bool:
                if state == ScreenState.STAGE_PREP:
                    return True
                current_row = self.vision.read_team_preset_rows(current).get(target_num)
                return current_row is not None and self.vision.is_stage_preset_row_selected(current, current_row)

            state, frame = self.wait_for_states(
                {ScreenState.STAGE_PRESET_LIST, ScreenState.STAGE_PREP}, timeout=3.0, poll=0.15,
                ready=selection_visible,
            )
            if state is None:
                state, frame = self.wait_for_states(
                    {ScreenState.STAGE_PRESET_LIST, ScreenState.STAGE_PREP}, timeout=7.0, poll=0.15,
                )
            if state == ScreenState.STAGE_PREP:
                state, frame = self._run_one_way_transition(
                    frame, ScreenState.STAGE_PREP, {ScreenState.STAGE_PRESET_LIST},
                    lambda _: self.ctrl.click_ref(1572, 1207, post_delay=0.55, box_w=135, box_h=40),
                    timeout=PAGE_TRANSITION_TIMEOUT,
                )
            if state != ScreenState.STAGE_PRESET_LIST:
                break
        raise RuntimeError(f"未能确认出战预设已勾选第 {target_num} 小队，已停止开始挑战。")

    # 副本内的技能释放、冷却核对和进度保存。

    def run_dungeon_skill_loop(
        self,
        equipped_tasks: list[KiboFarmTask],
        *,
        drop_empty_slots_on_first_run: bool = False,
    ) -> None:
        total_runs = max(t.needed_runs for t in equipped_tasks)
        names_str = ", ".join(f"NO.{t.meta.no} {t.meta.name}（剩余 {t.needed_runs} 次）" for t in equipped_tasks)
        logger.info("开始副本刷取。计划轮次=%d 奇波=%s", total_runs, names_str)

        next_break_at = random.randint(6, 11)
        remaining = [task.needed_runs for task in equipped_tasks]
        missed_streak = [0] * len(equipped_tasks)
        stalled = 0

        while any(remaining):
            run_idx = total_runs - max(remaining) + 1
            self._emit_status(
                "刷奇波技能",
                "下方显示每只奇波已释放的次数。",
                current_batch=equipped_tasks,
                run_idx=run_idx,
                total_runs=total_runs,
            )
            logger.info("开始副本轮次。轮次=%d/%d", run_idx, total_runs)
            confirmed = 0
            cast_slots_this_round: set[int] = set()
            reached_results = False
            defeated = False
            downed = False
            try:
                self._wait_for_dungeon_spawn_ready()
                self._walk_forward_until_combat()

                for slot_idx, task in enumerate(equipped_tasks):
                    if not remaining[slot_idx]:
                        continue
                    try:
                        self._switch_to_character(slot_idx)
                        cast_confirmed = self._cast_kibo_skill_verified(slot_idx)
                    except PartyMemberDown:
                        downed = True
                        self._emit_status("角色倒地", "正在结束当前轮并准备重新挑战。", current_batch=equipped_tasks)
                        break
                    if not cast_confirmed:
                        continue
                    cast_slots_this_round.add(slot_idx)
                    remaining[slot_idx] -= 1
                    confirmed += 1
                    task.current_casts += 1
                    rec = self.dex_store.records.get(task.meta.no)
                    if rec is not None:
                        rec["current_casts"] = task.current_casts
                        if task.current_casts >= 50:
                            rec["is_completed"] = True

                if drop_empty_slots_on_first_run and confirmed > 0:
                    for slot_idx in range(len(remaining)):
                        if remaining[slot_idx] <= 0:
                            continue
                        if slot_idx in cast_slots_this_round:
                            missed_streak[slot_idx] = 0
                        else:
                            missed_streak[slot_idx] += 1
                            if missed_streak[slot_idx] >= 2 and equipped_tasks[slot_idx].current_casts == 0:
                                remaining[slot_idx] = 0
                                logger.info("半自动模式：第 %d 号位连续 2 轮未检测到可用奇波技能，后续轮次跳过该位置。", slot_idx + 1)

                self.ctrl.human_pause(base=0.28)
                if not downed and any(remaining) and (
                    run_idx == next_break_at or random.random() < self.ctrl.prof["micro_break_prob"] * 0.5
                ):
                    self.ctrl.sleep(random.uniform(1.3, 3.1))
                    next_break_at = run_idx + random.randint(6, 11)
                pause_frame = self._open_pause_menu()
            except DungeonDefeatReached:
                defeated = True
            except DungeonResultsReached:
                reached_results = True
            finally:
                if confirmed:
                    self.dex_store.save()

            stalled = 0 if confirmed else stalled + 1
            retry = any(remaining) and stalled < 3
            if defeated:
                self._emit_status("挑战失败", "正在重新挑战。" if retry else "正在退出挑战。", current_batch=equipped_tasks)
                self._handle_dungeon_defeat(retry)
            elif reached_results:
                detail = "正在返回并重进同一关卡。" if retry else "正在退出结算页。"
                self._emit_status("副本结算", detail, current_batch=equipped_tasks)
                self._return_from_dungeon_results()
                if retry:
                    self.enter_dungeon_with_preset_team(current_batch=equipped_tasks)
            elif retry:
                state, _ = self._run_one_way_transition(
                    pause_frame, ScreenState.DUNGEON_PAUSE, {ScreenState.DUNGEON_BUFF_BANNER, ScreenState.DUNGEON_PRE_COMBAT},
                    lambda _: self.ctrl.click_ref(1344, 978, post_delay=0.75, box_w=175, box_h=38), timeout=SCENE_LOAD_TIMEOUT,
                )
                if state is None:
                    raise RuntimeError("点击重新挑战后未能确认回到副本起点。")
            else:
                state, _ = self._run_one_way_transition(
                    pause_frame, ScreenState.DUNGEON_PAUSE,
                    {ScreenState.STAGE_CARDS, ScreenState.RIDU_HUB, ScreenState.STAGE_PREP, ScreenState.OVERWORLD},
                    lambda _: self.ctrl.click_ref(708, 979, post_delay=0.75, box_w=38, box_h=38), timeout=SCENE_LOAD_TIMEOUT,
                )
                if state is None:
                    raise RuntimeError("点击退出关卡后未能确认已离开副本。")

            if stalled >= 3:
                raise RuntimeError("连续三次进场未确认任何奇波技能释放，已停止刷取。")

        self.return_to_overworld()
        self.ctrl.sleep(random.uniform(1.5, 3.2))

    def _return_from_dungeon_results(self) -> None:
        state, frame = self.wait_for_states({ScreenState.DUNGEON_RESULTS}, timeout=8.0)
        if state != ScreenState.DUNGEON_RESULTS:
            raise RuntimeError("未能确认副本结算页。")
        def locate_return(current: np.ndarray) -> tuple[int, int] | None:
            score, button = self.vision.match_dungeon_results_return(current)
            return button if score > 0.80 else None

        def click_return(current: np.ndarray) -> None:
            point = self._wait_for_control(
                current, ScreenState.DUNGEON_RESULTS, locate_return, "副本结算页未找到「返回」按钮。",
            )
            self.ctrl.click_ref(*point, jitter=False, post_delay=0.45)

        state, _ = self._run_one_way_transition(
            frame, ScreenState.DUNGEON_RESULTS,
            {ScreenState.STAGE_CARDS, ScreenState.RIDU_HUB, ScreenState.STAGE_PREP, ScreenState.OVERWORLD},
            click_return, timeout=SCENE_LOAD_TIMEOUT,
        )
        if state is None:
            raise RuntimeError("点击结算页「返回」后，未能确认已离开副本。")

    def _handle_dungeon_defeat(self, retry: bool) -> None:
        source = ScreenState.DUNGEON_DEFEAT
        state, frame = self.wait_for_states({source}, timeout=8.0)
        if state != source:
            raise RuntimeError("未能确认挑战失败页。")
        targets = {ScreenState.DUNGEON_BUFF_BANNER, ScreenState.DUNGEON_PRE_COMBAT} if retry else {
            ScreenState.STAGE_CARDS, ScreenState.RIDU_HUB, ScreenState.STAGE_PREP, ScreenState.OVERWORLD,
        }
        state, _ = self._run_one_way_transition(
            frame, source, targets,
            lambda _: self.ctrl.click_ref(1555 if retry else 1006, 1066, jitter=False, post_delay=0.75), timeout=SCENE_LOAD_TIMEOUT,
        )
        if state is None:
            raise RuntimeError("挑战失败页的操作未能完成。")

    def _confirm_dungeon_results(self) -> bool:
        """二次复核确实停留在副本结算页，避免单帧转场光效误触发结算退出。"""
        self.ctrl.sleep(0.25)
        frame = self.grab_frame()
        return self.vision.detect_screen_state(frame) == ScreenState.DUNGEON_RESULTS

    def _wait_for_dungeon_spawn_ready(self, timeout: float = 45.0) -> None:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            frame = self.grab_frame()
            st = self.vision.detect_screen_state(frame)
            if st == ScreenState.DUNGEON_DEFEAT:
                raise DungeonDefeatReached
            if st == ScreenState.DUNGEON_RESULTS and self._confirm_dungeon_results():
                raise DungeonResultsReached
            if st == ScreenState.DUNGEON_BUFF_BANNER:
                self.ctrl.click_ref(1280, 960, post_delay=0.55, box_w=680, box_h=260)
                continue
            if st in {ScreenState.DUNGEON_PRE_COMBAT, ScreenState.DUNGEON_COMBAT}:
                self.ctrl.human_pause(base=0.22)
                return
            self.ctrl.sleep(0.28)
        raise RuntimeError("等待副本加载进场超时。")

    def _walk_forward_until_combat(self, max_walk_sec: float = 4.8) -> None:
        for walk_attempt, walk_budget in enumerate((max_walk_sec, min(3.2, max_walk_sec))):
            frame = self.grab_frame()
            if self.vision.is_dungeon_defeat(frame):
                raise DungeonDefeatReached
            if self.vision.is_dungeon_results(frame) and self._confirm_dungeon_results():
                raise DungeonResultsReached
            if self.vision.is_dungeon_combat_active(frame):
                return
            if self.vision.detect_screen_state(frame) == ScreenState.DUNGEON_BUFF_BANNER:
                self.ctrl.click_ref(1280, 960, post_delay=0.45, box_w=680, box_h=260)
                continue

            use_sprint = random.random() < 0.52
            sprint_at = random.uniform(0.22, 0.58)
            sprint_done = False

            use_strafe = walk_attempt == 0 and random.random() < 0.28
            strafe_key = random.choice(["a", "d"])
            strafe_at = random.uniform(0.45, 1.05)
            strafe_done = False
            repress_done = False
            combat_triggered = False

            self.ctrl.key_down(self.hk_forward)
            try:
                start = time.perf_counter()
                while True:
                    elapsed = time.perf_counter() - start
                    if elapsed >= walk_budget:
                        break
                    if use_sprint and not sprint_done and elapsed >= sprint_at:
                        self.ctrl.press_key(self.hk_sprint, hold=random.uniform(0.05, 0.10), post_delay=0.02)
                        sprint_done = True
                    if use_strafe and not strafe_done and elapsed >= strafe_at:
                        self.ctrl.press_key(strafe_key, hold=random.uniform(0.055, 0.105), post_delay=0.02)
                        strafe_done = True
                    if not repress_done and elapsed >= min(2.3, walk_budget * 0.5):
                        # 若进场首帧吞掉了 W 按下事件，中途刷新一次按住状态
                        self.ctrl.key_up(self.hk_forward)
                        self.ctrl.sleep(0.06)
                        self.ctrl.key_down(self.hk_forward)
                        repress_done = True

                    self.ctrl.sleep(random.uniform(0.11, 0.17))
                    frame = self.grab_frame()
                    if self.vision.is_dungeon_defeat(frame):
                        raise DungeonDefeatReached
                    if self.vision.is_dungeon_results(frame) and self._confirm_dungeon_results():
                        raise DungeonResultsReached
                    if self.vision.detect_screen_state(frame) == ScreenState.DUNGEON_BUFF_BANNER:
                        self.ctrl.key_up(self.hk_forward)
                        self.ctrl.click_ref(1280, 960, post_delay=0.45, box_w=680, box_h=260)
                        self.ctrl.key_down(self.hk_forward)
                        continue
                    if self.vision.is_dungeon_combat_active(frame):
                        self.ctrl.sleep(self.ctrl.human_delay(base=0.14, spread=0.30))
                        combat_triggered = True
                        break
            finally:
                self.ctrl.key_up(self.hk_forward)
            if combat_triggered:
                break
            if walk_attempt == 0:
                logger.info("首次前进尚未检测到进入战斗，尝试补走一次。")
                self.ctrl.sleep(0.15)
        self.ctrl.human_pause(base=0.22)

    def _switch_to_character(self, slot_idx: int) -> None:
        key = self.hk_chars[slot_idx]
        for attempt in range(7):
            self._wait_for_skill_frame()
            self.ctrl.press_key(key, post_delay=0.0)
            if attempt == 0 and random.random() < self.ctrl.prof["double_tap_prob"]:
                self.ctrl.sleep(random.uniform(0.075, 0.130))
                self.ctrl.press_key(key, post_delay=0.0)
            self.ctrl.human_pause(base=0.26)
            frame = self._wait_for_skill_frame()
            ready, _ = self.vision.is_kibo_skill_q_ready(frame)
            if ready:
                return
        logger.warning("切换角色后未识别到技能就绪。角色槽=%d", slot_idx + 1)

    def _wait_for_skill_frame(self) -> np.ndarray:
        def _ready(st: ScreenState, _f: np.ndarray) -> bool:
            return st != ScreenState.DUNGEON_RESULTS or self._confirm_dungeon_results()

        state, frame = self.wait_for_states(
            {ScreenState.DUNGEON_COMBAT, ScreenState.DUNGEON_RESULTS, ScreenState.DUNGEON_DEFEAT},
            timeout=12.0,
            ready=_ready,
        )
        if state == ScreenState.DUNGEON_DEFEAT:
            raise DungeonDefeatReached
        if state == ScreenState.DUNGEON_RESULTS:
            raise DungeonResultsReached
        if state != ScreenState.DUNGEON_COMBAT:
            raise RuntimeError("等待战斗界面或副本结算超时。")
        if self.vision.read_downed_party_slots(frame):
            raise PartyMemberDown
        return frame

    def _cast_kibo_skill_verified(self, slot_idx: int) -> bool:
        ready, _ = self.vision.is_kibo_skill_q_ready(self._wait_for_skill_frame())
        if not ready:
            self.ctrl.sleep(0.15)
            ready, _ = self.vision.is_kibo_skill_q_ready(self._wait_for_skill_frame())
            if not ready:
                return False
        for attempt in range(7):
            self.ctrl.press_key(self.hk_skill, post_delay=0.0)
            if attempt == 0 and random.random() < self.ctrl.prof["double_tap_prob"]:
                self.ctrl.sleep(random.uniform(0.080, 0.140))
                self.ctrl.press_key(self.hk_skill, post_delay=0.0)
            self.ctrl.human_pause(base=0.30)
            frame = self._wait_for_skill_frame()
            ready, ratio = self.vision.is_kibo_skill_q_ready(frame)
            if not ready:
                logger.debug("检测到奇波技能进入冷却。角色槽=%d 技能图标高亮比=%.3f", slot_idx + 1, ratio)
                return True
        logger.warning("重试后仍未检测到技能进入冷却。角色槽=%d", slot_idx + 1)
        return False

    def _open_pause_menu(self) -> np.ndarray:
        targets = {ScreenState.DUNGEON_PAUSE, ScreenState.DUNGEON_RESULTS, ScreenState.DUNGEON_DEFEAT}
        playable = {ScreenState.DUNGEON_COMBAT, ScreenState.DUNGEON_PRE_COMBAT}
        state, frame = self.wait_for_states(
            targets | playable | {ScreenState.DUNGEON_BUFF_BANNER}, timeout=PAGE_TRANSITION_TIMEOUT,
        )
        if state == ScreenState.DUNGEON_BUFF_BANNER:
            self.ctrl.click_ref(1280, 960, post_delay=0.45, box_w=680, box_h=260)
            state, frame = self.wait_for_states(targets | playable, timeout=PAGE_TRANSITION_TIMEOUT)
        if state in playable:
            state, frame = self._run_one_way_transition(
                frame, state, targets,
                lambda _: self.ctrl.press_key(self.hk_esc, post_delay=0.55),
                timeout=PAGE_TRANSITION_TIMEOUT,
            )
        if state == ScreenState.DUNGEON_DEFEAT:
            raise DungeonDefeatReached
        if state == ScreenState.DUNGEON_RESULTS:
            raise DungeonResultsReached
        if state == ScreenState.DUNGEON_PAUSE:
            return frame
        raise RuntimeError("按 Esc 未能呼出「时序暂停」菜单。")

    # -------------------- 顶层主循环 --------------------

    @staticmethod
    def _is_recoverable_runtime_error(exc: Exception) -> bool:
        msg = str(exc)
        return not any(hint in msg for hint in _NON_RECOVERABLE_ERROR_HINTS)

    def run(self, max_batches: int = 0) -> None:
        batch_no = 0
        consecutive_recoveries = 0
        max_consecutive_recoveries = 2
        self.ctrl.arm_hotkeys()
        try:
            self.dex_store.load()
            if not self.dex_store.has_valid_cache(self.vision.all_kibos):
                logger.info("无有效图鉴缓存，开始全量扫描。")
                self.scan_full_dex_catalog(skip_known_completed=False, restore_window_before_ocr=False)

            if not self.dex_store.last_warehouse_scan_at:
                logger.info("尚无小屋扫描记录，开始首次扫描奇波小屋。")
                summary = self.scan_kibo_warehouse()
                logger.info("首次小屋扫描完成。页数=%d", summary["pages"])

            while True:
                if max_batches > 0 and batch_no >= max_batches:
                    logger.info("已达到组数上限。完成组数=%d", batch_no)
                    self._emit_status("已完成", f"已完成指定的 {max_batches} 组任务")
                    break

                pending = self.dex_store.get_pending_tasks(
                    self.vision.all_kibos,
                    target_casts=self.target_casts,
                    auto_higher_tier=self.auto_higher_tier,
                    extra_runs=self.extra_runs,
                    limit=len(self.vision.all_kibos),
                )
                try:
                    ready_tasks = self._equip_pending_from_warehouse(pending) if pending else []

                    if not ready_tasks:
                        msg = "小屋里未找到可装备的待刷奇波。" if pending else "本次目标已完成。"
                        logger.info(msg)
                        self._emit_status("未找到可用奇波" if pending else "全部完成", msg, current_batch=[])
                        break

                    self.enter_dungeon_with_preset_team(current_batch=ready_tasks)
                    self.run_dungeon_skill_loop(ready_tasks)
                    batch_no += 1
                    consecutive_recoveries = 0
                except RuntimeError as exc:
                    if not self._is_recoverable_runtime_error(exc) or consecutive_recoveries >= max_consecutive_recoveries:
                        raise
                    consecutive_recoveries += 1
                    logger.warning(
                        "本轮执行遇到偶发异常（%s），正在尝试退回大世界并自动续刷 (%d/%d)。",
                        exc, consecutive_recoveries, max_consecutive_recoveries,
                    )
                    self._emit_status(
                        "异常自动恢复",
                        f"遇到偶发中断，正在退回大世界并重试（第 {consecutive_recoveries}/{max_consecutive_recoveries} 次）...",
                    )
                    self.ctrl.release_all_keys()
                    self.return_to_overworld()
                    self.ctrl.sleep(1.5)
                    self.dex_store.load()

        finally:
            self.ctrl.disarm_hotkeys()
            self.ctrl.release_all_keys()
            self.ctrl.clear_stop_latch()

    def run_semi_auto_round(self) -> None:
        """半自动模式：跳过自动换奇波，直接使用指定预设编队中已手动装好的奇波刷一轮。"""
        consecutive_recoveries = 0
        max_consecutive_recoveries = 2
        total_needed = max(1, int(self.target_casts) + int(self.extra_runs))
        semi_tasks = [
            KiboFarmTask(
                meta=KiboMeta(
                    no=f"semi_{idx + 1}",
                    sort_key=float(idx + 1),
                    id=f"semi_{idx + 1}",
                    name=f"{idx + 1}号位奇波",
                    element="",
                    race="",
                    stage="",
                    role="",
                    special=False,
                ),
                current_casts=0,
                goal_casts=int(self.target_casts),
                needed_runs=total_needed,
            )
            for idx in range(3)
        ]
        self.ctrl.arm_hotkeys()
        try:
            self.dex_store.load()
            while True:
                active_tasks = [t for t in semi_tasks if t.needed_runs > 0]
                if not active_tasks:
                    break
                try:
                    self.enter_dungeon_with_preset_team(current_batch=active_tasks)
                    self.run_dungeon_skill_loop(active_tasks, drop_empty_slots_on_first_run=True)
                    preset_num = int((getattr(self, "cfg", None) or {}).get("team_preset_number", 10))
                    logger.info("半自动刷取完成。预设小队=%d 目标次数=%d", preset_num, self.target_casts)
                    self._emit_status("已完成", f"半自动刷取已完成（目标 {self.target_casts} 次）。", current_batch=[])
                    break
                except RuntimeError as exc:
                    if not self._is_recoverable_runtime_error(exc) or consecutive_recoveries >= max_consecutive_recoveries:
                        raise
                    for task in semi_tasks:
                        task.needed_runs = max(0, total_needed - task.current_casts)
                    consecutive_recoveries += 1
                    logger.warning(
                        "半自动刷取遇到偶发异常（%s），正在退回大世界并续刷 (%d/%d)。",
                        exc, consecutive_recoveries, max_consecutive_recoveries,
                    )
                    self._emit_status(
                        "异常自动恢复",
                        f"遇到偶发中断，正在退回大世界并重试（第 {consecutive_recoveries}/{max_consecutive_recoveries} 次）...",
                    )
                    self.ctrl.release_all_keys()
                    self.return_to_overworld()
                    self.ctrl.sleep(1.5)
        finally:
            self.ctrl.disarm_hotkeys()
            self.ctrl.release_all_keys()
            self.ctrl.clear_stop_latch()
