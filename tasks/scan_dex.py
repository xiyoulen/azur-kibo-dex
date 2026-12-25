"""
增量断点持久化星临图志（奇波图鉴）扫描任务 (`DexScanTask`)。

核心改进：
1. 每解析完 1 只奇波立即调用 `store.upsert_record(..., flush=True)` 原子落盘，并自动生成 `auto_dex/NO_*.png` 像素模板；
   即使中途按 F10 停止，已扫过的全部奇波数据 100% 保留；
2. 原生分辨率读取详情页左上角编号名称与右侧生态记录（技能释放次数、等级/六维/星结奖励），1080p 画布极速定位底部卡片条。
"""
from __future__ import annotations

import logging
import re
import time
from typing import Optional

import cv2
import numpy as np

from engine.box import Box, FramePacket, Point
from engine.matcher import OCR_CHAR_NORMALIZE
from engine.runner import NodeOutcome, NodeTask, TaskContext, operation_node
from engine.timer import Timer
from engine.ui_log import ui_log
from game.catalog import KiboCatalog
from game.kibo_matcher import CoarseToFineKiboMatcher
from game.pages import return_to_world_or_homeland
from game.store import ProgressStore

logger = logging.getLogger("azur.scan_dex")

# 1920×1080 图鉴 3×7 网格卡片编号中心坐标
DEX_COL_NO_X_1080 = (179, 421, 662, 903, 1144, 1385, 1625)
DEX_ROW_NO_Y_1080 = (164, 446, 730)


def find_unlocked_dex_grid_cards_1080(frame: FramePacket) -> list[Point]:
    """0.3ms 检测图鉴网格页所有带右上角青色徽章的已解锁卡片点击点。"""
    c = frame.canvas_1080
    points: list[Point] = []
    for cy in DEX_ROW_NO_Y_1080:
        for cx in DEX_COL_NO_X_1080:
            bx1, by1 = max(0, cx + 90), max(0, cy - 26)
            bx2, by2 = min(1920, cx + 158), min(1080, cy + 30)
            badge = c[by1:by2, bx1:bx2]
            if badge.size == 0:
                continue
            hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
            cyan_ratio = float(((hsv[:, :, 0] >= 78) & (hsv[:, :, 0] <= 108) & (hsv[:, :, 1] > 65)).mean())
            if cyan_ratio >= 0.10:
                points.append(Point.from_1080p(cx + 56, cy + 94, name="dex_unlocked_card"))
    return points


def inspect_dex_detail_bottom_strip_1080(
    frame: FramePacket,
    *,
    include_right_edge: bool = False,
) -> tuple[Optional[int], list[int]]:
    """
    1920×1080 画布下解析图鉴详情页底部横向卡片滚轴：
    返回 `(gold_selected_cx_1080, unlocked_click_xs_1080)`。
    """
    c = frame.canvas_1080
    x_min, x_max_gold = 352, 1594
    top_b = cv2.cvtColor(c[860:880, x_min:x_max_gold], cv2.COLOR_BGR2HSV)
    bot_b = cv2.cvtColor(c[1006:1031, x_min:x_max_gold], cv2.COLOR_BGR2HSV)
    top_gold = ((top_b[:, :, 0] >= 12) & (top_b[:, :, 0] <= 32) & (top_b[:, :, 1] > 55) & (top_b[:, :, 2] > 170)).astype(np.uint8)
    bot_gold = ((bot_b[:, :, 0] >= 12) & (bot_b[:, :, 0] <= 32) & (bot_b[:, :, 1] > 55) & (bot_b[:, :, 2] > 170)).astype(np.uint8)

    gold_xs = np.flatnonzero((top_gold.sum(axis=0) >= 2) & (bot_gold.sum(axis=0) >= 2))
    gold_cx: Optional[int] = None
    if gold_xs.size > 0:
        runs = np.split(gold_xs, np.flatnonzero(np.diff(gold_xs) > 9) + 1)
        border = max(runs, key=len)
        if len(border) >= 18:
            g_left, g_right = int(border[0]), int(border[-1])
            if g_left <= 6 and (g_right - g_left) < 94:
                gold_cx = g_right + x_min - 66
            else:
                gold_cx = x_min + (g_left + g_right) // 2

    x_max_badge = 1594 if include_right_edge else 1566
    max_click_x = 1560 if include_right_edge else 1530
    strip_top = cv2.cvtColor(c[868:920, x_min:x_max_badge], cv2.COLOR_BGR2HSV)
    cyan_m = (((strip_top[:, :, 0] >= 78) & (strip_top[:, :, 0] <= 108) & (strip_top[:, :, 1] > 65)).astype(np.uint8)) * 255
    cyan_m = cv2.morphologyEx(cyan_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(cyan_m)

    raw_xs: list[int] = []
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 180:
            bx = int(round(float(centroids[i][0]) + x_min))
            raw_xs.append(max(369, min(max_click_x, bx - 36)))
    raw_xs.sort()

    click_xs: list[int] = []
    for cx in raw_xs:
        if not click_xs or abs(cx - click_xs[-1]) >= 71:
            click_xs.append(cx)
    return gold_cx, click_xs


class DexScanTask(NodeTask):
    task_name = "scan_dex"

    def __init__(
        self,
        ctx: TaskContext,
        catalog: KiboCatalog,
        store: ProgressStore,
        kibo_matcher: CoarseToFineKiboMatcher,
        *,
        skip_known_completed: bool = True,
    ) -> None:
        self.catalog = catalog
        self.store = store
        self.kibo_matcher = kibo_matcher
        self.skip_known_completed = skip_known_completed
        self.scanned_nos: set[str] = set()
        super().__init__(ctx)

    @operation_node("enter_first_unlocked_detail", timeout_sec=35.0, is_start=True)
    def enter_first_unlocked_detail(self) -> NodeOutcome:
        self.ctx.emit_status("扫描星临图志", "正在打开星临图志首页...")
        ui_log("正在打开星临图志扫描已获取奇波...")
        frame = self.ctx.goto("DEX_GRID", timeout_sec=22.0)

        # 确保拉回图鉴顶部第一行 (NO.1)，兼容上次从详情页退回导致的列表下移
        for _ in range(2):
            self.ctx.input.drag(Point.from_1080p(960, 260), Point.from_1080p(960, 840), duration=0.26, post_delay=0.25)
        frame = self.ctx.grab()

        max_pages = int(self.ctx.config.get("max_dex_pages", 16))
        for _ in range(max_pages):
            cards = find_unlocked_dex_grid_cards_1080(frame)
            if cards:
                self.ctx.click(cards[0], name="open_first_dex_detail", frame=frame, jitter=False, post_delay=0.55)
                self.ctx.goto("DEX_DETAIL", timeout_sec=8.0)
                return NodeOutcome.next("scan_detail_strip")
            self.ctx.input.drag(Point.from_1080p(960, 820), Point.from_1080p(960, 260), duration=0.32, post_delay=0.35)
            frame = self.ctx.grab()

        return NodeOutcome.fail("在星临图志中未检测到任何已解锁奇波卡片。")

    def _advance_detail_strip(
        self,
        frame: FramePacket,
        gold_cx: Optional[int],
        click_xs: list[int],
        *,
        tag_no: Optional[str],
        at_right_end: bool,
        stale_drags: int,
        same_card_streak: int = 0,
    ) -> tuple[bool, bool, int]:
        """在底部滚轴中点击当前选中卡右侧紧邻的下一张已解锁卡片；若连续未切换则自动偏置重击或强制左滑滚轴，彻底杜绝尾端回弹死循环。"""
        force_drag = same_card_streak >= 2 and not at_right_end
        if same_card_streak >= 4 or (same_card_streak >= 2 and at_right_end):
            return False, True, stale_drags

        next_x: Optional[int] = None
        if not force_drag:
            if gold_cx is not None:
                right_candidates = [x for x in click_xs if x > gold_cx + 52]
                if right_candidates:
                    if same_card_streak == 1 and len(right_candidates) >= 2 and (right_candidates[0] - gold_cx) < 88:
                        next_x = right_candidates[1]
                    elif same_card_streak == 1:
                        next_x = max(369, right_candidates[0] - 14)
                    else:
                        next_x = right_candidates[0]
            elif click_xs and same_card_streak == 0:
                next_x = click_xs[0]

        if next_x is not None:
            prev_title = self._quick_title_signature(frame)
            card_tag = f"next_dex_card_from_{tag_no or len(self.scanned_nos)}"
            self.ctx.click(Point.from_1080p(next_x, 948, name=card_tag), frame=frame, jitter=False, post_delay=0.22)
            self._wait_title_changed(prev_title)
            return True, at_right_end, 0

        if at_right_end:
            return False, at_right_end, stale_drags

        before_strip = frame.canvas_1080[865:1025, 360:1580].copy()
        self.ctx.input.drag(
            Point.from_1080p(1440, 948),
            Point.from_1080p(540, 948),
            duration=0.34,
            hold_end=0.12,
            post_delay=0.52,
        )
        after_frame = self.ctx.grab()
        after_strip = after_frame.canvas_1080[865:1025, 360:1580]
        diff = float(np.abs(after_strip.astype(np.int16) - before_strip.astype(np.int16)).mean())
        after_gold_cx, _ = inspect_dex_detail_bottom_strip_1080(after_frame, include_right_edge=True)
        gold_unmoved = (
            gold_cx is not None
            and after_gold_cx is not None
            and abs(after_gold_cx - gold_cx) <= 36
        )
        if diff < 4.5 or gold_unmoved:
            stale_drags += 1
            if stale_drags >= 2:
                at_right_end = True
        else:
            stale_drags = 0
        return True, at_right_end, stale_drags

    @operation_node("scan_detail_strip", timeout_sec=420.0, max_retries=1)
    def scan_detail_strip(self) -> NodeOutcome:
        at_right_end = False
        stale_drags = 0
        last_card_key: Optional[tuple[Optional[str], int]] = None
        same_card_streak = 0

        while True:
            self.ctx.check_stop()
            frame = self.ctx.grab()
            if self.ctx.navigator.detect_page_name(frame, self.ctx.matcher) != "DEX_DETAIL":
                frame = self.ctx.goto("DEX_DETAIL", timeout_sec=8.0)

            gold_cx, click_xs = inspect_dex_detail_bottom_strip_1080(frame, include_right_edge=at_right_end)
            parsed_no = self._parse_and_persist_current_detail(frame, gold_cx)
            cur_card_key = (parsed_no, (gold_cx // 24) if gold_cx is not None else -1)
            if cur_card_key == last_card_key:
                same_card_streak += 1
            else:
                last_card_key = cur_card_key
                same_card_streak = 0

            if parsed_no:
                if parsed_no not in self.catalog.by_no:
                    logger.info("遇到超出当前奇波词表的编号 %s，安全跳过该卡并继续扫描后续卡片。", parsed_no)
                    keep_going, at_right_end, stale_drags = self._advance_detail_strip(
                        frame,
                        gold_cx,
                        click_xs,
                        tag_no=parsed_no,
                        at_right_end=at_right_end,
                        stale_drags=stale_drags,
                        same_card_streak=same_card_streak,
                    )
                    if not keep_going:
                        break
                    continue

                prev_cnt = len(self.scanned_nos)
                self.scanned_nos.add(parsed_no)
                cur_cnt = len(self.scanned_nos)
                self.ctx.emit_status(
                    "扫描星临图志",
                    f"已实时保存 {cur_cnt} 只已获取奇波（当前 NO.{parsed_no}）...",
                )
                if cur_cnt > prev_cnt and (cur_cnt == 1 or cur_cnt % 25 == 0):
                    meta = self.catalog.by_no.get(parsed_no)
                    label = f"NO.{parsed_no} {meta.name}" if meta else f"NO.{parsed_no}"
                    ui_log(f"图鉴扫描进度：已记录 {cur_cnt} 种奇波（当前 {label}）")

            keep_going, at_right_end, stale_drags = self._advance_detail_strip(
                frame,
                gold_cx,
                click_xs,
                tag_no=parsed_no,
                at_right_end=at_right_end,
                stale_drags=stale_drags,
                same_card_streak=same_card_streak,
            )
            if not keep_going:
                break

        # 将词表中未在本次（或历史已拥有记录）中出现的奇波补齐为未拥有，完成完整图鉴闭环
        default_tgt = int(self.ctx.config.get("target_skill_casts", 50))
        for km in self.catalog.all_kibos:
            if km.no not in self.store.records:
                self.store.upsert_record(km.no, km.name, owned=False, displayed_target=default_tgt)
        self.store.dex_scan_completed = True
        self.store.last_scan_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.store.save()
        return NodeOutcome.next("return_from_dex")

    @operation_node("return_from_dex", timeout_sec=40.0)
    def return_from_dex(self) -> NodeOutcome:
        return_to_world_or_homeland(self.ctx, timeout_sec=35.0)
        summary = {"scanned_owned": len(self.scanned_nos)}
        self.ctx.emit_status("图鉴扫描完成", f"共记录并保存 {len(self.scanned_nos)} 只已获取奇波。")
        ui_log(f"星临图志扫描完成：共记录 {len(self.scanned_nos)} 种已获取奇波。")
        return NodeOutcome.done("图鉴扫描完成", data=summary)

    def _quick_title_signature(self, frame: FramePacket) -> np.ndarray:
        return frame.luma_1080[219:282, 64:454].copy()

    def _wait_title_changed(self, prev_sig: np.ndarray) -> None:
        timer = Timer(1.6, count=4).start()
        while not timer.reached():
            cur = self._quick_title_signature(self.ctx.grab())
            if float(np.abs(cur.astype(np.int16) - prev_sig.astype(np.int16)).mean()) >= 4.0:
                return
            self.ctx.sleep(0.06)

    def _parse_and_persist_current_detail(self, frame: FramePacket, gold_cx_1080: Optional[int]) -> Optional[str]:
        # 1. 原生分辨率读取左上角 `NO.xxx 奇波名` (1440p: 85..605, 292..376 -> 1080p: 64..454, 219..282)
        title_box = Box.from_1080p(64, 219, 454, 282, name="dex_detail_title")
        _, norm_title, _ = self.ctx.matcher.ocr_line(frame, title_box)
        no_str, kibo_name = self.catalog.resolve_dex_title(norm_title)
        if no_str not in self.catalog.by_no and not self.catalog.is_number_after_catalog(no_str):
            dets = self.ctx.matcher.ocr_box(frame, title_box)
            joined = " ".join(d.normalized_text for d in dets)
            no_str, kibo_name = self.catalog.resolve_dex_title(joined)

        if not no_str:
            return None
        if no_str not in self.catalog.by_no:
            return no_str

        # 自动缓存 90px RGBA 像素小人模板（零额外交互开销）
        if gold_cx_1080 is not None and 412 <= gold_cx_1080 <= 1534:
            sp_patch = frame.canvas_1080[914:1022, gold_cx_1080 - 60 : gold_cx_1080 + 60].copy()
            self.kibo_matcher.cache_sprite_from_dex_card(sp_patch, no_str)

        # 若开启跳过已完成且本地已是 50 次完成态，直接跳过右侧生态记录 OCR！
        existing = self.store.records.get(no_str)
        target_casts = int(self.ctx.config.get("target_skill_casts", 50))
        if (
            self.skip_known_completed
            and existing
            and existing.get("owned")
            and self.store.is_record_completed(existing, max(50, target_casts))
        ):
            return no_str

        # 2. 解析右侧生态记录第一栏（技能释放次数）
        # 1440p records_crop=(1778..2375, 580..1050) -> 1080p=(1334..1781, 435..788)
        gold_patch = frame.canvas_1080[446:498, 1695:1748]
        gold_sat = float(cv2.cvtColor(gold_patch, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) if gold_patch.size else 0.0

        _, line_bot, _ = self.ctx.matcher.ocr_line(frame, Box.from_1080p(1448, 470, 1609, 503, name="dex_skill_bot"))
        is_done = False
        curr_casts = 0
        disp_target = 50

        if gold_sat >= 38.0:
            tm = re.search(r"(\d+)\s*次", line_bot)
            disp_target = int(tm.group(1)) if tm else 50
            curr_casts = disp_target
            is_done = True
        else:
            fm = re.search(r"(\d+)\s*/\s*(\d+)", line_bot)
            if fm:
                curr_casts, disp_target = int(fm.group(1)), int(fm.group(2))
            else:
                _, line_top, _ = self.ctx.matcher.ocr_line(frame, Box.from_1080p(1448, 444, 1759, 474, name="dex_skill_top"))
                joined = f"{line_top} {line_bot}".translate(OCR_CHAR_NORMALIZE)
                fm2 = re.search(r"(\d+)\s*/\s*(\d+)", joined)
                tm2 = re.search(r"(\d+)\s*次", joined)
                disp_target = int(tm2.group(1)) if tm2 else 50
                if fm2:
                    curr_casts = int(fm2.group(1))
                    disp_target = max(disp_target, int(fm2.group(2)))
                elif gold_sat >= 38.0:
                    is_done = True
                    curr_casts = disp_target

        rewards = self._read_reward_progress(frame)
        self.store.upsert_record(
            no=no_str,
            name=kibo_name,
            owned=True,
            is_completed=is_done,
            current_casts=curr_casts,
            displayed_target=disp_target,
            reward_progress=rewards,
            flush=True,
        )
        return no_str

    def _read_reward_progress(self, frame: FramePacket) -> dict[str, str]:
        rewards: dict[str, str] = {}
        for key, box_1080, max_val, badge_y_1080 in (
            ("level", (1448, 566, 1551, 595), 999, 565),
            ("potential", (1448, 673, 1520, 701), 6, 661),
        ):
            _, txt, _ = self.ctx.matcher.ocr_line(frame, Box.from_1080p(*box_1080))
            m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
            if m:
                c, t = int(m.group(1)), int(m.group(2))
                if 0 < t <= max_val and c <= t:
                    rewards[key] = f"{c}/{t}"
                    continue
            badge = cv2.cvtColor(
                frame.canvas_1080[badge_y_1080 - 13 : badge_y_1080 + 13, 1346:1382],
                cv2.COLOR_BGR2HSV,
            )
            if badge.size and float((cv2.inRange(badge, (38, 90, 115), (88, 255, 255)) > 0).mean()) >= 0.045:
                rewards[key] = "已完成"

        _, bond_txt, bond_conf = self.ctx.matcher.ocr_line(frame, Box.from_1080p(1605, 745, 1774, 781))
        rem = re.search(r"还可获取\s*([0-5])\s*次", bond_txt)
        if rem and bond_conf >= 0.62:
            rewards["bond"] = f"{5 - int(rem.group(1))}/5"
        else:
            _, done_txt, done_conf = self.ctx.matcher.ocr_line(frame, Box.from_1080p(1439, 744, 1706, 783))
            if done_conf >= 0.62 and "全部领取完成" in done_txt:
                rewards["bond"] = "5/5"
        return rewards
