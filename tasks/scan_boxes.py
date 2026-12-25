"""
零卸宠无损扫描奇波小屋任务 (`WarehouseScanTask`)。

彻底砍掉 v1 最容易弄乱队伍且报错的「先卸下一只奇波 -> 退出快捷编队 -> 点空位进小屋 -> 扫完再尝试装回原奇波」绕弯逻辑：
直接在「快捷编队」内展开奇波小屋网格翻页抓图，后台线程池用 `CoarseToFineKiboMatcher`（跳过所有空槽）并行盘点，
最后点右上角 `×` 无损退出（绝不点击「确认编队」），100% 不触碰玩家当前队伍配置！
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

from engine.box import FramePacket
from engine.runner import NodeOutcome, NodeTask, TaskContext, operation_node
from engine.ui_log import ui_log
from game.catalog import KiboCatalog, fallback_sort_key
from game.kibo_matcher import CoarseToFineKiboMatcher
from game.pages import is_loading_transition_1080, return_to_world_or_homeland
from game.store import ProgressStore
from tasks.team_helper import (
    ensure_overworld_dismounted_if_flying,
    jump_kibo_box_to_page,
    select_quick_team_kibo_slot,
    step_kibo_box_page,
)

logger = logging.getLogger("azur.scan_boxes")


class WarehouseScanTask(NodeTask):
    task_name = "scan_boxes"

    def __init__(
        self,
        ctx: TaskContext,
        catalog: KiboCatalog,
        store: ProgressStore,
        kibo_matcher: CoarseToFineKiboMatcher,
        *,
        start_box: int = 1,
        end_box: int = 0,
        return_overworld: bool = True,
    ) -> None:
        self.catalog = catalog
        self.store = store
        self.kibo_matcher = kibo_matcher
        self.start_box = max(1, int(start_box or 1))
        self.end_box = max(0, int(end_box or 0))
        self.return_overworld = return_overworld
        self.max_boxes = int(ctx.config.get("max_kibo_boxes", 60))
        self.preset_num = int(ctx.config.get("team_preset_number", 10))
        self.summary: dict = {}
        super().__init__(ctx)

    @operation_node("open_quick_warehouse", timeout_sec=60.0, is_start=True)
    def open_quick_warehouse(self) -> NodeOutcome:
        if self.end_box > 0 and self.start_box > self.end_box:
            return NodeOutcome.fail("小屋起始页码不能大于结束页码。")
        self.ctx.emit_status("扫描奇波小屋", "正在打开快捷编队小屋网格（零切队/零卸宠无损模式）...")
        range_hint = (
            f"（第 {self.start_box}~{self.end_box} 屋）"
            if self.end_box > 0
            else (f"（第 {self.start_box} 屋起）" if self.start_box > 1 else "")
        )
        ui_log(f"正在打开快捷编队扫描奇波小屋{range_hint}...")
        frame = self.ctx.grab()
        cur = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
        if cur not in ("TEAM_QUICK", "TEAM_OVERVIEW"):
            if cur == "OVERWORLD":
                hk_team = str(self.ctx.config.get("hotkeys", {}).get("open_team", "l"))
                self.ctx.press_key(hk_team, name="open_team_for_box_scan", post_delay=0.55)
                ensure_overworld_dismounted_if_flying(self.ctx, self.ctx.grab())
            elif cur == "UNKNOWN" and not is_loading_transition_1080(frame):
                # 兼容家园场景或自定义编队键：按一次 Esc 唤出主菜单，再由 PageNavigator 点击主菜单右上角「编队」直达
                hk_esc = str(self.ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))
                self.ctx.press_key(hk_esc, name="open_esc_for_box_scan", post_delay=0.75)
        self.ctx.goto("TEAM_QUICK", timeout_sec=25.0)
        select_quick_team_kibo_slot(self.ctx, 0, enable_names=True)
        return NodeOutcome.next("flip_and_recognize")

    @operation_node("flip_and_recognize", timeout_sec=240.0, max_retries=1)
    def flip_and_recognize(self) -> NodeOutcome:
        cur_page, frame = jump_kibo_box_to_page(self.ctx, self.start_box, max_boxes=self.max_boxes)
        full_range = self.start_box == 1 and self.end_box == 0

        workers = max(1, min(3, ((os.cpu_count() or 2) - 1) // 2))
        jobs: list[tuple[int, Future[tuple[set[str], set[str], int]]]] = []
        scanned_pages = 0

        def _analyze(pkt: FramePacket) -> tuple[set[str], set[str], int, int]:
            self.ctx.check_stop()
            avail_s, ambig_s, unread_s = self.kibo_matcher.scan_page_inventory(pkt)
            ghost_s = self.kibo_matcher.count_ghosted_or_badged_slots_1080(pkt)
            return avail_s, ambig_s, unread_s, ghost_s

        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="azur-box")
        try:
            while scanned_pages < self.max_boxes:
                # 拷贝独立帧投入后台池，前台立即继续翻下一页
                snap = FramePacket(
                    native=frame.native.copy(),
                    client_left=frame.client_left,
                    client_top=frame.client_top,
                    backend=frame.backend,
                )
                jobs.append((cur_page, pool.submit(_analyze, snap)))
                scanned_pages += 1
                done_cnt = sum(f.done() for _, f in jobs)
                self.ctx.emit_status(
                    "扫描奇波小屋",
                    f"已翻阅第 {cur_page} 屋（共扫 {scanned_pages} 页，后台已完成 {done_cnt} 页）...",
                )
                if self.end_box > 0 and cur_page >= self.end_box:
                    break
                nxt = step_kibo_box_page(self.ctx, cur_page, direction=1)
                if nxt is None:
                    break
                cur_page, frame = nxt

            available: set[str] = set()
            available_pages: dict[str, set[int]] = {}
            ambiguous: set[str] = set()
            unreadable = 0
            ghosted_total = 0

            for page_no, fut in jobs:
                while not fut.done():
                    self.ctx.emit_status(
                        "核对小屋名单",
                        f"正在并行核对 {sum(f.done() for _, f in jobs)} / {scanned_pages} 页...",
                    )
                    self.ctx.sleep(0.10)
                p_avail, p_ambig, p_unread, p_ghost = fut.result()
                available.update(p_avail)
                for no in p_avail:
                    available_pages.setdefault(no, set()).add(page_no)
                ambiguous.update(p_ambig)
                unreadable += p_unread
                ghosted_total += p_ghost
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        self._commit_inventory(
            available=available,
            available_pages=available_pages,
            ambiguous=ambiguous,
            unreadable=unreadable,
            ghosted_total=ghosted_total,
            scanned_pages=scanned_pages,
            full_range=full_range,
        )
        return NodeOutcome.next("exit_cleanly")

    @operation_node("exit_cleanly", timeout_sec=20.0)
    def exit_cleanly(self) -> NodeOutcome:
        if self.return_overworld:
            return_to_world_or_homeland(self.ctx, timeout_sec=18.0)
        else:
            self.ctx.goto("TEAM_OVERVIEW", timeout_sec=10.0)
        pages_n = self.summary.get("pages", 0)
        avail_n = self.summary.get("available", 0)
        miss_n = self.summary.get("missing", 0)
        self.ctx.emit_status(
            "小屋扫描完成",
            f"共扫描 {pages_n} 屋，定位在仓奇波 {avail_n} 种。",
        )
        ui_log(f"奇波小屋扫描完成：共盘点 {pages_n} 屋，定位在仓奇波 {avail_n} 种（未刷满暂缺 {miss_n} 种）。")
        return NodeOutcome.done("小屋扫描完成", data=self.summary)

    def _commit_inventory(
        self,
        *,
        available: set[str],
        available_pages: dict[str, set[int]],
        ambiguous: set[str],
        unreadable: int,
        ghosted_total: int = 0,
        scanned_pages: int,
        full_range: bool,
    ) -> None:
        default_target = int(self.ctx.config.get("target_skill_casts", 50))
        auto_higher = bool(self.ctx.config.get("auto_use_displayed_tier_if_higher", False))
        discovered = 0
        for no in sorted(available, key=fallback_sort_key):
            rec = self.store.records.get(no)
            if rec is not None and rec.get("owned"):
                continue
            meta = self.catalog.by_no.get(no)
            if meta is None and rec is None:
                continue
            self.store.upsert_record(
                no=no,
                name=(meta.name if meta else rec.get("name", "")),
                owned=True,
                is_completed=False,
                current_casts=0,
                displayed_target=default_target,
                missing_in_box=False,
            )
            discovered += 1

        # 若大世界快捷编队中存在家园/骑乘/其他编队半透明置灰卡，不将未检出奇波盲目封死为「小屋暂缺」（因关卡准备页原地可正常装载！）
        block_missing = (
            (not full_range)
            or ghosted_total > 0
            or (unreadable > 0 and scanned_pages <= 3)
            or unreadable > max(6, scanned_pages // 2)
        )
        scanned_end = self.start_box + scanned_pages - 1
        missing_cnt = 0

        for no, rec in self.store.records.items():
            if not rec.get("owned"):
                rec["missing_in_box"] = False
                continue
            is_done = ProgressStore.is_record_completed(rec, default_target, auto_higher_tier=auto_higher)
            if no in available:
                rec["missing_in_box"] = False
                pages = available_pages.get(no, set())
                if full_range:
                    rec["box_pages"] = sorted(pages)
                else:
                    kept = {
                        int(p)
                        for p in (rec.get("box_pages") or ())
                        if int(p) > 0 and not (self.start_box <= int(p) <= scanned_end)
                    }
                    rec["box_pages"] = sorted(kept | pages)
            elif is_done:
                # 已刷满（例如刷满后已进化）的奇波不标记、不计入「小屋暂缺」
                rec["missing_in_box"] = False
                if full_range:
                    rec.pop("box_pages", None)
            elif no not in ambiguous and not block_missing:
                rec["missing_in_box"] = True
                rec.pop("box_pages", None)
                missing_cnt += 1

        self.store.last_warehouse_scan_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.store.save()
        self.summary = {
            "pages": scanned_pages,
            "available": len(available),
            "discovered": discovered,
            "missing": missing_cnt,
            "unreadable": unreadable,
        }
        logger.info("奇波小屋无损扫描完成: %s", self.summary)
