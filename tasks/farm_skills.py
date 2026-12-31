"""
模块化奇波技能刷取任务 (`SkillFarmTask`) 与半自动刷取任务 (`SemiAutoTask`)。

核心架构：
1. **关卡准备页 (`塑流圜影 I` STAGE_PREP) 原地换宠直刷**：
   - 直接在 `塑流圜影 I` 准备页点击右侧奇波槽展开左侧奇波小屋抽屉，1 键替换本关独立出战奇波并立刻点击「开始挑战」；
   - **零污染大世界预设小队**：绝不覆盖玩家大世界 `第一小队..第十小队` 中的任何一个预设；
   - **突破家园/骑乘锁**：大世界快捷编队中被锁定的「家园中 / 骑乘中」奇波在日渡尘影准备页全部解锁可直接装备刷满；
   - **环形最短路径翻页**：准备页奇波小屋支持首尾环绕 (`1 <-> N`)，自动走环形最短距离跳页；
   - **跨组零加载黑屏**：每组 3 只刷满退回准备页后原地换下一组开战，全程无需退回大世界或重复进委托！
2. 每确认 1 次技能进入冷却，当场调用 `store.increment_cast(..., flush=True)` 原子落盘保存。
"""
from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from engine.box import Box, FramePacket, Point
from engine.runner import NodeOutcome, NodeTask, TaskContext, operation_node
from engine.timer import GameStuckError, Timer
from engine.ui_log import ui_log
from game.catalog import KiboCatalog, KiboMeta
from game.kibo_matcher import (
    CoarseToFineKiboMatcher,
    STAGE_PREP_BOT_GRID,
    STAGE_PREP_CHAR_LEVEL_POINTS_1080,
    STAGE_PREP_CHAR_POINTS_1080,
    STAGE_PREP_PET_LEVEL_POINTS_1080,
    STAGE_PREP_PET_POINTS_1080,
    STAGE_PREP_TOP_GRID,
)
from game.pages import (
    ANCHOR_DUNGEON_RESULTS_RETURN,
    ANCHOR_SULIU_CARD1_LABEL,
    ANCHOR_SULIU_CARD1_NUMERAL,
    ANCHOR_SULIU_CARD_NUMERALS,
    BTN_PAUSE_EXIT,
    BTN_PAUSE_RETRY,
    BTN_STAGE_BOX_NEXT,
    BTN_STAGE_BOX_PREV,
    BTN_STAGE_PREP_CHALLENGE,
    BTN_TOP_RIGHT_CLOSE,
    SULIU_STAGE_ROMANS,
    build_commission_tab_switch,
    build_stage_prep_names_switch,
    detect_suliu_prep_stage_level_1080,
    is_dungeon_combat_active_fast,
    is_flying_mount_hud,
    is_kibo_skill_q_ready,
    is_loading_transition_1080,
    is_stage_prep_drawer_open,
    is_team_blocked_by_flight,
    read_commission_tab_state,
    read_stage_prep_box_number,
    return_to_world_or_homeland,
)
from tasks.team_helper import ensure_overworld_dismounted_if_flying
from game.store import FarmCandidate, ProgressStore
from tasks.scan_boxes import WarehouseScanTask
from tasks.scan_dex import DexScanTask
from tasks.team_helper import read_team_preset_rows_1080

logger = logging.getLogger("azur.farm")

DUNGEON_BRANCH = "塑流圜影"
DUNGEON_STAGE = "塑流圜影 I"


def normalize_suliu_stage_level(val: object) -> int:
    """将塑流圜影难度配置安全归一化到 1..7（默认 1 = 塑流圜影 I）。"""
    try:
        lvl = int(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1
    return max(1, min(7, lvl))


def format_suliu_stage_name(level: object) -> str:
    lvl = normalize_suliu_stage_level(level)
    return f"{DUNGEON_BRANCH} {SULIU_STAGE_ROMANS[lvl]}"


def parse_suliu_stage_level_text(raw_text: str, norm_text: str = "") -> Optional[int]:
    """
    解析包含『塑流圜影』的单行 OCR 文本对应的难度等级 (1..7)。
    兼容 RapidOCR 在罗马数字上的全部实测形变：
    - `I` -> `I` / `|` / `1` / `l` / `!` / `！` / 漏字空后缀
    - `II` -> `II` / `||` / `11` / `|I` / `I|`
    - `III` -> `III` / `|||` / `111` / `川` / `川I` / `川|`
    - `IV` -> `IV` / `|V` / `1V` / `lV` / `!V` / `！V`
    - `V` -> `V`
    - `VI` -> `VI` / `V|` / `V1` / `Vl` / `V!` / `V！`
    - `VII` -> `VII` / `V||` / `V11` / `V|I` / `VI|` / `V川`
    """
    trans = str.maketrans("圆寰", "圜圜")
    cleaned_raw = re.sub(r"[\s·•.。\-—_]", "", raw_text or "").translate(trans)
    cleaned_norm = re.sub(r"[\s·•.。\-—_]", "", norm_text or "").translate(trans)
    probe = cleaned_raw if ("塑流" in cleaned_raw or "圜影" in cleaned_raw) else cleaned_norm
    if "塑流" not in probe and "圜影" not in probe:
        return None

    m = re.search(r"(?:塑流圜影|圜影|塑流)(.*)$", cleaned_raw)
    if not m:
        m = re.search(r"(?:塑流圜影|圜影|塑流)(.*)$", cleaned_norm)
    suffix = (m.group(1) if m else "").strip()
    if not suffix:
        return 1

    up = suffix.upper()
    # 按最长特征优先匹配，杜绝 VII -> VI -> V 或 III -> II -> I 前缀截断
    if re.search(r"(?:V(?:II|\|\||11|\|I|I\||1\||\|1|ll|川)|7)", up):
        return 7
    if re.search(r"(?:V[I\|1L!！]|6)", up):
        return 6
    if re.search(r"(?:[I\|1L!！]V|4)", up):
        return 4
    if "V" in up or "5" in up:
        return 5
    if re.search(r"(?:III|\|\|\||111|\|\|I|\|II|I\|\||川[I\|1]?|3)", up):
        return 3
    if re.search(r"(?:II|\|\||11|\|I|I\||1I|I1|2)", up):
        return 2
    if re.fullmatch(r"[I\|1L!！]?", up):
        return 1
    return None


def _read_stage_prep_suliu_level(frame: FramePacket, ctx: TaskContext) -> Optional[int]:
    """读取当前 STAGE_PREP 关卡难度 (1..7)：优先走 0.4ms 零 OCR 白字笔画模板匹配，未命中时回退单行过滤 OCR。"""
    tpl_lvl = detect_suliu_prep_stage_level_1080(frame, ctx.matcher)
    if tpl_lvl is not None:
        return tpl_lvl

    dets = ctx.matcher.ocr_box(frame, Box.from_1080p(260, 255, 580, 322))
    # 仅解析本身包含『塑流/圜影』的标题行，绝不拼接标题上方的背景水印 ('TT') 或标题下方的装饰符文 ('3')！
    for det in dets:
        lvl = parse_suliu_stage_level_text(det.text, det.normalized_text)
        if lvl is not None:
            return lvl
    return None


def _is_target_stage_prep(frame: FramePacket, ctx: TaskContext, target_level: int = 1) -> bool:
    """确认当前 STAGE_PREP 确实是指定的『塑流圜影 I ~ VII』目标难度。"""
    if is_stage_prep_drawer_open(frame):
        return True
    lvl = _read_stage_prep_suliu_level(frame, ctx)
    return lvl == normalize_suliu_stage_level(target_level)


def _is_target_stage_prep_1(frame: FramePacket, ctx: TaskContext) -> bool:
    """兼容旧接口：确认当前 STAGE_PREP 确实是『塑流圜影 I』而非 II..VII。"""
    return _is_target_stage_prep(frame, ctx, 1)


@dataclass
class ActiveBatchSlot:
    meta: KiboMeta
    current_casts: int
    goal_casts: int
    remaining_runs: int


class DungeonCombatHelper:
    """供全自动与半自动共享的委托进本与战斗技能释放引擎（1920×1080 标准基准）。"""

    def __init__(self, ctx: TaskContext, store: ProgressStore) -> None:
        self.ctx = ctx
        self.store = store
        self._warned_results_clear = False

    def target_stage_level(self) -> int:
        return normalize_suliu_stage_level(self.ctx.config.get("suliu_stage_level", 1))

    def target_stage_name(self) -> str:
        return format_suliu_stage_name(self.target_stage_level())

    def _exit_dungeon_to_outer_menu(self, frame: FramePacket) -> tuple[str, FramePacket]:
        """
        从副本战斗 / 暂停 / 胜利结算 (`DUNGEON_RESULTS`) / 挑战失败 (`DUNGEON_DEFEAT`) 安全退回外部选关页或准备页。
        注意：游戏内点击结算页『返回』或暂停页『退出』实际落地界面为 `STAGE_CARDS`（选关卡片页），
        此处严禁调用无正向边的 `ctx.goto('STAGE_PREP')`，彻底防止落地 `STAGE_CARDS` 后触发 `fallback_esc` 一路退回大世界挂机！
        """
        hk_esc = str(self.ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))
        outer_pages = {"STAGE_PREP", "STAGE_CARDS", "RIDU_HUB", "COMMISSION_PAGE", "OVERWORLD"}
        timer = Timer(75.0, count=12).start()
        act_cd = Timer(2.2, count=2)
        defeat_exit_btn = Box.around_1080p(755, 800, 55, 16, name="defeat_exit")

        cur_f = frame
        while not timer.reached():
            self.ctx.navigator.handle_popups(
                self.ctx,
                cur_f,
                allow_popups={"dialog_confirm_start", "level_up_modal", "buff_banner"},
            )
            p = self.ctx.navigator.detect_page_name(cur_f, self.ctx.matcher)
            if p in outer_pages:
                return p, cur_f
            if act_cd.reached():
                if p == "DUNGEON_RESULTS":
                    hit = self.ctx.matcher.match_anchor(cur_f, ANCHOR_DUNGEON_RESULTS_RETURN) if hasattr(self.ctx.matcher, "match_anchor") else None
                    target_box = ANCHOR_DUNGEON_RESULTS_RETURN.target_box(hit) if hit is not None else ANCHOR_DUNGEON_RESULTS_RETURN.search_box
                    self.ctx.click(target_box, name="results_return", frame=cur_f, jitter=False, post_delay=0.80)
                    act_cd.reset()
                elif p == "DUNGEON_DEFEAT":
                    self.ctx.click(defeat_exit_btn, name="defeat_exit", frame=cur_f, jitter=False, post_delay=0.80)
                    act_cd.reset()
                elif p == "DUNGEON_PAUSE":
                    self.ctx.click(BTN_PAUSE_EXIT, name="pause_exit_stage", frame=cur_f, jitter=False, post_delay=0.80)
                    act_cd.reset()
                elif p in ("DUNGEON_COMBAT", "DUNGEON_PRE_COMBAT"):
                    self.ctx.press_key(hk_esc, name="open_dungeon_pause_esc", post_delay=0.45)
                    act_cd.reset()
            self.ctx.sleep(0.20)
            cur_f = self.ctx.grab()
        raise GameStuckError("退出副本返回选关页加载超时。")

    def ensure_at_suliu_stage_prep(self, target_level: Optional[int] = None) -> FramePacket:
        """从任意界面精准导航至指定难度『日渡尘影 · 塑流圜影 I ~ VII』关卡准备页 (`STAGE_PREP`)。"""
        lvl = normalize_suliu_stage_level(target_level if target_level is not None else self.target_stage_level())
        frame = self.ctx.grab()
        cur = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)

        # 若刚退本正处于慢速笔记本过场加载画面，先耐心等待加载落地，避免误触发退回委托页重进
        if cur == "UNKNOWN" and is_loading_transition_1080(frame):
            settle_timer = Timer(60.0, count=8).start()
            while cur == "UNKNOWN" and is_loading_transition_1080(frame) and not settle_timer.reached():
                self.ctx.sleep(0.22)
                frame = self.ctx.grab()
                cur = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)

        if cur in ("DUNGEON_COMBAT", "DUNGEON_PRE_COMBAT", "DUNGEON_PAUSE", "DUNGEON_RESULTS", "DUNGEON_DEFEAT"):
            cur, frame = self._exit_dungeon_to_outer_menu(frame)

        if cur == "STAGE_PREP":
            if is_stage_prep_drawer_open(frame):
                self.ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_stage_prep_drawer", frame=frame, jitter=False, post_delay=0.55)
                frame = self.ctx.grab()
            if _is_target_stage_prep(frame, self.ctx, lvl):
                return frame
            # 当前在其他难度准备页，退回选卡页重选目标难度
            self.ctx.click(BTN_TOP_RIGHT_CLOSE, name="leave_wrong_stage_prep", frame=frame, jitter=False, post_delay=0.80)
            frame = self.ctx.grab()
            cur = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)

        if cur not in ("STAGE_CARDS", "RIDU_HUB", "COMMISSION_PAGE"):
            if cur == "OVERWORLD" or is_flying_mount_hud(frame, self.ctx.matcher):
                frame = ensure_overworld_dismounted_if_flying(self.ctx, frame)
            frame = self.ctx.goto("COMMISSION_PAGE", timeout_sec=45.0)
            cur = "COMMISSION_PAGE"

        if cur == "COMMISSION_PAGE":
            cur, frame = self._enter_ridu_from_commission(frame)

        if cur == "STAGE_CARDS":
            hdr_dets = self.ctx.matcher.ocr_box(frame, Box.from_1080p(60, 75, 420, 173))
            hdr_txt = "".join(d.normalized_text for d in hdr_dets).translate(str.maketrans("圆寰", "圜圜"))
            if DUNGEON_BRANCH[:2] not in hdr_txt:
                # 首次从星协集会进入可能默认落在限时深渊（如汐变圜影），退回日渡尘影主页切塑流圜影
                frame = self.ctx.goto("RIDU_HUB", timeout_sec=20.0)
                cur = "RIDU_HUB"

        if cur == "RIDU_HUB":
            frame = self._open_branch_from_ridu_hub(frame)
            cur = "STAGE_CARDS"

        if cur == "STAGE_CARDS":
            frame = self._select_suliu_stage_card(frame, lvl)

        return self.ctx.goto("STAGE_PREP", timeout_sec=20.0)

    def ensure_at_suliu_stage1_prep(self) -> FramePacket:
        """兼容入口：导航至当前配置的『塑流圜影 I ~ VII』关卡准备页。"""
        return self.ensure_at_suliu_stage_prep()

    def start_challenge_from_stage_prep(self, batch: list[ActiveBatchSlot], *, select_preset_num: Optional[int] = None) -> None:
        """在 STAGE_PREP 点击开始挑战并等待进入副本场景（自动确认编队未满提示与增益横幅）。"""
        frame = self.ctx.goto("STAGE_PREP", timeout_sec=12.0)
        if is_stage_prep_drawer_open(frame):
            self.ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_drawer_before_start", frame=frame, jitter=False, post_delay=0.50)
            frame = self.ctx.grab()

        if select_preset_num is not None:
            self._select_stage_preset_drawer(select_preset_num)
            frame = self.ctx.grab()

        # 安全防卡死：若某个槽位装了奇波却未上阵角色（或全队 0 角色），游戏会禁止点击「开始挑战」，自动为有奇波/队长的空角色位补上角色
        frame, active_kibo_count = self.ensure_stage_prep_playable_characters(frame)
        if batch and batch[0].meta.no.startswith("semi_") and 0 < active_kibo_count < len(batch):
            for extra_slot in batch[active_kibo_count:]:
                extra_slot.remaining_runs = 0
            ui_log(f"检测到当前编队共上阵 {active_kibo_count} 组角色与奇波，本轮自动仅刷前 {active_kibo_count} 号位。")

        active_display = [s for s in batch if s.remaining_runs > 0] or batch
        stage_name = self.target_stage_name()
        self.ctx.emit_status(
            "进入副本",
            f"正在开启「{stage_name}」挑战（本组 {len(active_display)} 只奇波）...",
            current_batch=self._serialize_batch(active_display),
        )

        entry_pages = {"DUNGEON_PRE_COMBAT", "DUNGEON_COMBAT", "DUNGEON_RESULTS", "DUNGEON_DEFEAT"}
        load_timer = Timer(75.0, count=12).start()
        click_cd = Timer(2.2, count=3)

        while True:
            frame = self.ctx.grab()
            if self.ctx.navigator.handle_popups(
                self.ctx,
                frame,
                allow_popups={"buff_banner", "dialog_confirm_start", "level_up_modal"},
            ):
                self.ctx.sleep(0.25)
                continue
            page_name = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if page_name in entry_pages:
                return
            if page_name == "STAGE_PREP" and click_cd.reached():
                self.ctx.click(BTN_STAGE_PREP_CHALLENGE, name="start_stage_challenge", frame=frame, post_delay=0.60)
                click_cd.reset()
                chk_flight = self.ctx.grab()
                if is_team_blocked_by_flight(chk_flight, self.ctx.matcher):
                    ui_log("检测到后台飞行状态阻止开启挑战，正在退回大世界降落后重新进入...")
                    w_frame = return_to_world_or_homeland(self.ctx, timeout_sec=60.0)
                    ensure_overworld_dismounted_if_flying(self.ctx, w_frame, force_press=True)
                    self.ensure_at_suliu_stage1_prep()
                    click_cd = Timer(2.2, count=3)
                    continue
            if load_timer.reached():
                raise GameStuckError("点击「开始挑战」后等待进入副本场景超时。")
            self.ctx.sleep(0.18)

    def navigate_and_start_stage(self, batch: list[ActiveBatchSlot], *, select_preset_num: Optional[int] = None) -> None:
        self.ensure_at_suliu_stage1_prep()
        self.start_challenge_from_stage_prep(batch, select_preset_num=select_preset_num)

    def _find_ridu_card_entry_point(self, frame: FramePacket) -> Optional[Point]:
        """全横向分段高清晰度搜索『日渡尘影』入口卡片（y=180..840 覆盖右上首排与居中/左移卡位，横向重叠 >= 380px 防切字）。"""
        card_bands = (
            Box.from_1080p(1060, 180, 1880, 840),
            Box.from_1080p(520, 180, 1440, 840),
            Box.from_1080p(60, 180, 920, 840),
        )
        for band in card_bands:
            for det in self.ctx.matcher.ocr_box(frame, band):
                norm = det.normalized_text.replace(" ", "")
                if det.score >= 0.58 and ("渡尘影" in norm or "日渡" in norm):
                    cx, cy = det.box.center.to_1080p()
                    return Point.from_1080p(cx, min(830, cy + 55), name="ridu_card_entry")
        return None

    def _ensure_star_assembly_tab_selected(self, frame: FramePacket, *, force_ocr: bool = False) -> FramePacket:
        """确保委托页底部切换至『星协集会』页签（快速亮度判别 + 底部页签栏动态 OCR 兜底，兼容页签数变化/偏移）。"""
        tab_state = read_commission_tab_state(frame)
        if not force_ocr and tab_state == "star_assembly":
            return frame
        if not force_ocr and tab_state == "regional":
            self.ctx.click(Point.from_1080p(1100, 1040, name="tab_star_assembly"), frame=frame, post_delay=0.55)
            frame = self.ctx.grab()
            if read_commission_tab_state(frame) == "star_assembly":
                return frame
        if hasattr(self.ctx.matcher, "ocr_box"):
            for det in self.ctx.matcher.ocr_box(frame, Box.from_1080p(240, 980, 1680, 1078, name="commission_tabs_bar")):
                norm = det.normalized_text.replace(" ", "")
                if det.score >= 0.55 and ("星协" in norm or "集会" in norm):
                    self.ctx.click(det.box, name="tab_star_assembly_ocr", frame=frame, post_delay=0.60)
                    return self.ctx.grab()
        return frame

    def _enter_ridu_from_commission(self, frame: FramePacket) -> tuple[str, FramePacket]:
        # 优先尝试零 OCR 快速切到底部「星协集会」页签；若因页签数量/位置偏移返回 unknown，不直接报错，转入下方动态 OCR 定位
        try:
            build_commission_tab_switch().set("star_assembly", self.ctx, timeout_sec=3.5)
            frame = self.ctx.grab()
        except GameStuckError:
            frame = self._ensure_star_assembly_tab_selected(self.ctx.grab(), force_ocr=True)

        timer = Timer(24.0, count=12).start()
        act_cd = Timer(2.2, count=3)
        attempts = 0
        while True:
            page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if page in ("RIDU_HUB", "STAGE_CARDS"):
                return page, frame
            if timer.reached():
                raise GameStuckError("委托页未能进入「日渡尘影」，请检查「星协集会」是否已解锁。")

            if page == "COMMISSION_PAGE" and act_cd.reached():
                attempts += 1
                click_pt = self._find_ridu_card_entry_point(frame)
                if click_pt is None:
                    frame = self._ensure_star_assembly_tab_selected(frame, force_ocr=(attempts >= 2))
                    click_pt = self._find_ridu_card_entry_point(frame)
                # 仅在已明确切到「星协集会」页签时才允许回退点击默认右侧卡位，绝不在未解锁仍停留在「地区委托」时盲点
                if click_pt is None and read_commission_tab_state(frame) == "star_assembly":
                    click_pt = Point.from_1080p(1635, 622, name="ridu_card_entry_fallback")
                if click_pt is not None:
                    self.ctx.click(click_pt, name="click_ridu_entry", frame=frame, jitter=False, post_delay=0.80)
                act_cd.reset()

            self.ctx.sleep(0.18)
            frame = self.ctx.grab()

    def _open_branch_from_ridu_hub(self, frame: FramePacket) -> FramePacket:
        timer = Timer(18.0, count=8).start()
        click_cd = Timer(2.2, count=3)
        search_bands = (
            Box.from_1080p(120, 315, 880, 885),
            Box.from_1080p(660, 315, 1420, 885),
        )
        while True:
            frame = self.ctx.grab()
            if self.ctx.navigator.detect_page_name(frame, self.ctx.matcher) == "STAGE_CARDS":
                return frame
            if timer.reached():
                raise GameStuckError(f"在日渡尘影主页未能打开「{DUNGEON_BRANCH}」。")
            if self.ctx.navigator.detect_page_name(frame, self.ctx.matcher) == "RIDU_HUB" and click_cd.reached():
                target_pt: Optional[Point] = None
                for band in search_bands:
                    for det in self.ctx.matcher.ocr_box(frame, band):
                        norm = "".join(det.normalized_text.split()).translate(str.maketrans("圆寰", "圜圜"))
                        if det.score >= 0.58 and DUNGEON_BRANCH[:2] in norm:
                            cx, cy = det.box.center.to_1080p()
                            target_pt = (
                                Point.from_1080p(390, 585, name="ridu_branch_card")
                                if cx < 620
                                else Point.from_1080p(cx, max(320, min(640, cy - 80)), name="ridu_branch_card")
                            )
                            break
                    if target_pt is not None:
                        break
                if target_pt is None:
                    target_pt = Point.from_1080p(390, 585, name="ridu_branch_card_fallback")
                self.ctx.click(target_pt, name="click_ridu_branch", frame=frame, jitter=False, post_delay=0.85)
                click_cd.reset()
            self.ctx.sleep(0.16)

    def _match_stage_card_numeral(self, frame: FramePacket, level: int):
        anchor = ANCHOR_SULIU_CARD_NUMERALS[level]
        hit = self.ctx.matcher.match_anchor(frame, anchor)
        if not hit.matched and level == 1:
            hit_legacy = self.ctx.matcher.match_anchor(frame, ANCHOR_SULIU_CARD1_NUMERAL)
            if hit_legacy.matched:
                return hit_legacy
        return hit

    def _select_suliu_stage_card(self, frame: FramePacket, target_level: int = 1) -> FramePacket:
        """
        在塑流圜影关卡列表页 (`STAGE_CARDS`) 通过 1:1 罗马数字模板精准点击目标难度 (`I ~ VII`)：
        - 含右侧深色背景防粘连且搜索框排除右边缘 `x > 1835` 半截裁切卡片，彻底杜绝 `I/II/III/IV/V/VI/VII` 混淆；
        - 根据当前屏幕可见卡片编号自动双向滚动（目标偏小向右拖露出 `I..IV`，目标偏大向左拖露出 `IV..VII`）；
        - 切入 `STAGE_PREP` 后在循环顶部统一复核关卡标题，误入其他难度时自动点右上角关闭退回重选。
        """
        lvl = normalize_suliu_stage_level(target_level)
        stage_name = format_suliu_stage_name(lvl)
        timer = Timer(22.0, count=9).start()
        click_cd = Timer(1.6, count=2)
        drag_cd = Timer(2.0, count=3)
        drags = 0

        while True:
            frame = self.ctx.grab()
            if self.ctx.navigator.detect_page_name(frame, self.ctx.matcher) == "STAGE_PREP":
                if _is_target_stage_prep(frame, self.ctx, lvl):
                    return frame
                # 兼容慢速电脑刚切入 STAGE_PREP 时左上关卡标题晚 1 帧滑入：短暂停留重抓复核一次，确认非目标难度再点关闭退回
                self.ctx.sleep(0.22)
                frame = self.ctx.grab()
                if self.ctx.navigator.detect_page_name(frame, self.ctx.matcher) == "STAGE_PREP":
                    if _is_target_stage_prep(frame, self.ctx, lvl):
                        return frame
                    self.ctx.click(BTN_TOP_RIGHT_CLOSE, name="leave_wrong_stage_card", frame=frame, jitter=False, post_delay=0.80)
                continue

            found_pt: Optional[Point] = None
            target_hit = self._match_stage_card_numeral(frame, lvl)
            if target_hit.matched:
                cx, cy = target_hit.box.center.to_1080p()
                found_pt = Point.from_1080p(cx + 25, min(720, cy + 190), name=f"suliu_card_{lvl}")
            elif lvl == 1:
                lbl_hit = self.ctx.matcher.match_anchor(frame, ANCHOR_SULIU_CARD1_LABEL)
                if lbl_hit.matched and (drags >= 1 or target_hit.score >= 0.70):
                    cx, cy = lbl_hit.box.center.to_1080p()
                    found_pt = Point.from_1080p(cx, max(260, cy - 240), name="suliu_card_1")

            visible_hits: dict[int, tuple[int, int]] = {}
            if found_pt is None:
                for cand_lvl in range(1, 8):
                    if cand_lvl == lvl:
                        continue
                    h = self._match_stage_card_numeral(frame, cand_lvl)
                    if h.matched:
                        visible_hits[cand_lvl] = h.box.center.to_1080p()

                # 若目标编号夹在两张可见卡片之间（如未解锁变暗），直接按实测固定卡距 376.5px 插值定位尝试点击
                if visible_hits and min(visible_hits) < lvl < max(visible_hits):
                    ref_lvl = min(visible_hits.keys(), key=lambda k: abs(k - lvl))
                    ref_cx, _ = visible_hits[ref_lvl]
                    est_cx = int(round(ref_cx + (lvl - ref_lvl) * 376.5))
                    if 160 <= est_cx <= 1780:
                        found_pt = Point.from_1080p(est_cx + 25, 530, name=f"suliu_card_{lvl}_interp")

            if found_pt is not None and click_cd.reached():
                self.ctx.click(found_pt, name=f"click_stage_{lvl}_card", frame=frame, jitter=False, post_delay=0.85)
                click_cd.reset()
            elif found_pt is None and drags < 3 and drag_cd.reached():
                if visible_hits:
                    drag_right = lvl < min(visible_hits)
                else:
                    drag_right = lvl <= 4
                if drag_right:
                    # 向右拖拽滚轴露出左侧低阶关卡 (I..IV)
                    self.ctx.input.drag(Point.from_1080p(412, 510), Point.from_1080p(1462, 510), duration=0.34, post_delay=0.55)
                else:
                    # 向左拖拽滚轴露出右侧高阶关卡 (IV..VII)
                    self.ctx.input.drag(Point.from_1080p(1462, 510), Point.from_1080p(412, 510), duration=0.34, post_delay=0.55)
                drags += 1
                drag_cd.reset()
            elif found_pt is None and drags >= 3 and click_cd.reached():
                fallback_pt: Optional[Point] = None
                if visible_hits:
                    ref_lvl = min(visible_hits.keys(), key=lambda k: abs(k - lvl))
                    ref_cx, _ = visible_hits[ref_lvl]
                    est_cx = int(round(ref_cx + (lvl - ref_lvl) * 376.5))
                    if 140 <= est_cx <= 1800:
                        fallback_pt = Point.from_1080p(est_cx + 25, 530, name=f"suliu_card_{lvl}_edge_interp")
                if fallback_pt is None and hasattr(self.ctx.matcher, "ocr_box"):
                    best_x: Optional[int] = None
                    for band in (
                        Box.from_1080p(120, 640, 1080, 945),
                        Box.from_1080p(720, 640, 1860, 945),
                    ):
                        for det in self.ctx.matcher.ocr_box(frame, band):
                            dx1, _, dx2, _ = det.box.to_1080p()
                            if dx2 >= 1885:
                                continue
                            parsed = parse_suliu_stage_level_text(det.text, det.normalized_text)
                            cx, cy = det.box.center.to_1080p()
                            if parsed == lvl:
                                fallback_pt = Point.from_1080p(cx, max(320, cy - 240), name=f"suliu_card_{lvl}_ocr")
                                break
                            if lvl == 1 and det.score >= 0.58 and DUNGEON_BRANCH[:2] in det.normalized_text.translate(str.maketrans("圆寰", "圜圜")):
                                if best_x is None or cx < best_x:
                                    best_x = cx
                                    fallback_pt = Point.from_1080p(cx, max(320, cy - 240), name="suliu_leftmost_card1_ocr")
                        if fallback_pt is not None and fallback_pt.name.endswith("_ocr") and lvl != 1:
                            break
                if fallback_pt is None and lvl == 1:
                    fallback_pt = Point.from_1080p(380, 530, name="suliu_leftmost_card1")
                elif fallback_pt is None and lvl == 7:
                    fallback_pt = Point.from_1080p(1740, 530, name="suliu_rightmost_card7")
                if fallback_pt is not None:
                    self.ctx.click(fallback_pt, name=f"click_stage_{lvl}_fallback", frame=frame, jitter=False, post_delay=0.85)
                click_cd.reset()

            if timer.reached():
                raise GameStuckError(f"未能在关卡列表中打开「{stage_name}」，请确认该难度已在游戏内解锁。")
            self.ctx.sleep(0.16)

    def _select_stage_one_card(self, frame: FramePacket) -> FramePacket:
        """兼容旧入口：在塑流圜影关卡列表页选择第 I 关。"""
        return self._select_suliu_stage_card(frame, 1)

    def _select_stage_preset_drawer(self, preset_num: int) -> None:
        frame = self.ctx.goto("STAGE_PRESET_LIST", timeout_sec=8.0)
        for _ in range(3):
            rows = read_team_preset_rows_1080(self.ctx, frame)
            if preset_num not in rows:
                min_seen = min(rows) if rows else 1
                if preset_num > min_seen:
                    self.ctx.input.drag(Point.from_1080p(380, 740), Point.from_1080p(380, 320), duration=0.30, post_delay=0.35)
                else:
                    self.ctx.input.drag(Point.from_1080p(380, 320), Point.from_1080p(380, 740), duration=0.30, post_delay=0.35)
                frame = self.ctx.grab()
                continue

            row_y_1080 = int(round(rows[preset_num] * 1080))
            # 1920×1080 实测 STAGE_PRESET_LIST 右侧勾选圆圈中心位于 x=782 (768..796)；勾选后抽屉不会自动收起，单击一次即刻关闭返回 STAGE_PREP
            badge = frame.canvas_1080[max(0, row_y_1080 - 10) : min(1080, row_y_1080 + 10), 771:793]
            yellow_ratio = 0.0
            if badge.size:
                hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
                yellow_ratio = float((cv2.inRange(hsv, (15, 75, 180), (38, 255, 255)) > 0).mean())
            if yellow_ratio <= 0.22:
                self.ctx.click(
                    Point(782 / 1920.0, rows[preset_num], name=f"check_stage_preset_{preset_num}"),
                    frame=frame,
                    jitter=False,
                    post_delay=0.45,
                )
            break

        self.ctx.goto("STAGE_PREP", timeout_sec=8.0)

    def run_combat_rounds(
        self,
        batch: list[ActiveBatchSlot],
        *,
        drop_inactive_slots: bool = False,
        select_preset_num: Optional[int] = None,
        has_more_pending_in_warehouse: bool = False,
        total_rounds_counter: Optional[list[int]] = None,
        next_rest_threshold: Optional[list[int]] = None,
    ) -> None:
        total_runs = max(s.remaining_runs for s in batch)
        missed_streak = [0] * len(batch)
        stalled_rounds = 0
        dynamic_refill = bool(self.ctx.config.get("dynamic_slot_refill", True))
        rest_enabled = bool(self.ctx.config.get("anti_detect_rest_breaks", True))

        hk = self.ctx.config.get("hotkeys", {})
        hk_forward = str(hk.get("move_forward", "w"))
        hk_sprint = str(hk.get("sprint", "shift"))
        hk_skill = str(hk.get("kibo_skill", "q"))
        hk_chars = [str(hk.get("char_1", "1")), str(hk.get("char_2", "2")), str(hk.get("char_3", "3"))]

        while any(s.remaining_runs > 0 for s in batch):
            run_idx = total_runs - max(s.remaining_runs for s in batch) + 1
            self.ctx.emit_status(
                "刷奇波技能",
                f"第 {run_idx} / {total_runs} 轮进行中...",
                current_batch=self._serialize_batch(batch),
                run_idx=run_idx,
                total_runs=total_runs,
            )

            spawn_state = self._wait_for_spawn()
            confirmed_this_round = 0

            if spawn_state == "PLAYABLE":
                combat_state = self._walk_until_combat(hk_forward, hk_sprint)
                if combat_state == "COMBAT":
                    for idx, slot in enumerate(batch):
                        if slot.remaining_runs <= 0:
                            continue
                        if self._switch_and_cast_q(hk_chars[idx], hk_skill):
                            slot.remaining_runs -= 1
                            slot.current_casts += 1
                            confirmed_this_round += 1
                            missed_streak[idx] = 0
                            if not slot.meta.no.startswith("semi_"):
                                self.store.increment_cast(slot.meta.no, goal_casts=slot.goal_casts, flush=True)
                            if any(nxt.remaining_runs > 0 for nxt in batch[idx + 1 :]):
                                self.ctx.sleep(random.uniform(0.22, 0.34))
                        elif drop_inactive_slots:
                            cur_after = self.ctx.navigator.detect_page_name(self.ctx.grab(), self.ctx.matcher)
                            if cur_after in ("DUNGEON_RESULTS", "DUNGEON_DEFEAT"):
                                break
                            missed_streak[idx] += 1
                            if missed_streak[idx] >= 2 and slot.current_casts == 0:
                                slot.remaining_runs = 0
                                logger.info("半自动模式：第 %d 号位连续 2 轮无可用奇波技能，后续自动跳过。", idx + 1)
                                ui_log(f"第 {idx + 1} 号位连续 2 轮无可用奇波技能，后续自动跳过。")

            if confirmed_this_round > 0:
                round_parts = [
                    (
                        f"{s.meta.name} {s.current_casts}/{s.goal_casts}（已刷满 ✔）"
                        if s.current_casts >= s.goal_casts
                        else f"{s.meta.name} {s.current_casts}/{s.goal_casts}"
                    )
                    for s in batch
                    if not (drop_inactive_slots and s.current_casts == 0 and s.remaining_runs == 0)
                ]
                if round_parts:
                    ui_log(f"第 {run_idx}/{total_runs} 轮完成：{' · '.join(round_parts)}")
                self.ctx.emit_status(
                    "刷奇波技能",
                    f"已完成第 {run_idx} / {total_runs} 轮",
                    current_batch=self._serialize_batch(batch),
                    run_idx=run_idx,
                    total_runs=total_runs,
                )

            if total_rounds_counter is not None:
                total_rounds_counter[0] += 1

            stalled_rounds = 0 if confirmed_this_round > 0 else stalled_rounds + 1

            # 动态满编补位：若队内已有奇波提前刷满、其余槽位还差 >= 5 轮且仓库仍有其他待刷奇波，立即退回准备页补满 3 只同刷！
            early_refill = (
                dynamic_refill
                and has_more_pending_in_warehouse
                and any(s.remaining_runs <= 0 for s in batch)
                and max((s.remaining_runs for s in batch), default=0) >= 5
            )
            need_more = (not early_refill) and any(s.remaining_runs > 0 for s in batch) and stalled_rounds < 3

            # 跨轮拟人随机反应间隔 + 周期性防风控小憩（打散服务端连续刷本时间间隔分布）
            self.ctx.sleep(random.uniform(0.24, 0.72))
            if (
                rest_enabled
                and total_rounds_counter is not None
                and next_rest_threshold is not None
                and total_rounds_counter[0] >= next_rest_threshold[0]
            ):
                rest_sec = random.uniform(7.5, 16.0)
                next_rest_threshold[0] = total_rounds_counter[0] + random.randint(22, 36)
                logger.info("已累计完成 %d 轮挑战，执行 %.1f 秒拟人防风控小憩...", total_rounds_counter[0], rest_sec)
                ui_log(f"已累计完成 {total_rounds_counter[0]} 轮，随机休息 {rest_sec:.0f} 秒...")
                self.ctx.emit_status(
                    "拟人小憩中",
                    f"已完成 {total_rounds_counter[0]} 轮，随机休息 {rest_sec:.0f}s 以打散行为频率...",
                    current_batch=self._serialize_batch(batch),
                )
                self.ctx.sleep(rest_sec)

            if early_refill:
                logger.info("动态满编补位触发：本组已有奇波刷满，退回准备页补充新待刷奇波保持 3 只满编。")
                ui_log("队内已有奇波提前刷满，返回准备页补充新奇波保持 3 只同刷...")
            self._finish_or_restart_round(need_more=need_more, batch=batch, select_preset_num=select_preset_num)
            if stalled_rounds >= 3:
                raise GameStuckError("连续 3 轮进场未检测到任何奇波技能成功释放，已熔断停止。")
            if early_refill:
                return

    def _wait_for_spawn(self) -> str:
        timer = Timer(75.0, count=12).start()
        while not timer.reached():
            frame = self.ctx.grab()
            self.ctx.navigator.handle_popups(self.ctx, frame, allow_popups={"buff_banner", "level_up_modal"})
            page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if page in ("DUNGEON_PRE_COMBAT", "DUNGEON_COMBAT"):
                return "PLAYABLE"
            if page in ("DUNGEON_RESULTS", "DUNGEON_DEFEAT"):
                return page
            self.ctx.sleep(0.20)
        raise GameStuckError("等待副本场景加载超时。")

    def _walk_until_combat(self, hk_forward: str, hk_sprint: str) -> str:
        frame = self.ctx.grab()
        if is_dungeon_combat_active_fast(frame, self.ctx.matcher):
            return "COMBAT"
        self.ctx.input.key_down(hk_forward)
        sprinted = False
        sprint_trigger_sec = random.uniform(0.20, 0.50)
        t0 = Timer(5.2, count=8).start()
        try:
            while not t0.reached():
                frame = self.ctx.grab()
                if self.ctx.navigator.handle_popups(self.ctx, frame, allow_popups={"buff_banner"}):
                    # 增益横幅弹窗关闭会吞掉此前已按下的前进键状态，需重新按下前进键并重置冲刺计时
                    self.ctx.input.key_up(hk_forward)
                    self.ctx.sleep(0.06)
                    self.ctx.input.key_down(hk_forward)
                    sprinted = False
                    t0.reset()
                    continue
                page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
                if page in ("DUNGEON_RESULTS", "DUNGEON_DEFEAT"):
                    return page
                if is_dungeon_combat_active_fast(frame, self.ctx.matcher):
                    return "COMBAT"
                if not sprinted and t0.current_time() >= sprint_trigger_sec:
                    self.ctx.press_key(hk_sprint, name="combat_sprint")
                    sprinted = True
                self.ctx.sleep(random.uniform(0.10, 0.16))
        finally:
            self.ctx.input.key_up(hk_forward)
        return "COMBAT" if is_dungeon_combat_active_fast(self.ctx.grab(), self.ctx.matcher) else "TIMEOUT"

    def _switch_and_cast_q(self, char_key: str, skill_key: str) -> bool:
        ready = False
        for _ in range(6):
            frame = self.ctx.grab()
            page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if page in ("DUNGEON_RESULTS", "DUNGEON_DEFEAT"):
                return False
            self.ctx.press_key(char_key, name=f"switch_char_{char_key}", post_delay=random.uniform(0.28, 0.38))
            chk = self.ctx.grab()
            if self.ctx.navigator.detect_page_name(chk, self.ctx.matcher) in ("DUNGEON_RESULTS", "DUNGEON_DEFEAT"):
                return False
            ready, _ = is_kibo_skill_q_ready(chk)
            if ready:
                break
        if not ready:
            return False

        for _ in range(6):
            self.ctx.press_key(skill_key, name="cast_kibo_q", post_delay=random.uniform(0.24, 0.35))
            frame = self.ctx.grab()
            still_ready, _ = is_kibo_skill_q_ready(frame)
            if not still_ready:
                return True
        return False

    def _handle_dungeon_terminal_page(
        self,
        page: str,
        frame: FramePacket,
        *,
        need_more: bool,
        batch: list[ActiveBatchSlot],
        select_preset_num: Optional[int],
    ) -> bool:
        if page == "DUNGEON_RESULTS":
            if need_more and not self._warned_results_clear:
                self._warned_results_clear = True
                ui_log("本轮小怪已被全部击败触发结算，正在自动返回重新进本（可在「运行参数」调高关卡难度防止秒怪）。")
            self._exit_dungeon_to_outer_menu(frame)
            if need_more:
                self.ensure_at_suliu_stage1_prep()
                self.start_challenge_from_stage_prep(batch, select_preset_num=select_preset_num)
            return True
        if page == "DUNGEON_DEFEAT":
            if need_more:
                self.ctx.click(
                    Box.around_1080p(1166, 800, 55, 16, name="defeat_retry"),
                    frame=frame,
                    jitter=False,
                    post_delay=0.80,
                )
            else:
                self._exit_dungeon_to_outer_menu(frame)
            return True
        if page == "STAGE_PREP":
            if need_more:
                self.start_challenge_from_stage_prep(batch, select_preset_num=select_preset_num)
            return True
        return False

    def _finish_or_restart_round(
        self,
        *,
        need_more: bool,
        batch: list[ActiveBatchSlot],
        select_preset_num: Optional[int] = None,
    ) -> None:
        hk_esc = str(self.ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))
        open_pause_timer = Timer(25.0, count=8).start()
        esc_cd = Timer(1.25, count=1)
        pause_frame: Optional[FramePacket] = None

        while not open_pause_timer.reached():
            frame = self.ctx.grab()
            if self.ctx.navigator.handle_popups(self.ctx, frame, allow_popups={"level_up_modal", "buff_banner"}):
                self.ctx.sleep(0.20)
                continue
            page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if self._handle_dungeon_terminal_page(
                page,
                frame,
                need_more=need_more,
                batch=batch,
                select_preset_num=select_preset_num,
            ):
                return
            if page == "DUNGEON_PAUSE":
                pause_frame = frame
                break
            if esc_cd.reached():
                self.ctx.press_key(hk_esc, name="open_dungeon_pause_esc", post_delay=0.45)
                esc_cd.reset()
            self.ctx.sleep(0.16)

        if pause_frame is None:
            frame = self.ctx.grab()
            page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if self._handle_dungeon_terminal_page(
                page,
                frame,
                need_more=need_more,
                batch=batch,
                select_preset_num=select_preset_num,
            ):
                return
            raise GameStuckError("尝试打开副本暂停菜单或等待副本结算页超时。")

        if need_more:
            timer = Timer(60.0, count=10).start()
            cd = Timer(2.0, count=3)
            while not timer.reached():
                cur_f = self.ctx.grab()
                self.ctx.navigator.handle_popups(self.ctx, cur_f, allow_popups={"level_up_modal", "buff_banner"})
                p = self.ctx.navigator.detect_page_name(cur_f, self.ctx.matcher)
                if p in ("DUNGEON_PRE_COMBAT", "DUNGEON_COMBAT"):
                    return
                if self._handle_dungeon_terminal_page(
                    p,
                    cur_f,
                    need_more=need_more,
                    batch=batch,
                    select_preset_num=select_preset_num,
                ):
                    return
                if p == "DUNGEON_PAUSE" and cd.reached():
                    self.ctx.click(BTN_PAUSE_RETRY, name="pause_retry_stage", frame=cur_f, jitter=False, post_delay=0.60)
                    cd.reset()
                self.ctx.sleep(0.15)
            raise GameStuckError("点击「重新挑战本间」后未能回到副本起点。")
        else:
            # 本组全部刷满：点击左下圆形退出门图标（并兼容确认放弃挑战弹窗及慢速笔记本 30~60s 退本加载）退回 STAGE_PREP
            self.ctx.click(BTN_PAUSE_EXIT, name="pause_exit_stage", frame=pause_frame, jitter=False, post_delay=0.80)
            timer = Timer(75.0, count=12).start()
            exit_cd = Timer(2.2, count=3).start()
            while not timer.reached():
                cur_f = self.ctx.grab()
                self.ctx.navigator.handle_popups(
                    self.ctx,
                    cur_f,
                    allow_popups={"dialog_confirm_start", "level_up_modal", "buff_banner"},
                )
                p = self.ctx.navigator.detect_page_name(cur_f, self.ctx.matcher)
                if p in ("STAGE_PREP", "STAGE_CARDS", "RIDU_HUB", "COMMISSION_PAGE", "OVERWORLD"):
                    return
                if p in ("DUNGEON_RESULTS", "DUNGEON_DEFEAT"):
                    self._exit_dungeon_to_outer_menu(cur_f)
                    return
                if p == "DUNGEON_PAUSE" and exit_cd.reached():
                    self.ctx.click(BTN_PAUSE_EXIT, name="pause_exit_stage_retry", frame=cur_f, jitter=False, post_delay=0.80)
                    exit_cd.reset()
                self.ctx.sleep(0.20)
            raise GameStuckError("退出副本返回关卡准备页加载超时。")

    def ensure_stage_prep_playable_characters(
        self, frame: FramePacket, *, fill_all_three: bool = False
    ) -> tuple[FramePacket, int]:
        """
        检查关卡准备页 3 个角色位并返回 `(最新帧, 具备角色+奇波的有效出战槽位数)`：
        - `fill_all_three=True`（全自动模式）：确保 1/2/3 号角色位全部补满 3 名角色；
        - `fill_all_three=False`（半自动模式）：保留纯空槽位不动，但若某槽位「装了奇波却没装角色」或「全队 0 角色」（此时游戏禁止开战），自动补上角色防卡死。
        """
        char_present: list[bool] = []
        pet_present: list[bool] = []
        for idx in range(3):
            clx, cly = STAGE_PREP_CHAR_LEVEL_POINTS_1080[idx]
            _, c_txt, c_conf = self.ctx.matcher.ocr_line(frame, Box.from_1080p(clx - 26, cly - 14, clx + 30, cly + 14))
            char_present.append(bool(c_conf >= 0.55 and re.search(r"[Ll][Vv]|[0-9]{1,2}", c_txt)))

            plx, ply = STAGE_PREP_PET_LEVEL_POINTS_1080[idx]
            _, p_txt, p_conf = self.ctx.matcher.ocr_line(frame, Box.from_1080p(plx - 26, ply - 14, plx + 30, ply + 14))
            pet_present.append(bool(p_conf >= 0.55 and re.search(r"[Ll][Vv]|[0-9]{1,2}", p_txt)))

        if fill_all_three:
            missing_char_slots = [i for i in range(3) if not char_present[i]]
        else:
            # 半自动下：有奇波无角色的孤儿槽位必须补角色，若全队无任何角色则至少补 1 号队长位
            missing_char_slots = [i for i in range(3) if pet_present[i] and not char_present[i]]
            if not any(char_present) and 0 not in missing_char_slots:
                missing_char_slots.append(0)

        if not missing_char_slots:
            active_cnt = sum(1 for i in range(3) if char_present[i] and pet_present[i])
            return frame, active_cnt

        slots_str = "、".join(str(i + 1) for i in missing_char_slots)
        logger.info("关卡准备页存在需补齐的空角色位 %s，正在原地自动补齐角色...", [i + 1 for i in missing_char_slots])
        ui_log(f"检测到准备页第 {slots_str} 号位缺少出战角色，正在自动补齐...")
        used_cells: set[tuple[int, int]] = set()
        for slot_idx in missing_char_slots:
            cx, cy = STAGE_PREP_CHAR_POINTS_1080[slot_idx]
            pt_char = Point.from_1080p(cx, cy, name=f"open_stage_char_{slot_idx + 1}")
            open_t = Timer(5.0, count=5).start()
            click_cd = Timer(1.25, count=1)
            while not open_t.reached():
                if click_cd.reached():
                    self.ctx.click(pt_char, frame=frame, jitter=False, post_delay=0.55)
                    click_cd.reset()
                frame = self.ctx.grab()
                if is_stage_prep_drawer_open(frame):
                    self.ctx.sleep(0.28)
                    frame = self.ctx.grab()
                    break
                self.ctx.sleep(0.15)
            picked = False
            for ry in (270, 418, 566):
                for rx in (154, 298, 442, 586, 730):
                    if (rx, ry) in used_cells:
                        continue
                    badge = frame.canvas_1080[max(0, ry - 56) : max(1, ry - 38), max(0, rx - 52) : max(1, rx - 34)]
                    hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
                    has_num = float(((hsv[:, :, 1] <= 38) & (hsv[:, :, 2] >= 65) & (hsv[:, :, 2] <= 150)).mean()) >= 0.28
                    plate = frame.luma_1080[min(1079, ry + 50) : min(1080, ry + 72), max(0, rx - 35) : min(1920, rx + 35)]
                    has_card = plate.size > 0 and float((plate < 88).mean()) >= 0.35
                    if has_card and not has_num:
                        self.ctx.click(Point.from_1080p(rx, ry, name="pick_stage_char"), frame=frame, jitter=False, post_delay=0.48)
                        used_cells.add((rx, ry))
                        frame = self.ctx.grab()
                        picked = True
                        break
                if picked:
                    break
        if is_stage_prep_drawer_open(frame):
            self.ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_char_drawer_after_fill", frame=frame, jitter=False, post_delay=0.50)
            frame = self.ctx.grab()
        for slot_idx in missing_char_slots:
            char_present[slot_idx] = True
        active_cnt = sum(1 for i in range(3) if char_present[i] and pet_present[i])
        return frame, active_cnt

    @staticmethod
    def _serialize_batch(batch: list[ActiveBatchSlot]) -> list[dict]:
        return [
            {
                "no": s.meta.no,
                "name": s.meta.name,
                "current": s.current_casts,
                "goal": s.goal_casts,
                "remaining": s.remaining_runs,
            }
            for s in batch
        ]


class SkillFarmTask(NodeTask):
    """全自动奇波技能刷取主状态机（STAGE_PREP 原地极速换宠直刷）。"""

    task_name = "farm_skills"

    def __init__(
        self,
        ctx: TaskContext,
        catalog: KiboCatalog,
        store: ProgressStore,
        kibo_matcher: CoarseToFineKiboMatcher,
        *,
        max_batches: int = 0,
    ) -> None:
        self.catalog = catalog
        self.store = store
        self.kibo_matcher = kibo_matcher
        self.max_batches = max(0, int(max_batches))
        self.combat = DungeonCombatHelper(ctx, store)

        self.batches_done = 0
        self.last_box_page = 1
        self.known_total_boxes: Optional[int] = None
        self._drawer_at_bottom: bool = False
        self.rescan_attempted = False
        self.current_batch: list[ActiveBatchSlot] = []
        self.has_more_pending = False
        self.total_rounds_counter = [0]
        self.next_rest_threshold = [random.randint(22, 36)]
        super().__init__(ctx)

    @operation_node("ensure_caches_ready", timeout_sec=600.0, is_start=True)
    def ensure_caches_ready(self) -> NodeOutcome:
        self.store.load()
        if not self.store.has_valid_cache(self.catalog.all_kibos):
            logger.info("首次运行无完整图鉴缓存，自动执行增量图鉴扫描...")
            ui_log("首次运行尚无本地图鉴记录，先自动扫描星临图志...")
            DexScanTask(self.ctx, self.catalog, self.store, self.kibo_matcher, skip_known_completed=False).execute()
        if not self.store.last_warehouse_scan_at:
            logger.info("尚无小屋位置索引，自动执行零卸宠奇波小屋扫描...")
            ui_log("尚无奇波小屋位置记录，先自动扫描奇波小屋...")
            WarehouseScanTask(self.ctx, self.catalog, self.store, self.kibo_matcher).execute()
        return NodeOutcome.next("equip_next_batch")

    @operation_node("equip_next_batch", timeout_sec=210.0, max_retries=1)
    def equip_next_batch(self) -> NodeOutcome:
        if self.max_batches > 0 and self.batches_done >= self.max_batches:
            self._close_drawer_and_return_overworld()
            self.ctx.emit_status("已完成", f"已完成指定的 {self.max_batches} 组刷取任务。")
            ui_log(f"已完成设定的 {self.max_batches} 组刷取任务。")
            return NodeOutcome.done("达到指定组数上限")

        target_casts = int(self.ctx.config.get("target_skill_casts", 50))
        auto_higher = bool(self.ctx.config.get("auto_use_displayed_tier_if_higher", False))
        extra_runs = int(self.ctx.config.get("extra_safety_runs", 0))

        pending = self.store.get_pending_candidates(
            self.catalog.all_kibos,
            target_casts=target_casts,
            auto_higher_tier=auto_higher,
            extra_runs=extra_runs,
        )
        if not pending:
            self._close_drawer_and_return_overworld()
            self.ctx.emit_status("全部完成", f"所有在仓奇波均已达到 {target_casts} 次目标！")
            ui_log(f"全部完成：所有在仓待刷奇波均已达到 {target_casts} 次目标！")
            return NodeOutcome.done("所有待刷目标已完成")

        equipped = self._equip_up_to_three_on_stage_prep(pending)
        if not equipped:
            if not self.rescan_attempted:
                self.rescan_attempted = True
                logger.info("按缓存页码未定位到待刷奇波，自动重扫一次奇波小屋刷新索引...")
                ui_log("按原小屋页码未找到待刷奇波，正在重新扫描奇波小屋刷新位置...")
                self._close_drawer_and_return_overworld()
                WarehouseScanTask(self.ctx, self.catalog, self.store, self.kibo_matcher).execute()
                return NodeOutcome.next("equip_next_batch")
            self._close_drawer_and_return_overworld()
            self.ctx.emit_status("未找到可用奇波", "在全部奇波小屋中未找到剩余待刷奇波。")
            ui_log("在全部奇波小屋中未找到剩余可上阵的待刷奇波。")
            return NodeOutcome.done("无可用待刷奇波")

        self.rescan_attempted = False
        self.current_batch = equipped
        self.has_more_pending = len(pending) > len(equipped)
        return NodeOutcome.next("run_stage_batch")

    @operation_node("run_stage_batch", timeout_sec=2400.0, max_retries=1)
    def run_stage_batch(self) -> NodeOutcome:
        names = "、".join(s.meta.name for s in self.current_batch)
        max_runs = max((s.remaining_runs for s in self.current_batch), default=0)
        stage_name = self.combat.target_stage_name()
        ui_log(f"本组出战就绪（{names}），进入「{stage_name}」开始刷取（本组最多 {max_runs} 轮）。")
        self.combat._warned_results_clear = False
        self.combat.start_challenge_from_stage_prep(self.current_batch)
        self.combat.run_combat_rounds(
            self.current_batch,
            drop_inactive_slots=False,
            has_more_pending_in_warehouse=self.has_more_pending,
            total_rounds_counter=self.total_rounds_counter,
            next_rest_threshold=self.next_rest_threshold,
        )
        self.batches_done += 1
        self.current_batch = []
        return NodeOutcome.next("equip_next_batch")

    def _close_drawer_and_return_overworld(self) -> None:
        frame = self.ctx.grab()
        if self.ctx.navigator.detect_page_name(frame, self.ctx.matcher) == "STAGE_PREP" and is_stage_prep_drawer_open(frame):
            self.ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_stage_drawer", frame=frame, jitter=False, post_delay=0.55)
        return_to_world_or_homeland(self.ctx, timeout_sec=75.0)

    def _choose_start_page(self, pending: list[FarmCandidate], *, cur_page: Optional[int] = None) -> int:
        known_pages = sorted({p for c in pending for p in c.box_pages if p > 0})
        if not known_pages:
            return cur_page if (cur_page is not None and cur_page > 0) else self.last_box_page
        if cur_page is not None and cur_page in known_pages:
            return cur_page
        anchor_page = cur_page if (cur_page is not None and cur_page > 0) else self.last_box_page
        ahead = [p for p in known_pages if p >= anchor_page]
        return ahead[0] if ahead else known_pages[0]

    def _ensure_stage_prep_characters_filled(self, frame: FramePacket) -> FramePacket:
        """确保关卡准备页 3 个角色位均已上阵角色（若某个角色位无 `Lv.xx` 字样则自动点击补上）。"""
        filled_frame, _ = self.combat.ensure_stage_prep_playable_characters(frame, fill_all_three=True)
        return filled_frame

    def _scroll_stage_drawer_to_top(self) -> FramePacket:
        """将 STAGE_PREP 左侧奇波抽屉拉回第 1~4 行顶部（消除跨屋翻页后残留的底部滚动偏移）。"""
        self.ctx.input.drag(
            Point.from_1080p(360, 300),
            Point.from_1080p(360, 790),
            duration=0.24,
            post_delay=0.42,
        )
        self._drawer_at_bottom = False
        return self.ctx.grab()

    def _scroll_stage_drawer_to_bottom(self) -> FramePacket:
        """将 STAGE_PREP 左侧奇波抽屉下滑到底部以露出第 5~6 行（第 21~30 号槽位）。"""
        self.ctx.input.drag(
            Point.from_1080p(360, 770),
            Point.from_1080p(360, 270),
            duration=0.28,
            post_delay=0.45,
        )
        self._drawer_at_bottom = True
        return self.ctx.grab()

    def _focus_stage_pet_slot(self, slot_idx: int) -> tuple[int, FramePacket]:
        """选中 STAGE_PREP 右侧第 `slot_idx` (0..2) 号奇波槽，确保左侧奇波抽屉展开、开启显示名字并归位到列表顶部。"""
        frame = self.ctx.grab()
        kx, ky = STAGE_PREP_PET_POINTS_1080[slot_idx]
        pt = Point.from_1080p(kx, ky, name=f"stage_pet_slot_{slot_idx + 1}")

        self.ctx.click(pt, frame=frame, jitter=False, post_delay=0.42)
        frame = self.ctx.grab()
        if not is_stage_prep_drawer_open(frame) and is_team_blocked_by_flight(frame, self.ctx.matcher):
            ui_log("检测到后台飞行状态阻止更换奇波，正在退回大世界降落后重新进入...")
            w_frame = return_to_world_or_homeland(self.ctx, timeout_sec=60.0)
            ensure_overworld_dismounted_if_flying(self.ctx, w_frame, force_press=True)
            frame = self.combat.ensure_at_suliu_stage1_prep()
            frame = self._ensure_stage_prep_characters_filled(frame)
            self.ctx.click(pt, frame=frame, jitter=False, post_delay=0.45)
            frame = self.ctx.grab()

        timer = Timer(8.0, count=6).start()
        cur_box: Optional[int] = read_stage_prep_box_number(frame, self.ctx.matcher) if is_stage_prep_drawer_open(frame) else None
        while cur_box is None and not timer.reached():
            self.ctx.click(pt, frame=frame, jitter=False, post_delay=0.45)
            frame = self.ctx.grab()
            if is_stage_prep_drawer_open(frame):
                cur_box = read_stage_prep_box_number(frame, self.ctx.matcher)

        if cur_box is None:
            raise GameStuckError("在关卡准备页点击奇波槽后未能打开左侧奇波小屋抽屉。")

        build_stage_prep_names_switch().set("on", self.ctx, timeout_sec=5.0)
        frame = self._scroll_stage_drawer_to_top()
        return cur_box, frame

    def _step_stage_box_page(self, cur_page: int, direction: int) -> tuple[int, FramePacket]:
        """在 STAGE_PREP 奇波抽屉内翻一页 (`direction=1` 向右 `>`, `direction=-1` 向左 `<`，支持首尾环绕)。"""
        btn = BTN_STAGE_BOX_NEXT if direction > 0 else BTN_STAGE_BOX_PREV
        timer = Timer(5.5, count=6).start()
        cd = Timer(1.1, count=2)
        frame = self.ctx.grab()

        while not timer.reached():
            if cd.reached():
                self.ctx.click(btn, name=f"stage_flip_box_{cur_page}_{direction}", frame=frame, jitter=False, post_delay=0.28)
                cd.reset()
            frame = self.ctx.grab()
            num = read_stage_prep_box_number(frame, self.ctx.matcher)
            if num is not None and num != cur_page:
                if cur_page == 1 and direction < 0 and num > 1:
                    self.known_total_boxes = num
                elif num == 1 and direction > 0 and cur_page > 1:
                    self.known_total_boxes = cur_page
                self.ctx.sleep(0.18)
                frame = self.ctx.grab()
                return num, frame
            self.ctx.sleep(0.08)

        # 若玩家总共只有 1 页奇波小屋，点击翻页后页码保持为 1
        num = read_stage_prep_box_number(frame, self.ctx.matcher) or cur_page
        if num == cur_page == 1:
            self.known_total_boxes = 1
        return num, frame

    def _jump_stage_box_to_page(self, cur_page: int, target_page: int, *, max_boxes: int) -> tuple[int, FramePacket]:
        """利用 STAGE_PREP 奇波小屋的首尾环绕特性，沿最短环形距离跳转到 `target_page`。"""
        frame = self.ctx.grab()
        read_cur = read_stage_prep_box_number(frame, self.ctx.matcher)
        if read_cur is not None:
            cur_page = read_cur
        if cur_page == target_page:
            return cur_page, frame

        # 若尚未探测总页数且从第 1 页往高页号跳，先向左点 1 下瞬时获知精确总屋数！
        if self.known_total_boxes is None and cur_page == 1 and target_page >= 4:
            cur_page, frame = self._step_stage_box_page(1, -1)
            if cur_page == target_page or self.known_total_boxes == 1:
                return cur_page, frame

        steps = 0
        while cur_page != target_page and steps < max_boxes:
            if self.known_total_boxes and self.known_total_boxes > 1:
                total = self.known_total_boxes
                if target_page > total:
                    break
                fwd = (target_page - cur_page) % total
                bwd = (cur_page - target_page) % total
                direction = 1 if fwd <= bwd else -1
            elif cur_page - target_page >= 10 and target_page <= 3:
                # 未知总屋数但当前在高页码（如 18~20）往第 1~3 页跳时，向右顺时针环绕仅需 1~3 步且顺带测出总屋数
                direction = 1
            else:
                direction = 1 if target_page > cur_page else -1

            nxt_page, frame = self._step_stage_box_page(cur_page, direction)
            if nxt_page == cur_page:
                break
            cur_page = nxt_page
            steps += 1
        return cur_page, frame

    def _equip_up_to_three_on_stage_prep(self, pending: list[FarmCandidate]) -> list[ActiveBatchSlot]:
        """直接在『塑流圜影 I ~ VII』关卡准备页原地装配最多 3 只待刷奇波（零加载黑屏、零预设污染、零家园骑乘锁）。"""
        max_boxes = int(self.ctx.config.get("max_kibo_boxes", 60))
        by_no = {c.meta.no: c for c in pending}
        stage_name = self.combat.target_stage_name()

        self.ctx.emit_status("原地更换奇波", f"正在「{stage_name}」准备页装载待刷奇波...")
        frame = self.combat.ensure_at_suliu_stage1_prep()
        frame = self._ensure_stage_prep_characters_filled(frame)

        # 先选中第 1 号奇波槽并跳到起始页（若当前已展开的那一屋本身就在候选页集合内，直接先扫当前屋，避免已上阵奇波白翻 20 页）
        cur_page, frame = self._focus_stage_pet_slot(0)
        start_page = self._choose_start_page(pending, cur_page=cur_page)
        cur_page, frame = self._jump_stage_box_to_page(cur_page, start_page, max_boxes=max_boxes)

        equipped: list[ActiveBatchSlot] = []
        remaining_nos = set(by_no.keys())
        visited_pages: set[int] = set()

        for _ in range(max_boxes + 1):
            self.ctx.check_stop()
            if cur_page in visited_pages:
                break
            visited_pages.add(cur_page)

            # 0. Unity 在 STAGE_PREP 翻页 (< / >) 时不会自动把滚动条重置回顶部：若上一页曾下滑到底部，必须先拉回顶部再扫第 1~4 行！
            if self._drawer_at_bottom:
                frame = self._scroll_stage_drawer_to_top()

            # 1. 先扫当前屋上半屏 4×5 = 20 个槽位（第 1~20 格）
            cur_page, equipped, frame, _ = self._try_equip_from_layout(
                frame,
                layout=STAGE_PREP_TOP_GRID,
                cur_page=cur_page,
                max_boxes=max_boxes,
                is_bottom_scroll=False,
                by_no=by_no,
                remaining_nos=remaining_nos,
                equipped=equipped,
            )

            # 2. 若尚未装满 3 只且第 4 行存在奇波（或第 3 行满员，说明下方第 5~6 行可能藏有第 21~30 号奇波），下滑扫底部 2×5 = 10 槽
            if len(equipped) < 3 and remaining_nos:
                if self._drawer_at_bottom:
                    frame = self._scroll_stage_drawer_to_top()
                top_slots = self.kibo_matcher.inspect_grid_slots(frame, layout=STAGE_PREP_TOP_GRID)
                row3_occupied = sum(1 for s in top_slots if s.row == 2 and s.occupied)
                row4_occupied = sum(1 for s in top_slots if s.row == 3 and s.occupied)
                if row4_occupied >= 1 or row3_occupied >= 5:
                    frame = self._scroll_stage_drawer_to_bottom()
                    cur_page, equipped, frame, _ = self._try_equip_from_layout(
                        frame,
                        layout=STAGE_PREP_BOT_GRID,
                        cur_page=cur_page,
                        max_boxes=max_boxes,
                        is_bottom_scroll=True,
                        by_no=by_no,
                        remaining_nos=remaining_nos,
                        equipped=equipped,
                    )

            if len(equipped) >= 3 or not remaining_nos:
                break

            if self.known_total_boxes is not None and len(visited_pages) >= self.known_total_boxes:
                break

            unvisited_known = sorted(
                {p for no in remaining_nos if no in by_no for p in by_no[no].box_pages if p > 0 and p not in visited_pages}
            )
            if unvisited_known:
                ahead = [p for p in unvisited_known if p >= cur_page]
                target_next = ahead[0] if ahead else unvisited_known[0]
                nxt_page, frame = self._jump_stage_box_to_page(cur_page, target_next, max_boxes=max_boxes)
            else:
                nxt_page, frame = self._step_stage_box_page(cur_page, 1)
            if nxt_page == cur_page or nxt_page in visited_pages:
                break
            cur_page = nxt_page

        return equipped

    def _try_equip_from_layout(
        self,
        frame: FramePacket,
        *,
        layout,
        cur_page: int,
        max_boxes: int,
        is_bottom_scroll: bool,
        by_no: dict[str, FarmCandidate],
        remaining_nos: set[str],
        equipped: list[ActiveBatchSlot],
    ) -> tuple[int, list[ActiveBatchSlot], FramePacket, bool]:
        changed = False
        tried_nos: set[str] = set()
        for _ in range(3):
            if len(equipped) >= 3 or not remaining_nos:
                break
            hits = [
                h
                for h in self.kibo_matcher.locate_targets_on_page(
                    frame,
                    remaining_nos,
                    layout=layout,
                    skip_equipped=False,
                    skip_status_badged=False,
                )
                if h.no in remaining_nos and h.no not in tried_nos
            ]
            if not hits:
                break
            hit = hits[0]
            tried_nos.add(hit.no)
            target_slot_idx = len(equipped)
            px_1080 = layout.col_x[hit.col]
            py_1080 = layout.row_pill_y[hit.row]
            sy_1080 = layout.row_sprite_y[hit.row]

            already_on_target = (
                hit.equipped_glow
                and self.kibo_matcher._has_stage_team_badge_1080(frame.canvas_1080, px_1080, sy_1080)
                and self.kibo_matcher._has_stage_focused_glow_1080(frame.canvas_1080, px_1080, py_1080)
            )
            if not already_on_target:
                if hit.equipped_glow:
                    # 目标奇波已提前挂在当前编队的其他槽位上：先点 1 下（可能直接换到当前选中槽，也可能从旧槽卸下）
                    self.ctx.click(hit.click_point, name=f"unequip_existing_{hit.no}", frame=frame, jitter=False, post_delay=0.36)
                    frame = self.ctx.grab()
                    now_badged = self.kibo_matcher._has_stage_team_badge_1080(frame.canvas_1080, px_1080, sy_1080)
                    now_focused = self.kibo_matcher._has_stage_focused_glow_1080(frame.canvas_1080, px_1080, py_1080)
                    if now_badged and now_focused:
                        already_on_target = True
                    elif now_badged and not now_focused:
                        # 跨槽直接点击未能卸下：遍历其余槽位定位并主动卸下该奇波，再切回 target_slot_idx
                        for other_idx in range(3):
                            if other_idx == target_slot_idx:
                                continue
                            box_other, frame = self._focus_stage_pet_slot(other_idx)
                            cur_page, frame = self._jump_stage_box_to_page(box_other, cur_page, max_boxes=max_boxes)
                            if is_bottom_scroll:
                                frame = self._scroll_stage_drawer_to_bottom()
                            elif self._drawer_at_bottom:
                                frame = self._scroll_stage_drawer_to_top()
                            if self.kibo_matcher._has_stage_focused_glow_1080(frame.canvas_1080, px_1080, py_1080):
                                self.ctx.click(
                                    hit.click_point,
                                    name=f"unequip_other_slot_{other_idx + 1}_{hit.no}",
                                    frame=frame,
                                    jitter=False,
                                    post_delay=0.36,
                                )
                                break
                        box_now, frame = self._focus_stage_pet_slot(target_slot_idx)
                        cur_page, frame = self._jump_stage_box_to_page(box_now, cur_page, max_boxes=max_boxes)
                        if is_bottom_scroll:
                            frame = self._scroll_stage_drawer_to_bottom()
                        elif self._drawer_at_bottom:
                            frame = self._scroll_stage_drawer_to_top()
                    else:
                        box_now, frame = self._focus_stage_pet_slot(target_slot_idx)
                        cur_page, frame = self._jump_stage_box_to_page(box_now, cur_page, max_boxes=max_boxes)
                        if is_bottom_scroll:
                            frame = self._scroll_stage_drawer_to_bottom()
                        elif self._drawer_at_bottom:
                            frame = self._scroll_stage_drawer_to_top()

                if not already_on_target:
                    # 此时焦点已锁定在 target_slot_idx 且画面停留在 cur_page，单击后复核左上角 (1) 入队灰圈角标防吞点击
                    self.ctx.click(hit.click_point, name=f"equip_stage_kibo_{hit.no}", frame=frame, jitter=False, post_delay=0.36)
                    frame = self.ctx.grab()
                    if not self.kibo_matcher._has_stage_team_badge_1080(frame.canvas_1080, px_1080, sy_1080):
                        self.ctx.click(hit.click_point, name=f"retry_equip_stage_kibo_{hit.no}", frame=frame, jitter=False, post_delay=0.40)
                        frame = self.ctx.grab()

            cand = by_no[hit.no]
            remaining_nos.discard(hit.no)
            equipped.append(
                ActiveBatchSlot(
                    meta=cand.meta,
                    current_casts=cand.current_casts,
                    goal_casts=cand.goal_casts,
                    remaining_runs=cand.needed_runs,
                )
            )
            changed = True
            self.last_box_page = cur_page
            logger.info(
                "STAGE_PREP 原地成功装备奇波 NO.%s %s (%s/%s, 第 %d 屋) -> 第 %d 号位。",
                cand.meta.no,
                cand.meta.name,
                hit.method,
                layout.name,
                cur_page,
                target_slot_idx + 1,
            )
            ui_log(
                f"已上阵第 {target_slot_idx + 1} 号位：NO.{cand.meta.no} {cand.meta.name}"
                f"（进度 {cand.current_casts}/{cand.goal_casts} 次，第 {cur_page} 屋）"
            )
            self.ctx.emit_status(
                "原地更换奇波",
                f"已装备 {len(equipped)}/3 只：{', '.join(s.meta.name for s in equipped)}",
                current_batch=DungeonCombatHelper._serialize_batch(equipped),
            )

            # 若还需继续装下一槽，立刻切到下一槽并跳回 cur_page 对应滚动位置（下一轮循环基于最新帧重新定位）
            if len(equipped) < 3 and remaining_nos:
                box_after_focus, frame = self._focus_stage_pet_slot(len(equipped))
                cur_page, frame = self._jump_stage_box_to_page(box_after_focus, cur_page, max_boxes=max_boxes)
                if is_bottom_scroll:
                    frame = self._scroll_stage_drawer_to_bottom()
                elif self._drawer_at_bottom:
                    frame = self._scroll_stage_drawer_to_top()

        return cur_page, equipped, frame, changed


class SemiAutoTask(NodeTask):
    """半自动刷取任务：直接使用玩家指定的预设小队按目标次数刷完一轮。"""

    task_name = "semi_auto"

    def __init__(self, ctx: TaskContext, store: ProgressStore) -> None:
        self.store = store
        self.combat = DungeonCombatHelper(ctx, store)
        super().__init__(ctx)

    @operation_node("run_semi_auto_round", timeout_sec=2400.0, max_retries=1, is_start=True)
    def run_semi_auto_round(self) -> NodeOutcome:
        target_casts = int(self.ctx.config.get("target_skill_casts", 50))
        extra_runs = int(self.ctx.config.get("extra_safety_runs", 0))
        preset_num = int(self.ctx.config.get("team_preset_number", 10))
        needed = max(1, target_casts + extra_runs)
        batch = [
            ActiveBatchSlot(
                meta=KiboMeta(
                    no=f"semi_{i + 1}",
                    sort_key=float(i + 1),
                    id=f"semi_{i + 1}",
                    name=f"{i + 1}号位奇波",
                    element="",
                    race="",
                    stage="",
                    role="",
                    special=False,
                ),
                current_casts=0,
                goal_casts=target_casts,
                remaining_runs=needed,
            )
            for i in range(3)
        ]
        stage_name = self.combat.target_stage_name()
        ui_log(f"开始半自动刷取：使用第 {preset_num} 小队进入「{stage_name}」（目标 {needed} 轮）。")
        self.combat._warned_results_clear = False
        self.combat.navigate_and_start_stage(batch, select_preset_num=preset_num)
        self.combat.run_combat_rounds(batch, drop_inactive_slots=True, select_preset_num=preset_num)
        cur_f = self.ctx.grab()
        if self.ctx.navigator.detect_page_name(cur_f, self.ctx.matcher) == "STAGE_PREP" and is_stage_prep_drawer_open(cur_f):
            self.ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_semi_stage_drawer", frame=cur_f, jitter=False, post_delay=0.55)
        return_to_world_or_homeland(self.ctx, timeout_sec=75.0)
        self.ctx.emit_status("已完成", f"半自动刷取已完成（目标 {target_casts} 次）。", current_batch=[])
        ui_log(f"半自动刷取已完成（目标 {target_casts} 次）。")
        return NodeOutcome.done("半自动刷取完成")
