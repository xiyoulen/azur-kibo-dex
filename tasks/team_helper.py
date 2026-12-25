"""
编队与快捷编队公共辅助组件（1920×1080 标准归一化坐标，零卸宠无损访问奇波小屋）。
"""
from __future__ import annotations

import logging
import re
from typing import Optional

import cv2

from engine.box import Box, FramePacket, Point
from engine.matcher import TemplateAnchor
from engine.runner import TaskContext
from engine.timer import GameStuckError, Timer
from engine.ui_log import ui_log
from game.kibo_matcher import (
    BOX_COL_X_1080,
    BOX_ROW_PILL_Y_1080,
    CoarseToFineKiboMatcher,
    QUICK_TEAM_CHAR_POINTS_1080,
    QUICK_TEAM_LEVEL_POINTS_1080,
    QUICK_TEAM_PET_POINTS_1080,
)
from game.pages import (
    ANCHOR_ESC_TEAM,
    ANCHOR_TEAM_LIST_ICON,
    ANCHOR_TEAM_QUICK_BTN,
    BTN_QUICK_TEAM_NEXT,
    BTN_QUICK_TEAM_PREV,
    BTN_TOP_RIGHT_CLOSE,
    build_quick_names_switch,
    has_next_kibo_box_1080,
    has_prev_kibo_box_1080,
    is_flying_mount_hud,
    is_loading_transition_1080,
    is_team_blocked_by_flight,
    read_kibo_box_number,
    return_to_world_or_homeland,
)

logger = logging.getLogger("azur.team")

TEAM_PRESET_NAMES = dict(enumerate((f"第{n}小队" for n in "一二三四五六七八九十"), 1))
ANCHOR_CHAR_EMPTY = TemplateAnchor("quick_team_char_empty", Box(0, 0, 1, 1), threshold=0.73)
ANCHOR_CHAR_EMPTY_SEL = TemplateAnchor("quick_team_char_empty_selected", Box(0, 0, 1, 1), threshold=0.73)
ANCHOR_PET_EMPTY_SEL = TemplateAnchor("quick_team_empty_selected", Box(0, 0, 1, 1), threshold=0.72)

# 点击快捷编队装备后关闭悬浮详情卡的安全空白区（1080p）
QUICK_PANEL_DISMISS_POINTS = (
    Point.from_1080p(1635, 112, name="dismiss_panel_1"),
    Point.from_1080p(1725, 131, name="dismiss_panel_2"),
)


def read_team_preset_rows_1080(ctx: TaskContext, frame: FramePacket) -> dict[int, float]:
    """读取预设抽屉左侧两位编号 ('01'..'10') 及其归一化中心 Y (0.0~1.0)。"""
    rows: dict[int, float] = {}
    items = ctx.matcher.ocr_box(frame, Box.from_1080p(105, 178, 148, 870, name="preset_numbers"))
    for it in items:
        num = it.normalized_text.strip()
        if it.score >= 0.82 and re.fullmatch(r"[0-9]{2}", num) and int(num) > 0:
            rows[int(num)] = it.box.center.y
    return rows


def ensure_overworld_dismounted_if_flying(
    ctx: TaskContext,
    frame: Optional[FramePacket] = None,
    *,
    force_press: bool = False,
) -> FramePacket:
    """
    若角色在大世界处于飞行骑乘状态（右侧显示「降低高度/退出骑乘」或顶部提示「飞行中无法打开编队」），
    自动按下退出骑乘键并等待角色平稳落地（高空下落超时未响应会自动补按重试）。
    """
    cur_frame = frame if frame is not None else ctx.grab()
    if not force_press and not (
        is_flying_mount_hud(cur_frame, ctx.matcher) or is_team_blocked_by_flight(cur_frame, ctx.matcher)
    ):
        return cur_frame

    hk_dismount = str(ctx.config.get("hotkeys", {}).get("dismount", "t"))
    ctx.emit_status("退出骑乘", "飞行状态下无法调整编队，正在自动退出骑乘并等待落地...")
    ui_log(f"检测到飞行骑乘状态，正在按 {hk_dismount.upper()} 退出骑乘并等待落地...")
    logger.info("检测到飞行骑乘状态阻止编队/进本，自动按 %s 退出骑乘...", hk_dismount.upper())

    ctx.press_key(hk_dismount, name="dismount_flight", hold=0.08, post_delay=0.45)
    land_timer = Timer(8.0, count=8).start()
    retry_cd = Timer(2.3, count=3).start()
    clear_streak = 0

    while True:
        cur_frame = ctx.grab()
        still_flying = is_flying_mount_hud(cur_frame, ctx.matcher)
        still_blocked = is_team_blocked_by_flight(cur_frame, ctx.matcher)
        page_now = ctx.navigator.detect_page_name(cur_frame, ctx.matcher)
        if page_now in ("OVERWORLD", "UNKNOWN") and not still_flying and not still_blocked:
            clear_streak += 1
            if clear_streak >= 2:
                return cur_frame
        else:
            clear_streak = 0

        if land_timer.reached():
            if still_flying:
                raise GameStuckError(
                    f"已尝试按 {hk_dismount.upper()} 退出飞行骑乘但角色仍未落地，请先手动降落（或检查设置中的「召唤坐骑」键位）后再试。"
                )
            return cur_frame

        if still_flying and retry_cd.reached():
            logger.info("角色仍在飞行高度中，补按 %s 重试退出骑乘...", hk_dismount.upper())
            ctx.press_key(hk_dismount, name="dismount_flight_retry", hold=0.08, post_delay=0.45)
            retry_cd.reset()
            continue

        ctx.sleep(0.18)


def open_team_overview_safely(ctx: TaskContext) -> FramePacket:
    """
    从任意界面安全打开「编队总览」(`TEAM_OVERVIEW`)：
    - 若当前在其他菜单（如日渡尘影、委托、Esc 主菜单、图鉴），先退回大世界/家园，避免后台角色处于飞行状态时在 Esc 菜单狂点「编队」无响应死循环；
    - 在大世界自动检测飞行骑乘 HUD 与「飞行中无法打开编队」提示，先落地退出骑乘再打开编队；
    - 兼容家园场景与未同步编队快捷键场景（落地确认无飞行阻拦后可通过 Esc 菜单点击「编队」进入）。
    """
    frame = ctx.grab()
    cur = ctx.navigator.detect_page_name(frame, ctx.matcher)
    if cur == "TEAM_OVERVIEW":
        return frame
    if cur in ("TEAM_QUICK", "TEAM_PRESET_LIST"):
        return ctx.goto("TEAM_OVERVIEW", timeout_sec=10.0)

    if cur != "OVERWORLD":
        frame = return_to_world_or_homeland(ctx, timeout_sec=25.0)

    hk_team = str(ctx.config.get("hotkeys", {}).get("open_team", "l"))
    hk_esc = str(ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))

    for attempt in range(2):
        frame = ensure_overworld_dismounted_if_flying(ctx, frame)
        ctx.press_key(hk_team, name="open_team_hotkey", post_delay=0.45)
        frame = ctx.grab()

        if is_team_blocked_by_flight(frame, ctx.matcher) or is_flying_mount_hud(frame, ctx.matcher):
            frame = ensure_overworld_dismounted_if_flying(ctx, frame, force_press=True)
            ctx.press_key(hk_team, name="open_team_after_dismount", post_delay=0.55)
            frame = ctx.grab()

        wait_t = Timer(3.2, count=4).start()
        while not wait_t.reached():
            if ctx.navigator.detect_page_name(frame, ctx.matcher) == "TEAM_OVERVIEW":
                return frame
            if is_team_blocked_by_flight(frame, ctx.matcher) or is_flying_mount_hud(frame, ctx.matcher):
                break
            ctx.sleep(0.16)
            frame = ctx.grab()

        if ctx.navigator.detect_page_name(frame, ctx.matcher) == "TEAM_OVERVIEW":
            return frame

        if is_team_blocked_by_flight(frame, ctx.matcher) or is_flying_mount_hud(frame, ctx.matcher):
            continue

        # 兼容家园场景或自定义编队键：唤出 Esc 主菜单并点击右上角「编队」（最多尝试 2 次点击，若被飞行拦截则立刻退回大世界下坐骑）
        if ctx.navigator.detect_page_name(frame, ctx.matcher) != "ESC_MENU":
            ctx.press_key(hk_esc, name="open_esc_for_team", post_delay=0.75)
            frame = ctx.grab()

        if ctx.navigator.detect_page_name(frame, ctx.matcher) == "ESC_MENU":
            for _ in range(2):
                ctx.click(ANCHOR_ESC_TEAM, name="click_esc_team_btn", frame=frame, post_delay=0.80)
                frame = ctx.grab()
                if ctx.navigator.detect_page_name(frame, ctx.matcher) == "TEAM_OVERVIEW":
                    return frame
                if is_team_blocked_by_flight(frame, ctx.matcher):
                    break
            # 仍在 ESC_MENU 未能进入编队（通常为后台处于飞行/腾空状态），先关闭主菜单退回大世界按退出骑乘键
            if ctx.navigator.detect_page_name(frame, ctx.matcher) == "ESC_MENU":
                ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_esc_for_dismount", frame=frame, jitter=False, post_delay=0.70)
                frame = ensure_overworld_dismounted_if_flying(ctx, ctx.grab(), force_press= (attempt == 0))

    return ctx.goto("TEAM_OVERVIEW", timeout_sec=10.0)


def open_team_and_select_preset(ctx: TaskContext, preset_number: int) -> FramePacket:
    """从任意界面进入编队总览并切换到用户指定的预设小队（如第 10 小队）。"""
    frame = open_team_overview_safely(ctx)

    target_name = TEAM_PRESET_NAMES.get(preset_number, f"第{preset_number}小队")
    hdr_items = ctx.matcher.ocr_box(frame, Box.from_1080p(1530, 15, 1759, 79, name="team_header_name"))
    hdr_text = "".join(it.normalized_text for it in hdr_items)
    if target_name in hdr_text:
        return frame

    # 打开预设抽屉并定位目标编号
    frame = ctx.goto("TEAM_PRESET_LIST", timeout_sec=8.0)
    find_timer = Timer(10.0, count=6).start()
    while True:
        rows = read_team_preset_rows_1080(ctx, frame)
        if preset_number in rows:
            row_y = rows[preset_number]
            ctx.click(Point(420 / 1920.0, row_y, name=f"select_preset_{preset_number}"), frame=frame, jitter=False, post_delay=0.45)
            break
        if find_timer.reached():
            raise GameStuckError(f"在预设编队列表中未找到第 {preset_number} 小队。")
        min_seen = min(rows) if rows else 1
        # 目标编号更大则向上拖列表，更小则向下拖列表
        if preset_number > min_seen:
            ctx.input.drag(Point.from_1080p(380, 740), Point.from_1080p(380, 320), duration=0.30, post_delay=0.35)
        else:
            ctx.input.drag(Point.from_1080p(380, 320), Point.from_1080p(380, 740), duration=0.30, post_delay=0.35)
        frame = ctx.grab()

    # 关闭预设抽屉回到编队总览
    if ctx.navigator.detect_page_name(ctx.grab(), ctx.matcher) == "TEAM_PRESET_LIST":
        ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_team_preset_drawer", jitter=False, post_delay=0.35)
    return ctx.goto("TEAM_OVERVIEW", timeout_sec=8.0)


def read_quick_team_occupied_pet_slots(ctx: TaskContext, frame: FramePacket) -> set[int]:
    """检测快捷编队顶部 3 个奇波位哪些已装有奇波。"""
    occupied: set[int] = set()
    gray = frame.luma_1080
    for slot, (x, y) in enumerate(QUICK_TEAM_LEVEL_POINTS_1080):
        _, text, conf = ctx.matcher.ocr_line(frame, Box.from_1080p(x - 14, y - 11, x + 28, y + 11))
        plate = gray[y - 5 : y + 6, x + 12 : x + 23]
        if conf >= 0.62 and re.search(r"(?:[Ll][Vv]|[\u4e00-\u9fa5]{2})", text):
            occupied.add(slot)
        elif plate.size and float((plate < 110).mean()) > 0.45 and float((plate > 200).mean()) > 0.08:
            occupied.add(slot)
    return occupied


def ensure_quick_team_characters_filled(ctx: TaskContext, frame: FramePacket) -> FramePacket:
    """检查快捷编队 3 个角色位是否有空位，若有空位则自动补齐 3 名角色。"""
    empty_slots: list[int] = []
    for slot, (cx, cy) in enumerate(QUICK_TEAM_CHAR_POINTS_1080):
        roi = Box.from_1080p(cx - 33, cy - 29, cx + 34, cy + 28)
        if (
            ctx.matcher.match(frame, "quick_team_char_empty", roi, threshold=0.73).matched
            or ctx.matcher.match(frame, "quick_team_char_empty_selected", roi, threshold=0.73).matched
        ):
            empty_slots.append(slot)

    if not empty_slots:
        return frame

    logger.info("快捷编队存在空角色位 %s，正在自动补齐角色...", [s + 1 for s in empty_slots])
    ctx.click(Point.from_1080p(*QUICK_TEAM_CHAR_POINTS_1080[empty_slots[0]], name="click_empty_char"), frame=frame, jitter=False, post_delay=0.45)
    frame = ctx.grab()

    # 从下方角色网格挑选非暗底角色填入空位
    gray = frame.luma_1080
    picked = 0
    for y in (532, 693, 854):
        for x in range(296, 1620, 147):
            plate = gray[y + 50 : y + 65, x - 28 : x + 28]
            if plate.size and float((plate < 85).mean()) >= 0.22 and float((plate > 190).mean()) >= 0.06:
                ctx.click(Point.from_1080p(x, y, name="pick_character"), frame=frame, jitter=False, post_delay=0.38)
                picked += 1
                frame = ctx.grab()
                gray = frame.luma_1080
                if picked >= len(empty_slots) + 1:
                    break
        if picked >= len(empty_slots) + 1:
            break
    return frame


def select_quick_team_kibo_slot(ctx: TaskContext, slot_idx: int, *, enable_names: bool = True) -> FramePacket:
    """在快捷编队中点击第 `slot_idx` (0..2) 个奇波槽以展开下方 3×10 奇波小屋网格。"""
    frame = ctx.goto("TEAM_QUICK", timeout_sec=8.0)
    pt = Point.from_1080p(*QUICK_TEAM_PET_POINTS_1080[slot_idx], name=f"quick_pet_slot_{slot_idx + 1}")
    timer = Timer(8.0, count=6).start()
    while True:
        if CoarseToFineKiboMatcher.is_grid_settled(frame):
            _, title_norm, _ = ctx.matcher.ocr_line(frame, Box.from_1080p(858, 399, 1061, 443))
            if "角色选择" not in title_norm:
                break
        if timer.reached():
            raise GameStuckError(f"点击第 {slot_idx + 1} 号奇波槽后未能展开奇波小屋网格。")
        ctx.click(pt, frame=frame, jitter=False, interval=1.1, post_delay=0.35)
        frame = ctx.grab()

    if enable_names:
        build_quick_names_switch().set("on", ctx, timeout_sec=5.0)
        frame = ctx.grab()
    return frame


def wait_kibo_grid_ready(ctx: TaskContext, *, dismiss_popup_card: bool = False) -> FramePacket:
    timer = Timer(6.0, count=6).start()
    dismiss_idx = 0
    while True:
        frame = ctx.grab()
        if CoarseToFineKiboMatcher.is_grid_settled(frame):
            return frame
        if dismiss_popup_card and dismiss_idx < len(QUICK_PANEL_DISMISS_POINTS):
            ctx.click(QUICK_PANEL_DISMISS_POINTS[dismiss_idx], frame=frame, jitter=False, post_delay=0.20)
            dismiss_idx += 1
        if timer.reached():
            return frame
        ctx.sleep(0.10)


def step_kibo_box_page(ctx: TaskContext, current_page: int, direction: int = 1) -> Optional[tuple[int, FramePacket]]:
    """向后 (`direction=1`) 或向前 (`direction=-1`) 翻一页奇波小屋，若已在边界则返回 None。"""
    frame = wait_kibo_grid_ready(ctx)
    if direction > 0 and not has_next_kibo_box_1080(frame):
        return None
    if direction < 0 and not has_prev_kibo_box_1080(frame):
        return None

    expected = current_page + direction
    btn = BTN_QUICK_TEAM_NEXT if direction > 0 else BTN_QUICK_TEAM_PREV
    timer = Timer(6.5, count=8).start()
    click_cd = Timer(1.3, count=2)

    while True:
        if click_cd.reached():
            ctx.click(btn, name=f"flip_box_{current_page}_to_{expected}", frame=frame, jitter=False, post_delay=0.22)
            click_cd.reset()

        frame = ctx.grab()
        if CoarseToFineKiboMatcher.is_grid_settled(frame):
            num = read_kibo_box_number(frame, ctx.matcher)
            if num == expected:
                return expected, frame
            if direction < 0 and expected == 1 and not has_prev_kibo_box_1080(frame):
                return 1, frame

        if timer.reached():
            last_num = read_kibo_box_number(frame, ctx.matcher)
            if last_num is not None and last_num != current_page:
                return last_num, frame
            raise GameStuckError(f"奇波小屋从第 {current_page} 页翻至第 {expected} 页超时（最后读到 {last_num}）。")
        ctx.sleep(0.10)


def jump_kibo_box_to_page(ctx: TaskContext, target_page: int, *, max_boxes: int = 60) -> tuple[int, FramePacket]:
    """在快捷编队中跳转到指定小屋页码 `target_page`。"""
    frame = wait_kibo_grid_ready(ctx, dismiss_popup_card=True)
    cur = read_kibo_box_number(frame, ctx.matcher)

    # 若暂未读出当前页码且目标是第 1 页，向左回到无 `<` 箭头为止
    if cur is None:
        rewind_guard = 0
        while has_prev_kibo_box_1080(frame) and rewind_guard < max_boxes:
            ctx.click(BTN_QUICK_TEAM_PREV, name=f"rewind_box_step_{rewind_guard}", frame=frame, jitter=False, post_delay=0.22)
            frame = wait_kibo_grid_ready(ctx)
            cur = read_kibo_box_number(frame, ctx.matcher)
            if cur is not None:
                break
            rewind_guard += 1
        if cur is None:
            cur = 1

    steps_guard = 0
    while cur != target_page and steps_guard < max_boxes:
        direction = 1 if target_page > cur else -1
        stepped = step_kibo_box_page(ctx, cur, direction=direction)
        if stepped is None:
            break
        cur, frame = stepped
        steps_guard += 1
    return cur, frame
