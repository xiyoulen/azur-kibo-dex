"""
自动检测显示器物理尺寸与可用工作区，并进入游戏内「设置 -> 图像」校准为标准 16:9 无挤压分辨率 (`Ensure1080pWindowedTask`)：

1. **2K / 4K / 带鱼屏等大屏显示器**（工作区可完整容纳带标题栏的 `1920×1080` 窗口）：
   - 自动切换为 **`窗口 + 1920×1080`**（1:1 原生像素，不占满全屏）。
2. **`1920×1080` 笔记本 / 台式显示器**（工作区高度扣除任务栏与窗口标题栏后不足 `1115px`，强开 `1920×1080` 窗口会被 Windows 挤扁为 `1920×1051` 等畸形比例）：
   - 自动切换为 **`全屏（Unity 无边框全屏） + 1920×1080`**，消除标题栏挤压，保持 **1:1 严格 `1920×1080` 客户区**。
3. **低于 `1920×1080` 的小屏笔记本**（如 `1366×768` / `1600×900`）：
   - 自动切换为 **`窗口 + 1280×720`** 标准 `16:9` 比例，由 `FramePacket.canvas_1080` 等比无损归一。
4. **全比例初始画面兼容（`21:9` 带鱼屏 / `16:10` 屏 / `4:3` 屏）**：
   - 左上角主菜单设置齿轮采用「宽幅搜索框 + 按原生高度等比无拉伸模板匹配」双路定位，防止带鱼屏横向压缩导致圆形齿轮失配；
   - 底部「图像」页签与页面内「显示模式」「分辨率」均通过原生分辨率 OCR 动态定位同行右侧当前值点击，任意初始屏幕长宽比均不会点偏。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import logging
import re
from typing import Optional

import cv2
import numpy as np
import win32con

from engine.box import Box, FramePacket, Point
from engine.runner import NodeOutcome, NodeTask, TaskContext, operation_node
from engine.timer import Timer
from engine.ui_log import ui_log

logger = logging.getLogger("azur.ensure_1080p")

user32 = ctypes.windll.user32

PT_ESC_SETTINGS_ICON = Point.from_1080p(186, 108, name="esc_settings_icon")
PT_SETTINGS_GRAPHICS_TAB = Point.from_1080p(899, 1012, name="settings_graphics_tab")
PT_DISPLAY_MODE_DROPDOWN = Point.from_1080p(1402, 383, name="display_mode_dropdown")
PT_RESOLUTION_DROPDOWN = Point.from_1080p(1402, 457, name="resolution_dropdown")


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


@dataclass(frozen=True)
class DisplayTargetPlan:
    width: int
    height: int
    windowed: bool
    label: str

    @property
    def mode_keyword(self) -> str:
        return "窗口" if self.windowed else "全屏"


def _windowed_outer_size(client_w: int, client_h: int) -> tuple[int, int]:
    rect = wintypes.RECT(0, 0, int(client_w), int(client_h))
    style = win32con.WS_OVERLAPPED | win32con.WS_CAPTION | win32con.WS_SYSMENU | win32con.WS_MINIMIZEBOX
    if user32.AdjustWindowRect(ctypes.byref(rect), style, False):
        return rect.right - rect.left, rect.bottom - rect.top
    return client_w + 16, client_h + 39


def get_monitor_metrics(hwnd: int = 0) -> tuple[int, int, int, int]:
    """返回游戏所在显示器的 `(screen_w, screen_h, work_w, work_h)` 真实物理像素。"""
    MONITOR_DEFAULTTOPRIMARY = 1
    hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd or 0), MONITOR_DEFAULTTOPRIMARY)
    mi = _MONITORINFO()
    mi.cbSize = ctypes.sizeof(_MONITORINFO)
    if hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        scr_w = mi.rcMonitor.right - mi.rcMonitor.left
        scr_h = mi.rcMonitor.bottom - mi.rcMonitor.top
        work_w = mi.rcWork.right - mi.rcWork.left
        work_h = mi.rcWork.bottom - mi.rcWork.top
        if scr_w > 0 and scr_h > 0:
            return scr_w, scr_h, work_w, work_h
    scr_w = int(user32.GetSystemMetrics(0))
    scr_h = int(user32.GetSystemMetrics(1))
    work_rect = wintypes.RECT()
    if user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work_rect), 0):  # SPI_GETWORKAREA
        return scr_w, scr_h, work_rect.right - work_rect.left, work_rect.bottom - work_rect.top
    return scr_w, scr_h, scr_w, max(0, scr_h - 48)


def choose_display_target_plan(
    hwnd: int = 0,
    *,
    monitor_metrics: tuple[int, int, int, int] | None = None,
) -> DisplayTargetPlan:
    """根据当前显示器尺寸与工作区自动规划最佳不挤压 16:9 目标档位。"""
    scr_w, scr_h, work_w, work_h = monitor_metrics or get_monitor_metrics(hwnd)
    req_1080_w, req_1080_h = _windowed_outer_size(1920, 1080)

    # 1. 2K / 4K / 带鱼屏大屏：工作区装得下带标题栏的 1920×1080 窗口 -> 1920×1080 窗口模式
    if work_w >= req_1080_w and work_h >= req_1080_h:
        return DisplayTargetPlan(1920, 1080, True, "1920×1080 窗口模式")

    # 2. 原生 1920×1080 屏幕（含 100%/125%/150% 缩放笔记本）：窗口模式会被标题栏挤成 1920×1051 -> 1920×1080 全屏模式
    if scr_w >= 1920 and scr_h >= 1080:
        return DisplayTargetPlan(1920, 1080, False, "1920×1080 全屏模式")

    # 3. 物理分辨率低于 1920×1080 的小屏笔记本（如 1600×900 / 1366×768）
    for cw, ch in ((1600, 900), (1280, 720)):
        rw, rh = _windowed_outer_size(cw, ch)
        if work_w >= rw and work_h >= rh:
            return DisplayTargetPlan(cw, ch, True, f"{cw}×{ch} 窗口模式")
    return DisplayTargetPlan(1280, 720, False, "1280×720 全屏模式")


def check_window_matches_plan(hwnd: int, width: int, height: int) -> tuple[bool, str, DisplayTargetPlan]:
    plan = choose_display_target_plan(hwnd)
    style = user32.GetWindowLongW(hwnd, win32con.GWL_STYLE)
    has_caption = bool(style & win32con.WS_CAPTION)
    mode_str = "窗口" if has_caption else "全屏/无边框"
    if width == plan.width and height == plan.height and (has_caption == plan.windowed):
        return True, f"{width}×{height} {mode_str}模式", plan
    if width == 1920 and height == 1080 and plan.width == 1920 and not plan.windowed:
        return True, f"1920×1080 {mode_str}模式", plan
    squash_hint = "，被标题栏挤压非16:9" if (width == 1920 and 980 <= height < 1080) else ""
    return False, f"{width}×{height} ({mode_str}{squash_hint})", plan


def is_strict_1080p_windowed(ctx: TaskContext) -> tuple[bool, str]:
    """检查当前游戏窗口是否已处于当前显示器对应的标准无挤压 16:9 模式。"""
    ctx.capture._hwnd = None
    geom = ctx.capture.find_window()
    if geom is None:
        return False, "未找到游戏窗口"
    ok, desc, _ = check_window_matches_plan(geom.hwnd, geom.width, geom.height)
    return ok, desc


def find_esc_settings_gear_target(frame: FramePacket, ctx: TaskContext) -> Box | Point:
    """
    在任意初始长宽比（16:9 / 21:9 带鱼屏 / 16:10）下定位主菜单左上角齿轮按钮：
    1. 优先按原生高度 `1080 / native_h` 等比无拉伸裁剪左上角区域匹配 `esc_settings_icon`（圆形齿轮在带鱼屏上零变形）；
    2. 次选在放宽后的 `Box(0.01, 0.02, 0.36, 0.28)` 归一化画布内匹配；
    3. 兜底返回按高度比例换算的左上角锚点坐标。
    """
    tpl = ctx.matcher.templates.get("esc_settings_icon")
    nw, nh = frame.native_width, frame.native_height
    if tpl is not None and nw > 0 and nh > 0:
        scale = 1080.0 / float(nh)
        crop_w = min(nw, max(int(round(480.0 / scale)), tpl.width + 20))
        crop_h = min(nh, max(int(round(280.0 / scale)), tpl.height + 20))
        roi = frame.native[:crop_h, :crop_w]
        scaled_w = max(tpl.width + 2, int(round(crop_w * scale)))
        scaled_h = max(tpl.height + 2, int(round(crop_h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        roi_scaled = cv2.resize(roi, (scaled_w, scaled_h), interpolation=interp)
        if tpl.mask is not None:
            res = cv2.matchTemplate(roi_scaled, tpl.bgr, cv2.TM_CCOEFF_NORMED, mask=tpl.mask)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            res = cv2.matchTemplate(roi_scaled, tpl.bgr, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) >= 0.68:
            x1_n = (max_loc[0] / scale) / nw
            y1_n = (max_loc[1] / scale) / nh
            x2_n = ((max_loc[0] + tpl.width) / scale) / nw
            y2_n = ((max_loc[1] + tpl.height) / scale) / nh
            return Box(
                max(0.0, min(1.0, x1_n)),
                max(0.0, min(1.0, y1_n)),
                max(0.0, min(1.0, x2_n)),
                max(0.0, min(1.0, y2_n)),
                name="esc_settings_icon_aspect",
            )

    wide_search = Box(0.01, 0.02, 0.36, 0.28, name="esc_settings_search_wide")
    hit = ctx.matcher.match(frame, "esc_settings_icon", wide_search, threshold=0.66)
    if hit.matched:
        return hit.box

    # 按高度锚定的左上角等比兜底点（21:9 下自动左移至真实左上角，不会因宽度拉长而偏右）
    if nw > 0 and nh > 0:
        fx = min(0.32, max(0.03, (186.0 * (nh / 1080.0)) / float(nw)))
        fy = 108.0 / 1080.0
        return Point(fx, fy, name="esc_settings_icon_fallback")
    return PT_ESC_SETTINGS_ICON


def find_graphics_tab_target(frame: FramePacket, ctx: TaskContext) -> Optional[Box]:
    """通过原生分辨率 OCR 在底部（及侧边）页签栏定位「图像」页签，兼容任意屏幕比例。"""
    for search_region in (
        Box(0.08, 0.84, 0.92, 0.99, name="settings_bottom_tabs"),
        Box(0.02, 0.12, 0.26, 0.86, name="settings_side_tabs"),
    ):
        for det in ctx.matcher.ocr_box(frame, search_region):
            clean = det.normalized_text.replace(" ", "")
            if det.score >= 0.55 and "图像" in clean:
                return det.box
    return None


def locate_setting_row_value(
    frame: FramePacket,
    ctx: TaskContext,
    row_keyword: str,
) -> tuple[str, Optional[Box | Point], Box]:
    """
    在「设置 -> 图像」页面通过原生分辨率 OCR 定位包含 `row_keyword`（如「显示模式」或「分辨率」）的设置行，
    并在同一水平行右侧提取当前值文本与点击框，同时生成紧贴该控件下方的下拉选项搜索框。
    返回 `(current_value_text, click_target, dropdown_search_box)`。
    """
    dets = ctx.matcher.ocr_box(frame, Box(0.04, 0.18, 0.96, 0.72, name=f"settings_rows_{row_keyword}"))
    label_candidates = [
        d
        for d in dets
        if d.score >= 0.55 and row_keyword in d.normalized_text.replace(" ", "") and d.box.center.x < 0.58
    ]
    if not label_candidates:
        default_pt = PT_DISPLAY_MODE_DROPDOWN if "显示" in row_keyword else PT_RESOLUTION_DROPDOWN
        default_dd = (
            Box(0.55, 0.36, 0.90, 0.62, name="display_mode_dd_fallback")
            if "显示" in row_keyword
            else Box(0.52, 0.42, 0.92, 0.90, name="resolution_dd_fallback")
        )
        return "", None, default_dd

    label_det = min(label_candidates, key=lambda d: d.box.x1)
    ly = label_det.box.center.y
    lh = max(0.024, label_det.box.y2 - label_det.box.y1)
    row_tol = max(0.030, lh * 1.05)

    right_dets = sorted(
        [
            d
            for d in dets
            if d.score >= 0.50
            and abs(d.box.center.y - ly) <= row_tol
            and d.box.x1 >= label_det.box.x2 + 0.04
        ],
        key=lambda d: d.box.x1,
    )

    if right_dets:
        val_text = "".join(d.normalized_text.replace(" ", "") for d in right_dets)
        val_box = Box(
            min(d.box.x1 for d in right_dets),
            min(d.box.y1 for d in right_dets),
            max(d.box.x2 for d in right_dets),
            max(d.box.y2 for d in right_dets),
            name=f"row_val_{row_keyword}",
        )
        vx = val_box.center.x
        vy_bottom = val_box.y2
        click_target: Box | Point = val_box
    else:
        val_text = ""
        # 同行右侧无可读文字时，利用 Unity 居中面板固定高度像素跨度推算右侧下拉框中心 X，Y 严格对齐 OCR 读出的同行中心 ly
        nw, nh = max(1, frame.native_width), max(1, frame.native_height)
        delta_x_norm = (1052.0 * (nh / 1080.0)) / float(nw)
        vx = min(0.90, max(0.56, label_det.box.center.x + delta_x_norm))
        vy_bottom = min(0.92, ly + lh * 0.6)
        click_target = Point(vx, ly, name=f"row_val_inferred_{row_keyword}")

    dd_box = Box(
        max(0.35, vx - 0.17),
        max(0.18, vy_bottom - 0.01),
        min(0.96, vx + 0.17),
        min(0.95, vy_bottom + 0.45),
        name=f"dd_options_{row_keyword}",
    )
    return val_text, click_target, dd_box


class Ensure1080pWindowedTask(NodeTask):
    """根据显示器尺寸自动进入游戏设置菜单调整为最佳标准无挤压分辨率（兼容 21:9 / 16:10 / 16:9 任意初始比例）。"""

    task_name = "ensure_1080p"

    def __init__(self, ctx: TaskContext, *, return_overworld: bool = True) -> None:
        self.return_overworld = return_overworld
        self.plan: DisplayTargetPlan = DisplayTargetPlan(1920, 1080, True, "1920×1080 窗口模式")
        super().__init__(ctx)

    def _refresh_plan(self) -> tuple[bool, str]:
        self.ctx.capture._hwnd = None
        geom = self.ctx.capture.find_window()
        if geom is None:
            return False, "未找到游戏窗口"
        ok, desc, self.plan = check_window_matches_plan(geom.hwnd, geom.width, geom.height)
        return ok, desc

    @operation_node("check_current_window", timeout_sec=10.0, is_start=True)
    def check_current_window(self) -> NodeOutcome:
        ok, desc = self._refresh_plan()
        if ok:
            logger.info("游戏窗口已符合标准分辨率要求：%s。", desc)
            return NodeOutcome.done(f"已是 {desc}")
        logger.info("检测到当前游戏窗口为 %s，正在进入游戏内设置切换为 %s...", desc, self.plan.label)
        ui_log(f"检测到游戏画面为 {desc}，正在自动进入设置调整为 {self.plan.label}...")
        self.ctx.emit_status("校准游戏分辨率", f"当前为 {desc}，正在进入游戏设置调为 {self.plan.label}...")
        return NodeOutcome.next("open_ingame_settings")

    @operation_node("open_ingame_settings", timeout_sec=220.0, max_retries=2)
    def open_ingame_settings(self) -> NodeOutcome:
        from tasks.launch_game import LaunchGameTask, is_on_title_screen

        init_frame = self.ctx.grab()
        if self.ctx.navigator.detect_page_name(init_frame, self.ctx.matcher) == "UNKNOWN" and is_on_title_screen(
            init_frame, self.ctx.matcher
        ):
            logger.info("校准分辨率前检测到游戏仍停留在标题画面，先自动点击进入大世界...")
            LaunchGameTask(self.ctx).execute()
            ok_after, desc_after = self._refresh_plan()
            if ok_after:
                return NodeOutcome.done(f"已是 {desc_after}")

        hk_esc = str(self.ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))
        timer = Timer(18.0, count=8).start()

        while not timer.reached():
            frame = self.ctx.grab()
            if self._is_settings_screen(frame):
                return NodeOutcome.next("switch_to_graphics_tab")

            page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if page == "ESC_MENU" or self._looks_like_esc_menu(frame):
                target = find_esc_settings_gear_target(frame, self.ctx)
                self.ctx.click(target, name="click_esc_settings_icon", frame=frame, jitter=False, post_delay=0.85)
                continue

            self.ctx.press_key(hk_esc, name="esc_for_settings", interval=1.3, post_delay=0.75)

        return NodeOutcome.retry("未能打开游戏内「设置」页面")

    @operation_node("switch_to_graphics_tab", timeout_sec=18.0, max_retries=1)
    def switch_to_graphics_tab(self) -> NodeOutcome:
        timer = Timer(12.0, count=6).start()
        while not timer.reached():
            frame = self.ctx.grab()
            if self._is_graphics_tab_active(frame):
                return NodeOutcome.next("apply_target_display_plan")
            tab_target: Box | Point = find_graphics_tab_target(frame, self.ctx) or PT_SETTINGS_GRAPHICS_TAB
            self.ctx.click(tab_target, name="click_bottom_graphics_tab", frame=frame, jitter=False, post_delay=0.70)

        return NodeOutcome.fail("进入游戏设置后未能切换到「图像」页签。")

    @operation_node("apply_target_display_plan", timeout_sec=35.0, max_retries=2)
    def apply_target_display_plan(self) -> NodeOutcome:
        self._refresh_plan()
        frame = self.ctx.grab()

        # 1. OCR 定位「显示模式」同行右侧当前值并按需切换（「窗口」或「全屏」）
        mode_txt, mode_target, mode_dd_box = locate_setting_row_value(frame, self.ctx, "显示模式")
        need_mode_switch = (
            ("窗口" not in mode_txt or "无边框" in mode_txt)
            if self.plan.windowed
            else ("全屏" not in mode_txt)
        )
        if need_mode_switch:
            click_mode = mode_target or PT_DISPLAY_MODE_DROPDOWN
            self.ctx.click(click_mode, name="open_display_mode_dd", frame=frame, jitter=False, post_delay=0.55)
            dd_frame = self.ctx.grab()
            picked_mode = False
            for d in self.ctx.matcher.ocr_box(dd_frame, mode_dd_box):
                clean = d.normalized_text.replace(" ", "")
                if d.score < 0.60:
                    continue
                if self.plan.windowed and ("窗口" in clean and "无边框" not in clean):
                    self.ctx.click(d.box, name="select_windowed_mode", frame=dd_frame, jitter=False, post_delay=1.35)
                    picked_mode = True
                    break
                if (not self.plan.windowed) and ("全屏" in clean):
                    self.ctx.click(d.box, name="select_fullscreen_mode", frame=dd_frame, jitter=False, post_delay=1.35)
                    picked_mode = True
                    break
            if not picked_mode:
                base_pt = click_mode.center if isinstance(click_mode, Box) else click_mode
                offset_y = (60.0 if self.plan.windowed else 112.0) / 1080.0
                self.ctx.click(
                    Point(base_pt.x, min(0.92, base_pt.y + offset_y), name="select_display_mode_fallback"),
                    frame=dd_frame,
                    jitter=False,
                    post_delay=1.35,
                )
            self.ctx.capture._hwnd = None
            self.ctx.capture.find_window()
            frame = self.ctx.grab()

        # 2. OCR 定位「分辨率」同行右侧当前值并切换目标分辨率（1920×1080 / 1600×900 / 1280×720）
        ok_now, _ = self._refresh_plan()
        if not ok_now:
            res_pattern = rf"{self.plan.width}\s*[x×\*]\s*{self.plan.height}"
            _, res_target, res_dd_box = locate_setting_row_value(frame, self.ctx, "分辨率")
            click_res = res_target or PT_RESOLUTION_DROPDOWN
            self.ctx.click(click_res, name="open_resolution_dd", frame=frame, jitter=False, post_delay=0.55)
            scroll_anchor_x = click_res.center.x if isinstance(click_res, Box) else click_res.x
            scroll_anchor_y = min(0.88, (click_res.y2 if isinstance(click_res, Box) else click_res.y) + 0.11)
            picked_res = False
            for scroll_idx in range(5):
                dd_frame = self.ctx.grab()
                for d in self.ctx.matcher.ocr_box(dd_frame, res_dd_box):
                    clean = d.normalized_text.replace(" ", "").lower()
                    if d.score >= 0.58 and re.search(res_pattern, clean):
                        self.ctx.click(
                            d.box,
                            name=f"select_{self.plan.width}x{self.plan.height}",
                            frame=dd_frame,
                            jitter=False,
                            post_delay=1.35,
                        )
                        picked_res = True
                        break
                if picked_res:
                    break
                if scroll_idx < 4:
                    self.ctx.input.scroll(Point(scroll_anchor_x, scroll_anchor_y), clicks=-4, post_delay=0.35)

            self.ctx.capture._hwnd = None
            self.ctx.capture.find_window()

        # 3. 若弹出确认保留分辨率提示框，点击确认
        chk_frame = self.ctx.grab()
        for d in self.ctx.matcher.ocr_box(chk_frame, Box(0.20, 0.42, 0.80, 0.78)):
            if d.score >= 0.65 and d.normalized_text.replace(" ", "") in ("确认", "确定", "保留", "应用"):
                self.ctx.click(d.box, name="confirm_res_dialog", frame=chk_frame, jitter=False, post_delay=0.65)
                break

        ok_final, final_desc = self._refresh_plan()
        if not ok_final:
            return NodeOutcome.retry(f"切换后游戏客户区仍为 {final_desc}，准备复核重试")

        logger.info("已通过游戏内设置成功切换至 %s！", self.plan.label)
        ui_log(f"已将游戏画面调整为 {self.plan.label}。")
        return NodeOutcome.next("leave_settings")

    @operation_node("leave_settings", timeout_sec=18.0)
    def leave_settings(self) -> NodeOutcome:
        from game.pages import return_to_world_or_homeland

        hk_esc = str(self.ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))
        for _ in range(3):
            frame = self.ctx.grab()
            cur_page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if cur_page in ("ESC_MENU", "OVERWORLD") or not self._is_settings_screen(frame):
                break
            self.ctx.press_key(hk_esc, name="leave_settings_esc", post_delay=0.70)
        if self.return_overworld:
            return_to_world_or_homeland(self.ctx, timeout_sec=14.0)
        return NodeOutcome.done(f"已切换为 {self.plan.label}")

    def _is_settings_screen(self, frame: FramePacket) -> bool:
        _, txt, sc = self.ctx.matcher.ocr_line(frame, Box(0.01, 0.015, 0.14, 0.08))
        if sc >= 0.62 and "设置" in txt:
            return True
        dets = self.ctx.matcher.ocr_box(frame, Box(0.01, 0.01, 0.26, 0.14))
        return any("设置" in d.normalized_text for d in dets if d.score >= 0.62)

    def _is_graphics_tab_active(self, frame: FramePacket) -> bool:
        dets = self.ctx.matcher.ocr_box(frame, Box(0.05, 0.10, 0.55, 0.56))
        for d in dets:
            if d.score < 0.60:
                continue
            clean = d.normalized_text.replace(" ", "")
            if "显示模式" in clean or "分辨率" in clean:
                return True
            if d.box.center.y <= 0.26 and "图像" in clean:
                return True
        return False

    def _looks_like_esc_menu(self, frame: FramePacket) -> bool:
        dets = self.ctx.matcher.ocr_box(frame, Box(0.42, 0.66, 0.98, 0.96))
        return any(
            any(kw in d.normalized_text for kw in ("委托", "商城", "图鉴", "星临图志", "编队"))
            for d in dets
            if d.score >= 0.62
        )
