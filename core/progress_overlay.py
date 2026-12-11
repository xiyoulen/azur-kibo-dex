"""贴在游戏客户区上的免激活任务进度窗口。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import threading
from contextlib import contextmanager

import pywintypes
import win32api
import win32con
import win32gui

from core.capture import APP_WINDOW_TITLE, GameCapture

logger = logging.getLogger(__name__)
OVERLAY_WINDOW_TITLE = f"{APP_WINDOW_TITLE}-进度悬浮窗"
WM_CAPTURE_VISIBILITY = win32con.WM_APP + 1
WM_REFRESH = win32con.WM_APP + 2


class ProgressOverlay:
    def __init__(self) -> None:
        self._ready = threading.Event()
        self._capture_lock = threading.Lock()
        self._hwnd = 0
        self._game_hwnd = 0
        self._status: dict = {}
        self._suppressed = False
        self._layout = None
        self._painted_status: dict = {}
        threading.Thread(target=self._run, name="game-progress-overlay", daemon=True).start()
        if not self._ready.wait(3.0) or not self._hwnd:
            raise RuntimeError("无法启动游戏进度悬浮框。")

    def set_game_window(self, hwnd: int = 0) -> None:
        self._game_hwnd = hwnd
        self._status = {}
        if self._hwnd:
            try:
                win32gui.PostMessage(self._hwnd, WM_REFRESH, 0, 0)
            except pywintypes.error:
                logger.debug("更新悬浮框游戏窗口失败。", exc_info=True)

    def update(self, status: dict) -> None:
        self._status = status.copy()

    @contextmanager
    def hide_for_desktop_capture(self):
        if not self._hwnd:
            yield
            return
        # 同步消息确保隐藏完成，锁防止并行预览在另一张桌面截图尚未结束时恢复窗口。
        with self._capture_lock:
            try:
                win32gui.SendMessageTimeout(
                    self._hwnd, WM_CAPTURE_VISIBILITY, 1, 0, win32con.SMTO_ABORTIFHUNG, 1000,
                )
                if ctypes.windll.dwmapi.DwmFlush() != 0:
                    raise RuntimeError("桌面合成器未确认悬浮框已隐藏，已跳过本次抓图。")
                yield
            finally:
                try:
                    win32gui.SendMessageTimeout(self._hwnd, WM_CAPTURE_VISIBILITY, 0, 0, win32con.SMTO_ABORTIFHUNG, 1000)
                except pywintypes.error:
                    pass

    def _run(self) -> None:
        try:
            window_class = win32gui.WNDCLASS()
            window_class.hInstance = win32gui.GetModuleHandle(None)
            window_class.lpszClassName = "AzurDexProgressOverlay"
            window_class.lpfnWndProc = self._wnd_proc
            try:
                win32gui.RegisterClass(window_class)
            except pywintypes.error as exc:
                if exc.winerror != 1410:  # ERROR_CLASS_ALREADY_EXISTS
                    raise
            self._title_font = self._font(-20, 700)
            self._body_font = self._font(-15, 400)
            self._badge_font = self._font(-13, 650)
            self._background = win32gui.CreateSolidBrush(win32api.RGB(13, 23, 41))
            self._track = win32gui.CreateSolidBrush(win32api.RGB(55, 76, 102))
            self._fill = win32gui.CreateSolidBrush(win32api.RGB(103, 220, 226))
            self._badge = win32gui.CreateSolidBrush(win32api.RGB(46, 67, 93))
            self._error_accent = win32gui.CreateSolidBrush(win32api.RGB(255, 143, 157))
            hwnd = win32gui.CreateWindowEx(
                win32con.WS_EX_TOOLWINDOW | win32con.WS_EX_NOACTIVATE
                | win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_TOPMOST,
                window_class.lpszClassName, OVERLAY_WINDOW_TITLE, win32con.WS_POPUP,
                0, 0, 1, 1, 0, 0, window_class.hInstance, None,
            )
            win32gui.SetLayeredWindowAttributes(hwnd, 0, 208, win32con.LWA_ALPHA)
            set_timer = ctypes.windll.user32.SetTimer
            set_timer.argtypes = (ctypes.wintypes.HWND, ctypes.c_size_t, ctypes.wintypes.UINT, ctypes.c_void_p)
            set_timer.restype = ctypes.c_size_t
            if not set_timer(hwnd, 1, 100, None):
                raise RuntimeError("无法启动悬浮框刷新计时器。")
            self._hwnd = hwnd
            self._ready.set()
            win32gui.PumpMessages()
        except Exception:
            logger.exception("进度悬浮框启动或运行失败。")
        finally:
            self._ready.set()

    @staticmethod
    def _font(height: int, weight: int):
        font = win32gui.LOGFONT()
        font.lfFaceName = "Microsoft YaHei UI"
        font.lfHeight = height
        font.lfWeight = weight
        return win32gui.CreateFontIndirect(font)

    def _wnd_proc(self, hwnd, message, wparam, lparam):
        if message in (win32con.WM_TIMER, WM_REFRESH):
            self._refresh(hwnd)
            return 0
        if message == WM_CAPTURE_VISIBILITY:
            self._suppressed = bool(wparam)
            self._refresh(hwnd)
            return 0
        if message == win32con.WM_NCHITTEST:
            return win32con.HTTRANSPARENT
        if message == win32con.WM_MOUSEACTIVATE:
            return win32con.MA_NOACTIVATE
        if message == win32con.WM_PAINT:
            self._paint(hwnd)
            return 0
        return win32gui.DefWindowProc(hwnd, message, wparam, lparam)

    def _refresh(self, hwnd: int) -> None:
        game_hwnd = self._game_hwnd
        status = self._status
        rect = None
        if not self._suppressed and status and game_hwnd == win32gui.GetForegroundWindow():
            rect = GameCapture.get_window_rect(game_hwnd)
        if rect is None:
            if win32gui.IsWindowVisible(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_HIDE)
            self._layout = None
            return

        width = min(410, rect.client_width - 36)
        height = 90 + (28 if status.get("total_runs") else 0) + 22 * len(status.get("current_batch", []))
        layout = (rect.client_left + 18, rect.client_top + 108, width, height)
        changed = status is not self._painted_status
        self._painted_status = status
        if layout != self._layout or not self._above_game(hwnd, game_hwnd):
            if self._layout is None or layout[2:] != self._layout[2:]:
                region = win32gui.CreateRoundRectRgn(0, 0, width + 1, height + 1, 22, 22)
                try:
                    win32gui.SetWindowRgn(hwnd, region, True)
                except win32gui.error:
                    win32gui.DeleteObject(region)
                    logger.debug("无法设置悬浮框圆角。", exc_info=True)
            flags = win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW | win32con.SWP_NOOWNERZORDER
            win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, *layout, flags)
            self._layout = layout
            changed = True
        if changed:
            win32gui.InvalidateRect(hwnd, None, False)

    @staticmethod
    def _above_game(hwnd: int, game_hwnd: int) -> bool:
        style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        if not style & win32con.WS_EX_TOPMOST or not win32gui.IsWindowVisible(hwnd):
            return False
        # 从游戏窗口向上查找，检查实际 Z 顺序，不能只依赖置顶标志。
        visited = {game_hwnd}
        current = win32gui.GetWindow(game_hwnd, win32con.GW_HWNDPREV)
        while current and current not in visited:
            if current == hwnd:
                return True
            visited.add(current)
            current = win32gui.GetWindow(current, win32con.GW_HWNDPREV)
        return False

    def _paint(self, hwnd: int) -> None:
        dc, ps = win32gui.BeginPaint(hwnd)
        try:
            _, _, width, height = win32gui.GetClientRect(hwnd)
            win32gui.FillRect(dc, (0, 0, width, height), self._background)
            win32gui.SetBkMode(dc, win32con.TRANSPARENT)
            prior_font = win32gui.SelectObject(dc, self._title_font)
            single = win32con.DT_SINGLELINE | win32con.DT_END_ELLIPSIS | win32con.DT_NOPREFIX
            status = self._painted_status
            phase = status.get("phase", "")
            error = phase == "运行出错"
            win32gui.FillRect(dc, (0, 14, 3, height - 14), self._error_accent if error else self._fill)
            title_right = width - 16
            if shortcut := status.get("stop_shortcut"):
                label = f"停止  {shortcut}"
                win32gui.SelectObject(dc, self._badge_font)
                text_width, _ = win32gui.GetTextExtentPoint32(dc, label)
                badge_left = width - 16 - min(text_width + 18, width // 2)
                win32gui.FillRect(dc, (badge_left, 10, width - 16, 34), self._badge)
                win32gui.SetTextColor(dc, win32api.RGB(224, 238, 255))
                win32gui.DrawText(dc, label, -1, (badge_left + 7, 10, width - 23, 34),
                                  single | win32con.DT_CENTER | win32con.DT_VCENTER)
                title_right = badge_left - 10
            win32gui.SelectObject(dc, self._title_font)
            win32gui.SetTextColor(dc, win32api.RGB(255, 193, 199) if error else win32api.RGB(245, 249, 255))
            win32gui.DrawText(dc, phase, -1, (16, 10, title_right, 34), single)
            win32gui.SelectObject(dc, self._body_font)
            win32gui.SetTextColor(dc, win32api.RGB(202, 215, 240))
            win32gui.DrawText(dc, status.get("detail", ""), -1, (16, 42, width - 16, 79),
                              win32con.DT_WORDBREAK | win32con.DT_END_ELLIPSIS | win32con.DT_NOPREFIX)
            y = 80
            if total := status.get("total_runs", 0):
                run = min(status.get("run_idx", 0), total)
                win32gui.DrawText(dc, f"副本第 {run} / {total} 轮", -1, (16, y, width - 16, y + 20), single)
                win32gui.FillRect(dc, (16, y + 19, width - 16, y + 23), self._track)
                if run:
                    end = 16 + round((width - 32) * run / total)
                    win32gui.FillRect(dc, (16, y + 19, end, y + 23), self._fill)
                y += 28
            for item in status.get("current_batch", []):
                count = f"{item['current_casts']} / {item['goal_casts']} 次"
                win32gui.DrawText(dc, item["name"], -1, (16, y, width - 114, y + 20), single)
                win32gui.DrawText(dc, count, -1, (width - 110, y, width - 16, y + 20), single | win32con.DT_RIGHT)
                y += 22
            win32gui.SelectObject(dc, prior_font)
        finally:
            win32gui.EndPaint(hwnd, ps)
