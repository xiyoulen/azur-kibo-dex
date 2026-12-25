"""
免闪烁、免截屏污染的游戏左上角实时进度悬浮窗 (`WDA_EXCLUDEFROMCAPTURE`)。

技术升级：
调用 Windows 10 (2004+) / Windows 11 原生 `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE=0x11)`，
使桌面窗口管理器 (DWM) 对肉眼正常显示该悬浮窗，但在任何截屏 API（PrintWindow / BitBlt / mss / WGC）中自动完全隐形！
无需每次抓屏前隐藏再恢复窗口，彻底消除闪烁和同步锁开销。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import threading

import pywintypes
import win32api
import win32con
import win32gui

from engine.capture import APP_WINDOW_TITLE, WindowCapture

logger = logging.getLogger("azur.overlay")

OVERLAY_TITLE = "桌面便签"
WM_REFRESH = win32con.WM_APP + 2
WDA_EXCLUDEFROMCAPTURE = 0x00000011


class GameHudOverlay:
    def __init__(self, *, enabled: bool = False) -> None:
        self._ready = threading.Event()
        self._hwnd = 0
        self._game_hwnd = 0
        self._enabled = bool(enabled)
        self._status: dict = {}
        self._layout = None
        self._started = False
        if self._enabled:
            self._ensure_started()

    def _ensure_started(self) -> None:
        if self._started:
            return
        self._started = True
        threading.Thread(target=self._loop, name="deksnote-ui", daemon=True).start()
        self._ready.wait(2.5)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if self._enabled:
            self._ensure_started()
        self._notify()

    def attach_game(self, hwnd: int = 0) -> None:
        self._game_hwnd = int(hwnd or 0)
        if not hwnd:
            self._status = {}
        self._notify()

    def update(self, status: dict) -> None:
        self._status = dict(status)
        self._notify()

    def _notify(self) -> None:
        if self._hwnd:
            try:
                win32gui.PostMessage(self._hwnd, WM_REFRESH, 0, 0)
            except Exception:
                pass

    @staticmethod
    def _make_font(height: int, weight: int):
        lf = win32gui.LOGFONT()
        lf.lfFaceName = "Microsoft YaHei UI"
        lf.lfHeight = height
        lf.lfWeight = weight
        return win32gui.CreateFontIndirect(lf)

    def _loop(self) -> None:
        try:
            wc = win32gui.WNDCLASS()
            wc.hInstance = win32gui.GetModuleHandle(None)
            wc.lpszClassName = "DeskNoteLayeredWidget"
            wc.lpfnWndProc = self._wnd_proc
            try:
                win32gui.RegisterClass(wc)
            except pywintypes.error as exc:
                if exc.winerror != 1410:
                    raise

            self._f_title = self._make_font(-19, 700)
            self._f_body = self._make_font(-14, 400)
            self._f_badge = self._make_font(-12, 650)
            self._bg_brush = win32gui.CreateSolidBrush(win32api.RGB(12, 20, 36))
            self._track_brush = win32gui.CreateSolidBrush(win32api.RGB(44, 64, 92))
            self._fill_brush = win32gui.CreateSolidBrush(win32api.RGB(78, 214, 232))
            self._badge_brush = win32gui.CreateSolidBrush(win32api.RGB(38, 58, 84))

            hwnd = win32gui.CreateWindowEx(
                win32con.WS_EX_TOOLWINDOW
                | win32con.WS_EX_NOACTIVATE
                | win32con.WS_EX_LAYERED
                | win32con.WS_EX_TRANSPARENT
                | win32con.WS_EX_TOPMOST,
                wc.lpszClassName,
                OVERLAY_TITLE,
                win32con.WS_POPUP,
                0,
                0,
                1,
                1,
                0,
                0,
                wc.hInstance,
                None,
            )
            win32gui.SetLayeredWindowAttributes(hwnd, 0, 214, win32con.LWA_ALPHA)
            try:
                ctypes.windll.user32.SetWindowDisplayAffinity(ctypes.wintypes.HWND(hwnd), WDA_EXCLUDEFROMCAPTURE)
            except Exception:
                pass

            set_timer = ctypes.windll.user32.SetTimer
            set_timer.argtypes = (ctypes.wintypes.HWND, ctypes.c_size_t, ctypes.wintypes.UINT, ctypes.c_void_p)
            set_timer.restype = ctypes.c_size_t
            set_timer(hwnd, 1, 150, None)
            self._hwnd = hwnd
            self._ready.set()
            win32gui.PumpMessages()
        except Exception:
            logger.debug("进度浮窗初始化跳过。", exc_info=True)
        finally:
            self._ready.set()

    def _wnd_proc(self, hwnd, msg, wparam, lparam):
        if msg in (win32con.WM_TIMER, WM_REFRESH):
            self._refresh(hwnd)
            return 0
        if msg == win32con.WM_NCHITTEST:
            return win32con.HTTRANSPARENT
        if msg == win32con.WM_MOUSEACTIVATE:
            return win32con.MA_NOACTIVATE
        if msg == win32con.WM_PAINT:
            self._paint(hwnd)
            return 0
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    def _refresh(self, hwnd: int) -> None:
        st = self._status
        geom = None
        if self._enabled and st and self._game_hwnd:
            fg = win32gui.GetForegroundWindow()
            if fg == self._game_hwnd:
                geom = WindowCapture.get_geometry(self._game_hwnd)

        if geom is None:
            if win32gui.IsWindowVisible(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_HIDE)
            self._layout = None
            return

        batch = st.get("current_batch") or []
        width = min(390, max(260, geom.width - 36))
        height = 84 + (24 if st.get("total_runs") else 0) + 21 * len(batch)
        layout = (geom.left + 18, geom.top + 104, width, height)
        if layout != self._layout:
            rgn = win32gui.CreateRoundRectRgn(0, 0, width + 1, height + 1, 18, 18)
            try:
                win32gui.SetWindowRgn(hwnd, rgn, True)
            except Exception:
                win32gui.DeleteObject(rgn)
            flags = win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW | win32con.SWP_NOOWNERZORDER
            win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, *layout, flags)
            self._layout = layout
        win32gui.InvalidateRect(hwnd, None, True)

    def _paint(self, hwnd: int) -> None:
        hdc, ps = win32gui.BeginPaint(hwnd)
        try:
            rc = win32gui.GetClientRect(hwnd)
            w, h = rc[2], rc[3]
            if w <= 2 or h <= 2:
                return
            win32gui.FillRect(hdc, rc, self._bg_brush)
            win32gui.FillRect(hdc, (0, 0, 5, h), self._fill_brush)
            win32gui.SetBkMode(hdc, win32con.TRANSPARENT)

            st = self._status
            phase = str(st.get("phase") or "运行中")
            detail = str(st.get("detail") or "")

            win32gui.SelectObject(hdc, self._f_title)
            win32gui.SetTextColor(hdc, win32api.RGB(240, 247, 255))
            win32gui.DrawText(hdc, phase, -1, (16, 12, w - 88, 38), win32con.DT_LEFT | win32con.DT_SINGLELINE)

            badge_rc = (w - 82, 12, w - 14, 32)
            win32gui.FillRect(hdc, badge_rc, self._badge_brush)
            win32gui.SelectObject(hdc, self._f_badge)
            win32gui.SetTextColor(hdc, win32api.RGB(154, 224, 245))
            win32gui.DrawText(
                hdc,
                "F10 急停",
                -1,
                badge_rc,
                win32con.DT_CENTER | win32con.DT_VCENTER | win32con.DT_SINGLELINE,
            )

            win32gui.SelectObject(hdc, self._f_body)
            win32gui.SetTextColor(hdc, win32api.RGB(180, 198, 224))
            win32gui.DrawText(
                hdc,
                detail,
                -1,
                (16, 40, w - 14, 64),
                win32con.DT_LEFT | win32con.DT_SINGLELINE | win32con.DT_END_ELLIPSIS,
            )

            y = 68
            total_runs = int(st.get("total_runs") or 0)
            run_idx = int(st.get("run_idx") or 0)
            if total_runs > 0:
                bar_w = w - 32
                win32gui.FillRect(hdc, (16, y, 16 + bar_w, y + 8), self._track_brush)
                fill_w = max(4, min(bar_w, int(round(bar_w * run_idx / max(1, total_runs)))))
                win32gui.FillRect(hdc, (16, y, 16 + fill_w, y + 8), self._fill_brush)
                y += 18

            for item in st.get("current_batch") or []:
                line = f"NO.{item.get('no')} {item.get('name')}  ({item.get('current', 0)}/{item.get('goal', 50)})"
                win32gui.SetTextColor(hdc, win32api.RGB(218, 232, 248))
                win32gui.DrawText(hdc, line, -1, (16, y, w - 14, y + 20), win32con.DT_LEFT | win32con.DT_SINGLELINE)
                y += 21
        finally:
            win32gui.EndPaint(hwnd, ps)
