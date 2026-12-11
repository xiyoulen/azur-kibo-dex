"""枚举、激活和捕获游戏窗口，并将客户区坐标转换为识别基准坐标。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np
import win32con
import win32gui
import win32ui

if TYPE_CHECKING:
    from core.progress_overlay import ProgressOverlay

try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

try:
    import mss  # type: ignore

    _HAS_MSS = True
except ImportError:
    _HAS_MSS = False


REF_W = 2560
REF_H = 1440

WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)


@dataclass
class WindowRect:
    hwnd: int
    title: str
    client_left: int
    client_top: int
    client_width: int
    client_height: int

    @property
    def scale_x(self) -> float:
        return self.client_width / REF_W

    @property
    def scale_y(self) -> float:
        return self.client_height / REF_H

    def ref_to_screen(self, ref_x: float, ref_y: float) -> tuple[int, int]:
        sx = int(round(self.client_left + ref_x * self.scale_x))
        sy = int(round(self.client_top + ref_y * self.scale_y))
        return sx, sy


APP_WINDOW_TITLE = "星临图志助手"


class GameCapture:
    def __init__(self, window_titles: list[str]) -> None:
        self.window_titles = [t.lower() for t in window_titles]
        self._hwnd: Optional[int] = None
        self._mss = mss.mss() if _HAS_MSS else None
        self.progress_overlay: Optional[ProgressOverlay] = None

    def find_game_window(self) -> Optional[WindowRect]:
        matched: list[tuple[int, str, int]] = []
        ignore_keywords = [
            "python",
            "powershell",
            "cmd.exe",
            "visual studio",
            "code",
            ".mp4",
            "vlc",
            "potplayer",
            "自动化控制台",
            "奇波助手",
            APP_WINDOW_TITLE,
            "edge",
            "chrome",
        ]

        def _cb(hwnd: int, _: int) -> bool:
            try:
                if not ctypes.windll.user32.IsWindowVisible(hwnd) or ctypes.windll.user32.IsIconic(hwnd):
                    return True
                length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
                if length <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 2)
                ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 2)
                title = buf.value
                t_low = title.lower()
                if any(k in t_low for k in ignore_keywords):
                    return True
                for target in self.window_titles:
                    if target in t_low:
                        rc = ctypes.wintypes.RECT()
                        if ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(rc)):
                            area = max(0, rc.right - rc.left) * max(0, rc.bottom - rc.top)
                            if area >= 640 * 360:
                                matched.append((int(hwnd), title, area))
                        break
            except Exception:
                pass
            return True

        ctypes.windll.user32.EnumWindows(WNDENUMPROC(_cb), 0)
        if not matched:
            return None
        matched.sort(key=lambda x: x[2], reverse=True)
        hwnd, title, _ = matched[0]
        self._hwnd = hwnd
        return self.get_window_rect(hwnd, title)

    @staticmethod
    def get_window_rect(hwnd: int, title: str = "") -> Optional[WindowRect]:
        if not ctypes.windll.user32.IsWindow(hwnd) or ctypes.windll.user32.IsIconic(hwnd):
            return None
        rc = ctypes.wintypes.RECT()
        if not ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return None
        w = rc.right - rc.left
        h = rc.bottom - rc.top
        if w <= 0 or h <= 0:
            return None
        pt = ctypes.wintypes.POINT(0, 0)
        ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(pt))
        if not title:
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
            title = buf.value
        return WindowRect(
            hwnd=hwnd,
            title=title,
            client_left=int(pt.x),
            client_top=int(pt.y),
            client_width=int(w),
            client_height=int(h),
        )

    def ensure_foreground(self) -> Optional[WindowRect]:
        """
        可靠地将游戏窗口从前端浏览器背后切到前台激活态：
        解决从独立前端窗口点击“开始”时 Windows ForegroundLock 阻止 pythonw 后台进程调用 SetForegroundWindow 的问题，
        并在刚切入游戏窗口时预留 0.28s 焦点唤醒缓冲，防止首个按键被游戏引擎忽略。
        """
        rect = self.get_window_rect(self._hwnd) if self._hwnd else None
        if rect is None:
            rect = self.find_game_window()
        if rect is None:
            return None

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        fg_hwnd = user32.GetForegroundWindow()
        if fg_hwnd == rect.hwnd:
            return rect

        # 1. 使用标准 AttachThreadInput 共享前台输入队列焦点权限并置顶游戏窗口
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        cur_tid = kernel32.GetCurrentThreadId()
        attached = False
        try:
            if ctypes.windll.user32.IsIconic(rect.hwnd):
                user32.ShowWindow(rect.hwnd, win32con.SW_RESTORE)
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
            user32.BringWindowToTop(rect.hwnd)
            user32.SetForegroundWindow(rect.hwnd)
        except Exception:
            pass
        finally:
            if attached:
                try:
                    user32.AttachThreadInput(fg_tid, cur_tid, False)
                except Exception:
                    pass

        # 2. 若系统 ForegroundLockTimeout 依然拦截，使用 SwitchToThisWindow + Alt 解锁
        if user32.GetForegroundWindow() != rect.hwnd:
            try:
                user32.SwitchToThisWindow(rect.hwnd, True)
            except Exception:
                pass

        if user32.GetForegroundWindow() != rect.hwnd:
            try:
                # 若前台是助手窗口，先最小化以让出焦点给游戏。
                cur_fg = user32.GetForegroundWindow()
                if cur_fg:
                    buf = ctypes.create_unicode_buffer(256)
                    user32.GetWindowTextW(cur_fg, buf, 256)
                    if APP_WINDOW_TITLE in buf.value:
                        user32.ShowWindow(cur_fg, win32con.SW_MINIMIZE)
                        time.sleep(0.15)
                user32.keybd_event(0x12, 0, 0, 0)       # Alt down
                try:
                    user32.SetForegroundWindow(rect.hwnd)
                finally:
                    user32.keybd_event(0x12, 0, 0x0002, 0)  # Alt up
            except Exception:
                pass

        # 给 DirectX/Unity 引擎 0.28s 处理 WM_ACTIVATEAPP 窗口激活，确保第一下按键不丢
        time.sleep(0.28)
        return self.get_window_rect(rect.hwnd, rect.title)

    @staticmethod
    def restore_console_window() -> None:
        """任务结束后恢复最小化的助手窗口。"""
        user32 = ctypes.windll.user32

        def _cb(hwnd: int, _: int) -> bool:
            try:
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 2)
                    user32.GetWindowTextW(hwnd, buf, length + 2)
                    if APP_WINDOW_TITLE in buf.value and user32.IsIconic(hwnd):
                        user32.ShowWindow(hwnd, win32con.SW_RESTORE)
                        user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)

    def grab(self) -> tuple[Optional[np.ndarray], Optional[WindowRect]]:
        """优先用 PrintWindow 捕获客户区，返回 2560×1440 的 BGR 图像。"""
        rect = self.get_window_rect(self._hwnd) if self._hwnd else None
        if rect is None:
            rect = self.find_game_window()
        if rect is None:
            return None, None

        frame = self._grab_print_window(rect)

        # 窗口捕获失败时，隐藏悬浮窗后再截取客户区对应的桌面区域。
        if frame is None:
            try:
                visibility = self.progress_overlay.hide_for_desktop_capture() if self.progress_overlay else nullcontext()
                with visibility:
                    frame = self._grab_desktop(rect)
            except Exception:
                frame = None

        if frame is None:
            return None, rect

        if frame.shape[1] != REF_W or frame.shape[0] != REF_H:
            frame = cv2.resize(frame, (REF_W, REF_H), interpolation=cv2.INTER_AREA)
        return frame, rect

    def _grab_desktop(self, rect: WindowRect) -> Optional[np.ndarray]:
        frame = None
        try:
            if self._mss is not None:
                mon = {
                    "left": rect.client_left,
                    "top": rect.client_top,
                    "width": rect.client_width,
                    "height": rect.client_height,
                }
                raw = np.asarray(self._mss.grab(mon), dtype=np.uint8)
                frame = raw[:, :, :3].copy()
        except Exception:
            pass
        return frame if frame is not None else self._grab_win32_bitblt(rect)

    @staticmethod
    def _grab_print_window(rect: WindowRect) -> Optional[np.ndarray]:
        hwnd_dc = 0
        mfc_dc = None
        save_dc = None
        bmp = None
        try:
            hwnd_dc = win32gui.GetWindowDC(rect.hwnd)
            if not hwnd_dc:
                return None
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, rect.client_width, rect.client_height)
            save_dc.SelectObject(bmp)
            # PW_CLIENTONLY(1) | PW_RENDERFULLCONTENT(2) = 3
            ok = ctypes.windll.user32.PrintWindow(rect.hwnd, save_dc.GetSafeHdc(), 3)
            if not ok:
                return None
            buf = bmp.GetBitmapBits(True)
            img = np.frombuffer(buf, dtype=np.uint8).reshape((rect.client_height, rect.client_width, 4))
            bgr = img[:, :, :3]
            # 校验非空黑屏缓冲
            if float(bgr[::16, ::16].mean()) < 1.5:
                return None
            return bgr.copy()
        except Exception:
            return None
        finally:
            if bmp is not None:
                try:
                    handle = bmp.GetHandle()
                    if handle:
                        win32gui.DeleteObject(handle)
                except Exception:
                    pass
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception:
                    pass
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception:
                    pass
            if hwnd_dc:
                try:
                    win32gui.ReleaseDC(rect.hwnd, hwnd_dc)
                except Exception:
                    pass

    @staticmethod
    def _grab_win32_bitblt(rect: WindowRect) -> Optional[np.ndarray]:
        desktop_hwnd = win32gui.GetDesktopWindow()
        hwnd_dc = 0
        mfc_dc = None
        save_dc = None
        bmp = None
        try:
            hwnd_dc = win32gui.GetWindowDC(desktop_hwnd)
            if not hwnd_dc:
                return None
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, rect.client_width, rect.client_height)
            save_dc.SelectObject(bmp)
            save_dc.BitBlt(
                (0, 0),
                (rect.client_width, rect.client_height),
                mfc_dc,
                (rect.client_left, rect.client_top),
                win32con.SRCCOPY,
            )
            buf = bmp.GetBitmapBits(True)
            img = np.frombuffer(buf, dtype=np.uint8).reshape((rect.client_height, rect.client_width, 4))
            return img[:, :, :3].copy()
        except Exception:
            return None
        finally:
            if bmp is not None:
                try:
                    handle = bmp.GetHandle()
                    if handle:
                        win32gui.DeleteObject(handle)
                except Exception:
                    pass
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception:
                    pass
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception:
                    pass
            if hwnd_dc:
                try:
                    win32gui.ReleaseDC(desktop_hwnd, hwnd_dc)
                except Exception:
                    pass
