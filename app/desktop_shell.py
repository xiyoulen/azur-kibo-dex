"""
原生桌面单实例窗口聚焦与多显示器 DPI 自适应居中辅助工具（纯 ctypes Win32 实现，无 pywin32 EnumWindows 异常与资源管理器同名误判）。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os

import win32api
import win32con

_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_SW_RESTORE = 9


def is_matching_qt_app_window(
    *,
    class_name: str,
    window_title: str,
    window_pid: int,
    current_pid: int,
    title_keyword: str = "星临图志助手",
) -> bool:
    """仅匹配其他进程中的 PySide6/Qt6 助手主窗口，排除资源管理器文件夹（CabinetWClass）、浏览器标签页及自身进程。"""
    if window_pid == current_pid:
        return False
    if not class_name.startswith("Qt"):
        return False
    if not window_title:
        return False
    return window_title == "星临图志助手" or (bool(title_keyword) and window_title.startswith(title_keyword))


def find_existing_app_hwnds(title_keyword: str = "星临图志助手") -> list[int]:
    """枚举当前桌面已打开的星临图志助手 Qt 主窗口句柄（使用 ctypes EnumWindows 规避 pywin32 GetLastError 误报）。"""
    found: list[int] = []
    cur_pid = os.getpid()
    try:
        user32 = ctypes.windll.user32

        def _cb(hwnd: int, _lparam: int) -> bool:
            try:
                if not user32.IsWindowVisible(hwnd):
                    return True
                cls_buf = ctypes.create_unicode_buffer(128)
                user32.GetClassNameW(hwnd, cls_buf, 128)
                if not cls_buf.value.startswith("Qt"):
                    return True
                txt_buf = ctypes.create_unicode_buffer(256)
                user32.GetWindowTextW(hwnd, txt_buf, 256)
                pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if is_matching_qt_app_window(
                    class_name=cls_buf.value,
                    window_title=txt_buf.value,
                    window_pid=int(pid.value),
                    current_pid=cur_pid,
                    title_keyword=title_keyword,
                ):
                    found.append(int(hwnd))
            except Exception:
                pass
            return True

        cb_ref = _WNDENUMPROC(_cb)
        user32.EnumWindows(cb_ref, 0)
    except Exception:
        return []
    return found


def has_visible_app_window(title_keyword: str = "星临图志助手") -> bool:
    return bool(find_existing_app_hwnds(title_keyword))


def focus_existing_app_window(title_keyword: str = "星临图志助手") -> bool:
    found = find_existing_app_hwnds(title_keyword)
    if not found:
        return False
    hwnd = found[0]
    try:
        user32 = ctypes.windll.user32
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, _SW_RESTORE)
        if not user32.SetForegroundWindow(hwnd):
            user32.FlashWindow(hwnd, True)
    except Exception:
        pass
    return True


def compute_centered_bounds(pref_w: int = 1180, pref_h: int = 760) -> tuple[int, int, int, int]:
    try:
        user32 = ctypes.windll.user32
        dpi = int(user32.GetDpiForSystem()) if hasattr(user32, "GetDpiForSystem") else 96
        scale = max(1.0, dpi / 96.0)
        mon = win32api.MonitorFromPoint((0, 0), win32con.MONITOR_DEFAULTTOPRIMARY)
        wx0, wy0, wx1, wy1 = win32api.GetMonitorInfo(mon)["Work"]
        lw = (wx1 - wx0) / scale
        lh = (wy1 - wy0) / scale
        w = min(pref_w, max(860, int(lw * 0.88)))
        h = min(pref_h, max(620, int(lh * 0.88)))
        x = int(wx0 / scale + max(0.0, (lw - w) / 2))
        y = int(wy0 / scale + max(0.0, (lh - h) / 2))
        return x, y, w, h
    except Exception:
        return 120, 80, pref_w, pref_h
