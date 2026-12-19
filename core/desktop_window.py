"""用系统 WebView2 在助手自己的窗口中显示本地界面。"""
from __future__ import annotations

import ctypes
import os
import sys
import winreg
from pathlib import Path

import win32api
import win32con
import win32gui

WEBVIEW2_DOWNLOAD_URL = "https://developer.microsoft.com/microsoft-edge/webview2/#download"
_RUNTIME_KEY = r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"


def has_webview2_runtime() -> bool:
    for location, access in (
        (winreg.HKEY_CURRENT_USER, winreg.KEY_READ),
        (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_READ | winreg.KEY_WOW64_32KEY),
    ):
        try:
            with winreg.OpenKey(location, _RUNTIME_KEY, access=access) as key:
                version, _ = winreg.QueryValueEx(key, "pv")
                if version and version != "0.0.0.0":
                    return True
        except OSError:
            continue
    return False


def focus_assistant_window(title: str) -> bool:
    windows = []

    def collect(hwnd, _):
        try:
            if (win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd) == title
                    and win32gui.GetClassName(hwnd).startswith("WindowsForms10.")):
                windows.append(hwnd)
        except win32gui.error:
            pass
        return True

    win32gui.EnumWindows(collect, None)
    if not windows:
        return False
    hwnd = windows[0]
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except win32gui.error:
        # Windows 可能阻止后台程序抢焦点，提醒已运行的窗口即可。
        win32gui.FlashWindow(hwnd, True)
    return True


def _centered_window_bounds(
    preferred_width: int = 1280,
    preferred_height: int = 860,
    min_width: int = 760,
    min_height: int = 580,
) -> dict[str, int]:
    """按主屏工作区与系统 DPI 计算居中的逻辑坐标和尺寸，避免 pywebview 高分屏偏移。"""
    try:
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
        dpi = int(user32.GetDpiForSystem()) if hasattr(user32, "GetDpiForSystem") else 96
        scale = max(1.0, dpi / 96.0)
        monitor = win32api.MonitorFromPoint((0, 0), win32con.MONITOR_DEFAULTTOPRIMARY)
        wx0, wy0, wx1, wy1 = win32api.GetMonitorInfo(monitor)["Work"]
        logical_w = (wx1 - wx0) / scale
        logical_h = (wy1 - wy0) / scale
        width = min(preferred_width, max(min_width, int(logical_w * 0.90)))
        height = min(preferred_height, max(min_height, int(logical_h * 0.90)))
        x = int(wx0 / scale + max(0.0, (logical_w - width) / 2))
        y = int(wy0 / scale + max(0.0, (logical_h - height) / 2))
        return {"x": x, "y": y, "width": width, "height": height}
    except Exception:
        return {"width": preferred_width, "height": preferred_height}


def unblock_bundled_dlls(base_dir: Path | None = None) -> int:
    """清理从浏览器下载并用系统解压后附带在 DLL 上的 Zone.Identifier 锁定标记，避免 .NET / pythonnet 拒绝加载。"""
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(Path(base_dir))
    elif getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        roots.append(exe_dir)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass).resolve()
            if mp != exe_dir and exe_dir not in mp.parents:
                roots.append(mp)
    else:
        return 0

    removed = 0
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for ext in ("*.dll", "*.pyd"):
            for path in root.rglob(ext):
                if path in seen:
                    continue
                seen.add(path)
                ads = f"{path}:Zone.Identifier"
                try:
                    os.remove(ads)
                    removed += 1
                except OSError:
                    pass
    return removed


def run_desktop_window(title: str, url: str, icon: Path, profile: Path) -> None:
    unblock_bundled_dlls()
    import webview

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Azur.DexAssistant")
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["ALLOW_FILE_URLS"] = False
    bounds = _centered_window_bounds()
    webview.create_window(title, url, min_size=(760, 580),
                          background_color="#eff3fa", text_select=True, **bounds)
    webview.start(gui="edgechromium", icon=str(icon), private_mode=False, storage_path=str(profile))
