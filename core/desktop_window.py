"""用系统 WebView2 在助手自己的窗口中显示本地界面。"""
from __future__ import annotations

import ctypes
import winreg
from pathlib import Path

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


def run_desktop_window(title: str, url: str, icon: Path, profile: Path) -> None:
    import webview

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Azur.DexAssistant")
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["ALLOW_FILE_URLS"] = False
    webview.create_window(title, url, width=1280, height=860, min_size=(760, 580),
                          background_color="#eff3fa", text_select=True)
    webview.start(gui="edgechromium", icon=str(icon), private_mode=False, storage_path=str(profile))
