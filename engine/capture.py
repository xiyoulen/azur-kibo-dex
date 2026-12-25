"""
窗口级后台截图与 16:9 客户区环境自检模块。

核心升级（参考 March7thAssistant / BetterGI / ok-script）：
1. 优先采用 `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)` 抓取游戏窗口独立渲染缓冲：
   - 游戏窗口被浏览器、QQ 或助手界面遮挡在后台时仍能稳定抓出纯净画面；
   - 天然隔绝桌面上的一切悬浮窗、通知弹窗污染游戏识别；
2. 回退采用桌面客户区裁剪（配合悬浮窗 `WDA_EXCLUDEFROMCAPTURE` 免隐藏防闪烁）；
3. 返回 `FramePacket` 双尺度帧：保留原生分辨率给高精度 OCR，惰性缩放 1920×1080 给极速模板匹配；
4. 提供完整的分辨率、16:9 比例、管理员权限、HDR/黑屏自检以及一键修正窗口为 1920×1080 客户区能力。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import win32con
import win32gui
import win32ui

from engine.box import REF_H, REF_W, FramePacket
from engine.timer import GameWindowError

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

WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
DEFAULT_WINDOW_TITLES = ("蓝色星原：旅谣", "蓝色星原", "AzurPromilia", "Azur Promilia")
APP_WINDOW_TITLE = "星临图志 · 图鉴管理"


def is_process_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


@dataclass(frozen=True)
class ClientGeometry:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int
    is_minimized: bool = False
    is_foreground: bool = False

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(1, self.height)

    @property
    def is_16_by_9(self) -> bool:
        return abs(self.aspect_ratio - (16.0 / 9.0)) <= 0.025


class WindowCapture:
    """面向《蓝色星原：旅谣》的高可靠窗口捕获器。"""

    def __init__(self, window_titles: tuple[str, ...] | list[str] = DEFAULT_WINDOW_TITLES) -> None:
        self.window_titles = [t.lower() for t in window_titles]
        self._hwnd: Optional[int] = None
        self._mss = mss.mss() if _HAS_MSS else None
        self.last_backend: str = "none"
        self.last_capture_ms: float = 0.0

    @staticmethod
    def _get_window_class_name(hwnd: int) -> str:
        """仅通过 user32 查询窗口类名，绝不打开目标游戏进程内核句柄。"""
        cls_buf = ctypes.create_unicode_buffer(128)
        ctypes.windll.user32.GetClassNameW(hwnd, cls_buf, 128)
        return cls_buf.value

    @staticmethod
    def _safe_get_window_title(hwnd: int) -> str:
        """使用 InternalGetWindowText 直接读取内核缓存标题，避免跨进程发送 WM_GETTEXT 导致无响应窗口阻塞调用线程。"""
        buf = ctypes.create_unicode_buffer(256)
        try:
            n = ctypes.windll.user32.InternalGetWindowText(ctypes.wintypes.HWND(hwnd), buf, 256)
            if n > 0:
                return buf.value
        except Exception:
            pass
        if ctypes.windll.user32.IsHungAppWindow(ctypes.wintypes.HWND(hwnd)):
            return ""
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value

    def find_window(self, *, include_minimized: bool = False) -> Optional[ClientGeometry]:
        user32 = ctypes.windll.user32
        # 快速路径：已缓存的 Unity 游戏窗口句柄仍然存活时直接返回几何信息，免除全桌面 EnumWindows
        cached = self._hwnd
        if cached and user32.IsWindow(cached) and user32.IsWindowVisible(cached):
            if self._get_window_class_name(cached) == "UnityWndClass":
                geom = self.get_geometry(cached, allow_minimized=include_minimized)
                if geom is not None and (geom.is_minimized or geom.width * geom.height >= 640 * 360):
                    return geom

        matched: list[tuple[int, int, str, int, bool]] = []
        ignore_keywords = (
            "antigravity",
            "python",
            "powershell",
            "cmd.exe",
            "visual studio",
            "code",
            ".mp4",
            "vlc",
            "potplayer",
            "星临图志",
            "自动化控制台",
            "奇波助手",
            "桌面便签",
            "edge",
            "chrome",
            "bilibili",
        )
        exact_titles = {"蓝色星原：旅谣", "azurpromilia", "azur promilia"}

        def _cb(hwnd: int, _: int) -> bool:
            try:
                if not user32.IsWindowVisible(hwnd):
                    return True
                minimized = bool(user32.IsIconic(hwnd))
                if minimized and not include_minimized:
                    return True
                # 先零阻塞过滤窗口类名，直接跳过桌面上 99.8% 的非 Unity 窗口，绝不向第三方程序发跨进程消息！
                if self._get_window_class_name(hwnd) != "UnityWndClass":
                    return True

                title = self._safe_get_window_title(hwnd)
                if not title:
                    return True
                t_low = title.strip().lower()
                if any(k in t_low for k in ignore_keywords):
                    return True

                priority = 2 if t_low in exact_titles else (1 if any(t in t_low for t in self.window_titles) else 0)
                if priority == 0:
                    return True

                if minimized:
                    matched.append((priority, int(hwnd), title, 1, True))
                else:
                    rc = ctypes.wintypes.RECT()
                    if user32.GetClientRect(hwnd, ctypes.byref(rc)):
                        area = max(0, rc.right - rc.left) * max(0, rc.bottom - rc.top)
                        if area >= 640 * 360:
                            matched.append((priority, int(hwnd), title, area, False))
            except Exception:
                pass
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
        if not matched:
            return None
        matched.sort(key=lambda item: (item[0], not item[4], item[3]), reverse=True)
        _, hwnd, title, _, _ = matched[0]
        self._hwnd = hwnd
        return self.get_geometry(hwnd, title, allow_minimized=include_minimized)

    @staticmethod
    def get_geometry(hwnd: int, title: str = "", *, allow_minimized: bool = False) -> Optional[ClientGeometry]:
        user32 = ctypes.windll.user32
        if not hwnd or not user32.IsWindow(hwnd):
            return None
        minimized = bool(user32.IsIconic(hwnd))
        if minimized and not allow_minimized:
            return None
        if not title:
            title = WindowCapture._safe_get_window_title(hwnd)
        fg = int(user32.GetForegroundWindow() or 0) == int(hwnd)
        if minimized:
            return ClientGeometry(hwnd=hwnd, title=title, left=0, top=0, width=0, height=0, is_minimized=True, is_foreground=fg)
        rc = ctypes.wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return None
        w = int(rc.right - rc.left)
        h = int(rc.bottom - rc.top)
        if w <= 0 or h <= 0:
            return None
        pt = ctypes.wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        return ClientGeometry(
            hwnd=int(hwnd),
            title=title,
            left=int(pt.x),
            top=int(pt.y),
            width=w,
            height=h,
            is_minimized=False,
            is_foreground=fg,
        )

    def ensure_foreground(self, *, settle_sec: float = 0.22) -> ClientGeometry:
        geom = self.get_geometry(self._hwnd or 0, allow_minimized=True) or self.find_window(include_minimized=True)
        if geom is None:
            raise GameWindowError("未检测到《蓝色星原：旅谣》游戏窗口，请确认游戏已启动。")

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        if geom.is_minimized:
            user32.ShowWindow(geom.hwnd, win32con.SW_RESTORE)
            time.sleep(0.20)

        if int(user32.GetForegroundWindow() or 0) == geom.hwnd:
            refreshed = self.get_geometry(geom.hwnd, geom.title)
            if refreshed is None:
                raise GameWindowError("游戏窗口无法获取客户区坐标。")
            return refreshed

        # 先直接调用标准激活（从本进程 Qt 窗口启动时已持有前台锁，无需跨线程 AttachThreadInput）
        try:
            user32.BringWindowToTop(geom.hwnd)
            user32.SetForegroundWindow(geom.hwnd)
        except Exception:
            pass

        if int(user32.GetForegroundWindow() or 0) != geom.hwnd:
            try:
                user32.SwitchToThisWindow(geom.hwnd, True)
            except Exception:
                pass

        if settle_sec > 0:
            time.sleep(settle_sec)
        refreshed = self.get_geometry(geom.hwnd, geom.title)
        if refreshed is None:
            raise GameWindowError("游戏窗口恢复前台失败，请检查游戏是否处于最小化状态。")
        return refreshed

    def resize_client_area(self, target_w: int, target_h: int, *, center_in_work_area: bool = True) -> ClientGeometry:
        """
        将窗口化游戏的内部客户区 (`GetClientRect`) 精确调整为指定的 `target_w × target_h`：
        1. 若窗口处于最大化/最小化状态先恢复普通窗口态；
        2. 按窗口所在显示器真实 DPI 计算外框尺寸，并通过二次像素差值补偿消除 DWM 隐形边框误差；
        3. 发送 `WM_EXITSIZEMOVE` 通知 Unity 引擎立即重建渲染缓冲分辨率。
        """
        target_w = int(target_w)
        target_h = int(target_h)
        if target_w < 640 or target_h < 360:
            raise ValueError("目标窗口客户区尺寸不能小于 640×360。")

        geom = self.get_geometry(self._hwnd or 0, allow_minimized=True) or self.find_window(include_minimized=True)
        if geom is None:
            raise GameWindowError("未检测到《蓝色星原：旅谣》游戏窗口，请确认游戏已打开。")

        user32 = ctypes.windll.user32
        hwnd = geom.hwnd

        # 若最小化或最大化，先恢复为可调整大小的普通窗口
        placement_flags = user32.GetWindowLongW(hwnd, win32con.GWL_STYLE)
        if geom.is_minimized or (placement_flags & win32con.WS_MAXIMIZE):
            user32.ShowWindow(hwnd, win32con.SW_RESTORE)
            time.sleep(0.18)

        style = user32.GetWindowLongW(hwnd, win32con.GWL_STYLE)
        ex_style = user32.GetWindowLongW(hwnd, win32con.GWL_EXSTYLE)
        if not (style & win32con.WS_CAPTION):
            # 若游戏当前处于无边框全屏，补回标准重叠窗口样式以便窗口化调整尺寸
            style = (style & ~win32con.WS_POPUP) | win32con.WS_OVERLAPPEDWINDOW
            user32.SetWindowLongW(hwnd, win32con.GWL_STYLE, style)
            user32.SetWindowPos(
                hwnd, 0, 0, 0, 0, 0,
                win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOZORDER | win32con.SWP_FRAMECHANGED | win32con.SWP_NOACTIVATE,
            )
            time.sleep(0.12)

        rc = ctypes.wintypes.RECT(0, 0, target_w, target_h)
        adjusted = False
        if hasattr(user32, "AdjustWindowRectExForDpi") and hasattr(user32, "GetDpiForWindow"):
            try:
                dpi = int(user32.GetDpiForWindow(hwnd)) or 96
                adjusted = bool(user32.AdjustWindowRectExForDpi(ctypes.byref(rc), style, False, ex_style, dpi))
            except Exception:
                adjusted = False
        if not adjusted:
            user32.AdjustWindowRectEx(ctypes.byref(rc), style, False, ex_style)

        outer_w = int(rc.right - rc.left)
        outer_h = int(rc.bottom - rc.top)

        # 计算显示器工作区居中位置，确保顶部标题栏绝不跑出屏幕外
        import win32api

        mon = win32api.MonitorFromWindow(hwnd, win32con.MONITOR_DEFAULTTONEAREST)
        mon_info = win32api.GetMonitorInfo(mon)
        mx0, my0, mx1, my1 = mon_info["Monitor"]
        wx0, wy0, wx1, wy1 = mon_info["Work"]
        phys_w, phys_h = mx1 - mx0, my1 - my0
        if target_w > phys_w or target_h > phys_h:
            raise GameWindowError(
                f"目标尺寸 {target_w}×{target_h} 超出当前显示器物理分辨率 ({phys_w}×{phys_h})，请选择更小的尺寸（如 1600×900 或 1280×720）。"
            )

        if center_in_work_area:
            pos_x = max(wx0, wx0 + ((wx1 - wx0) - outer_w) // 2)
            pos_y = max(wy0, wy0 + ((wy1 - wy0) - outer_h) // 2)
            swp_flags = win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE
        else:
            pos_x = pos_y = 0
            swp_flags = win32con.SWP_NOMOVE | win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE

        WM_ENTERSIZEMOVE = 0x0231
        WM_EXITSIZEMOVE = 0x0232
        dummy_res = ctypes.c_ulonglong(0)
        user32.SendMessageTimeoutW(hwnd, WM_ENTERSIZEMOVE, 0, 0, win32con.SMTO_ABORTIFHUNG, 300, ctypes.byref(dummy_res))
        user32.SetWindowPos(hwnd, 0, pos_x, pos_y, outer_w, outer_h, swp_flags)
        user32.SendMessageTimeoutW(hwnd, WM_EXITSIZEMOVE, 0, 0, win32con.SMTO_ABORTIFHUNG, 500, ctypes.byref(dummy_res))
        time.sleep(0.15)

        # 二次像素差值微调：消除部分系统主题边框或窗口尺寸钳制导致的 1~8px 客户区误差
        actual = self.get_geometry(hwnd, geom.title)
        if actual is not None and (actual.width != target_w or actual.height != target_h):
            dw = target_w - actual.width
            dh = target_h - actual.height
            if abs(dw) <= 48 and abs(dh) <= 80:
                user32.SendMessageTimeoutW(hwnd, WM_ENTERSIZEMOVE, 0, 0, win32con.SMTO_ABORTIFHUNG, 300, ctypes.byref(dummy_res))
                user32.SetWindowPos(
                    hwnd, 0, pos_x, pos_y, outer_w + dw, outer_h + dh, swp_flags,
                )
                user32.SendMessageTimeoutW(hwnd, WM_EXITSIZEMOVE, 0, 0, win32con.SMTO_ABORTIFHUNG, 500, ctypes.byref(dummy_res))
                time.sleep(0.12)
                actual = self.get_geometry(hwnd, geom.title)

        if actual is None:
            raise GameWindowError("调整游戏窗口尺寸后未能读取新客户区。")
        return actual

    def resize_client_to_1080p(self) -> ClientGeometry:
        """快捷将游戏客户区调整为标准 1920×1080。"""
        return self.resize_client_area(REF_W, REF_H)

    def grab(self, *, prefer_background: bool = True) -> FramePacket:
        """捕获一帧游戏画面，优先走窗口缓冲区 `PrintWindow`，失败时无缝回退到桌面客户区截图。"""
        t0 = time.perf_counter()
        geom = self.get_geometry(self._hwnd or 0, allow_minimized=True)
        if geom is None:
            geom = self.find_window(include_minimized=True)
        if geom is None:
            raise GameWindowError("未找到《蓝色星原：旅谣》窗口，请先打开游戏。")
        if geom.is_minimized:
            raise GameWindowError("《蓝色星原：旅谣》窗口当前处于最小化状态，系统停止渲染画面，请恢复窗口（可放在后台被其他窗口遮挡，但不能最小化）。")

        raw: Optional[np.ndarray] = None
        backend = "none"
        if prefer_background:
            raw = self._grab_print_window(geom)
            if raw is not None:
                backend = "print_window"

        if raw is None:
            raw, backend = self._grab_desktop(geom)

        if raw is None:
            raise GameWindowError("无法捕获游戏窗口画面，请确认助手已以管理员身份运行。")

        self.last_backend = backend
        self.last_capture_ms = (time.perf_counter() - t0) * 1000.0
        return FramePacket(
            native=raw,
            client_left=geom.left,
            client_top=geom.top,
            backend=backend,
            timestamp=time.perf_counter(),
        )

    @staticmethod
    def _grab_print_window(geom: ClientGeometry) -> Optional[np.ndarray]:
        # Unity 加载 3D 副本场景期间主消息队列可能短暂挂起，此时跳过同步 PrintWindow 直接走瞬时桌面缓冲防卡顿
        try:
            if ctypes.windll.user32.IsHungAppWindow(geom.hwnd):
                return None
        except Exception:
            pass
        hwnd_dc = 0
        mfc_dc = None
        save_dc = None
        bmp = None
        try:
            hwnd_dc = win32gui.GetWindowDC(geom.hwnd)
            if not hwnd_dc:
                return None
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, geom.width, geom.height)
            save_dc.SelectObject(bmp)
            # PW_CLIENTONLY(1) | PW_RENDERFULLCONTENT(2) = 3
            ok = ctypes.windll.user32.PrintWindow(geom.hwnd, save_dc.GetSafeHdc(), 3)
            if not ok:
                return None
            buf = bmp.GetBitmapBits(True)
            img = np.frombuffer(buf, dtype=np.uint8).reshape((geom.height, geom.width, 4))
            bgr = img[:, :, :3]
            if float(bgr[::16, ::16].mean()) < 1.2:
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
                    win32gui.ReleaseDC(geom.hwnd, hwnd_dc)
                except Exception:
                    pass

    def _grab_desktop(self, geom: ClientGeometry) -> tuple[Optional[np.ndarray], str]:
        if self._mss is not None:
            try:
                mon = {"left": geom.left, "top": geom.top, "width": geom.width, "height": geom.height}
                raw = np.asarray(self._mss.grab(mon), dtype=np.uint8)
                return raw[:, :, :3].copy(), "mss"
            except Exception:
                pass
        return self._grab_bitblt(geom), "bitblt"

    @staticmethod
    def _grab_bitblt(geom: ClientGeometry) -> Optional[np.ndarray]:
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
            bmp.CreateCompatibleBitmap(mfc_dc, geom.width, geom.height)
            save_dc.SelectObject(bmp)
            save_dc.BitBlt((0, 0), (geom.width, geom.height), mfc_dc, (geom.left, geom.top), win32con.SRCCOPY)
            buf = bmp.GetBitmapBits(True)
            img = np.frombuffer(buf, dtype=np.uint8).reshape((geom.height, geom.width, 4))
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

    def diagnose(self) -> dict:
        """输出面向前端和调试桥接的完整环境诊断快照。"""
        admin = is_process_admin()
        geom = self.find_window(include_minimized=True)
        if geom is None:
            return {
                "ok": False,
                "is_admin": admin,
                "window_found": False,
                "reason": "未检测到游戏窗口",
            }
        info = {
            "ok": not geom.is_minimized,
            "is_admin": admin,
            "window_found": True,
            "hwnd": geom.hwnd,
            "title": geom.title,
            "is_minimized": geom.is_minimized,
            "is_foreground": geom.is_foreground,
            "client_width": geom.width,
            "client_height": geom.height,
            "aspect_ratio": round(geom.aspect_ratio, 4),
            "is_16_by_9": geom.is_16_by_9,
        }
        if not geom.is_minimized:
            try:
                pkt = self.grab()
                sample = pkt.canvas_1080[::8, ::8]
                mean_luma = float(sample.mean())
                overexposed_frac = float((sample.min(axis=2) >= 248).mean())
                info.update(
                    {
                        "capture_ok": True,
                        "backend": pkt.backend,
                        "capture_ms": round(self.last_capture_ms, 2),
                        "mean_luma": round(mean_luma, 1),
                        "hdr_suspect": overexposed_frac >= 0.38,
                    }
                )
            except Exception as exc:
                info.update({"capture_ok": False, "error": str(exc)})
        return info
