"""
双模式拟人极速键鼠引擎（前台微曲轨迹模式 + Windows 后台借鼠礼让模式 + F10 全修饰键急停）。

反风控与速度平衡设计：
1. 告别机械 0 步瞬移与恒定 22ms/38ms 按压特征：
   - 前台点击采用 4~7 步二阶贝塞尔微曲滑行（总耗时仅 ~30~50ms，既有真实 PointerMove 弧线轨迹，又比原版 65 步 WindMouse 快 6 倍）；
   - 每次点击（即使针对小图标 Point）均注入带手部漂移偏置的二维截断高斯微扰（±2~3px），杜绝成百上千次 (x, y) 零方差单像素连点；
   - 悬停稳定、鼠标按下驻留、键盘按下驻留、动作后间隔全部服从对数正态随机分布；
   - 严禁随机连点 (`double_tap_prob = 0`)，杜绝 UI 误双点。
2. F10 急停同时注册无修饰键及 Shift/Ctrl/Alt 组合，冲刺按住 Shift 时按 F10 依然瞬时响应。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import math
import random
import threading
import time
from typing import Iterable, Optional

import win32con

from engine.box import Box, FramePacket, Point
from engine.capture import ClientGeometry, WindowCapture
from engine.timer import EmergencyStopError

logger = logging.getLogger("azur.input")

PUL = ctypes.POINTER(ctypes.c_ulong)


class KeyBdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_short),
        ("wParamH", ctypes.wintypes.WORD),
    ]


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class InputUnion(ctypes.Union):
    _fields_ = [("ki", KeyBdInput), ("mi", MouseInput), ("hi", HardwareInput)]


class Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("ii", InputUnion)]


INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_XDOWN = 0x0080
MOUSEEVENTF_XUP = 0x0100
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

XBUTTON1 = 0x0001
XBUTTON2 = 0x0002
WM_XBUTTONDOWN = 0x020B
WM_XBUTTONUP = 0x020C
MK_XBUTTON1 = 0x0020
MK_XBUTTON2 = 0x0040

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000

EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}
MOUSE_VKS = {0x02, 0x04, 0x05, 0x06}

MOUSE_BUTTON_SPECS: dict[str, tuple[int, int, int]] = {
    "mouse2": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, 0),
    "mouse3": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, 0),
    "mouse4": (MOUSEEVENTF_XDOWN, MOUSEEVENTF_XUP, XBUTTON1),
    "mouse5": (MOUSEEVENTF_XDOWN, MOUSEEVENTF_XUP, XBUTTON2),
}

HOTKEY_SYNONYMS: dict[str, str] = {
    "left shift": "lshift",
    "leftshift": "lshift",
    "escape": "esc",
    "空格": "space",
    "回车": "enter",
    "m2": "mouse2",
    "mb2": "mouse2",
    "rmb": "mouse2",
    "右键": "mouse2",
    "鼠标右键": "mouse2",
    "m3": "mouse3",
    "mb3": "mouse3",
    "mmb": "mouse3",
    "中键": "mouse3",
    "鼠标中键": "mouse3",
    "m4": "mouse4",
    "mb4": "mouse4",
    "xbutton1": "mouse4",
    "鼠标4": "mouse4",
    "侧键1": "mouse4",
    "鼠标侧键1": "mouse4",
    "下侧键": "mouse4",
    "后退侧键": "mouse4",
    "m5": "mouse5",
    "mb5": "mouse5",
    "xbutton2": "mouse5",
    "鼠标5": "mouse5",
    "侧键2": "mouse5",
    "鼠标侧键2": "mouse5",
    "上侧键": "mouse5",
    "前进侧键": "mouse5",
}

VK_MAP: dict[str, int] = {
    "esc": 0x1B,
    "escape": 0x1B,
    "enter": 0x0D,
    "space": 0x20,
    "tab": 0x09,
    "shift": 0x10,
    "lshift": 0xA0,
    "ctrl": 0x11,
    "alt": 0x12,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "pageup": 0x21,
    "pagedown": 0x22,
    "mouse2": 0x02,
    "mouse3": 0x04,
    "mouse4": 0x05,
    "mouse5": 0x06,
    **{k: ord(k.upper()) for k in "abcdefghijklmnopqrstuvwxyz0123456789"},
    **{f"f{n}": 0x6F + n for n in range(1, 25)},
}


def normalize_hotkey_name(raw: str) -> str:
    cleaned = str(raw or "").strip().lower()
    return HOTKEY_SYNONYMS.get(cleaned, cleaned)


def _make_lparam(x: int, y: int) -> int:
    return ((y & 0xFFFF) << 16) | (x & 0xFFFF)


def _lognorm_clamped(median: float, sigma: float, low: float, high: float) -> float:
    val = random.lognormvariate(math.log(max(1e-4, median)), sigma)
    return max(low, min(high, val))


class InputEngine:
    """统一封装前台微曲拟人键鼠与后台借鼠礼让操作。"""

    def __init__(
        self,
        capture: WindowCapture,
        *,
        mode: str = "foreground",
        stop_keys: Iterable[str] = ("F10",),
        stop_event: Optional[threading.Event] = None,
        dry_run: bool = False,
        polite_mouse: bool = True,
    ) -> None:
        self.capture = capture
        self.mode = mode if mode in ("foreground", "background_borrow", "background_post") else "foreground"
        self.stop_event = stop_event
        self.dry_run = dry_run
        self.polite_mouse = polite_mouse

        self._lock = threading.Lock()
        self._held_keys: set[str] = set()
        self._mouse_down: bool = False
        self._bias_x = random.uniform(-0.22, 0.22)
        self._bias_y = random.uniform(-0.22, 0.22)

        self.stop_vk_pairs: list[tuple[str, int]] = []
        self.update_stop_keys(stop_keys)

        self._hotkey_latched = False
        self._latched_key_name = ""
        self._armed_wanted = False
        self._is_armed = False
        self._arm_ready = threading.Event()
        self._hk_thread = threading.Thread(target=self._hotkey_loop, name="StarAtlasHotkey", daemon=True)
        self._hk_thread.start()

    # -------------------- 全局 F10 急停与安全释放 --------------------

    def update_stop_keys(self, stop_keys: Iterable[str]) -> None:
        pairs: list[tuple[str, int]] = []
        for k in stop_keys:
            kl = normalize_hotkey_name(str(k))
            if kl in VK_MAP:
                pairs.append((str(k).strip().upper(), VK_MAP[kl]))
        self.stop_vk_pairs = pairs or [("F10", VK_MAP["f10"])]

    def arm_hotkeys(self) -> None:
        if self._armed_wanted and (self._is_armed or self._hotkey_latched):
            return
        self._hotkey_latched = False
        self._latched_key_name = ""
        self._arm_ready.clear()
        self._armed_wanted = True
        self._arm_ready.wait(timeout=0.35)

    def disarm_hotkeys(self) -> None:
        self._armed_wanted = False

    def clear_stop_latch(self) -> None:
        self._hotkey_latched = False
        self._latched_key_name = ""

    def check_stop(self) -> None:
        if self._hotkey_latched:
            self.release_all()
            raise EmergencyStopError(f"用户按下了急停快捷键 {self._latched_key_name or 'F10'}。")
        if self.stop_event is not None and self.stop_event.is_set():
            self.release_all()
            raise EmergencyStopError("收到界面停止指令。")

    def sleep(self, seconds: float) -> None:
        end = time.perf_counter() + max(0.0, seconds)
        while True:
            self.check_stop()
            rem = end - time.perf_counter()
            if rem <= 0:
                break
            time.sleep(min(0.04, rem))

    def human_sleep(self, base: float, *, spread: float = 0.18) -> None:
        if base <= 0:
            return
        self.sleep(_lognorm_clamped(base, spread, base * 0.72, base * 1.48))

    def _hotkey_loop(self) -> None:
        user32 = ctypes.windll.user32
        msg = ctypes.wintypes.MSG()
        registered: list[int] = []
        vk_names: dict[int, str] = {}

        def _unreg() -> None:
            for hid in registered:
                try:
                    user32.UnregisterHotKey(None, hid)
                except Exception:
                    pass
            registered.clear()
            vk_names.clear()
            self._is_armed = False

        while True:
            if self._armed_wanted and not self._is_armed:
                _unreg()
                hid_seq = 0x5B00
                for name, vk in self.stop_vk_pairs:
                    vk_names[vk] = name
                    if vk in MOUSE_VKS:
                        continue
                    for mod in (0, MOD_SHIFT, MOD_CONTROL, MOD_ALT):
                        hid_seq += 1
                        if user32.RegisterHotKey(None, hid_seq, mod | MOD_NOREPEAT, vk):
                            registered.append(hid_seq)
                self._is_armed = True
                self._arm_ready.set()
            elif not self._armed_wanted and self._is_armed:
                _unreg()

            if self._is_armed:
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                    if msg.message == WM_HOTKEY:
                        vk = (msg.lParam >> 16) & 0xFFFF
                        self._latch_stop(vk_names.get(vk, "F10"))
                for name, vk in self.stop_vk_pairs:
                    if user32.GetAsyncKeyState(vk) & 0x8000:
                        self._latch_stop(name)
            time.sleep(0.02)

    def _latch_stop(self, key_name: str) -> None:
        if self._hotkey_latched:
            return
        self._hotkey_latched = True
        self._latched_key_name = key_name
        if self.stop_event is not None:
            self.stop_event.set()
        self.release_all()
        logger.warning("急停热键触发，已释放所有键鼠状态。按键=%s", key_name)

    def _send_binding(self, kl: str, *, up: bool) -> None:
        if kl in MOUSE_BUTTON_SPECS:
            down_flag, up_flag, mouse_data = MOUSE_BUTTON_SPECS[kl]
            self._send_mouse_flags(up_flag if up else down_flag, data=mouse_data)
        else:
            self._send_vk(VK_MAP[kl], up=up)

    def release_all(self) -> None:
        with self._lock:
            held = list(self._held_keys)
            self._held_keys.clear()
            mouse_down = self._mouse_down
            self._mouse_down = False
        for k in held:
            try:
                self._send_binding(k, up=True)
            except Exception:
                pass
        if mouse_down:
            try:
                self._send_mouse_flags(MOUSEEVENTF_LEFTUP)
            except Exception:
                pass

    # -------------------- 底层 Win32 SendInput 与微曲拟人轨迹 --------------------

    @staticmethod
    def _get_cursor_pos() -> tuple[int, int]:
        pt = ctypes.wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    @staticmethod
    def _screen_to_abs(sx: int, sy: int) -> tuple[int, int]:
        user32 = ctypes.windll.user32
        vx = user32.GetSystemMetrics(76)
        vy = user32.GetSystemMetrics(77)
        vw = max(1, user32.GetSystemMetrics(78))
        vh = max(1, user32.GetSystemMetrics(79))
        ax = int(round((sx - vx) * 65535 / max(1, vw - 1)))
        ay = int(round((sy - vy) * 65535 / max(1, vh - 1)))
        return max(0, min(65535, ax)), max(0, min(65535, ay))

    def _send_mouse_flags(self, flags: int, sx: Optional[int] = None, sy: Optional[int] = None, data: int = 0) -> None:
        dx = dy = 0
        if sx is not None and sy is not None:
            dx, dy = self._screen_to_abs(sx, sy)
            flags |= MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        extra = ctypes.c_ulong(0)
        ii = InputUnion()
        ii.mi = MouseInput(dx, dy, data, flags, 0, ctypes.pointer(extra))
        inp = Input(ctypes.c_ulong(INPUT_MOUSE), ii)
        ctypes.windll.user32.SendInput(1, ctypes.pointer(inp), ctypes.sizeof(inp))

    @staticmethod
    def _send_vk(vk: int, *, up: bool) -> None:
        user32 = ctypes.windll.user32
        scan = user32.MapVirtualKeyW(vk, 0)
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if up else 0)
        if vk in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        extra = ctypes.c_ulong(0)
        ii = InputUnion()
        ii.ki = KeyBdInput(0 if scan else vk, scan, flags, 0, ctypes.pointer(extra))
        inp = Input(ctypes.c_ulong(INPUT_KEYBOARD), ii)
        user32.SendInput(1, ctypes.pointer(inp), ctypes.sizeof(inp))

    def _drift_bias(self) -> None:
        self._bias_x = max(-0.32, min(0.32, self._bias_x + random.gauss(0.0, 0.045)))
        self._bias_y = max(-0.32, min(0.32, self._bias_y + random.gauss(0.0, 0.045)))

    def _apply_micro_jitter(self, cx: int, cy: int, w: int, h: int, *, radius_px: float = 2.6) -> tuple[int, int]:
        """即使对 Point / jitter=False 的精细按钮，也施加 ±2~3px 级微米手部散布，彻底消灭零方差单像素点击特征。"""
        self._drift_bias()
        jx = self._bias_x * radius_px + random.gauss(0.0, radius_px * 0.48)
        jy = self._bias_y * radius_px + random.gauss(0.0, radius_px * 0.48)
        jx = max(-radius_px, min(radius_px, jx))
        jy = max(-radius_px, min(radius_px, jy))
        nx = max(1, min(w - 2, int(round(cx + jx))))
        ny = max(1, min(h - 2, int(round(cy + jy))))
        return nx, ny

    def _fast_human_glide(self, dest_x: int, dest_y: int) -> None:
        """
        4~7 步极速二阶贝塞尔微弧滑行（总耗时仅 ~26~48ms）：
        既消除 0 步瞬移外挂特征、让 Unity 正常收到 PointerMove/PointerEnter，又不拖慢刷本节奏。
        """
        x0, y0 = self._get_cursor_pos()
        dist = math.hypot(dest_x - x0, dest_y - y0)
        if dist < 4.0:
            self._send_mouse_flags(0, dest_x, dest_y)
            return

        steps = min(7, max(3, int(dist / 210.0) + 3))
        # 法线方向随机轻微弧度偏转
        nx = -(dest_y - y0) / dist
        ny = (dest_x - x0) / dist
        bend = random.uniform(-1.0, 1.0) * min(22.0, dist * 0.09)
        ctrl_x = (x0 + dest_x) * 0.5 + nx * bend
        ctrl_y = (y0 + dest_y) * 0.5 + ny * bend

        for i in range(1, steps + 1):
            t = i / steps
            # Ease-out 减速进点
            u = 1.0 - (1.0 - t) ** 2
            bx = int(round(((1 - u) ** 2) * x0 + 2 * (1 - u) * u * ctrl_x + (u ** 2) * dest_x))
            by = int(round(((1 - u) ** 2) * y0 + 2 * (1 - u) * u * ctrl_y + (u ** 2) * dest_y))
            self._send_mouse_flags(0, bx, by)
            if i < steps:
                time.sleep(random.uniform(0.0042, 0.0075))

    def _wait_for_user_mouse_idle(self, max_wait: float = 4.0) -> None:
        if not self.polite_mouse:
            return
        deadline = time.perf_counter() + max_wait
        p0 = self._get_cursor_pos()
        time.sleep(0.045)
        p1 = self._get_cursor_pos()
        if math.dist(p0, p1) <= 3.0:
            return
        logger.info("检测到用户正在移动鼠标，暂停点击等待空闲礼让...")
        idle_since: Optional[float] = None
        prev = p1
        while time.perf_counter() < deadline:
            self.check_stop()
            time.sleep(0.08)
            cur = self._get_cursor_pos()
            if math.dist(cur, prev) <= 3.0:
                if idle_since is None:
                    idle_since = time.perf_counter()
                elif time.perf_counter() - idle_since >= 0.38:
                    return
            else:
                idle_since = None
            prev = cur

    # -------------------- 高层统一动作 API --------------------

    def _resolve_geometry(self) -> ClientGeometry:
        if self.mode == "foreground":
            return self.capture.ensure_foreground(settle_sec=0.12)
        geom = self.capture.get_geometry(self.capture._hwnd or 0) or self.capture.find_window()
        if geom is None:
            return self.capture.ensure_foreground(settle_sec=0.12)
        return geom

    def click(
        self,
        target: Box | Point,
        *,
        frame: Optional[FramePacket] = None,
        jitter: bool = True,
        post_delay: float = 0.0,
    ) -> tuple[int, int]:
        """点击归一化 Box 或 Point，返回客户区像素坐标 (cx, cy)。"""
        self.check_stop()
        geom = self._resolve_geometry()
        w = frame.native_width if frame is not None else geom.width
        h = frame.native_height if frame is not None else geom.height
        left = frame.client_left if frame is not None else geom.left
        top = frame.client_top if frame is not None else geom.top

        if isinstance(target, Box):
            cx, cy = target.sample_click_pixels(w, h, jitter=jitter)
            if not jitter:
                cx, cy = self._apply_micro_jitter(cx, cy, w, h, radius_px=2.5)
        else:
            raw_x, raw_y = target.to_pixels(w, h)
            cx, cy = self._apply_micro_jitter(raw_x, raw_y, w, h, radius_px=(4.0 if jitter else 2.5))

        if self.dry_run:
            return cx, cy

        sx, sy = left + cx, top + cy
        user32 = ctypes.windll.user32
        hold_sec = _lognorm_clamped(0.046, 0.22, 0.032, 0.086)

        if self.mode == "background_post":
            lparam = _make_lparam(cx, cy)
            user32.PostMessageW(geom.hwnd, win32con.WM_ACTIVATE, win32con.WA_ACTIVE, 0)
            user32.PostMessageW(geom.hwnd, win32con.WM_MOUSEMOVE, 0, lparam)
            user32.PostMessageW(geom.hwnd, win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lparam)
            time.sleep(hold_sec)
            user32.PostMessageW(geom.hwnd, win32con.WM_LBUTTONUP, 0, lparam)
        elif self.mode == "background_borrow":
            self._wait_for_user_mouse_idle()
            orig_x, orig_y = self._get_cursor_pos()
            if int(user32.GetForegroundWindow() or 0) != geom.hwnd:
                geom = self.capture.ensure_foreground(settle_sec=0.06)
                sx, sy = geom.left + cx, geom.top + cy
            self._send_mouse_flags(0, sx, sy)
            time.sleep(random.uniform(0.020, 0.032))
            with self._lock:
                self._mouse_down = True
            self._send_mouse_flags(MOUSEEVENTF_LEFTDOWN, sx, sy)
            time.sleep(_lognorm_clamped(0.034, 0.18, 0.025, 0.056))
            self._send_mouse_flags(MOUSEEVENTF_LEFTUP, sx, sy)
            with self._lock:
                self._mouse_down = False
            time.sleep(random.uniform(0.028, 0.040))
            self._send_mouse_flags(0, orig_x, orig_y)
        else:
            # foreground：4~7 步微曲快速进点 + 对数正态悬停与按压时长
            self._fast_human_glide(sx, sy)
            time.sleep(random.uniform(0.018, 0.036))
            with self._lock:
                self._mouse_down = True
            self._send_mouse_flags(MOUSEEVENTF_LEFTDOWN, sx, sy)
            time.sleep(hold_sec)
            self._send_mouse_flags(MOUSEEVENTF_LEFTUP, sx, sy)
            with self._lock:
                self._mouse_down = False

        if post_delay > 0:
            self.human_sleep(post_delay, spread=0.16)
        return cx, cy

    def drag(
        self,
        start: Point,
        end: Point,
        *,
        duration: float = 0.28,
        hold_end: float = 0.09,
        post_delay: float = 0.0,
    ) -> None:
        """带轻微横向自然弧度与末尾消惯性驻留的拟人平滑拖拽。"""
        self.check_stop()
        geom = self.capture.ensure_foreground(settle_sec=0.10)
        if self.dry_run:
            return
        x1, y1 = start.to_pixels(geom.width, geom.height)
        x2, y2 = end.to_pixels(geom.width, geom.height)
        x1, y1 = self._apply_micro_jitter(x1, y1, geom.width, geom.height, radius_px=4.0)
        x2, y2 = self._apply_micro_jitter(x2, y2, geom.width, geom.height, radius_px=4.0)
        sx1, sy1 = geom.left + x1, geom.top + y1
        sx2, sy2 = geom.left + x2, geom.top + y2

        if self.polite_mouse and self.mode != "foreground":
            self._wait_for_user_mouse_idle()

        self._fast_human_glide(sx1, sy1)
        time.sleep(random.uniform(0.020, 0.036))
        with self._lock:
            self._mouse_down = True
        self._send_mouse_flags(MOUSEEVENTF_LEFTDOWN, sx1, sy1)
        try:
            adj_dur = duration * random.uniform(0.90, 1.12)
            steps = max(12, int(adj_dur / 0.014))
            arc_x = random.uniform(-3.5, 3.5) if abs(sy2 - sy1) > abs(sx2 - sx1) else 0.0
            arc_y = random.uniform(-3.5, 3.5) if abs(sx2 - sx1) >= abs(sy2 - sy1) else 0.0
            for i in range(1, steps + 1):
                self.check_stop()
                t = i / steps
                eased = 1.0 - (1.0 - t) ** 3
                wave = math.sin(t * math.pi)
                cx = int(round(sx1 + (sx2 - sx1) * eased + arc_x * wave))
                cy = int(round(sy1 + (sy2 - sy1) * eased + arc_y * wave))
                self._send_mouse_flags(0, cx, cy)
                time.sleep((adj_dur / steps) * random.uniform(0.85, 1.15))
            if hold_end > 0:
                time.sleep(hold_end * random.uniform(0.90, 1.18))
        finally:
            self._send_mouse_flags(MOUSEEVENTF_LEFTUP, sx2, sy2)
            with self._lock:
                self._mouse_down = False
        if post_delay > 0:
            self.human_sleep(post_delay, spread=0.16)

    def scroll(self, at: Point | Box, clicks: int = -3, *, post_delay: float = 0.0) -> None:
        self.check_stop()
        geom = self.capture.ensure_foreground(settle_sec=0.08)
        if self.dry_run:
            return
        pt = at.center if isinstance(at, Box) else at
        cx, cy = pt.to_pixels(geom.width, geom.height)
        cx, cy = self._apply_micro_jitter(cx, cy, geom.width, geom.height, radius_px=6.0)
        sx, sy = geom.left + cx, geom.top + cy
        self._fast_human_glide(sx, sy)
        time.sleep(random.uniform(0.016, 0.028))
        self._send_mouse_flags(MOUSEEVENTF_WHEEL, sx, sy, data=ctypes.c_ulong(clicks * 120 & 0xFFFFFFFF).value)
        if post_delay > 0:
            self.human_sleep(post_delay, spread=0.16)

    def press_key(self, key: str, *, hold: Optional[float] = None, post_delay: float = 0.0) -> None:
        self.check_stop()
        kl = normalize_hotkey_name(key)
        vk = VK_MAP.get(kl)
        if vk is None:
            raise ValueError(f"未知按键名称: {key}")
        geom = self._resolve_geometry()
        if self.dry_run:
            return

        actual_hold = (
            _lognorm_clamped(hold, 0.18, max(0.022, hold * 0.72), max(0.080, hold * 1.35))
            if hold is not None
            else _lognorm_clamped(0.052, 0.22, 0.035, 0.088)
        )

        if self.mode == "background_post":
            user32 = ctypes.windll.user32
            user32.PostMessageW(geom.hwnd, win32con.WM_ACTIVATE, win32con.WA_ACTIVE, 0)
            if kl in MOUSE_BUTTON_SPECS:
                lparam_pos = _make_lparam(max(1, geom.width // 2), max(1, geom.height // 2))
                if kl == "mouse4":
                    user32.PostMessageW(geom.hwnd, WM_XBUTTONDOWN, (XBUTTON1 << 16) | MK_XBUTTON1, lparam_pos)
                    time.sleep(actual_hold)
                    user32.PostMessageW(geom.hwnd, WM_XBUTTONUP, XBUTTON1 << 16, lparam_pos)
                elif kl == "mouse5":
                    user32.PostMessageW(geom.hwnd, WM_XBUTTONDOWN, (XBUTTON2 << 16) | MK_XBUTTON2, lparam_pos)
                    time.sleep(actual_hold)
                    user32.PostMessageW(geom.hwnd, WM_XBUTTONUP, XBUTTON2 << 16, lparam_pos)
                elif kl == "mouse3":
                    user32.PostMessageW(geom.hwnd, win32con.WM_MBUTTONDOWN, win32con.MK_MBUTTON, lparam_pos)
                    time.sleep(actual_hold)
                    user32.PostMessageW(geom.hwnd, win32con.WM_MBUTTONUP, 0, lparam_pos)
                else:
                    user32.PostMessageW(geom.hwnd, win32con.WM_RBUTTONDOWN, win32con.MK_RBUTTON, lparam_pos)
                    time.sleep(actual_hold)
                    user32.PostMessageW(geom.hwnd, win32con.WM_RBUTTONUP, 0, lparam_pos)
            else:
                scan = user32.MapVirtualKeyW(vk, 0)
                lparam_down = 1 | (scan << 16)
                lparam_up = 1 | (scan << 16) | (1 << 30) | (1 << 31)
                user32.PostMessageW(geom.hwnd, win32con.WM_KEYDOWN, vk, lparam_down)
                time.sleep(actual_hold)
                user32.PostMessageW(geom.hwnd, win32con.WM_KEYUP, vk, lparam_up)
        else:
            if int(ctypes.windll.user32.GetForegroundWindow() or 0) != geom.hwnd:
                self.capture.ensure_foreground(settle_sec=0.10)
            self._send_binding(kl, up=False)
            time.sleep(actual_hold)
            self._send_binding(kl, up=True)

        if post_delay > 0:
            self.human_sleep(post_delay, spread=0.16)

    def key_down(self, key: str) -> None:
        self.check_stop()
        kl = normalize_hotkey_name(key)
        if kl not in VK_MAP:
            raise ValueError(f"未知按键名称: {key}")
        self.capture.ensure_foreground(settle_sec=0.08)
        if self.dry_run:
            return
        with self._lock:
            self._held_keys.add(kl)
        self._send_binding(kl, up=False)

    def key_up(self, key: str) -> None:
        kl = normalize_hotkey_name(key)
        if kl not in VK_MAP:
            raise ValueError(f"未知按键名称: {key}")
        if self.dry_run:
            return
        with self._lock:
            self._held_keys.discard(kl)
        self._send_binding(kl, up=True)
