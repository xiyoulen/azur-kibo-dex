"""封装 Win32 键鼠输入、光标移动和全局停止快捷键。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import math
import random
import threading
import time
from typing import Iterable, Optional

from core.capture import GameCapture

logger = logging.getLogger("azur_kibo_bot")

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
        ("wParamH", ctypes.c_ushort),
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
    _fields_ = [
        ("ki", KeyBdInput),
        ("mi", MouseInput),
        ("hi", HardwareInput),
    ]


class Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("ii", InputUnion)]


INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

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
    **{key: ord(key.upper()) for key in "abcdefghijklmnopqrstuvwxyz0123456789"},
    **{f"f{number}": 0x6F + number for number in range(1, 25)},
}

SQRT3 = math.sqrt(3.0)
SQRT5 = math.sqrt(5.0)

# 光标轨迹和操作间隔参数。
DEFAULT_INPUT_PROFILE = {
    "gravity": 11.0,
    "wind": 5.2,
    "max_step": 68.0,
    "damping_dist": 95.0,
    "step_dt_range": (0.0045, 0.0105),
    "delay_scale": 0.85,
    "double_tap_prob": 0.20,
    "micro_break_prob": 0.08,
}


WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000


class EmergencyStopException(KeyboardInterrupt):
    """用户按下全局热键（F10）或点击前端停止按钮主动终止脚本。"""


class InputController:
    def __init__(
        self,
        capture: GameCapture,
        stop_keys: Iterable[str] = ("F10",),
        key_hold_min: float = 0.038,
        key_hold_max: float = 0.078,
        dry_run: bool = False,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self.capture = capture
        self.stop_event = stop_event
        self.stop_vk_pairs: list[tuple[str, int]] = []
        self.update_stop_keys(stop_keys)

        self.key_hold_min = key_hold_min
        self.key_hold_max = key_hold_max
        self.dry_run = dry_run
        self._held_keys: set[str] = set()
        self._mouse_left_down: bool = False
        self._state_lock = threading.Lock()
        self.prof = DEFAULT_INPUT_PROFILE

        self._hand_bias_x = random.uniform(-0.18, 0.18)
        self._hand_bias_y = random.uniform(-0.18, 0.18)

        # 独立线程接收全局快捷键消息，并定期检查按键状态。
        self._hotkey_latched: bool = False
        self._latched_key_name: str = ""
        self._armed_wanted: bool = False
        self._is_armed: bool = False
        self._arm_ready_event = threading.Event()
        self._hotkey_thread = threading.Thread(target=self._hotkey_monitor_loop, name="GlobalHotkeyMonitor", daemon=True)
        self._hotkey_thread.start()

    def update_stop_keys(self, stop_keys: Iterable[str]) -> None:
        pairs: list[tuple[str, int]] = []
        for k in stop_keys:
            kl = str(k).strip().lower()
            if kl in VK_MAP:
                pairs.append((str(k).strip().upper(), VK_MAP[kl]))
        if not pairs:
            pairs = [("F10", VK_MAP["f10"])]
        self.stop_vk_pairs = pairs

    def arm_hotkeys(self) -> None:
        """任务启动时启用全局停止快捷键并重置触发状态；若已处于监听态则直接复用，不覆盖已触发的急停信号。"""
        if self._armed_wanted and (self._is_armed or self._hotkey_latched):
            return
        self._hotkey_latched = False
        self._latched_key_name = ""
        self._arm_ready_event.clear()
        self._armed_wanted = True
        self._arm_ready_event.wait(timeout=0.35)

    def disarm_hotkeys(self) -> None:
        """任务结束时注销停止快捷键。"""
        self._armed_wanted = False

    def clear_stop_latch(self) -> None:
        """任务彻底退出后复位急停锁存态，避免空闲时辅助调用误触发停止异常。"""
        self._hotkey_latched = False
        self._latched_key_name = ""

    def _trigger_hotkey_latch(self, key_name: str) -> None:
        if self._hotkey_latched:
            return
        self._hotkey_latched = True
        self._latched_key_name = key_name
        if self.stop_event is not None:
            self.stop_event.set()
        self.release_all_keys()
        logger.warning("停止快捷键已触发，已释放键鼠。按键=%s", key_name)

    def _hotkey_monitor_loop(self) -> None:
        user32 = ctypes.windll.user32
        msg = ctypes.wintypes.MSG()
        is_armed = False
        registered_ids: list[int] = []
        vk_to_name: dict[int, str] = {}

        def _unregister_all() -> None:
            nonlocal is_armed
            for hid in registered_ids:
                try:
                    user32.UnregisterHotKey(None, hid)
                except Exception:
                    pass
            registered_ids.clear()
            while user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
                pass
            is_armed = False
            self._is_armed = False

        while True:
            try:
                if self._armed_wanted and not is_armed and not self._hotkey_latched:
                    # 等待启动前残留按键抬起（最多 0.25s），避免误触连发
                    t_wait = time.perf_counter() + 0.25
                    while time.perf_counter() < t_wait:
                        if not any(user32.GetAsyncKeyState(vk) & 0x8000 for _, vk in self.stop_vk_pairs):
                            break
                        time.sleep(0.01)

                    while user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
                        pass

                    vk_to_name = {vk: name for name, vk in self.stop_vk_pairs}
                    hid_seq = 0x5A00
                    # 同时注册无修饰键与 Shift/Ctrl/Alt 组合（防止脚本正按住 Shift 冲刺时按下 F10 不触发 WM_HOTKEY）
                    for _, vk in self.stop_vk_pairs:
                        for mod in (0, MOD_SHIFT, MOD_CONTROL, MOD_ALT):
                            hid_seq += 1
                            if user32.RegisterHotKey(None, hid_seq, mod | MOD_NOREPEAT, vk):
                                registered_ids.append(hid_seq)

                    is_armed = True
                    self._is_armed = True
                    self._arm_ready_event.set()

                elif (not self._armed_wanted or self._hotkey_latched) and is_armed:
                    _unregister_all()

                if is_armed and not self._hotkey_latched:
                    # 通道 1：读取内核热键消息队列（哪怕 1ms 的极短敲击也不会漏掉）
                    while user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
                        if msg.message == WM_HOTKEY:
                            vk_hit = (int(msg.lParam) >> 16) & 0xFFFF
                            k_name = vk_to_name.get(vk_hit, "F10")
                            _unregister_all()
                            self._trigger_hotkey_latch(k_name)
                            break

                    # 同时轮询按键状态，处理全局快捷键未成功注册的情况。
                    if not self._hotkey_latched:
                        for k_name, vk in self.stop_vk_pairs:
                            if user32.GetAsyncKeyState(vk) & 0x8000:
                                _unregister_all()
                                self._trigger_hotkey_latch(k_name)
                                break

                    time.sleep(0.006)
                else:
                    time.sleep(0.025)
            except Exception:
                time.sleep(0.03)

    def check_stop(self) -> None:
        if self._hotkey_latched:
            self.release_all_keys()
            k = self._latched_key_name or "F10"
            raise EmergencyStopException(f"已按 [{k}] 停止任务，键鼠已释放。")
        if self.stop_event is not None and self.stop_event.is_set():
            self.release_all_keys()
            raise EmergencyStopException("收到停止指令，已释放所有键鼠并安全停止。")
        if not self._armed_wanted:
            for k_name, vk in self.stop_vk_pairs:
                if ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000:
                    self.release_all_keys()
                    raise EmergencyStopException(f"已按 [{k_name}] 停止任务，键鼠已释放。")

    def sleep(self, seconds: float) -> None:
        end = time.perf_counter() + max(0.0, seconds)
        while time.perf_counter() < end:
            self.check_stop()
            time.sleep(min(0.015, max(0.003, end - time.perf_counter())))

    def human_delay(self, base: float = 0.16, spread: float = 0.26, max_mult: float = 1.9) -> float:
        scaled_base = max(0.012, base * self.prof["delay_scale"])
        raw = random.lognormvariate(math.log(scaled_base), spread)
        return max(scaled_base * 0.60, min(scaled_base * max_mult, raw))

    def human_pause(self, base: float = 0.14) -> None:
        self.sleep(self.human_delay(base=base, spread=0.25))

    def _drift_hand_bias(self) -> None:
        self._hand_bias_x = max(-0.28, min(0.28, self._hand_bias_x + random.gauss(0, 0.04)))
        self._hand_bias_y = max(-0.28, min(0.28, self._hand_bias_y + random.gauss(0, 0.04)))

    @staticmethod
    def get_cursor_pos() -> tuple[int, int]:
        pt = ctypes.wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    @staticmethod
    def _screen_to_abs(sx: int, sy: int) -> tuple[int, int]:
        v_left = ctypes.windll.user32.GetSystemMetrics(76)
        v_top = ctypes.windll.user32.GetSystemMetrics(77)
        v_w = max(1, ctypes.windll.user32.GetSystemMetrics(78))
        v_h = max(1, ctypes.windll.user32.GetSystemMetrics(79))
        ax = int(round((sx - v_left) * 65535 / max(1, v_w - 1)))
        ay = int(round((sy - v_top) * 65535 / max(1, v_h - 1)))
        return ax, ay

    def _send_mouse(self, flags: int, sx: int = 0, sy: int = 0) -> None:
        if self.dry_run:
            return
        extra = ctypes.c_ulong(0)
        ii = InputUnion()
        if flags & MOUSEEVENTF_ABSOLUTE:
            ax, ay = self._screen_to_abs(sx, sy)
            ii.mi = MouseInput(ax, ay, 0, flags | MOUSEEVENTF_VIRTUALDESK, 0, ctypes.pointer(extra))
        else:
            ii.mi = MouseInput(sx, sy, 0, flags, 0, ctypes.pointer(extra))
        inp = Input(ctypes.c_ulong(INPUT_MOUSE), ii)
        ctypes.windll.user32.SendInput(1, ctypes.pointer(inp), ctypes.sizeof(inp))

    def _send_key(self, key: str, is_up: bool) -> None:
        if self.dry_run:
            return
        vk = VK_MAP[key.lower()]
        scan = ctypes.windll.user32.MapVirtualKeyW(vk, 0)
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if is_up else 0)
        extra = ctypes.c_ulong(0)
        ii = InputUnion()
        ii.ki = KeyBdInput(0, scan, flags, 0, ctypes.pointer(extra))
        inp = Input(ctypes.c_ulong(INPUT_KEYBOARD), ii)
        ctypes.windll.user32.SendInput(1, ctypes.pointer(inp), ctypes.sizeof(inp))

    # WindMouse 光标轨迹。

    def _wind_mouse_move(self, start_x: float, start_y: float, dest_x: float, dest_y: float) -> None:
        """逐步应用目标引力和随机扰动，生成光标移动轨迹。"""
        if self.dry_run:
            return

        total_dist = math.hypot(dest_x - start_x, dest_y - start_y)
        if total_dist < 3.0:
            self._send_mouse(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, int(round(dest_x)), int(round(dest_y)))
            return

        g_0 = self.prof["gravity"] * random.uniform(0.88, 1.16)
        w_0 = self.prof["wind"] * random.uniform(0.82, 1.25)
        # 按总移动距离调整单步位移上限。
        m_0 = max(24.0, min(165.0, self.prof["max_step"] * (0.65 + total_dist / 1350.0) * random.uniform(0.85, 1.20)))
        d_0 = self.prof["damping_dist"] * random.uniform(0.85, 1.15)
        dt_min, dt_max = self.prof["step_dt_range"]

        cur_x, cur_y = float(start_x), float(start_y)
        v_x = v_y = w_x = w_y = 0.0
        last_ix, last_iy = int(round(cur_x)), int(round(cur_y))

        max_iters = 65
        for _ in range(max_iters):
            self.check_stop()
            dist = math.hypot(dest_x - cur_x, dest_y - cur_y)
            if dist < 2.0:
                break

            w_mag = min(w_0, dist)
            if dist >= d_0:
                w_x = w_x / SQRT3 + (random.uniform(-1.0, 1.0) * w_mag) / SQRT5
                w_y = w_y / SQRT3 + (random.uniform(-1.0, 1.0) * w_mag) / SQRT5
            else:
                # 接近目标时衰减随机扰动。
                w_x /= SQRT3
                w_y /= SQRT3
                if m_0 < 6.0:
                    m_0 = random.uniform(5.0, 10.0)
                else:
                    m_0 /= SQRT5

            v_x += w_x + g_0 * (dest_x - cur_x) / dist
            v_y += w_y + g_0 * (dest_y - cur_y) / dist

            v_mag = math.hypot(v_x, v_y)
            if v_mag > m_0:
                # 随机速度截断脉冲（令步幅忽大忽小，模拟真实手腕肌肉发力不均）
                v_clip = m_0 * random.uniform(0.58, 1.0)
                v_x = (v_x / v_mag) * v_clip
                v_y = (v_y / v_mag) * v_clip

            cur_x += v_x
            cur_y += v_y
            ix, iy = int(round(cur_x)), int(round(cur_y))
            if ix != last_ix or iy != last_iy:
                self._send_mouse(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, ix, iy)
                last_ix, last_iy = ix, iy
                # 步进时间间隔非均匀波动（前中段快，末段略顿）
                dt = random.uniform(dt_min, dt_max) * (1.35 if dist < d_0 * 0.5 else 1.0)
                time.sleep(dt)

        fx, fy = int(round(dest_x)), int(round(dest_y))
        if last_ix != fx or last_iy != fy:
            self._send_mouse(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, fx, fy)

    def _sample_point_in_box(self, ref_x: float, ref_y: float, box_w: float, box_h: float) -> tuple[float, float]:
        self._drift_hand_bias()
        half_w = max(2.0, box_w * 0.42)
        half_h = max(2.0, box_h * 0.42)
        ox = self._hand_bias_x * half_w + random.gauss(0.0, half_w * 0.36)
        oy = self._hand_bias_y * half_h + random.gauss(0.0, half_h * 0.36)
        ox = max(-half_w, min(half_w, ox))
        oy = max(-half_h, min(half_h, oy))
        return ref_x + ox, ref_y + oy

    def move_to_ref(
        self,
        ref_x: float,
        ref_y: float,
        jitter: bool = True,
        box_w: float = 22.0,
        box_h: float = 18.0,
    ) -> tuple[int, int]:
        self.check_stop()
        rect = self.capture.ensure_foreground()
        if rect is None:
            return (0, 0)

        tx_ref, ty_ref = self._sample_point_in_box(ref_x, ref_y, box_w, box_h) if jitter else (ref_x, ref_y)
        sx, sy = rect.ref_to_screen(tx_ref, ty_ref)
        cx, cy = self.get_cursor_pos()
        self._wind_mouse_move(cx, cy, sx, sy)
        return sx, sy

    def click_ref(
        self,
        ref_x: float,
        ref_y: float,
        jitter: bool = True,
        post_delay: float = 0.16,
        box_w: float = 28.0,
        box_h: float = 20.0,
    ) -> None:
        sx, sy = self.move_to_ref(ref_x, ref_y, jitter=jitter, box_w=box_w, box_h=box_h)
        if not self.dry_run and sx == 0 and sy == 0:
            logger.warning("游戏窗口未就绪，已跳过本次点击。")
            return
        # 预留至少 1.5~3 帧悬停稳定，避免 Unity EventSystem 尚未响应 PointerEnter 就触发按下导致吞点击
        self.sleep(random.uniform(0.026, 0.048))
        with self._state_lock:
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self._mouse_left_down = True

        hold_t = random.uniform(0.046, 0.084)
        # 仅在允许抖动时做 1px 微移；jitter=False（如列表/卡片条点击）保持静止，避免触发 ScrollRect 拖动吞点击
        if jitter and not self.dry_run and sx > 0 and random.random() < 0.30:
            self.sleep(hold_t * 0.5)
            self._send_mouse(
                MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                sx + random.choice([-1, 0, 1]),
                sy + random.choice([-1, 0, 1]),
            )
            self.sleep(hold_t * 0.5)
        else:
            self.sleep(hold_t)

        with self._state_lock:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self._mouse_left_down = False
        if post_delay > 0:
            self.sleep(self.human_delay(base=post_delay, spread=0.22))

    def drag_ref(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration: float = 0.22,
        steps: int = 16,
        post_delay: float = 0.22,
        hold_before_up: float = 0.065,
    ) -> None:
        self.check_stop()
        rect = self.capture.ensure_foreground()
        if rect is None:
            return
        rx1 = x1 + random.uniform(-16.0, 16.0)
        ry1 = y1 + random.uniform(-12.0, 12.0)
        rx2 = x2 + random.uniform(-18.0, 18.0)
        ry2 = y2 + random.uniform(-12.0, 12.0)

        self.move_to_ref(rx1, ry1, jitter=False)
        sx1, sy1 = self.get_cursor_pos()
        sx2, sy2 = rect.ref_to_screen(rx2, ry2)

        self.sleep(random.uniform(0.022, 0.040))
        with self._state_lock:
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self._mouse_left_down = True
        self.sleep(random.uniform(0.022, 0.040))

        self._wind_mouse_move(sx1, sy1, sx2, sy2)

        # 在终点保持短暂停顿，令 Unity ScrollRect 速度衰减归零，避免松手惯性飞滑跳过卡片
        self.sleep(max(0.035, hold_before_up * random.uniform(0.90, 1.15)))
        with self._state_lock:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self._mouse_left_down = False
        if post_delay > 0:
            self.sleep(self.human_delay(base=post_delay, spread=0.22))

    def drag_carousel_no_fling_ref(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration: float = 0.26,
        hold_stop: float = 0.22,
        post_delay: float = 0.10,
    ) -> None:
        """拖动卡片条时逐步减速，并在松开鼠标前等待列表惯性衰减。"""
        self.check_stop()
        rect = self.capture.ensure_foreground()
        if rect is None:
            return

        rx1 = x1 + random.uniform(-6.0, 6.0)
        ry1 = y1 + random.uniform(-6.0, 6.0)
        rx2 = x2 + random.uniform(-6.0, 6.0)
        ry2 = y2 + random.uniform(-6.0, 6.0)

        self.move_to_ref(rx1, ry1, jitter=False)
        sx1, sy1 = self.get_cursor_pos()
        sx2, sy2 = rect.ref_to_screen(rx2, ry2)

        self.sleep(random.uniform(0.020, 0.035))
        with self._state_lock:
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self._mouse_left_down = True
        self.sleep(random.uniform(0.020, 0.035))

        if not self.dry_run:
            steps = random.randint(20, 26)
            step_dt = max(0.006, (duration * random.uniform(0.92, 1.08)) / steps)
            arc_amp = random.uniform(-5.0, 5.0)
            for i in range(1, steps + 1):
                self.check_stop()
                t = i / steps
                # Ease-Out Cubic：前段顺滑拉动，末段显著减速刹停
                eased = 1.0 - (1.0 - t) ** 3
                cx = int(round(sx1 + (sx2 - sx1) * eased))
                cy = int(round(sy1 + (sy2 - sy1) * eased + math.sin(t * math.pi) * arc_amp))
                self._send_mouse(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, cx, cy)
                time.sleep(step_dt)
            self._send_mouse(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, sx2, sy2)

        # 关键刹停：在终点稳住约 0.22s 彻底消除 Unity ScrollRect 惯性余速
        self.sleep(hold_stop * random.uniform(0.95, 1.10))
        with self._state_lock:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self._mouse_left_down = False
        if post_delay > 0:
            self.sleep(post_delay)

    def press_key(self, key: str, hold: float | None = None, post_delay: float = 0.12) -> None:
        self.check_stop()
        rect = self.capture.ensure_foreground()
        if not self.dry_run and rect is None:
            logger.warning("游戏窗口未就绪，已跳过按键。按键=%s", key)
            return
        k = key.lower()
        with self._state_lock:
            self._send_key(k, is_up=False)
            self._held_keys.add(k)
        h = (hold * random.uniform(0.85, 1.15)) if hold is not None else random.uniform(self.key_hold_min, self.key_hold_max)
        self.sleep(h)
        with self._state_lock:
            self._send_key(k, is_up=True)
            self._held_keys.discard(k)
        if post_delay > 0:
            self.sleep(self.human_delay(base=post_delay, spread=0.22))

    def key_down(self, key: str) -> None:
        self.check_stop()
        rect = self.capture.ensure_foreground()
        if not self.dry_run and rect is None:
            logger.warning("游戏窗口未就绪，已跳过按住按键。按键=%s", key)
            return
        k = key.lower()
        with self._state_lock:
            self._send_key(k, is_up=False)
            self._held_keys.add(k)

    def key_up(self, key: str) -> None:
        k = key.lower()
        with self._state_lock:
            self._send_key(k, is_up=True)
            self._held_keys.discard(k)

    def release_all_keys(self) -> None:
        with self._state_lock:
            for k in list(self._held_keys):
                try:
                    self._send_key(k, is_up=True)
                except Exception:
                    pass
            self._held_keys.clear()
            if self._mouse_left_down:
                try:
                    self._send_mouse(MOUSEEVENTF_LEFTUP)
                except Exception:
                    pass
                self._mouse_left_down = False
