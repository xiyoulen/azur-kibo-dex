"""星临图志助手核心引擎单元测试（归一化坐标、双门限计时器、点击熔断、模板匹配、BFS 页面导航、节点状态机）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.box import REF_H, REF_W, Box, FramePacket, Point, UID_MASK_BOX
from engine.matcher import TemplateAnchor, VisionMatcher, write_image_unicode
from engine.navigator import Page, PageNavigator, PopupHandler, Switch
from engine.runner import NodeOutcome, NodeTask, TaskContext, operation_node
from engine.timer import ClickCircuitBreaker, ConfirmTimer, GameStuckError, GameTooManyClickError, Timer


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


def test_box_normalization_across_resolutions() -> None:
    # 2560x1440 的 (1920, 1080) 精确对应 1920x1080 的 (1440, 810) 与 1280x720 的 (960, 540)
    b = Box.from_1440p(1280, 720, 2560, 1440, name="quad")
    assert b.to_1080p() == (960, 540, 1920, 1080)
    assert b.to_pixels(1280, 720) == (640, 360, 1280, 720)
    assert b.to_pixels(3840, 2160) == (1920, 1080, 3840, 2160)

    # 双尺度帧容器：2K 原生帧保持原生 OCR 裁剪尺寸，同时 canvas_1080 自动缩放到 1920x1080
    raw_2k = np.full((1440, 2560, 3), 180, dtype=np.uint8)
    pkt = FramePacket(native=raw_2k, client_left=10, client_top=20)
    assert pkt.is_16_by_9
    assert pkt.canvas_1080.shape == (REF_H, REF_W, 3)

    roi = Box.from_1080p(100, 100, 300, 200)
    native_crop, _, _ = pkt.crop_native(roi)
    c1080_crop, _, _ = pkt.crop_1080(roi)
    # 2K 原生裁剪宽高应为 1080p 的 4/3 倍，保留更高 OCR 清晰度
    assert c1080_crop.shape[:2] == (100, 200)
    assert native_crop.shape[:2] == (134, 267)

    # UID 脱敏副本必须将左下角完全置黑且不污染原图
    masked = pkt.masked_copy_1080()
    ux1, uy1, ux2, uy2 = UID_MASK_BOX.to_1080p()
    assert int(masked[uy1:uy2, ux1:ux2].max()) == 0
    assert int(pkt.native[-10, 10, 0]) == 180


def test_dual_threshold_timer_and_confirm_timer() -> None:
    clk = FakeClock()
    t = Timer(limit=5.0, count=4, clock=clk)
    assert t.reached()  # 未 start 时立即可执行首轮动作
    t.start()

    # 模拟电脑严重卡顿 6 秒但只采样了 1 帧 -> 绝不能误判超时！
    clk.advance(6.0)
    assert not t.reached()  # count=1 < 4
    assert not t.reached()  # count=2 < 4
    assert not t.reached()  # count=3 < 4
    assert t.reached()      # count=4 >= 4 且 time=6.0 >= 5.0

    # ConfirmTimer：单帧抖动必须归零，连续满帧且满时才确认
    ct = ConfirmTimer(limit=0.25, count=3, clock=clk)
    assert not ct.observe(True)
    clk.advance(0.15)
    assert not ct.observe(True)
    assert not ct.observe(False)  # 中途一帧丢失，重置
    assert not ct.observe(True)
    clk.advance(0.15)
    assert not ct.observe(True)
    clk.advance(0.15)
    assert ct.observe(True)


def test_click_circuit_breaker_anti_loop() -> None:
    clk = FakeClock()
    cb = ClickCircuitBreaker(max_same_target=4, window_sec=20.0, clock=clk)
    for _ in range(3):
        assert cb.can_act("btn_start", 1.0)
        cb.record("click", "btn_start", interval=1.0)
        assert not cb.can_act("btn_start", 1.0)
        clk.advance(1.1)

    with pytest.raises(GameTooManyClickError):
        cb.record("click", "btn_start", interval=1.0)

    # 单次顺序切换（如 max_same_target=10 时 pair_limit=14：切 2 号位试按 8 次 -> 切 3 号位试按 6 次，仅 1 次 A->B 切换）不应被误判为 A<->B 乒乓死循环
    cb2 = ClickCircuitBreaker(max_same_target=10, window_sec=30.0, clock=clk)
    for _ in range(8):
        cb2.record("key", "switch_char_2", interval=0.1)
        clk.advance(0.2)
    for _ in range(6):
        cb2.record("key", "switch_char_3", interval=0.1)
        clk.advance(0.2)

    # 真正的 A<->B 反复横跳（交替 >= 3 次且满 pair_limit=14 步）仍必须立即触发乒乓熔断
    cb3 = ClickCircuitBreaker(max_same_target=10, window_sec=30.0, clock=clk)
    with pytest.raises(GameTooManyClickError):
        for i in range(14):
            cb3.record("click", "page_a" if i % 2 == 0 else "page_b", interval=0.1)
            clk.advance(0.2)


def test_matcher_rejects_blurry_template_and_matches_rgba_mask(tmp_path: Path) -> None:
    # 1. 空白模糊模板（复现 v1.0.10 事故样本）必须被直接拦截，返回 0 分
    blank = np.full((40, 80, 3), 120, dtype=np.uint8)
    write_image_unicode(tmp_path / "blurry_bad.png", blank)

    # 2. 带 Alpha 透明背景的十字白色图标模板
    icon_bgr = np.zeros((32, 32, 3), dtype=np.uint8)
    icon_alpha = np.zeros((32, 32), dtype=np.uint8)
    cv2.line(icon_bgr, (6, 16), (26, 16), (250, 250, 250), 3)
    cv2.line(icon_bgr, (16, 6), (16, 26), (250, 250, 250), 3)
    cv2.line(icon_alpha, (6, 16), (26, 16), 255, 5)
    cv2.line(icon_alpha, (16, 6), (16, 26), 255, 5)
    write_image_unicode(tmp_path / "plus_icon.png", np.dstack([icon_bgr, icon_alpha]))

    matcher = VisionMatcher(tmp_path)

    # 即使游戏背景变成完全不同的亮紫色渐变，RGBA 掩膜依然能高分精准命中
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas[:, :] = (210, 40, 190)  # 高饱和紫色树背景
    mask_bool = icon_alpha > 128
    canvas[200 : 232, 400 : 432][mask_bool] = icon_bgr[mask_bool]

    pkt = FramePacket(native=canvas)
    bad_hit = matcher.match(pkt, "blurry_bad")
    assert not bad_hit.matched and bad_hit.score == 0.0

    anchor = TemplateAnchor("plus_icon", Box.from_1080p(360, 160, 480, 280), threshold=0.85, mode="rgba_mask")
    good_hit = matcher.match_anchor(pkt, anchor)
    assert good_hit.matched
    assert good_hit.score > 0.95
    assert abs(good_hit.point_1080[0] - 416) <= 2
    assert abs(good_hit.point_1080[1] - 216) <= 2


class DummyCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.idx = 0
        self._hwnd = 12345

    def grab(self, *, prefer_background: bool = True) -> FramePacket:
        im = self.frames[min(self.idx, len(self.frames) - 1)]
        self.idx += 1
        return FramePacket(native=im, backend="mock")


class DummyInput:
    def __init__(self) -> None:
        self.mode = "foreground"
        self.actions: list[str] = []

    def check_stop(self) -> None:
        pass

    def sleep(self, seconds: float) -> None:
        pass

    def release_all(self) -> None:
        pass

    def click(self, target: Box | Point, **_: object) -> tuple[int, int]:
        self.actions.append(f"click:{getattr(target, 'name', '')}")
        return (100, 100)

    def press_key(self, key: str, **_: object) -> None:
        self.actions.append(f"key:{key}")


def test_page_navigator_bfs_and_popup_interception(tmp_path: Path) -> None:
    # 用左上角像素颜色区分状态: popup(255) / page_a(50) / page_b(100) / page_c(150)
    def make_frame(val: int) -> np.ndarray:
        return np.full((1080, 1920, 3), val, dtype=np.uint8)

    nav = PageNavigator()
    p_a = nav.register_page(Page("A", lambda f, _: int(f.canvas_1080[10, 10, 0]) == 50))
    p_b = nav.register_page(Page("B", lambda f, _: int(f.canvas_1080[10, 10, 0]) == 100))
    p_c = nav.register_page(Page("C", lambda f, _: int(f.canvas_1080[10, 10, 0]) == 150, confirm_frames=2))

    p_a.link_key("B", "esc", interval=0.0)
    p_b.link_click("C", Box.from_1080p(500, 500, 600, 600, name="to_c"), interval=0.0)

    nav.register_popup(
        PopupHandler(
            "level_up",
            lambda f, _: int(f.canvas_1080[10, 10, 0]) == 255,
            lambda ctx, f: ctx.click(Point.from_1080p(960, 950, name="dismiss_level_up"), frame=f),
            interval=0.0,
        )
    )

    assert [e.target for _, e in (nav.shortest_path("A", "C") or [])] == ["B", "C"]

    cap = DummyCapture([make_frame(255), make_frame(50), make_frame(100), make_frame(150), make_frame(150)])
    inp = DummyInput()
    ctx = TaskContext(
        capture=cap,  # type: ignore[arg-type]
        input=inp,  # type: ignore[arg-type]
        matcher=VisionMatcher(tmp_path),
        navigator=nav,
        error_log_dir=tmp_path / "errors",
    )

    final_pkt = ctx.goto("C", timeout_sec=5.0)
    assert int(final_pkt.canvas_1080[10, 10, 0]) == 150
    assert inp.actions == ["click:dismiss_level_up", "key:esc", "click:to_c"]

    # Switch 组件状态切换测试
    cap2 = DummyCapture([make_frame(50), make_frame(100)])
    ctx.capture = cap2  # type: ignore[assignment]
    sw = Switch("show_names").add_state(
        "off",
        lambda f, _: int(f.canvas_1080[10, 10, 0]) == 50,
        Point.from_1080p(400, 900, name="toggle_names"),
    ).add_state(
        "on",
        lambda f, _: int(f.canvas_1080[10, 10, 0]) == 100,
        Point.from_1080p(400, 900, name="toggle_names"),
    )
    assert sw.set("on", ctx)


def test_operation_node_runner_and_blackbox_dump(tmp_path: Path) -> None:
    class DemoTask(NodeTask):
        task_name = "demo"

        def __init__(self, ctx: TaskContext, should_fail: bool = False) -> None:
            self.counter = 0
            self.should_fail = should_fail
            super().__init__(ctx)

        @operation_node("step_1", is_start=True)
        def step_1(self) -> NodeOutcome:
            self.counter += 1
            if self.counter < 2:
                return NodeOutcome.wait(0.0)
            return NodeOutcome.next("step_2")

        @operation_node("step_2", max_retries=1)
        def step_2(self) -> NodeOutcome:
            if self.should_fail:
                return NodeOutcome.fail("模拟异常触发黑匣子")
            return NodeOutcome.done("success", data={"steps": self.counter})

    frame = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    err_dir = tmp_path / "errors"
    ctx = TaskContext(
        capture=DummyCapture([frame]),  # type: ignore[arg-type]
        input=DummyInput(),  # type: ignore[arg-type]
        matcher=VisionMatcher(tmp_path),
        navigator=PageNavigator(),
        error_log_dir=err_dir,
    )
    ctx.grab()

    res = DemoTask(ctx, should_fail=False).execute()
    assert res == {"steps": 2}

    with pytest.raises(GameStuckError):
        DemoTask(ctx, should_fail=True).execute()

    dumps = list(err_dir.glob("error_*/blackbox.json"))
    assert len(dumps) == 1
    masked_png = dumps[0].parent / "scene_1080p_masked.png"
    assert masked_png.is_file()


def test_mouse_side_buttons_hotkey_dispatch_and_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    from engine.capture import ClientGeometry, WindowCapture
    from engine.input import (
        InputEngine,
        MOUSEEVENTF_XDOWN,
        MOUSEEVENTF_XUP,
        XBUTTON1,
        XBUTTON2,
        normalize_hotkey_name,
    )

    assert normalize_hotkey_name("Mouse4") == "mouse4"
    assert normalize_hotkey_name("m4") == "mouse4"
    assert normalize_hotkey_name("侧键1") == "mouse4"
    assert normalize_hotkey_name("XButton2") == "mouse5"
    assert normalize_hotkey_name("侧键2") == "mouse5"

    class StubCap(WindowCapture):
        def get_geometry(self, hwnd: int):  # type: ignore[override]
            return ClientGeometry(hwnd=777, title="AzurPromilia", left=0, top=0, width=1920, height=1080, is_foreground=True)

        def ensure_foreground(self, *, settle_sec: float = 0.0) -> ClientGeometry:
            return ClientGeometry(hwnd=777, title="AzurPromilia", left=0, top=0, width=1920, height=1080, is_foreground=True)

    inp = InputEngine(StubCap(), dry_run=False)
    sent_mouse: list[tuple[int, int]] = []
    monkeypatch.setattr(inp, "_send_mouse_flags", lambda flags, sx=None, sy=None, data=0: sent_mouse.append((flags, data)))
    monkeypatch.setattr("ctypes.windll.user32.GetForegroundWindow", lambda: 777)

    inp.press_key("Mouse4", hold=0.02)
    assert sent_mouse == [(MOUSEEVENTF_XDOWN, XBUTTON1), (MOUSEEVENTF_XUP, XBUTTON1)]

    sent_mouse.clear()
    inp.key_down("侧键2")
    inp.release_all()
    assert sent_mouse == [(MOUSEEVENTF_XDOWN, XBUTTON2), (MOUSEEVENTF_XUP, XBUTTON2)]

