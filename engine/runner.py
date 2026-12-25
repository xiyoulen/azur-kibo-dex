"""
`@operation_node` 模块化节点状态机执行器、原子操作上下文 (TaskContext) 与脱敏故障黑匣子转储。

借鉴自 ZenlessZoneZero-OneDragon (@operation_node) 与 Alas (appear_then_click + error dump)：
1. 业务逻辑拆解为细粒度、无深层嵌套的节点方法，每个节点只返回 `NodeOutcome`（跳转下一节点 / 等待 / 重试 / 完成）；
2. `TaskContext` 统一承载 `appear_then_click`、双门限等待、状态推送与点击熔断计数；
3. 任何未捕获的卡死/识别异常自动触发 `dump_blackbox()`：保存左下角 UID 已涂黑的 1080p 现场 PNG + 最近 25 步操作记录 JSON。
"""
from __future__ import annotations

import functools
import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from engine.box import Box, FramePacket, Point
from engine.capture import WindowCapture
from engine.input import InputEngine
from engine.matcher import MatchResult, TemplateAnchor, VisionMatcher, write_image_unicode
from engine.navigator import Page, PageNavigator
from engine.timer import ClickCircuitBreaker, EmergencyStopError, GameStuckError, Timer

logger = logging.getLogger("azur.runner")


@dataclass(frozen=True)
class NodeOutcome:
    status: str  # "next" | "wait" | "retry" | "done" | "fail"
    next_node: str = ""
    sleep_sec: float = 0.0
    reason: str = ""
    data: Any = None

    @classmethod
    def next(cls, next_node: str, *, sleep_sec: float = 0.0, data: Any = None) -> "NodeOutcome":
        return cls(status="next", next_node=next_node, sleep_sec=sleep_sec, data=data)

    @classmethod
    def wait(cls, sleep_sec: float = 0.12, reason: str = "") -> "NodeOutcome":
        return cls(status="wait", sleep_sec=sleep_sec, reason=reason)

    @classmethod
    def retry(cls, reason: str = "", sleep_sec: float = 0.25) -> "NodeOutcome":
        return cls(status="retry", reason=reason, sleep_sec=sleep_sec)

    @classmethod
    def done(cls, summary: str = "", data: Any = None) -> "NodeOutcome":
        return cls(status="done", reason=summary, data=data)

    @classmethod
    def fail(cls, reason: str) -> "NodeOutcome":
        return cls(status="fail", reason=reason)


@dataclass(frozen=True)
class NodeSpec:
    name: str
    func_name: str
    timeout_sec: float = 25.0
    min_frames: int = 10
    max_retries: int = 2
    is_start: bool = False


def operation_node(
    name: str,
    *,
    timeout_sec: float = 25.0,
    min_frames: int = 10,
    max_retries: int = 2,
    is_start: bool = False,
) -> Callable:
    """将类方法声明为一个带双门限超时与自动重试的独立状态机节点。"""

    def _decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> NodeOutcome:
            return fn(*args, **kwargs)

        setattr(
            _wrapped,
            "__node_spec__",
            NodeSpec(
                name=name,
                func_name=fn.__name__,
                timeout_sec=timeout_sec,
                min_frames=min_frames,
                max_retries=max_retries,
                is_start=is_start,
            ),
        )
        return _wrapped

    return _decorator


@dataclass
class TaskContext:
    """所有页面导航与业务节点共享的统一执行上下文。"""

    capture: WindowCapture
    input: InputEngine
    matcher: VisionMatcher
    navigator: PageNavigator
    config: dict = field(default_factory=dict)
    error_log_dir: Optional[Path] = None
    status_callback: Optional[Callable[[dict], None]] = None
    breaker: ClickCircuitBreaker = field(default_factory=ClickCircuitBreaker)
    last_frame: Optional[FramePacket] = None

    def check_stop(self) -> None:
        self.input.check_stop()

    def sleep(self, seconds: float) -> None:
        self.input.sleep(seconds)

    def grab(self) -> FramePacket:
        self.check_stop()
        prefer_bg = self.config.get("capture_prefer_background", True)
        pkt = self.capture.grab(prefer_background=bool(prefer_bg))
        self.last_frame = pkt
        return pkt

    def emit_status(self, phase: str, detail: str = "", **extra: Any) -> None:
        if self.status_callback is not None:
            payload = {"phase": phase, "detail": detail, **extra}
            self.status_callback(payload)

    def click(
        self,
        target: Box | Point,
        *,
        name: str = "",
        frame: Optional[FramePacket] = None,
        interval: float = 0.0,
        jitter: bool = True,
        post_delay: float = 0.0,
    ) -> bool:
        action_name = name or getattr(target, "name", "") or "unnamed_click"
        if interval > 0.0 and not self.breaker.can_act(action_name, interval):
            return False
        cx, cy = self.input.click(target, frame=frame or self.last_frame, jitter=jitter, post_delay=post_delay)
        self.breaker.record("click", action_name, interval=interval, detail=f"{cx},{cy}")
        return True

    def press_key(
        self,
        key: str,
        *,
        name: str = "",
        interval: float = 0.0,
        hold: Optional[float] = None,
        post_delay: float = 0.0,
    ) -> bool:
        action_name = name or f"key:{key.upper()}"
        if interval > 0.0 and not self.breaker.can_act(action_name, interval):
            return False
        self.input.press_key(key, hold=hold, post_delay=post_delay)
        self.breaker.record("key", action_name, interval=interval)
        return True

    def appear(self, anchor: TemplateAnchor, frame: Optional[FramePacket] = None) -> MatchResult:
        pkt = frame if frame is not None else self.grab()
        return self.matcher.match_anchor(pkt, anchor)

    def appear_then_click(
        self,
        anchor: TemplateAnchor,
        *,
        frame: Optional[FramePacket] = None,
        interval: float = 1.25,
        jitter: bool = True,
        post_delay: float = 0.0,
    ) -> bool:
        """Alas 经典原子原语：仅当锚点出现 且 冷却时间已到时点击一次，天然防连点与漏点。"""
        pkt = frame if frame is not None else self.grab()
        hit = self.matcher.match_anchor(pkt, anchor)
        if not hit.matched:
            return False
        if not self.breaker.can_act(anchor.label, interval):
            return False
        box = anchor.target_box(hit)
        return self.click(box, name=anchor.label, frame=pkt, interval=interval, jitter=jitter, post_delay=post_delay)

    def goto(self, page: Page | str, *, timeout_sec: float = 20.0, allow_popups: Optional[set[str]] = None) -> FramePacket:
        return self.navigator.goto(page, self, timeout_sec=timeout_sec, allow_popups=allow_popups)

    def dump_blackbox(self, exc: BaseException, *, node_name: str = "") -> Optional[Path]:
        """在任务出错时自动导出 UID 已脱敏的现场截图与最近动作黑匣子，供一键排查。"""
        if isinstance(exc, EmergencyStopError) or self.error_log_dir is None:
            return None
        try:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            bundle_dir = self.error_log_dir / f"error_{stamp}"
            bundle_dir.mkdir(parents=True, exist_ok=True)

            frame = self.last_frame
            if frame is None:
                try:
                    frame = self.capture.grab()
                except Exception:
                    frame = None

            detected_page = "UNKNOWN"
            screenshot_file = ""
            resolution = "unknown"
            backend = "none"
            if frame is not None:
                detected_page = self.navigator.detect_page_name(frame, self.matcher)
                masked = frame.masked_copy_1080()
                img_path = bundle_dir / "scene_1080p_masked.png"
                if write_image_unicode(img_path, masked):
                    screenshot_file = img_path.name
                resolution = f"{frame.native_width}x{frame.native_height}"
                backend = frame.backend

            report = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "node": node_name,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "detected_page": detected_page,
                "native_resolution": resolution,
                "capture_backend": backend,
                "input_mode": self.input.mode,
                "screenshot": screenshot_file,
                "recent_actions": self.breaker.format_recent(25),
                "traceback": traceback.format_exc(),
            }
            report_path = bundle_dir / "blackbox.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.error("已保存脱敏故障现场黑匣子: %s", report_path)
            return bundle_dir
        except Exception:
            logger.debug("保存故障黑匣子失败。", exc_info=True)
            return None


class NodeTask:
    """继承此类并用 `@operation_node` 装饰方法即可声明一个模块化任务。"""

    task_name: str = "unnamed_task"

    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx
        self._nodes: dict[str, tuple[NodeSpec, Callable[[], NodeOutcome]]] = {}
        self._start_node: Optional[str] = None
        self._collect_nodes()

    def _collect_nodes(self) -> None:
        first_found: Optional[str] = None
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            spec: Optional[NodeSpec] = getattr(attr, "__node_spec__", None)
            if spec is None:
                continue
            self._nodes[spec.name] = (spec, attr)
            if first_found is None:
                first_found = spec.name
            if spec.is_start:
                self._start_node = spec.name
        if self._start_node is None:
            self._start_node = first_found

    def on_retry_recover(self, node_name: str, attempt: int, reason: str) -> None:
        """子类可覆写：节点重试前的自愈清理钩子。"""
        self.ctx.input.release_all()
        self.ctx.breaker.clear_cooldown()

    def execute(self, start_node: Optional[str] = None) -> Any:
        cur_name = start_node or self._start_node
        if not cur_name or cur_name not in self._nodes:
            raise RuntimeError(f"任务 {self.task_name} 未找到有效起始节点。")

        spec, fn = self._nodes[cur_name]
        node_timer = Timer(spec.timeout_sec, count=spec.min_frames).start()
        retries = 0

        try:
            while True:
                self.ctx.check_stop()
                outcome = fn()

                if outcome.status == "done":
                    logger.info("任务「%s」完成。摘要=%s", self.task_name, outcome.reason or "OK")
                    return outcome.data

                if outcome.status == "next":
                    if outcome.next_node not in self._nodes:
                        raise KeyError(f"任务 {self.task_name} 尝试跳转到未定义节点: {outcome.next_node}")
                    if outcome.sleep_sec > 0:
                        self.ctx.sleep(outcome.sleep_sec)
                    cur_name = outcome.next_node
                    spec, fn = self._nodes[cur_name]
                    node_timer = Timer(spec.timeout_sec, count=spec.min_frames).start()
                    retries = 0
                    continue

                if outcome.status == "fail":
                    raise GameStuckError(f"节点「{cur_name}」失败: {outcome.reason}")

                if outcome.status == "retry" or node_timer.reached():
                    reason = outcome.reason or f"节点「{cur_name}」执行超时 ({spec.timeout_sec:.0f}s)"
                    if retries >= spec.max_retries:
                        raise GameStuckError(f"{reason}（已重试 {retries} 次）")
                    retries += 1
                    logger.warning("节点「%s」触发重试 (%d/%d): %s", cur_name, retries, spec.max_retries, reason)
                    self.on_retry_recover(cur_name, retries, reason)
                    node_timer.reset()
                    if outcome.sleep_sec > 0:
                        self.ctx.sleep(outcome.sleep_sec)
                    continue

                # outcome.status == "wait"
                node_timer.tick()
                if outcome.sleep_sec > 0:
                    self.ctx.sleep(outcome.sleep_sec)
        except BaseException as exc:
            self.ctx.input.release_all()
            self.ctx.dump_blackbox(exc, node_name=cur_name or "")
            raise
