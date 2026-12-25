"""
零 OCR 有向图页面自动导航器 (Page + BFS Shortest-Path) 与双态开关器 (Switch)。

借鉴自 AzurLaneAutoScript (module/ui/page.py, ui.py, switch.py) 与 March7thAssistant (screens.json)：
1. 每个界面抽象为一个 `Page` 节点，仅靠毫秒级模板/颜色/亮度特征识别（严禁在全局识别里跑全屏 OCR）；
2. 页面之间通过有向边 `link(target, action)` 相连，`Navigator.goto(target)` 自动用 BFS 求最短路径并逐步推进；
3. 内置全局弹窗拦截器链（如「当前编队未满」「LEVEL UP!! 点击继续」「增益提示横幅」），任何导航循环中自动消解；
4. `Switch` 封装游戏内页签与开关（如「显示名字」开关、「星协集会」页签），容忍动画过渡期的 unknown 状态。
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

from engine.box import Box, FramePacket, Point
from engine.matcher import TemplateAnchor, VisionMatcher
from engine.timer import ConfirmTimer, GameStuckError, Timer

if TYPE_CHECKING:
    from engine.runner import TaskContext

logger = logging.getLogger("azur.navigator")

PageDetector = Callable[[FramePacket, VisionMatcher], bool]
EdgeCallback = Callable[["TaskContext", FramePacket], None]
PopupDetector = Callable[[FramePacket, VisionMatcher], bool]
PopupCallback = Callable[["TaskContext", FramePacket], None]


@dataclass(frozen=True)
class PageEdge:
    target: str
    action: EdgeCallback
    interval: float = 1.35
    description: str = ""


@dataclass
class Page:
    """声明式游戏界面节点。"""

    name: str
    detector: PageDetector
    confirm_frames: int = 1
    confirm_sec: float = 0.0
    edges: dict[str, PageEdge] = field(default_factory=dict)

    def link(
        self,
        target: "Page | str",
        action: EdgeCallback,
        *,
        interval: float = 1.35,
        description: str = "",
    ) -> "Page":
        target_name = target.name if isinstance(target, Page) else str(target)
        self.edges[target_name] = PageEdge(
            target=target_name,
            action=action,
            interval=interval,
            description=description or f"{self.name} -> {target_name}",
        )
        return self

    def link_click(
        self,
        target: "Page | str",
        button: Box | Point | TemplateAnchor,
        *,
        interval: float = 1.35,
        jitter: bool = True,
    ) -> "Page":
        target_name = target.name if isinstance(target, Page) else str(target)
        label = f"nav:{self.name}->{target_name}"

        def _act(ctx: "TaskContext", frame: FramePacket) -> None:
            if isinstance(button, TemplateAnchor):
                hit = ctx.matcher.match_anchor(frame, button)
                click_target: Box | Point = button.target_box(hit)
            else:
                click_target = button
            ctx.click(click_target, name=label, frame=frame, interval=0.0, jitter=jitter)

        return self.link(target_name, _act, interval=interval, description=label)

    def link_key(
        self,
        target: "Page | str",
        key: str,
        *,
        interval: float = 1.35,
    ) -> "Page":
        target_name = target.name if isinstance(target, Page) else str(target)
        label = f"nav:{self.name}->[{key}]->{target_name}"

        def _act(ctx: "TaskContext", _frame: FramePacket) -> None:
            ctx.press_key(key, name=label, interval=0.0)

        return self.link(target_name, _act, interval=interval, description=label)


@dataclass(frozen=True)
class PopupHandler:
    """全局异步弹窗/横幅拦截规则。"""

    name: str
    detector: PopupDetector
    handler: PopupCallback
    interval: float = 1.2
    enabled_by_default: bool = True


class PageNavigator:
    """基于 Page 有向图的 BFS 最短路径自动导航器。"""

    def __init__(self) -> None:
        self.pages: dict[str, Page] = {}
        self._priority_order: list[str] = []
        self.popups: list[PopupHandler] = []
        self.loading_detector: Optional[Callable[[FramePacket], bool]] = None
        self.unknown_fallback: Optional[Callable[["TaskContext", FramePacket], None]] = None

    def register_page(self, page: Page) -> Page:
        if page.name not in self.pages:
            self._priority_order.append(page.name)
        self.pages[page.name] = page
        return page

    def register_popup(self, popup: PopupHandler) -> PopupHandler:
        self.popups.append(popup)
        return popup

    def detect_page(self, frame: FramePacket, matcher: VisionMatcher) -> Optional[Page]:
        for name in self._priority_order:
            page = self.pages[name]
            if page.detector(frame, matcher):
                return page
        return None

    def detect_page_name(self, frame: FramePacket, matcher: VisionMatcher) -> str:
        page = self.detect_page(frame, matcher)
        return page.name if page is not None else "UNKNOWN"

    def shortest_path(self, source: str, target: str) -> Optional[list[tuple[str, PageEdge]]]:
        """BFS 求从 source 到 target 的最短跳转边序列。"""
        if source == target:
            return []
        if source not in self.pages or target not in self.pages:
            return None
        visited: set[str] = {source}
        queue: deque[tuple[str, list[tuple[str, PageEdge]]]] = deque([(source, [])])
        while queue:
            curr, path = queue.popleft()
            page = self.pages.get(curr)
            if page is None:
                continue
            for nxt, edge in page.edges.items():
                if nxt in visited:
                    continue
                next_path = [*path, (curr, edge)]
                if nxt == target:
                    return next_path
                visited.add(nxt)
                queue.append((nxt, next_path))
        return None

    def handle_popups(
        self,
        ctx: "TaskContext",
        frame: FramePacket,
        *,
        allow_popups: Optional[set[str]] = None,
    ) -> Optional[str]:
        for popup in self.popups:
            if allow_popups is not None:
                if popup.name not in allow_popups:
                    continue
            elif not popup.enabled_by_default:
                continue
            if popup.detector(frame, ctx.matcher):
                tag = f"popup:{popup.name}"
                if ctx.breaker.can_act(tag, popup.interval):
                    logger.info("全局拦截器命中弹窗「%s」，自动处理。", popup.name)
                    ctx.breaker.record("popup", tag, interval=popup.interval)
                    popup.handler(ctx, frame)
                    return popup.name
        return None

    def goto(
        self,
        target: Page | str,
        ctx: "TaskContext",
        *,
        timeout_sec: float = 20.0,
        min_frames: int = 12,
        allow_popups: Optional[set[str]] = None,
        poll_sec: float = 0.12,
    ) -> FramePacket:
        """自动从任意已知界面（或未知弹窗态）沿最短路径导航到目标 Page。"""
        target_name = target.name if isinstance(target, Page) else str(target)
        if target_name not in self.pages:
            raise KeyError(f"未注册的目标页面: {target_name}")
        target_page = self.pages[target_name]

        timeout = Timer(timeout_sec, count=min_frames).start()
        confirm = ConfirmTimer(
            limit=target_page.confirm_sec,
            count=max(1, target_page.confirm_frames),
        )
        unknown_timer = Timer(2.8, count=5).start()
        last_seen: str = "UNKNOWN"

        while True:
            ctx.check_stop()
            frame = ctx.grab()

            # 1. 优先运行全局弹窗拦截器
            if self.handle_popups(ctx, frame, allow_popups=allow_popups):
                unknown_timer.reset()
                confirm.reset()
                ctx.sleep(poll_sec)
                continue

            # 2. 判定当前所在 Page（若处于过场黑屏/加载界面，自动重置未知计时器，绝不乱按 Esc！）
            cur_page = self.detect_page(frame, ctx.matcher)
            cur_name = cur_page.name if cur_page is not None else "UNKNOWN"
            if cur_name != "UNKNOWN":
                last_seen = cur_name
                unknown_timer.reset()
            elif self.loading_detector is not None and self.loading_detector(frame):
                unknown_timer.reset()
                confirm.reset()
                ctx.sleep(poll_sec)
                continue

            # 3. 检查是否到达并稳定停留在目标页
            if confirm.observe(cur_name == target_name):
                return frame

            if timeout.reached():
                raise GameStuckError(
                    f"导航至界面「{target_name}」超时（耗时 {timeout.current_time():.1f}s，采样 {timeout.current_count()} 帧，最后识别界面={last_seen}）。"
                )

            # 4. 已知起点：按 BFS 最短路径迈出下一步
            if cur_page is not None and cur_name != target_name:
                path = self.shortest_path(cur_name, target_name)
                if path:
                    _, edge = path[0]
                    edge_key = f"edge:{cur_name}->{edge.target}"
                    if ctx.breaker.can_act(edge_key, edge.interval):
                        logger.info("页面导航: %s -> %s (目标=%s)", cur_name, edge.target, target_name)
                        ctx.breaker.record("nav", edge_key, interval=edge.interval, detail=edge.description)
                        edge.action(ctx, frame)
                elif self.unknown_fallback is not None and ctx.breaker.can_act("nav:no_path_fallback", 1.8):
                    ctx.breaker.record("nav", "nav:no_path_fallback", interval=1.8, detail=f"from={cur_name}")
                    self.unknown_fallback(ctx, frame)
            elif cur_page is None and unknown_timer.reached() and self.unknown_fallback is not None:
                if ctx.breaker.can_act("nav:unknown_fallback", 1.8):
                    logger.info("界面持续处于过渡/未知态，执行安全回退动作以恢复已知界面...")
                    ctx.breaker.record("nav", "nav:unknown_fallback", interval=1.8)
                    self.unknown_fallback(ctx, frame)
                unknown_timer.reset()

            ctx.sleep(poll_sec)


@dataclass(frozen=True)
class _SwitchState:
    name: str
    checker: Callable[[FramePacket, VisionMatcher], bool]
    click_target: Optional[Box | Point | TemplateAnchor]


class Switch:
    """
    游戏内双态/多态开关与页签控制器（借鉴 Alas Switch）：
    支持原地切换开关（`is_selector=False`，如「显示名字」滑块）与多页签选择器（`is_selector=True`，如「地区委托 / 星协集会」）。
    """

    def __init__(self, name: str, *, is_selector: bool = False) -> None:
        self.name = name
        self.is_selector = is_selector
        self._states: list[_SwitchState] = []

    def add_state(
        self,
        state: str,
        checker: Callable[[FramePacket, VisionMatcher], bool],
        click_target: Optional[Box | Point | TemplateAnchor] = None,
    ) -> "Switch":
        if state == "unknown":
            raise ValueError("Switch 状态名不能为 'unknown'")
        self._states.append(_SwitchState(name=state, checker=checker, click_target=click_target))
        return self

    def get(self, frame: FramePacket, matcher: VisionMatcher) -> str:
        for st in self._states:
            if st.checker(frame, matcher):
                return st.name
        return "unknown"

    def set(
        self,
        target_state: str,
        ctx: "TaskContext",
        *,
        timeout_sec: float = 6.0,
        click_interval: float = 1.2,
    ) -> bool:
        state_map = {s.name: s for s in self._states}
        if target_state not in state_map:
            raise KeyError(f"Switch {self.name} 未定义状态: {target_state}")

        timeout = Timer(timeout_sec, count=6).start()
        click_timer = Timer(click_interval, count=2)
        unknown_timer = Timer(3.5, count=5).start()

        while True:
            ctx.check_stop()
            frame = ctx.grab()
            cur = self.get(frame, ctx.matcher)
            if cur == target_state:
                return True

            if timeout.reached():
                raise GameStuckError(f"切换控件「{self.name}」至状态「{target_state}」超时（当前状态={cur}）。")

            if cur != "unknown":
                unknown_timer.reset()
                if click_timer.reached():
                    # selector 点目标页签本身；toggle 点当前状态的滑块位置
                    chosen = state_map[target_state] if self.is_selector else state_map[cur]
                    btn = chosen.click_target or state_map[target_state].click_target
                    if btn is not None:
                        if isinstance(btn, TemplateAnchor):
                            hit = ctx.matcher.match_anchor(frame, btn)
                            target_box: Box | Point = btn.target_box(hit)
                        else:
                            target_box = btn
                        ctx.click(target_box, name=f"switch:{self.name}->{target_state}", frame=frame, interval=0.0)
                        click_timer.reset()
            elif unknown_timer.reached():
                logger.warning("Switch %s 持续处于 unknown 状态，等待动画稳定...", self.name)
                unknown_timer.reset()

            ctx.sleep(0.12)
