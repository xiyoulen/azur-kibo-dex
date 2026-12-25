"""
「时间 + 采样帧数」双门限计时器、连续多帧确认计时器与点击死循环熔断器。

借鉴自 AzurLaneAutoScript (module/base/timer.py & module/base/base.py)：
- 电脑偶发掉帧/卡顿时，单靠物理时间会误触发超时（例如卡顿 6 秒只采了 1 帧就判失败）；
- 单靠单帧识别容易被转场闪白/粒子光效欺骗（需 ConfirmTimer 至少连续 N 帧且满 T 秒才确认）；
- 同一按钮在短窗口内连续点击超限自动触发 GameTooManyClickError，避免卡界面无限连点。
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional


class EmergencyStopError(KeyboardInterrupt):
    """用户按下全局停止热键（默认 F10）或点击界面停止按钮主动中断。"""


class GameWindowError(RuntimeError):
    """游戏窗口未运行、已最小化或尺寸异常。"""


class GameStuckError(RuntimeError):
    """界面长时间无状态迁移或等待目标超时。"""


class GameTooManyClickError(GameStuckError):
    """同一控件在短时间内被重复点击超过安全阈值，触发熔断保护。"""


class Timer:
    """
    时间 (limit 秒) + 访问/帧采样次数 (count 次) 双门限计时器。
    未调用 start() 前 reached() 返回 True，便于 `if interval.reached(): click(); interval.reset()` 首轮立即执行。
    """

    def __init__(self, limit: float, count: int = 0, *, clock: Callable[[], float] = time.perf_counter) -> None:
        self.limit = float(limit)
        self.count = max(0, int(count))
        self._clock = clock
        self._start: float = 0.0
        self._access: int = 0

    @classmethod
    def from_seconds(cls, limit: float, frame_cost: float = 0.25) -> Timer:
        count = max(2, int(limit / max(0.05, frame_cost)))
        return cls(limit=limit, count=count)

    def start(self) -> Timer:
        if self._start <= 0.0:
            self._start = self._clock()
            self._access = 0
        return self

    def started(self) -> bool:
        return self._start > 0.0

    def current_time(self) -> float:
        return max(0.0, self._clock() - self._start) if self.started() else 0.0

    def current_count(self) -> int:
        return self._access

    def tick(self) -> Timer:
        """每采样一帧或轮询一次推进计数。"""
        if self.started():
            self._access += 1
        return self

    def reached(self, *, tick: bool = True) -> bool:
        if not self.started():
            return True
        if tick:
            self._access += 1
        return self.current_time() >= self.limit and self._access >= self.count

    def reset(self) -> Timer:
        self._start = self._clock()
        self._access = 0
        return self

    def clear(self) -> Timer:
        self._start = 0.0
        self._access = 0
        return self

    def reached_and_reset(self) -> bool:
        if self.reached():
            self.reset()
            return True
        return False


class ConfirmTimer:
    """
    稳定态确认计时器：只有当目标条件连续命中满 `limit` 秒 且 至少连续命中 `count` 帧时才返回 True；
    中途任意一帧不满足立即调用 `reset()` 清零，彻底杜绝单帧光效误触发（如战斗中误判结算页）。
    """

    def __init__(self, limit: float = 0.25, count: int = 2, *, clock: Callable[[], float] = time.perf_counter) -> None:
        self.timer = Timer(limit=limit, count=max(1, count - 1), clock=clock)

    def observe(self, matched: bool) -> bool:
        if not matched:
            self.timer.clear()
            return False
        if not self.timer.started():
            self.timer.start()
            return self.timer.limit <= 0.0 and self.timer.count <= 0
        return self.timer.reached(tick=True)

    def reset(self) -> None:
        self.timer.clear()


@dataclass(frozen=True)
class ActionRecord:
    timestamp: float
    action: str
    target: str
    detail: str = ""


class ClickCircuitBreaker:
    """
    动作历史黑匣子与防死循环点击熔断器：
    - 保留最近 `history_size` 条动作供故障转储（blackbox dump）输出；
    - 为每个具名控件提供独立冷却计时器 `can_click(target, interval)`；
    - 当同一 `target` 在 `window_sec` 内连续被点击达 `max_same_target` 次，或总连续点击同一两项交替达上限时触发熔断。
    """

    def __init__(
        self,
        max_same_target: int = 10,
        window_sec: float = 40.0,
        history_size: int = 50,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.max_same_target = max(3, int(max_same_target))
        self.window_sec = float(window_sec)
        self._clock = clock
        self.history: deque[ActionRecord] = deque(maxlen=history_size)
        self._cooldowns: dict[str, float] = {}

    def clear(self) -> None:
        self.history.clear()
        self._cooldowns.clear()

    def clear_cooldown(self, target: Optional[str] = None) -> None:
        if target is None:
            self._cooldowns.clear()
        else:
            self._cooldowns.pop(target, None)

    def can_act(self, target: str, interval: float = 1.2) -> bool:
        now = self._clock()
        ready_at = self._cooldowns.get(target, 0.0)
        return now >= ready_at

    def record(self, action: str, target: str, *, interval: float = 1.2, detail: str = "") -> None:
        now = self._clock()
        self._cooldowns[target] = now + max(0.0, float(interval))
        self.history.append(ActionRecord(timestamp=now, action=action, target=target, detail=detail))

        if action not in ("click", "key"):
            return

        cutoff = now - self.window_sec
        recent = [r for r in self.history if r.timestamp >= cutoff and r.action in ("click", "key")]
        if len(recent) < self.max_same_target:
            return

        tail = recent[-self.max_same_target :]
        if all(r.target == target for r in tail):
            raise GameTooManyClickError(
                f"控件「{target}」在 {self.window_sec:.0f} 秒内连续触发 {self.max_same_target} 次仍无界面推进，已自动熔断保护。"
            )

        # 检测 A <-> B 两点乒乓死循环（必须真正发生 >=3 次 A->B->A->B 往返切换，避免单次 A...->B... 顺序切换误判）
        pair_limit = self.max_same_target + 4
        if len(recent) >= pair_limit:
            pair_tail = recent[-pair_limit:]
            distinct = {r.target for r in pair_tail}
            transitions = sum(1 for a, b in zip(pair_tail, pair_tail[1:]) if a.target != b.target)
            if len(distinct) == 2 and transitions >= 3:
                names = " ↔ ".join(sorted(distinct))
                raise GameTooManyClickError(
                    f"检测到控件「{names}」连续往返触发 {pair_limit} 次疑似死循环，已自动熔断保护。"
                )

    def format_recent(self, limit: int = 15) -> list[str]:
        if not self.history:
            return []
        t0 = self.history[-1].timestamp
        items = list(self.history)[-limit:]
        return [
            f"[{r.timestamp - t0:+6.2f}s] {r.action.upper():5s} {r.target}" + (f" ({r.detail})" if r.detail else "")
            for r in items
        ]
