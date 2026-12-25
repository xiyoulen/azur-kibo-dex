"""星临图志助手通用视觉自动化内核（1920×1080 归一化坐标基准）。"""
from engine.box import REF_H, REF_W, Box, FramePacket, Point, UID_MASK_BOX
from engine.timer import (
    ClickCircuitBreaker,
    ConfirmTimer,
    EmergencyStopError,
    GameStuckError,
    GameTooManyClickError,
    GameWindowError,
    Timer,
)

__all__ = [
    "REF_W",
    "REF_H",
    "Box",
    "Point",
    "FramePacket",
    "UID_MASK_BOX",
    "Timer",
    "ConfirmTimer",
    "ClickCircuitBreaker",
    "EmergencyStopError",
    "GameStuckError",
    "GameTooManyClickError",
    "GameWindowError",
]
