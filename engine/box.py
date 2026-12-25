"""
0.0~1.0 归一化相对坐标几何模型与双分辨率帧容器（1920×1080 标准基准 + 原生分辨率 OCR）。

设计原则（参考 BetterGI / ok-script / Alas）：
1. 所有 UI 坐标与模板统一以 1920×1080 (16:9) 为基准定义，内部存储为 0.0~1.0 归一化比例；
2. 模板匹配与像素小人匹配在惰性缓存的 1920×1080 画布上执行，兼顾速度与尺度一致性；
3. OCR 直接在游戏原生客户区分辨率（如 2560×1440 / 3840×2160）局部裁剪上执行，保留最高字形清晰度；
4. 任何外发预览或故障现场截图统一经过 UID_MASK_BOX 自动脱敏遮罩。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

REF_W = 1920
REF_H = 1080
LEGACY_1440_W = 2560
LEGACY_1440_H = 1440


@dataclass(frozen=True)
class Point:
    """归一化 0.0~1.0 相对坐标点。"""

    x: float
    y: float
    name: str = ""

    @classmethod
    def from_1080p(cls, x: float, y: float, name: str = "") -> Point:
        return cls(x / REF_W, y / REF_H, name=name)

    @classmethod
    def from_1440p(cls, x: float, y: float, name: str = "") -> Point:
        return cls(x / LEGACY_1440_W, y / LEGACY_1440_H, name=name)

    def to_1080p(self) -> tuple[int, int]:
        return int(round(self.x * REF_W)), int(round(self.y * REF_H))

    def to_pixels(self, width: int, height: int) -> tuple[int, int]:
        px = max(0, min(width - 1, int(round(self.x * width))))
        py = max(0, min(height - 1, int(round(self.y * height))))
        return px, py


@dataclass(frozen=True)
class Box:
    """归一化 0.0~1.0 相对坐标矩形 (x1, y1, x2, y2)。"""

    x1: float
    y1: float
    x2: float
    y2: float
    name: str = ""

    @classmethod
    def from_1080p(cls, x1: float, y1: float, x2: float, y2: float, name: str = "") -> Box:
        return cls(
            max(0.0, min(1.0, x1 / REF_W)),
            max(0.0, min(1.0, y1 / REF_H)),
            max(0.0, min(1.0, x2 / REF_W)),
            max(0.0, min(1.0, y2 / REF_H)),
            name=name,
        )

    @classmethod
    def from_1440p(cls, x1: float, y1: float, x2: float, y2: float, name: str = "") -> Box:
        return cls(
            max(0.0, min(1.0, x1 / LEGACY_1440_W)),
            max(0.0, min(1.0, y1 / LEGACY_1440_H)),
            max(0.0, min(1.0, x2 / LEGACY_1440_W)),
            max(0.0, min(1.0, y2 / LEGACY_1440_H)),
            name=name,
        )

    @classmethod
    def around_1080p(cls, cx: float, cy: float, half_w: float, half_h: float, name: str = "") -> Box:
        return cls.from_1080p(cx - half_w, cy - half_h, cx + half_w, cy + half_h, name=name)

    @property
    def center(self) -> Point:
        return Point((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5, name=self.name)

    def expand_1080p(self, dx: float, dy: Optional[float] = None) -> Box:
        """按 1080p 像素外扩弹性搜索边界（类似 Alas button offset）。"""
        ey = dx if dy is None else dy
        return Box(
            max(0.0, self.x1 - dx / REF_W),
            max(0.0, self.y1 - ey / REF_H),
            min(1.0, self.x2 + dx / REF_W),
            min(1.0, self.y2 + ey / REF_H),
            name=self.name,
        )

    def to_1080p(self) -> tuple[int, int, int, int]:
        return self.to_pixels(REF_W, REF_H)

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = max(0, min(width, int(round(self.x1 * width))))
        py1 = max(0, min(height, int(round(self.y1 * height))))
        px2 = max(px1 + 1, min(width, int(round(self.x2 * width))))
        py2 = max(py1 + 1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2

    def center_pixels(self, width: int, height: int) -> tuple[int, int]:
        return self.center.to_pixels(width, height)

    def sample_click_pixels(self, width: int, height: int, *, jitter: bool = True) -> tuple[int, int]:
        """在按钮安全内缩区内生成点击坐标，兼顾自然度与零越界风险。"""
        px1, py1, px2, py2 = self.to_pixels(width, height)
        cx = (px1 + px2) * 0.5
        cy = (py1 + py2) * 0.5
        if not jitter:
            return int(round(cx)), int(round(cy))
        half_w = max(0.0, (px2 - px1) * 0.24)
        half_h = max(0.0, (py2 - py1) * 0.24)
        rx = cx + random.gauss(0.0, max(0.5, half_w * 0.45))
        ry = cy + random.gauss(0.0, max(0.5, half_h * 0.45))
        sx = int(round(max(cx - half_w, min(cx + half_w, rx))))
        sy = int(round(max(cy - half_h, min(cy + half_h, ry))))
        return max(0, min(width - 1, sx)), max(0, min(height - 1, sy))


# 左下角 UID 紧凑隐私遮罩区域（1920×1080 下精准覆盖 `UID:xxxxxxxxxxx` 文本条，不遮挡其余界面控件）
UID_MASK_BOX = Box.from_1080p(124, 1048, 308, 1078, name="uid_privacy_mask")


def mask_uid_in_place(image: np.ndarray) -> np.ndarray:
    """原地遮盖图像左下角 UID 区域，返回原数组引用。"""
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image
    h, w = image.shape[:2]
    x1, y1, x2, y2 = UID_MASK_BOX.to_pixels(w, h)
    image[y1:y2, x1:x2] = 0
    return image


@dataclass
class FramePacket:
    """
    单次抓屏产生的双尺度图像数据包：
    - `native`: 游戏窗口原始客户区分辨率 BGR 帧（供高清晰度局部 OCR 使用）
    - `canvas_1080`: 惰性生成并缓存的 1920×1080 BGR 标准帧（供模板匹配与颜色锚点使用）
    - `luma_1080`: 惰性生成并缓存的 1920×1080 亮度通道 Y（供抗背景染色匹配使用）
    """

    native: np.ndarray
    client_left: int = 0
    client_top: int = 0
    backend: str = "print_window"
    timestamp: float = field(default_factory=time.perf_counter)
    _canvas_1080: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _luma_1080: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    @property
    def native_width(self) -> int:
        return int(self.native.shape[1])

    @property
    def native_height(self) -> int:
        return int(self.native.shape[0])

    @property
    def aspect_ratio(self) -> float:
        return self.native_width / max(1, self.native_height)

    @property
    def is_16_by_9(self) -> bool:
        return abs(self.aspect_ratio - (16.0 / 9.0)) <= 0.025

    @property
    def canvas_1080(self) -> np.ndarray:
        if self._canvas_1080 is None:
            if self.native_width == REF_W and self.native_height == REF_H:
                self._canvas_1080 = self.native
            else:
                interp = cv2.INTER_AREA if self.native_width > REF_W else cv2.INTER_LINEAR
                self._canvas_1080 = cv2.resize(self.native, (REF_W, REF_H), interpolation=interp)
        return self._canvas_1080

    @property
    def luma_1080(self) -> np.ndarray:
        if self._luma_1080 is None:
            self._luma_1080 = cv2.cvtColor(self.canvas_1080, cv2.COLOR_BGR2GRAY)
        return self._luma_1080

    def crop_native(self, box: Box) -> tuple[np.ndarray, int, int]:
        """按原生分辨率裁剪区域，返回 (crop, offset_x, offset_y)。"""
        x1, y1, x2, y2 = box.to_pixels(self.native_width, self.native_height)
        return self.native[y1:y2, x1:x2], x1, y1

    def crop_1080(self, box: Box) -> tuple[np.ndarray, int, int]:
        """按 1920×1080 标准画布裁剪区域，返回 (crop, offset_x, offset_y)。"""
        x1, y1, x2, y2 = box.to_1080p()
        return self.canvas_1080[y1:y2, x1:x2], x1, y1

    def crop_luma_1080(self, box: Box) -> tuple[np.ndarray, int, int]:
        """按 1920×1080 亮度画布裁剪区域，返回 (crop_gray, offset_x, offset_y)。"""
        x1, y1, x2, y2 = box.to_1080p()
        return self.luma_1080[y1:y2, x1:x2], x1, y1

    def to_screen_coords(self, point_or_box: Point | Box, *, jitter: bool = True) -> tuple[int, int]:
        """将归一化 Point 或 Box 转换为物理屏幕绝对坐标。"""
        if isinstance(point_or_box, Box):
            cx, cy = point_or_box.sample_click_pixels(self.native_width, self.native_height, jitter=jitter)
        else:
            cx, cy = point_or_box.to_pixels(self.native_width, self.native_height)
        return self.client_left + cx, self.client_top + cy

    def masked_copy_1080(self) -> np.ndarray:
        """生成已遮盖左下角 UID 的 1920×1080 脱敏副本。"""
        out = self.canvas_1080.copy()
        return mask_uid_in_place(out)
