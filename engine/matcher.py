"""
1920×1080 标准掩膜/亮度模板匹配引擎 + 原生高分屏按需局部 RapidOCR 引擎。

核心防呆设计（吸取 v1.0.10 结算页空白模板误触发与紫色树背景染色教训）：
1. 模板加载时自动计算 Laplacian 边缘锐度，任何模糊/纯色无特征模板（Laplacian < 3.2）直接拒绝命中；
2. 支持三种匹配通道：
   - `rgba_mask`: 利用 PNG Alpha 透明通道作掩膜，彻底忽略半透明按钮背后的雪地/树林/技能特效；
   - `luma`: 仅在 Y 亮度通道匹配，抵御环境光色温/染色漂移；
   - `bgr`: 标准三通道归一化相关匹配；
3. OCR 严格禁止在全局导航循环中运行，且仅对 `FramePacket.crop_native(box)` 原生清晰度小区域按需调用。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from engine.box import REF_H, REF_W, Box, FramePacket, Point

# 高频字形相近 OCR 归一化表（保留并扩充自实测样本）
OCR_CHAR_NORMALIZE = str.maketrans(
    {
        "啤": "哞",
        "哗": "哞",
        "眸": "哞",
        "²": "哞",
        "利": "莉",
        "圆": "圜",
        "寰": "圜",
        "０": "0",
        "１": "1",
        "２": "2",
        "３": "3",
        "４": "4",
        "５": "5",
        "６": "6",
        "７": "7",
        "８": "8",
        "９": "9",
        "／": "/",
    }
)


def read_image_unicode(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def write_image_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, enc = cv2.imencode(ext, image)
    if not ok:
        return False
    enc.tofile(str(path))
    return True


def compute_sharpness(image: np.ndarray) -> float:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return 0.0
    bgr = image[:, :, :3] if image.ndim == 3 else image
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return float(np.abs(cv2.Laplacian(gray, cv2.CV_16S)).mean())


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    score: float
    point_1080: tuple[int, int]
    box: Box

    @property
    def point(self) -> Point:
        return Point.from_1080p(self.point_1080[0], self.point_1080[1], name=self.box.name)


@dataclass(frozen=True)
class TemplateAnchor:
    """声明式 1080p UI 锚点/按钮定义（对标 Alas Button 与 M7A screens.json）。"""

    template_name: str
    search_box: Box
    threshold: float = 0.78
    mode: str = "bgr"  # "bgr" | "luma" | "rgba_mask"
    click_box: Optional[Box] = None
    name: str = ""

    @property
    def label(self) -> str:
        return self.name or self.template_name

    def target_box(self, hit: Optional[MatchResult] = None) -> Box:
        if self.click_box is not None:
            return self.click_box
        if hit is not None and hit.matched:
            return hit.box
        return self.search_box


@dataclass
class CachedTemplate:
    name: str
    bgr: np.ndarray
    gray: np.ndarray
    mask: Optional[np.ndarray]
    sharpness: float

    @property
    def height(self) -> int:
        return int(self.bgr.shape[0])

    @property
    def width(self) -> int:
        return int(self.bgr.shape[1])


@dataclass(frozen=True)
class OcrDetection:
    text: str
    normalized_text: str
    score: float
    box: Box


class VisionMatcher:
    """管理所有 1080p UI 模板缓存与按需原生分辨率 RapidOCR。"""

    MIN_TEMPLATE_SHARPNESS = 3.2

    def __init__(
        self,
        template_dir: Path,
        *,
        ocr_threads: int = 2,
        abort_checker: Optional[Callable[[], None]] = None,
    ) -> None:
        self.template_dir = template_dir
        self.abort_checker = abort_checker
        self._ocr_threads = ocr_threads
        self._ocr_lock = threading.Lock()
        self._ocr: Optional[RapidOCR] = None
        self.templates: dict[str, CachedTemplate] = {}
        self.reload_templates()

    def reload_templates(self) -> int:
        self.templates.clear()
        if not self.template_dir.is_dir():
            return 0
        for p in sorted(self.template_dir.glob("*.png")):
            raw = read_image_unicode(p, cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                continue
            if raw.ndim == 2:
                bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
                gray = raw
                mask = None
            elif raw.shape[2] == 4:
                bgr = raw[:, :, :3]
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                alpha = raw[:, :, 3]
                # 仅当存在有效透明背景像素且前景像素充足时启用掩膜
                if int((alpha <= 128).sum()) > 10 and int((alpha > 128).sum()) >= 36:
                    mask = ((alpha > 128).astype(np.uint8)) * 255
                else:
                    mask = None
            else:
                bgr = raw[:, :, :3]
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                mask = None
            sharp = compute_sharpness(bgr)
            self.templates[p.stem] = CachedTemplate(
                name=p.stem,
                bgr=bgr,
                gray=gray,
                mask=mask,
                sharpness=sharp,
            )
        return len(self.templates)

    def _ensure_ocr(self) -> RapidOCR:
        if self._ocr is None:
            self._ocr = RapidOCR(
                intra_op_num_threads=self._ocr_threads,
                inter_op_num_threads=1,
            )
        return self._ocr

    def match(
        self,
        frame: FramePacket,
        template_name: str,
        search_box: Optional[Box] = None,
        *,
        threshold: float = 0.78,
        mode: str = "bgr",
    ) -> MatchResult:
        tpl = self.templates.get(template_name)
        empty_box = search_box or Box(0.0, 0.0, 1.0, 1.0, name=template_name)
        if tpl is None or tpl.sharpness < self.MIN_TEMPLATE_SHARPNESS:
            return MatchResult(False, 0.0, (0, 0), empty_box)

        use_luma = mode == "luma"
        if search_box is not None:
            sub, ox, oy = frame.crop_luma_1080(search_box) if use_luma else frame.crop_1080(search_box)
        else:
            sub = frame.luma_1080 if use_luma else frame.canvas_1080
            ox, oy = 0, 0

        if sub.shape[0] < tpl.height or sub.shape[1] < tpl.width:
            return MatchResult(False, 0.0, (0, 0), empty_box)

        target_tpl = tpl.gray if use_luma else tpl.bgr
        use_mask = tpl.mask if (mode == "rgba_mask" or tpl.mask is not None) else None
        if use_mask is not None:
            res = cv2.matchTemplate(sub, target_tpl, cv2.TM_CCOEFF_NORMED, mask=use_mask)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            res = cv2.matchTemplate(sub, target_tpl, cv2.TM_CCOEFF_NORMED)

        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val)
        hx1 = ox + int(max_loc[0])
        hy1 = oy + int(max_loc[1])
        hx2 = hx1 + tpl.width
        hy2 = hy1 + tpl.height
        cx = (hx1 + hx2) // 2
        cy = (hy1 + hy2) // 2
        hit_box = Box.from_1080p(hx1, hy1, hx2, hy2, name=template_name)
        return MatchResult(score >= threshold, score, (cx, cy), hit_box)

    def match_anchor(self, frame: FramePacket, anchor: TemplateAnchor) -> MatchResult:
        return self.match(
            frame,
            anchor.template_name,
            anchor.search_box,
            threshold=anchor.threshold,
            mode=anchor.mode,
        )

    def ocr_line(self, frame: FramePacket, box: Box) -> tuple[str, str, float]:
        """
        在游戏原生分辨率上识别单行文本（跳过 DBNet 检测，耗时 ~6-12ms）。
        返回 (raw_text, normalized_text, confidence)。
        """
        sub, _, _ = frame.crop_native(box)
        if sub.size == 0:
            return "", "", 0.0
        if self.abort_checker is not None:
            self.abort_checker()
        ocr = self._ensure_ocr()
        with self._ocr_lock:
            res, _ = ocr(sub, use_det=False, use_cls=False)
        if res and res[0]:
            raw = str(res[0][0]).strip()
            norm = raw.translate(OCR_CHAR_NORMALIZE).strip()
            return raw, norm, float(res[0][1])
        return "", "", 0.0

    def ocr_box(self, frame: FramePacket, box: Optional[Box] = None) -> list[OcrDetection]:
        """
        在游戏原生分辨率局部区域内做完整文本框检测 + 识别，并将检测框转换回归一化 Box（方便直接点击）。
        """
        if box is not None:
            sub, ox, oy = frame.crop_native(box)
        else:
            sub, ox, oy = frame.native, 0, 0
        if sub.size == 0:
            return []
        if self.abort_checker is not None:
            self.abort_checker()
        ocr = self._ensure_ocr()
        with self._ocr_lock:
            res, _ = ocr(sub, use_cls=False)
        if self.abort_checker is not None:
            self.abort_checker()

        nw, nh = float(frame.native_width), float(frame.native_height)
        detections: list[OcrDetection] = []
        for pts, txt, sc in res or []:
            xs = [pt[0] + ox for pt in pts]
            ys = [pt[1] + oy for pt in pts]
            det_box = Box(
                max(0.0, min(xs) / nw),
                max(0.0, min(ys) / nh),
                min(1.0, max(xs) / nw),
                min(1.0, max(ys) / nh),
                name=str(txt).strip(),
            )
            raw = str(txt).strip()
            detections.append(
                OcrDetection(
                    text=raw,
                    normalized_text=raw.translate(OCR_CHAR_NORMALIZE).strip(),
                    score=float(sc),
                    box=det_box,
                )
            )
        return detections
