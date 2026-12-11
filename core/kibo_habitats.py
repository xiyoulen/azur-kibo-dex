"""为图鉴卡片绘制公开地图上的奇波出没点。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.image_files import read_image

@lru_cache(maxsize=1)
def load_habitats(path: Path) -> dict:
    if not path.is_file():
        return {"regions": {}, "pets": {}}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=3)
def load_basemap(path: Path) -> np.ndarray | None:
    return read_image(path, cv2.IMREAD_COLOR)


def _crop_range(coordinates: np.ndarray, limit: int) -> tuple[int, int]:
    minimum, maximum = coordinates.min(), coordinates.max()
    size = min(limit, max(680, int(maximum - minimum) + 232))
    start = min(limit - size, max(0, int((maximum + minimum - size) / 2)))
    return start, start + size


def draw_habitat(basemap: np.ndarray, coordinates: list[list[float | bool]], *, preview: bool) -> np.ndarray:
    height, width = basemap.shape[:2]
    points = np.rint(np.array([point[:2] for point in coordinates]) * (width - 1, height - 1)).astype(int)
    left, right = _crop_range(points[:, 0], width)
    top, bottom = _crop_range(points[:, 1], height)
    cropped = basemap[top:bottom, left:right]
    points -= (left, top)

    if preview:
        scale = 320 / max(cropped.shape[:2])
        image = cv2.resize(cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        points = np.rint(points * scale).astype(int)
    else:
        image = cropped.copy()
    radius = 4 if preview else 10
    for (x, y), (_, _, is_random) in zip(points, coordinates):
        center = (int(x), int(y))
        cv2.circle(image, center, radius + 2, (31, 25, 19), -1, cv2.LINE_AA)
        thickness = (1 if preview else 3) if is_random else -1
        cv2.circle(image, center, radius, (89, 216, 255), thickness, cv2.LINE_AA)
    return image
