"""OpenCV 编解码与 Windows 文件路径分开处理。"""
from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path, flags: int) -> np.ndarray | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags) if data else None


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"无法编码图片：{path.name}")
    path.write_bytes(encoded.tobytes())
