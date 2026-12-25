"""
实机开发桥接与 1920×1080 模板/捷径探测服务（仅监听本机 127.0.0.1:17865）。

用途：
1. 在用户的管理员交互桌面会话中运行一次后，提供 HTTP 接口执行：
   - 窗口诊断、`PrintWindow` 后台截图 vs 桌面截图对比（所有输出强制经过 `mask_uid_in_place` 左下角脱敏！）；
   - 测试前台 / 后台借鼠 / 后台 PostMessage 三种模式在《蓝色星原：旅谣》中的真实响应；
   - 探测游戏内无绕弯捷径（例如 STAGE_PREP 原地改队、图鉴详情页按键/滚轮翻页、直接打开奇波小屋快捷键）；
   - 在线裁剪并生成 1920×1080 原生清晰度 RGBA 掩膜模板，热重载 `VisionMatcher`。
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from flask import Blueprint, Flask, jsonify, request
from werkzeug.serving import make_server

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.box import Box, FramePacket, Point, mask_uid_in_place
from engine.capture import WindowCapture, is_process_admin
from engine.input import InputEngine
from engine.matcher import VisionMatcher, compute_sharpness, write_image_unicode

DEV_HOST = "127.0.0.1"
DEV_PORT = 17865


class DevBridgeState:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.capture = WindowCapture()
        self.stop_event = threading.Event()
        self.input = InputEngine(self.capture, mode="foreground", stop_event=self.stop_event)
        self.matcher = VisionMatcher(root_dir / "assets" / "ui_templates", abort_checker=self.input.check_stop)
        self.lock = threading.Lock()


def create_dev_blueprint(state: DevBridgeState) -> Blueprint:
    bp = Blueprint("devtools", __name__, url_prefix="/api/dev")

    @bp.get("/ping")
    def api_ping():
        return jsonify(
            {
                "ok": True,
                "is_admin": is_process_admin(),
                "input_mode": state.input.mode,
                "templates_loaded": len(state.matcher.templates),
                "diagnose": state.capture.diagnose(),
            }
        )

    @bp.get("/frame")
    def api_frame():
        backend_pref = request.args.get("backend", "auto")
        save_to = request.args.get("save_to", "").strip()
        include_b64 = request.args.get("b64", "0") == "1"
        try:
            with state.lock:
                pkt = state.capture.grab(prefer_background=(backend_pref != "desktop"))
            masked_1080 = pkt.masked_copy_1080()
            saved_path = ""
            if save_to:
                out_p = Path(save_to)
                write_image_unicode(out_p, masked_1080)
                saved_path = str(out_p)

            # 同时快速计算所有已加载模板在整屏或常见位置上的最高分摘要（可选）
            resp: dict = {
                "ok": True,
                "backend": pkt.backend,
                "capture_ms": round(state.capture.last_capture_ms, 2),
                "native_width": pkt.native_width,
                "native_height": pkt.native_height,
                "is_16_by_9": pkt.is_16_by_9,
                "sharpness": round(compute_sharpness(masked_1080), 2),
                "saved_path": saved_path,
            }
            if include_b64:
                ok_enc, buf = cv2.imencode(".jpg", masked_1080, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok_enc:
                    resp["image_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
            return jsonify(resp)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @bp.post("/ocr")
    def api_ocr():
        body = request.get_json(silent=True) or {}
        coords = body.get("box_1080")  # [x1, y1, x2, y2] or None
        line_only = bool(body.get("line_only", False))
        try:
            state.stop_event.clear()
            state.input.clear_stop_latch()
            with state.lock:
                raw_pkt = state.capture.grab()
            safe_native = mask_uid_in_place(raw_pkt.native.copy())
            pkt = FramePacket(
                native=safe_native,
                client_left=raw_pkt.client_left,
                client_top=raw_pkt.client_top,
                backend=raw_pkt.backend,
                timestamp=raw_pkt.timestamp,
            )
            box = Box.from_1080p(*coords) if coords and len(coords) == 4 else None
            t0 = time.perf_counter()
            if line_only and box is not None:
                raw, norm, sc = state.matcher.ocr_line(pkt, box)
                cost_ms = (time.perf_counter() - t0) * 1000.0
                return jsonify({"ok": True, "cost_ms": round(cost_ms, 2), "raw": raw, "normalized": norm, "score": round(sc, 4)})
            items = state.matcher.ocr_box(pkt, box)
            cost_ms = (time.perf_counter() - t0) * 1000.0
            return jsonify(
                {
                    "ok": True,
                    "cost_ms": round(cost_ms, 2),
                    "items": [
                        {
                            "text": it.text,
                            "normalized": it.normalized_text,
                            "score": round(it.score, 4),
                            "box_1080": list(it.box.to_1080p()),
                            "center_1080": list(it.box.center.to_1080p()),
                        }
                        for it in items
                    ],
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @bp.post("/act")
    def api_act():
        """
        执行测试动作并可选在动作后抓一张脱敏 1080p 截图保存：
        {
          "mode": "foreground" | "background_borrow" | "background_post",
          "action": "click" | "key" | "drag" | "scroll" | "ensure_foreground" | "resize_1080p",
          "x": 960, "y": 540,            # 1080p 坐标
          "x2": 400, "y2": 540,          # drag 终点
          "key": "l",
          "clicks": -3,                  # scroll
          "wait_after": 0.45,
          "save_after": "C:/.../after.png"
        }
        """
        body = request.get_json(silent=True) or {}
        req_mode = body.get("mode")
        action = str(body.get("action", "")).strip()
        wait_after = float(body.get("wait_after", 0.35))
        save_after = str(body.get("save_after", "")).strip()

        try:
            with state.lock:
                prev_mode = state.input.mode
                if req_mode in ("foreground", "background_borrow", "background_post"):
                    state.input.mode = req_mode
                try:
                    state.stop_event.clear()
                    state.input.clear_stop_latch()
                    if action == "ensure_foreground":
                        geom = state.capture.ensure_foreground()
                        detail = f"{geom.width}x{geom.height}"
                    elif action == "resize_1080p":
                        geom = state.capture.resize_client_to_1080p()
                        detail = f"{geom.width}x{geom.height}"
                    elif action == "resize_window":
                        tw = int(body.get("width", 1920))
                        th = int(body.get("height", 1080))
                        geom = state.capture.resize_client_area(tw, th)
                        detail = f"{geom.width}x{geom.height}"
                    elif action == "click":
                        pt = Point.from_1080p(float(body["x"]), float(body["y"]))
                        cx, cy = state.input.click(pt, jitter=bool(body.get("jitter", False)))
                        detail = f"clicked_native=({cx},{cy}) mode={state.input.mode}"
                    elif action == "key":
                        k = str(body["key"])
                        hold = float(body.get("hold", 0.04))
                        state.input.press_key(k, hold=hold)
                        detail = f"pressed={k} mode={state.input.mode}"
                    elif action == "drag":
                        p1 = Point.from_1080p(float(body["x"]), float(body["y"]))
                        p2 = Point.from_1080p(float(body["x2"]), float(body["y2"]))
                        dur = float(body.get("duration", 0.28))
                        state.input.drag(p1, p2, duration=dur)
                        detail = f"dragged mode={state.input.mode}"
                    elif action == "scroll":
                        pt = Point.from_1080p(float(body.get("x", 960)), float(body.get("y", 540)))
                        state.input.scroll(pt, clicks=int(body.get("clicks", -3)))
                        detail = f"scrolled mode={state.input.mode}"
                    else:
                        return jsonify({"ok": False, "error": f"未知 action: {action}"}), 400
                finally:
                    if not body.get("persist_mode", False):
                        state.input.mode = prev_mode

                if wait_after > 0:
                    time.sleep(wait_after)
                pkt = state.capture.grab()
                masked = pkt.masked_copy_1080()
                saved_path = ""
                if save_after:
                    write_image_unicode(Path(save_after), masked)
                    saved_path = save_after
                return jsonify(
                    {
                        "ok": True,
                        "detail": detail,
                        "backend": pkt.backend,
                        "native_size": [pkt.native_width, pkt.native_height],
                        "saved_after": saved_path,
                    }
                )
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @bp.post("/crop_template")
    def api_crop_template():
        """
        直接从当前 1920×1080 标准画布裁剪保存新模板（支持可选的自适应高对比前景 Alpha 掩膜提取）：
        {
          "name": "stage_prep_start_btn",
          "box_1080": [x1, y1, x2, y2],
          "alpha_mode": "none" | "bright_fg" | "dark_fg" | "auto_edge"
        }
        """
        body = request.get_json(silent=True) or {}
        tpl_name = str(body.get("name", "")).strip()
        coords = body.get("box_1080")
        alpha_mode = str(body.get("alpha_mode", "none")).strip()
        if not tpl_name or not coords or len(coords) != 4:
            return jsonify({"ok": False, "error": "需要提供 name 和 4 元素 box_1080"}), 400
        # 严禁裁剪左下角 UID 区域作为模板
        box = Box.from_1080p(*coords, name=tpl_name)
        try:
            with state.lock:
                pkt = state.capture.grab()
            canvas = pkt.masked_copy_1080()
            x1, y1, x2, y2 = box.to_1080p()
            crop = canvas[y1:y2, x1:x2].copy()
            sharp = compute_sharpness(crop)
            if sharp < VisionMatcher.MIN_TEMPLATE_SHARPNESS:
                return jsonify({"ok": False, "error": f"裁剪区域缺乏边缘特征 (sharpness={sharp:.2f} < 3.2)，拒绝写入模糊模板！"}), 400

            out_img = _apply_alpha_mask(crop, alpha_mode)
            out_path = state.matcher.template_dir / f"{tpl_name}.png"
            write_image_unicode(out_path, out_img)
            count = state.matcher.reload_templates()
            self_hit = state.matcher.match(pkt, tpl_name, box.expand_1080p(20, 20), threshold=0.75)
            return jsonify(
                {
                    "ok": True,
                    "path": str(out_path),
                    "shape": list(out_img.shape),
                    "sharpness": round(sharp, 2),
                    "self_score": round(self_hit.score, 4),
                    "total_templates": count,
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    return bp


def _apply_alpha_mask(crop_bgr: np.ndarray, alpha_mode: str) -> np.ndarray:
    if alpha_mode == "none":
        return crop_bgr
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if alpha_mode == "bright_fg":
        # 提取高亮白色图标/文字笔画（适合半透明背景上的白色小图标）
        mask = ((gray >= 200) | (hsv[:, :, 1] >= 95)).astype(np.uint8) * 255
        mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    elif alpha_mode == "dark_fg":
        mask = (gray <= 95).astype(np.uint8) * 255
        mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    elif alpha_mode == "auto_edge":
        edges = np.abs(cv2.Laplacian(gray, cv2.CV_16S))
        mask = (edges >= 18).astype(np.uint8) * 255
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    else:
        return crop_bgr
    if int((mask > 0).sum()) < 40:
        return crop_bgr
    return np.dstack([crop_bgr, mask])


def elevate_if_needed(script_path: Path, extra_args: list[str]) -> bool:
    if is_process_admin():
        return False
    exe = str(Path(sys.executable))
    params = subprocess.list2cmdline([str(script_path), *extra_args, "--elevated"])
    ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, str(ROOT_DIR), 1)
    return ret > 32


def main() -> None:
    parser = argparse.ArgumentParser(description="星临图志助手实机开发桥接服务")
    parser.add_argument("--port", type=int, default=DEV_PORT)
    parser.add_argument("--no-elevate", action="store_true")
    parser.add_argument("--elevated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not args.no_elevate and not args.elevated and not is_process_admin():
        if elevate_if_needed(Path(__file__).resolve(), [f"--port={args.port}"]):
            return

    app = Flask(__name__)
    state = DevBridgeState(ROOT_DIR)
    app.register_blueprint(create_dev_blueprint(state))

    @app.get("/")
    def index():
        return jsonify({"service": "azur-dev-bridge", "ok": True, "is_admin": is_process_admin()})

    print(f"[azur bridge] listening on http://{DEV_HOST}:{args.port} (admin={is_process_admin()})", flush=True)
    with make_server(DEV_HOST, args.port, app, threaded=True) as srv:
        srv.serve_forever()


if __name__ == "__main__":
    main()
