"""
星临图志助手本地调试服务与原生桌面启动主入口。
"""
from __future__ import annotations

import argparse
import base64
import ctypes
from io import BytesIO
import logging
from logging.handlers import RotatingFileHandler
import os
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import cv2
from flask import Flask, abort, jsonify, render_template, request, send_file
from werkzeug.serving import make_server

_SRC_ROOT = Path(__file__).resolve().parent.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from app.paths import APP_DIR, IS_FROZEN, RESOURCE_DIR, USER_DIR, prepare_user_data

prepare_user_data(USER_DIR, APP_DIR)
_EARLY_LOG_DIR = USER_DIR / "logs"
_EARLY_LOG_DIR.mkdir(parents=True, exist_ok=True)
if sys.stdout is None:
    sys.stdout = open(_EARLY_LOG_DIR / "stdout.log", "a", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(_EARLY_LOG_DIR / "stderr.log", "a", encoding="utf-8")

from app.desktop_shell import focus_existing_app_window
from app.runtime import AssistantRuntime
from app.updater import APP_VERSION
from devtools.bridge_server import DevBridgeState, create_dev_blueprint
from engine.capture import is_process_admin
from game.catalog import draw_habitat_map, load_basemap, load_habitats
from game.pages import is_kibo_skill_q_ready
from game.store import ProgressStore

HOST = "127.0.0.1"
PORT = 17865
APP_URL = f"http://{HOST}:{PORT}"


def is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex((HOST, port)) == 0


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        fh = RotatingFileHandler(log_dir / "runtime.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        fh.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%H:%M:%S"))
        root.addHandler(fh)


def create_app(runtime: AssistantRuntime) -> Flask:
    res_dir = runtime.root_dir
    app = Flask(
        __name__,
        template_folder=str(res_dir / "app" / "templates"),
        static_folder=str(res_dir / "app" / "static"),
    )

    bridge_state = DevBridgeState.__new__(DevBridgeState)
    bridge_state.root_dir = res_dir
    bridge_state.capture = runtime.capture
    bridge_state.stop_event = runtime.stop_event
    bridge_state.input = runtime.input
    bridge_state.matcher = runtime.matcher
    bridge_state.lock = threading.Lock()
    dev_bp = create_dev_blueprint(bridge_state)

    @dev_bp.post("/reload")
    def api_dev_reload():
        try:
            res = runtime.hot_reload()
            return jsonify(res)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @dev_bp.get("/detect_page")
    def api_dev_detect_page():
        try:
            pkt = runtime.capture.grab()
            page = runtime.navigator.detect_page_name(pkt, runtime.matcher)
            q_ready, q_ratio = is_kibo_skill_q_ready(pkt)
            return jsonify(
                {
                    "ok": True,
                    "page": page,
                    "backend": pkt.backend,
                    "capture_ms": round(runtime.capture.last_capture_ms, 2),
                    "native_size": [pkt.native_width, pkt.native_height],
                    "q_ready": q_ready,
                    "q_ratio": round(q_ratio, 4),
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @dev_bp.post("/run_task")
    def api_dev_run_task():
        body = request.get_json(silent=True) or {}
        kind = str(body.get("kind", "ensure_1080p"))
        ok, msg = runtime.start_task(
            kind,
            max_batches=body.get("max_batches", 0),
            start_box=body.get("start_box"),
            end_box=body.get("end_box"),
            full=body.get("full", False),
        )
        return jsonify({"ok": ok, "msg": msg})

    @dev_bp.post("/stop_task")
    def api_dev_stop_task():
        runtime.stop_task()
        return jsonify({"ok": True})

    app.register_blueprint(dev_bp)

    habitat_json = res_dir / "data" / "kibo_habitats.json"
    habitat_maps_dir = res_dir / "assets" / "habitat_maps"

    @app.get("/")
    def page_index():
        return render_template("index.html")

    runtime.last_client_poll = 0.0  # type: ignore[attr-defined]

    @app.get("/api/status")
    def api_status():
        runtime.last_client_poll = time.perf_counter()  # type: ignore[attr-defined]
        target = int(runtime.config.get("target_skill_casts", 50))
        auto_higher = bool(runtime.config.get("auto_use_displayed_tier_if_higher", False))
        habitats = load_habitats(habitat_json).get("pets", {})

        kibos = []
        owned_cnt = done_cnt = pending_cnt = missing_cnt = 0
        for km in runtime.catalog.all_kibos:
            rec = runtime.store.records.get(km.no, {})
            owned = bool(rec.get("owned", False))
            completed = owned and ProgressStore.is_record_completed(rec, target, auto_higher_tier=auto_higher)
            missing = bool(rec.get("missing_in_box", False)) and not completed
            curr = int(rec.get("current_casts", 0))
            disp_tgt = int(rec.get("displayed_target", target))
            pages = rec.get("box_pages") or []
            if owned:
                owned_cnt += 1
                if completed:
                    done_cnt += 1
                elif missing:
                    missing_cnt += 1
                else:
                    pending_cnt += 1
            kibos.append(
                {
                    "no": km.no,
                    "id": km.id,
                    "name": km.name,
                    "element": km.element,
                    "race": km.race,
                    "role": km.role,
                    "owned": owned,
                    "completed": completed,
                    "missing_in_box": missing,
                    "current_casts": curr,
                    "displayed_target": disp_tgt,
                    "box_pages": pages,
                    "rewards": rec.get("reward_progress") or {},
                    "has_habitat": km.no in habitats or km.id in habitats,
                }
            )

        return jsonify(
            {
                "ok": True,
                "version": APP_VERSION,
                "is_admin": is_process_admin(),
                "running": runtime.running,
                "task_type": runtime.task_type,
                "live": runtime.live_state,
                "config": runtime.config,
                "stats": {
                    "total": len(kibos),
                    "owned": owned_cnt,
                    "completed": done_cnt,
                    "pending": pending_cnt,
                    "missing": missing_cnt,
                    "last_dex_scan": runtime.store.last_scan_at,
                    "last_box_scan": runtime.store.last_warehouse_scan_at,
                },
                "logs": list(runtime.log_buffer.lines)[-80:],
                "kibos": kibos,
            }
        )

    @app.post("/api/config")
    def api_save_config():
        body = request.get_json(silent=True) or {}
        cfg = runtime.update_config(body)
        return jsonify({"ok": True, "config": cfg})

    @app.post("/api/task/start")
    def api_start_task():
        body = request.get_json(silent=True) or {}
        kind = str(body.get("kind", "farm_skills"))
        ok, msg = runtime.start_task(
            kind,
            max_batches=body.get("max_batches", 0),
            start_box=body.get("start_box"),
            end_box=body.get("end_box"),
            full=body.get("full", False),
        )
        return jsonify({"ok": ok, "msg": msg})

    @app.post("/api/task/stop")
    def api_stop_task():
        runtime.stop_task()
        return jsonify({"ok": True, "msg": "已发送停止信号"})

    @app.post("/api/store/reset_missing")
    def api_reset_missing():
        target = int(runtime.config.get("target_skill_casts", 50))
        auto_higher = bool(runtime.config.get("auto_use_displayed_tier_if_higher", False))
        cnt = runtime.store.reset_missing_flags(target, auto_higher_tier=auto_higher)
        return jsonify({"ok": True, "cleared": cnt, "msg": f"已清除 {cnt} 只未刷满奇波的小屋暂缺标记。"})

    @app.post("/api/catalog/sync")
    def api_sync_catalog():
        try:
            res = runtime.sync_online_catalog()
            return jsonify({"ok": True, **res})
        except Exception as exc:
            return jsonify({"ok": False, "msg": str(exc)}), 400

    @app.post("/api/game/detect_path")
    def api_detect_game_path():
        from tasks.launch_game import detect_game_exe_path

        found = detect_game_exe_path()
        if found is None:
            return jsonify({"ok": False, "msg": "未能自动定位游戏客户端路径，请手动填写 AzurPromilia.exe 路径。"}), 404
        runtime.update_config({"game_exe_path": str(found)})
        return jsonify({"ok": True, "game_exe_path": str(found)})

    @app.post("/api/store/toggle_kibo")
    def api_toggle_kibo():
        body = request.get_json(silent=True) or {}
        no = str(body.get("no", "")).upper()
        meta = runtime.catalog.by_no.get(no)
        if meta is None:
            return jsonify({"ok": False, "msg": "未知奇波编号"}), 404
        state_val = str(body.get("state", "pending"))
        tgt = int(runtime.config.get("target_skill_casts", 50))
        if state_val == "unowned":
            runtime.store.upsert_record(no, meta.name, owned=False, flush=True)
        elif state_val == "completed":
            runtime.store.upsert_record(
                no,
                meta.name,
                owned=True,
                is_completed=True,
                current_casts=tgt,
                displayed_target=tgt,
                missing_in_box=False,
                flush=True,
            )
        elif state_val == "missing":
            cur = int((runtime.store.records.get(no) or {}).get("current_casts", 0))
            runtime.store.upsert_record(
                no,
                meta.name,
                owned=True,
                is_completed=False,
                current_casts=cur,
                displayed_target=tgt,
                missing_in_box=True,
                flush=True,
            )
        else:
            runtime.store.upsert_record(
                no,
                meta.name,
                owned=True,
                is_completed=False,
                current_casts=0,
                displayed_target=tgt,
                missing_in_box=False,
                flush=True,
            )
        return jsonify({"ok": True})

    @app.get("/api/preview")
    def api_preview():
        try:
            pkt = runtime.capture.grab()
            page = runtime.navigator.detect_page_name(pkt, runtime.matcher)
            q_ready, q_ratio = is_kibo_skill_q_ready(pkt)
            masked = pkt.masked_copy_1080()
            small = cv2.resize(masked, (960, 540), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 84])
            b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
            return jsonify(
                {
                    "ok": True,
                    "page": page,
                    "backend": pkt.backend,
                    "capture_ms": round(runtime.capture.last_capture_ms, 2),
                    "resolution": f"{pkt.native_width}×{pkt.native_height}",
                    "is_16_by_9": pkt.is_16_by_9,
                    "q_ready": q_ready,
                    "q_ratio": round(q_ratio, 3),
                    "image": f"data:image/jpeg;base64,{b64}",
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "msg": str(exc)})

    @app.post("/api/window/resize")
    def api_resize_window():
        body = request.get_json(silent=True) or {}
        w = int(body.get("width") or runtime.config.get("game_window_width", 1920))
        h = int(body.get("height") or runtime.config.get("game_window_height", 1080))
        runtime.update_config({"game_window_width": w, "game_window_height": h})
        try:
            geom = runtime.capture.resize_client_area(w, h)
            ratio_note = "标准 16:9" if geom.is_16_by_9 else f"比例 {geom.aspect_ratio:.3f}"
            return jsonify(
                {
                    "ok": True,
                    "width": geom.width,
                    "height": geom.height,
                    "msg": f"已将游戏客户区调整为 {geom.width}×{geom.height}（{ratio_note}）。",
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "msg": str(exc)})

    @app.post("/api/window/resize_1080p")
    def api_resize_1080p():
        try:
            geom = runtime.capture.resize_client_to_1080p()
            return jsonify({"ok": True, "msg": f"已将游戏客户区精确调整为 {geom.width}×{geom.height}。"})
        except Exception as exc:
            return jsonify({"ok": False, "msg": str(exc)})

    @app.post("/api/app/quit")
    def api_app_quit():
        runtime.stop_task()
        threading.Timer(0.25, lambda: os._exit(0)).start()
        return jsonify({"ok": True})

    @app.get("/api/sprite/<kibo_id>")
    def api_sprite(kibo_id: str):
        for candidate in (
            res_dir / "assets" / "pixel_sprites" / f"{kibo_id}.png",
            runtime.user_dir / "wiki_thumbs" / f"{kibo_id}.png",
            res_dir / "assets" / "wiki_thumbs" / f"{kibo_id}.png",
        ):
            if candidate.is_file():
                return send_file(candidate, mimetype="image/png", max_age=86400)
        abort(404)

    @app.get("/api/habitat/<no>")
    def api_habitat(no: str):
        data = load_habitats(habitat_json)
        meta = runtime.catalog.by_no.get(no.upper())
        if meta is None:
            return jsonify({"ok": False, "items": []})
        pets = data.get("pets", {})
        regions = data.get("regions", {})
        entries = pets.get(meta.no) or pets.get(meta.id) or {}
        items = []
        if isinstance(entries, dict):
            for idx, (reg_id, pts) in enumerate(entries.items()):
                reg_info = regions.get(str(reg_id), {})
                items.append(
                    {
                        "index": idx,
                        "region_name": reg_info.get("name", reg_id),
                        "count": len(pts) if isinstance(pts, list) else 0,
                        "url": f"/api/habitat_image/{meta.no}/{idx}",
                    }
                )
        return jsonify({"ok": True, "items": items})

    @app.get("/api/habitat_image/<no>/<int:idx>")
    def api_habitat_image(no: str, idx: int):
        data = load_habitats(habitat_json)
        meta = runtime.catalog.by_no.get(no.upper())
        if meta is None:
            abort(404)
        pet_regions = data.get("pets", {}).get(meta.id) or data.get("pets", {}).get(meta.no) or {}
        if not isinstance(pet_regions, dict):
            abort(404)
        reg_items = list(pet_regions.items())
        if idx < 0 or idx >= len(reg_items):
            abort(404)
        reg_id, pts = reg_items[idx]
        reg_meta = data.get("regions", {}).get(str(reg_id), {})
        candidates = [
            habitat_maps_dir / f"{reg_id}.webp",
            habitat_maps_dir / f"{reg_id}.png",
        ]
        if reg_meta.get("file"):
            candidates.insert(0, habitat_maps_dir / str(reg_meta["file"]))
        map_path = next((p for p in candidates if p.is_file()), None)
        if map_path is None:
            abort(404)
        basemap = load_basemap(map_path)
        if basemap is None:
            abort(404)
        rendered = draw_habitat_map(basemap, pts, preview=False)
        ok, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            abort(500)
        return send_file(BytesIO(buf.tobytes()), mimetype="image/jpeg")

    @app.get("/api/logs/export")
    def api_export_logs():
        mem = BytesIO()
        log_dir = runtime.user_dir / "logs"
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in ("runtime.log", "stdout.log", "stderr.log"):
                f = log_dir / name
                if f.is_file():
                    zf.write(f, name)
            err_root = log_dir / "errors"
            if err_root.is_dir():
                for bundle in sorted(err_root.glob("error_*"))[-5:]:
                    for f in bundle.iterdir():
                        if f.is_file():
                            zf.write(f, f"errors/{bundle.name}/{f.name}")
        mem.seek(0)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return send_file(
            mem,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"星临图志助手-日志-{stamp}.zip",
        )

    return app


def elevate_self(extra_args: list[str]) -> bool:
    exe = Path(sys.executable).resolve()
    if IS_FROZEN:
        params = subprocess.list2cmdline([*extra_args, "--elevated"])
    else:
        script = APP_DIR / "main.py"
        if not script.is_file():
            script = Path(__file__).resolve()
        params = subprocess.list2cmdline([str(script), *extra_args, "--elevated"])
    ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", str(exe), params, str(APP_DIR), 1)
    return ret > 32


def main() -> None:
    parser = argparse.ArgumentParser(description="星临图志助手")
    parser.add_argument("--no-window", action="store_true", help="仅启动后台本地服务，不弹出窗口")
    parser.add_argument("--dev-bridge", action="store_true", help="开启本机 127.0.0.1 调试桥接端口（日常使用默认关闭）")
    parser.add_argument("--no-elevate", action="store_true", help="不自动请求管理员权限")
    parser.add_argument("--elevated", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    if not args.no_elevate and not args.elevated and not args.smoke_test and not is_process_admin():
        fwd = []
        if args.no_window:
            fwd.append("--no-window")
        if args.dev_bridge:
            fwd.append("--dev-bridge")
        if args.port != PORT:
            fwd.append(f"--port={args.port}")
        if elevate_self(fwd):
            return

    prepare_user_data(USER_DIR, APP_DIR)
    setup_logging(USER_DIR / "logs")

    if not args.no_window and not args.smoke_test and focus_existing_app_window("星临图志"):
        return

    runtime = AssistantRuntime(RESOURCE_DIR, user_dir=USER_DIR)
    use_bridge = bool(args.dev_bridge or args.no_window or runtime.config.get("enable_dev_bridge", False))
    logging.getLogger("azur").info(
        "星临图志助手已启动 (版本=%s, 管理员=%s, 打包态=%s, 调试桥接=%s)",
        APP_VERSION,
        is_process_admin(),
        IS_FROZEN,
        f"127.0.0.1:{args.port}" if use_bridge else "已关闭(安全离线态)",
    )

    if args.no_window:
        app = create_app(runtime)
        with make_server(HOST, args.port, app, threaded=True) as server:
            server.serve_forever()
        return

    srv = None
    if use_bridge and not is_port_open(args.port):
        try:
            app = create_app(runtime)
            srv = make_server(HOST, args.port, app, threaded=True)
            threading.Thread(target=srv.serve_forever, name="staratlas-dev-http", daemon=True).start()
        except Exception:
            srv = None

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Desktop.StarAtlas.Note")
    except Exception:
        pass

    if args.smoke_test:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from app.qt_window import AzurMainWindow, get_theme_qss

    qt_app = QApplication.instance() or QApplication(sys.argv)
    qt_app.setStyleSheet(get_theme_qss(str(runtime.config.get("ui_theme", "light"))))
    icon_p = RESOURCE_DIR / "assets" / "app_icon.ico"
    if icon_p.is_file():
        qt_app.setWindowIcon(QIcon(str(icon_p)))

    win = AzurMainWindow(runtime)
    win.show()
    if args.smoke_test:
        from PySide6.QtCore import QTimer

        QTimer.singleShot(350, win.close)
    try:
        qt_app.exec()
    finally:
        runtime.stop_task()
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
