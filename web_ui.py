"""
《蓝色星原：旅谣》星临图志助手。通过 `web_ui.pyw` 启动 WebView2 桌面窗口。
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import nullcontext
from uuid import uuid4
from io import BytesIO
from pathlib import Path
from typing import Optional

from core.user_data import APP_DIR, RESOURCE_DIR as ROOT_DIR, USER_DIR, load_user_config, migrate_user_data, prepare_user_data

LOG_DIR = USER_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

if sys.stdout is None:
    sys.stdout = open(LOG_DIR / "webui_stdout.log", "a", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(LOG_DIR / "webui_stderr.log", "a", encoding="utf-8")

import cv2  # noqa: E402
import win32api  # noqa: E402
import win32con  # noqa: E402
from flask import Flask, abort, jsonify, render_template, request, send_file, url_for  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

from core.bot import TEAM_PRESET_NAMES, AzurKiboBot  # noqa: E402
from core.capture import APP_WINDOW_TITLE  # noqa: E402
from core.desktop_window import (  # noqa: E402
    WEBVIEW2_DOWNLOAD_URL, focus_assistant_window, has_webview2_runtime, run_desktop_window,
)
from core.updater import (  # noqa: E402
    APP_VERSION, RELEASES_PAGE_URL, UpdateInfo, can_auto_update,
    check_for_update, download_and_stage_update, get_install_dir, launch_windows_updater,
)
from core.image_files import read_image  # noqa: E402
from core.input_ctrl import VK_MAP, EmergencyStopException  # noqa: E402
from core.kibo_habitats import draw_habitat, load_basemap, load_habitats  # noqa: E402
from core.progress_overlay import ProgressOverlay  # noqa: E402

PORT = 17860
HOST = "127.0.0.1"
APP_URL = f"http://{HOST}:{PORT}"
INSTANCE_ID = uuid4().hex
TARGET_CAST_OPTIONS = (25, 50)
HABITAT_DATA = ROOT_DIR / "data" / "kibo_habitats.json"
HABITAT_MAPS = ROOT_DIR / "assets" / "habitat_maps"
APP_ICON = ROOT_DIR / "assets" / "app_icon.ico"


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((HOST, port)) == 0


def _launcher_command() -> list[str]:
    executable = Path(sys.executable)
    if getattr(sys, "frozen", False):
        return [str(executable)]
    pythonw = executable.with_name("pythonw.exe")
    return [str(pythonw if pythonw.is_file() else executable), str(ROOT_DIR / "web_ui.pyw")]


def _stop_assistant(mgr: BotRuntimeManager) -> None:
    mgr.stop()
    if overlay := mgr.bot.capture.progress_overlay:
        overlay.set_game_window()
    if worker := mgr._worker:
        worker.join(timeout=1.5)


def _shutdown_assistant(mgr: BotRuntimeManager) -> None:
    try:
        _stop_assistant(mgr)
    finally:
        os._exit(0)


root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
logging.getLogger("werkzeug").setLevel(logging.ERROR)

logger = logging.getLogger("web_ui")


def setup_file_logging() -> None:
    if any(isinstance(h, RotatingFileHandler) for h in root_logger.handlers):
        return
    file_handler = RotatingFileHandler(
        LOG_DIR / "runtime.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8",
    )
    file_handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%H:%M:%S"))
    root_logger.addHandler(file_handler)

EDITABLE_HOTKEYS: dict[str, tuple[str, str]] = {
    "open_team": ("编队界面", "l"),
    "dismount": ("召唤坐骑", "t"),
    "kibo_skill": ("奇波技能", "q"),
    "move_forward": ("前进移动", "w"),
}


class BotRuntimeManager:
    def __init__(self) -> None:
        prepare_user_data()
        self.cfg_path = USER_DIR / "config.json"
        self.config = load_user_config(self.cfg_path)
        if self.config.get("target_skill_casts") not in TARGET_CAST_OPTIONS:
            self.config["target_skill_casts"] = 50
        if self.config.get("team_preset_number") not in TEAM_PRESET_NAMES:
            self.config["team_preset_number"] = 10
            self.config["team_preset_name"] = TEAM_PRESET_NAMES[10]
        self.config.setdefault("show_progress_overlay", True)
        self.stop_event = threading.Event()
        self.bot = AzurKiboBot(
            ROOT_DIR,
            self.config,
            dry_run=False,
            status_callback=self._on_bot_status,
            stop_event=self.stop_event,
            user_dir=USER_DIR,
        )
        try:
            self.bot.capture.progress_overlay = ProgressOverlay()
        except RuntimeError as exc:
            logger.warning("%s", exc)
        self._worker: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.running = False
        self.task_type = "idle"
        self.live_state = {
            "phase": "待机就绪",
            "detail": (
                "已加载本地奇波图鉴进度，点击「开始自动刷奇波技能」会按小屋页面挑选待刷奇波。"
                if self.bot.dex_store.has_valid_cache(self.bot.vision.all_kibos)
                else "首次使用可直接点「开始刷技能」，助手会先扫描图鉴和小屋。"
            ),
            "run_idx": 0,
            "total_runs": 0,
            "current_batch": [],
        }
        self.update_lock = threading.Lock()
        self.update_info: Optional[UpdateInfo] = None
        self.update_state: dict = {
            "phase": "idle",
            "detail": "",
            "progress": 0,
            "latest_version": APP_VERSION,
            "has_update": False,
            "release_url": RELEASES_PAGE_URL,
            "notes": "",
        }

    @property
    def progress_overlay(self) -> Optional[ProgressOverlay]:
        if self.config["show_progress_overlay"]:
            return self.bot.capture.progress_overlay
        return None

    @property
    def stop_shortcuts(self) -> list[str]:
        return list(dict.fromkeys(key for key, _ in self.bot.ctrl.stop_vk_pairs))

    def _on_bot_status(self, payload: dict) -> None:
        self.live_state["phase"] = payload.get("phase", self.live_state["phase"])
        self.live_state["detail"] = payload.get("detail", self.live_state["detail"])
        self.live_state["run_idx"] = payload.get("run_idx", 0)
        self.live_state["total_runs"] = payload.get("total_runs", 0)
        if "current_batch" in payload:
            self.live_state["current_batch"] = payload["current_batch"]
        if self.running and (overlay := self.progress_overlay):
            overlay.update({
                **self.live_state,
                "detail": payload.get("overlay_detail", self.live_state["detail"]),
                "stop_shortcut": " / ".join(self.stop_shortcuts),
            })

    def _report_task_error(self, error: Exception) -> None:
        phase = self.live_state["phase"]
        self._on_bot_status({
            "phase": "运行出错",
            "detail": str(error),
            "overlay_detail": f"任务在「{phase}」阶段停止。详细原因见助手窗口。",
            "current_batch": [],
        })

    def save_config(self, updates: dict) -> dict:
        team = updates.get("team_preset_number", self.config["team_preset_number"])
        casts = updates.get("target_skill_casts", self.config["target_skill_casts"])
        if type(team) is not int or team not in TEAM_PRESET_NAMES:
            raise ValueError("预设编队请选择第 1 到第 10 小队。")
        if type(casts) is not int or casts not in TARGET_CAST_OPTIONS:
            raise ValueError("技能目标请选择 25 次或 50 次。")
        show_overlay = updates.get("show_progress_overlay", self.config["show_progress_overlay"])
        if type(show_overlay) is not bool:
            raise ValueError("请选择开启或关闭进度悬浮窗。")
        raw_box_start = updates.get("kibo_box_start", self.config.get("kibo_box_start"))
        raw_box_end = updates.get("kibo_box_end", self.config.get("kibo_box_end"))
        if raw_box_start in (None, "") or ("kibo_box_start" not in updates and raw_box_start == 0):
            box_start = None
        elif type(raw_box_start) is int and 1 <= raw_box_start <= 999:
            box_start = raw_box_start
        else:
            raise ValueError("小屋起始编号请留空（从第 1 屋开始）或填写 1~999 的整数。")
        if raw_box_end in (None, "") or ("kibo_box_end" not in updates and raw_box_end == 0):
            box_end = None
        elif type(raw_box_end) is int and 1 <= raw_box_end <= 999:
            box_end = raw_box_end
        else:
            raise ValueError("小屋结束编号请留空（扫到最后一屋）或填写 1~999 的整数。")
        if box_start is not None and box_end is not None and box_start > box_end:
            raise ValueError("小屋起始编号不能大于结束编号。")
        hotkeys = updates.get("hotkeys")
        validated_hotkeys: dict[str, str] = {}
        if hotkeys is not None:
            if not isinstance(hotkeys, dict):
                raise ValueError("快捷键配置格式无效。")
            for key_name, (label, default_key) in EDITABLE_HOTKEYS.items():
                if key_name not in hotkeys:
                    continue
                raw_val = hotkeys[key_name]
                if not isinstance(raw_val, str):
                    raise ValueError(f"{label}键位无效，请填写单个按键。")
                normalized = raw_val.strip().lower() or default_key
                if normalized not in VK_MAP:
                    raise ValueError(f"{label}键位无效，请填写单个按键，例如 {default_key.upper()} 或 F8。")
                validated_hotkeys[key_name] = normalized
        self.config["target_skill_casts"] = casts
        self.config["show_progress_overlay"] = show_overlay
        self.config["kibo_box_start"] = box_start
        self.config["kibo_box_end"] = box_end
        if "team_preset_number" in updates:
            self.config["team_preset_number"] = team
            self.config["team_preset_name"] = TEAM_PRESET_NAMES[team]
        if validated_hotkeys:
            self.config.setdefault("hotkeys", {}).update(validated_hotkeys)

        self.cfg_path.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        self.bot.reload_config(self.config)
        if not show_overlay and (overlay := self.bot.capture.progress_overlay):
            overlay.set_game_window()
        return self.config

    def start_farming(self, max_batches: int = 0, *, semi_auto: bool = False) -> tuple[bool, str]:
        with self._lock:
            if self.running:
                return False, "任务已在运行中。"
            rect = self.bot.capture.find_game_window()
            if rect is None:
                return False, "未检测到《蓝色星原：旅谣》窗口，请先打开游戏并保持窗口可见（不要最小化）。"
            self.stop_event.clear()
            self.running = True
            self.task_type = "semi_auto" if semi_auto else "farming"
            self.bot.reload_config(self.config)
            self.bot.ctrl.arm_hotkeys()
            def _run() -> None:
                try:
                    mode_name = "半自动刷一轮" if semi_auto else "技能刷取"
                    logger.info("启动%s。启动延时=2 秒 停止快捷键=%s", mode_name, " / ".join(self.stop_shortcuts))
                    self._on_bot_status({
                        "phase": "准备半自动刷取" if semi_auto else "准备刷奇波技能",
                        "detail": "即将切回游戏，使用已配置的预设编队刷一轮。" if semi_auto else "即将切回游戏。",
                        "current_batch": [],
                    })
                    self.bot.ctrl.sleep(2.0)
                    if semi_auto:
                        self.bot.run_semi_auto_round()
                    else:
                        self.bot.run(max_batches=max_batches)
                except EmergencyStopException as e:
                    logger.warning("%s", e)
                    self._on_bot_status({"phase": "任务已停止", "detail": "已释放键鼠。", "current_batch": []})
                except Exception as e:
                    logger.exception("技能刷取中止。阶段=%s 错误=%s", self.live_state["phase"], e)
                    self._report_task_error(e)
                finally:
                    self.bot.ctrl.disarm_hotkeys()
                    self.bot.ctrl.release_all_keys()
                    self.bot.ctrl.clear_stop_latch()
                    self.stop_event.clear()
                    failed = self.live_state["phase"] == "运行出错"
                    if not failed and (overlay := self.progress_overlay):
                        overlay.set_game_window()
                    self.running = False
                    self.task_type = "idle"
                    if not failed or not self.progress_overlay:
                        self.bot.capture.restore_console_window()
                    if self.live_state["phase"] not in {"任务已停止", "运行出错", "全部完成", "已完成", "未找到可用奇波"}:
                        self._on_bot_status({"phase": "待机就绪", "detail": "任务已结束"})

            self._worker = threading.Thread(target=_run, daemon=True)
            if overlay := self.progress_overlay:
                overlay.set_game_window(rect.hwnd)
            self._worker.start()
            return True, "任务已启动"

    def start_dex_scan(self, full_rescan: bool = False, *, scan_boxes: bool = False) -> tuple[bool, str]:
        with self._lock:
            if self.running:
                return False, "当前有任务正在运行，请先停止。"
            rect = self.bot.capture.find_game_window()
            if rect is None:
                return False, "未检测到《蓝色星原：旅谣》游戏窗口，请先打开游戏并保持可见。"
            self.stop_event.clear()
            self.running = True
            self.task_type = "scan_boxes" if scan_boxes else "scan_dex"
            self.bot.reload_config(self.config)
            self.bot.ctrl.arm_hotkeys()

            def _run_scan() -> None:
                try:
                    if scan_boxes:
                        self._on_bot_status({"phase": "扫描奇波小屋", "detail": "将检查小屋的所有页面。", "current_batch": []})
                        summary = self.bot.scan_kibo_warehouse()
                        detail = (f"已检查 {summary['pages']} 页。重新找到 {summary['restored']} 种，"
                                  f"小屋里未找到 {summary['missing']} 种。")
                        if summary['unresolved']:
                            detail += f"有 {summary['unresolved']} 种暂无法确认，保留上次记录。"
                        self._on_bot_status({"phase": "奇波小屋扫描完成", "detail": detail})
                        logger.info(
                            "小屋扫描完成。页数=%d 重新找到=%d 小屋暂缺=%d 未确认=%d 未识别槽位=%d",
                            summary["pages"], summary["restored"], summary["missing"],
                            summary["unresolved"], summary["unreadable"],
                        )
                        return
                    logger.info("启动图鉴扫描。启动延时=1.5 秒 停止快捷键=%s", " / ".join(self.stop_shortcuts))
                    self._on_bot_status({"phase": "准备扫描图鉴", "detail": "即将进入星临图志。", "current_batch": []})
                    self.bot.ctrl.sleep(1.5)
                    summary = self.bot.scan_full_dex_catalog(
                        skip_known_completed=not full_rescan,
                        restore_window_before_ocr=True,
                    )
                    detail = (
                        f"已获取 {summary['owned']} 只，其中 {summary['completed']} 只已达标，{summary['pending']} 只待刷。"
                        f"未获取 {summary['unowned']} 只。"
                    )
                    if summary["unregistered_tail"]:
                        detail += "已跳过图鉴末尾的新编号，当前版本收录的奇波已更新。"
                    self._on_bot_status({"phase": "图鉴更新完成", "detail": detail})
                except EmergencyStopException as e:
                    logger.warning("%s", e)
                    self._on_bot_status({"phase": "任务已停止", "detail": "已释放键鼠。", "current_batch": []})
                except Exception as e:
                    logger.exception("扫描中止。任务=%s 阶段=%s 错误=%s", self.task_type, self.live_state["phase"], e)
                    self._report_task_error(e)
                finally:
                    self.bot.ctrl.disarm_hotkeys()
                    self.bot.ctrl.release_all_keys()
                    self.bot.ctrl.clear_stop_latch()
                    self.stop_event.clear()
                    failed = self.live_state["phase"] == "运行出错"
                    if not failed and (overlay := self.progress_overlay):
                        overlay.set_game_window()
                    self.running = False
                    self.task_type = "idle"
                    if not failed or not self.progress_overlay:
                        self.bot.capture.restore_console_window()

            self._worker = threading.Thread(target=_run_scan, daemon=True)
            if overlay := self.progress_overlay:
                overlay.set_game_window(rect.hwnd)
            self._worker.start()
            return True, "已启动奇波小屋扫描" if scan_boxes else "已启动图鉴扫描更新"

    def stop(self) -> None:
        self.stop_event.set()
        self.bot.ctrl.disarm_hotkeys()
        self.bot.ctrl.release_all_keys()


app = Flask(__name__, template_folder=str(ROOT_DIR / "templates"))
manager: Optional[BotRuntimeManager] = None


def get_mgr() -> BotRuntimeManager:
    global manager
    if manager is None:
        manager = BotRuntimeManager()
    return manager


@app.route("/")
def index():
    return render_template("index.html", app_title=APP_WINDOW_TITLE)


@app.route("/favicon.ico")
def favicon():
    return send_file(APP_ICON, mimetype="image/x-icon")


@app.route("/api/status")
def api_status():
    mgr = get_mgr()
    rect = mgr.bot.capture.find_game_window()
    win_info = None
    if rect is not None:
        win_info = {
            "title": rect.title,
            "width": rect.client_width,
            "height": rect.client_height,
        }
    ds = mgr.bot.dex_store
    return jsonify(
        {
            "admin": is_admin(),
            "app_version": APP_VERSION,
            "can_auto_update": can_auto_update(),
            "instance": INSTANCE_ID,
            "running": mgr.running,
            "task_type": mgr.task_type,
            "window": win_info,
            "stop_shortcuts": mgr.stop_shortcuts,
            "live": mgr.live_state,
            "config": mgr.config,
            "update": getattr(mgr, "update_state", None),
            "dex_cache": {
                "has_cache": ds.has_valid_cache(mgr.bot.vision.all_kibos),
                "last_scan_at": ds.last_scan_at,
                "last_warehouse_scan_at": ds.last_warehouse_scan_at,
                "record_count": len(ds.records),
            },
        }
    )


@app.route("/api/kibos")
def api_kibos():
    mgr = get_mgr()
    ds = mgr.bot.dex_store
    has_cache = ds.has_valid_cache(mgr.bot.vision.all_kibos)
    target_casts = int(mgr.config.get("target_skill_casts", 50))
    active_nos = {x["no"] for x in mgr.live_state.get("current_batch", [])}
    sprite_dir = ROOT_DIR / "assets" / "pixel_sprites"
    original_sprites = {path.stem for path in sprite_dir.glob("*.png")}
    auto_sprites = {path.stem for path in (USER_DIR / "auto_dex").glob("NO_*.png")}
    habitats = load_habitats(HABITAT_DATA)
    habitat_regions = {
        region: info for region, info in habitats["regions"].items()
        if (HABITAT_MAPS / f"{region}.webp").is_file()
    }

    items = []
    for km in mgr.bot.vision.all_kibos:
        rec = ds.records.get(km.no)
        casts = int(rec.get("current_casts", 0)) if rec else 0
        if km.no in active_nos and mgr.running:
            st = "active"
        elif rec is None:
            st = "unscanned"
        elif not rec.get("owned", False):
            st = "unowned"
        elif ds.is_record_completed(rec, target_casts):
            st = "completed"
        elif rec.get("missing_in_box", False):
            st = "missing"
        else:
            st = "pending"

        items.append(
            {
                "no": km.no,
                "id": km.id,
                "name": km.name,
                "element": km.element,
                "stage": km.stage,
                "special": km.special,
                "status": st,
                "casts": casts,
                "target": target_casts,
                "sprite_url": url_for("api_kibo_sprite", no=km.no) if (
                    str(km.id) in original_sprites or f"NO_{km.no}" in auto_sprites
                ) else None,
                "reward_progress": rec.get("reward_progress", {}) if rec and rec.get("owned") else {},
                "habitats": [
                    {
                        "name": info["name"],
                        "preview_url": url_for("api_kibo_habitat", no=km.no, region=region, preview=1),
                        "image_url": url_for("api_kibo_habitat", no=km.no, region=region),
                    }
                    for region, info in habitat_regions.items()
                    if region in habitats["pets"].get(str(km.id), {})
                ],
            }
        )
    return jsonify(
        {
            "has_cache": has_cache,
            "last_scan_at": ds.last_scan_at,
            "items": items,
        }
    )


@app.route("/api/kibos/<no>/sprite.png")
def api_kibo_sprite(no: str):
    meta = get_mgr().bot.vision.kibos_by_no.get(no.upper())
    if meta is None:
        abort(404)
    sprite_dir = ROOT_DIR / "assets" / "pixel_sprites"
    original = sprite_dir / f"{meta.id}.png"
    if original.is_file():
        sheet = read_image(original, cv2.IMREAD_UNCHANGED)
        if sheet is not None:
            # 原始素材是横向动画帧，标签内展示第一帧并保留透明通道。
            ok, png = cv2.imencode(".png", sheet[:, :sheet.shape[0]])
            if ok:
                return send_file(BytesIO(png.tobytes()), mimetype="image/png", max_age=3600)
    auto = USER_DIR / "auto_dex" / f"NO_{meta.no}.png"
    if auto.is_file():
        return send_file(auto, mimetype="image/png")
    abort(404)


@app.route("/api/kibos/<no>/habitat/<region>.webp")
def api_kibo_habitat(no: str, region: str):
    meta = get_mgr().bot.vision.kibos_by_no.get(no.upper())
    habitats = load_habitats(HABITAT_DATA)
    if meta is None or region not in habitats["regions"]:
        abort(404)
    points = habitats["pets"].get(str(meta.id), {}).get(region)
    if not points:
        abort(404)
    basemap = load_basemap(HABITAT_MAPS / f"{region}.webp")
    if basemap is None:
        abort(404)
    image = draw_habitat(basemap, points, preview=request.args.get("preview") == "1")
    ok, encoded = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 93])
    if not ok:
        abort(500)
    return send_file(BytesIO(encoded.tobytes()), mimetype="image/webp", max_age=3600)


@app.route("/api/update/check", methods=["GET", "POST"])
def api_update_check():
    mgr = get_mgr()
    try:
        info = check_for_update(current_version=APP_VERSION)
    except Exception as exc:
        return jsonify({
            "ok": False,
            "current_version": APP_VERSION,
            "can_auto_update": can_auto_update(),
            "release_url": RELEASES_PAGE_URL,
            "msg": str(exc),
        }), 502
    with mgr.update_lock:
        mgr.update_info = info
        if mgr.update_state.get("phase") not in ("downloading", "restarting"):
            mgr.update_state.update({
                "phase": "available" if info.has_update else "up_to_date",
                "detail": info.message,
                "progress": 0,
                "latest_version": info.latest_version,
                "has_update": info.has_update,
                "release_url": info.release_url,
                "notes": info.notes,
            })
    return jsonify({
        "ok": True,
        "current_version": info.current_version,
        "latest_version": info.latest_version,
        "has_update": info.has_update,
        "can_auto_update": can_auto_update(),
        "release_url": info.release_url,
        "notes": info.notes,
        "msg": info.message,
    })


@app.route("/api/update/apply", methods=["POST"])
def api_update_apply():
    mgr = get_mgr()
    if mgr.running:
        return jsonify({"ok": False, "msg": "任务运行中，请先停止任务再更新。"}), 409
    if not can_auto_update():
        return jsonify({"ok": False, "msg": "当前为源码运行模式，请通过 git pull 更新，或前往发布页下载便携版。"}), 400
    with mgr.update_lock:
        if mgr.update_state.get("phase") in ("downloading", "restarting"):
            return jsonify({"ok": False, "msg": "正在下载或应用更新，请稍候。"}), 409
        info = mgr.update_info
        if info is None or not info.has_update:
            try:
                info = check_for_update(current_version=APP_VERSION)
                mgr.update_info = info
            except Exception as exc:
                return jsonify({"ok": False, "msg": str(exc)}), 502
        if not info.has_update:
            return jsonify({"ok": False, "msg": f"当前已是最新版本（v{APP_VERSION}）。"}), 400
        mgr.update_state.update({
            "phase": "downloading",
            "detail": f"正在下载 v{info.latest_version} 更新包...",
            "progress": 0,
            "latest_version": info.latest_version,
            "has_update": True,
            "release_url": info.release_url,
            "notes": info.notes,
        })

    def _run_update(target_info: UpdateInfo) -> None:
        try:
            def on_progress(downloaded: int, total: int) -> None:
                pct = min(99, int(downloaded * 100 / total)) if total > 0 else 0
                mb = downloaded / (1024 * 1024)
                detail = (
                    f"正在下载 v{target_info.latest_version}（{mb:.1f} MB / {total / (1024 * 1024):.1f} MB）..."
                    if total > 0
                    else f"正在下载 v{target_info.latest_version}（已下载 {mb:.1f} MB）..."
                )
                with mgr.update_lock:
                    mgr.update_state["progress"] = pct
                    mgr.update_state["detail"] = detail

            install_dir = get_install_dir()
            staged_root = download_and_stage_update(
                target_info,
                install_dir=install_dir,
                progress_cb=on_progress,
            )
            with mgr.update_lock:
                mgr.update_state.update({
                    "phase": "restarting",
                    "progress": 100,
                    "detail": f"校验完成，正在替换为 v{target_info.latest_version} 并重启助手（user_data 会完整保留）...",
                })
            launch_windows_updater(install_dir=install_dir, staged_app_dir=staged_root)
            logger.info("已启动外部更新脚本，准备重启至 v%s。", target_info.latest_version)
            time.sleep(0.8)
            _shutdown_assistant(mgr)
        except Exception as exc:
            logger.exception("软件内更新失败")
            with mgr.update_lock:
                mgr.update_state.update({
                    "phase": "error",
                    "detail": str(exc),
                })

    threading.Thread(target=_run_update, args=(info,), daemon=True, name="app-updater").start()
    return jsonify({"ok": True, "msg": "已开始下载更新包，校验通过后会自动重启。"})


def _sanitize_log_text(text: str) -> str:
    text = re.sub(r"([A-Za-z]:\\Users\\)[^\\\r\n]+", r"\1<user>", text)
    text = re.sub(r"(UID\s*[:：=]?\s*)\d{6,}", r"\1<hidden>", text, flags=re.IGNORECASE)
    return text


def _read_log_tail(path: Path, max_lines: int = 400) -> str:
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def build_diagnostic_log_text(mgr: BotRuntimeManager, log_dir: Path = LOG_DIR) -> str:
    rect = None
    try:
        rect = mgr.bot.capture.find_game_window()
    except Exception:
        rect = None
    win_desc = f"{rect.title} ({rect.client_width}x{rect.client_height})" if rect is not None else "未检测到"
    cfg = mgr.config or {}
    ds = getattr(mgr.bot, "dex_store", None)
    header_lines = [
        "=== 星临图志助手 诊断日志 ===",
        f"导出时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"助手版本: v{APP_VERSION} ({'便携版EXE' if getattr(sys, 'frozen', False) else '源码运行'})",
        f"管理员权限: {'是' if is_admin() else '否'}",
        f"系统环境: {platform.platform()}",
        f"游戏窗口: {win_desc}",
        f"当前状态: running={mgr.running} task={mgr.task_type} phase={mgr.live_state.get('phase', '')}",
        f"状态详情: {mgr.live_state.get('detail', '')}",
        f"刷取配置: target={cfg.get('target_skill_casts')} team={cfg.get('team_preset_number')} box_range={cfg.get('kibo_box_start')}~{cfg.get('kibo_box_end')} overlay={cfg.get('show_progress_overlay')}",
        f"快捷键: {json.dumps(cfg.get('hotkeys', {}), ensure_ascii=False)}",
        f"图鉴缓存: records={len(ds.records) if ds else 0} last_dex={getattr(ds, 'last_scan_at', '')} last_box={getattr(ds, 'last_warehouse_scan_at', '')}",
        "",
        "=== runtime.log (最近 400 行) ===",
        _read_log_tail(log_dir / "runtime.log", max_lines=400) or "(暂无运行日志)",
    ]
    stderr_tail = _read_log_tail(log_dir / "webui_stderr.log", max_lines=120)
    if stderr_tail.strip():
        header_lines.extend(["", "=== webui_stderr.log (最近 120 行) ===", stderr_tail])
    return _sanitize_log_text("\n".join(header_lines) + "\n")


@app.route("/api/logs/export", methods=["GET"])
def api_export_logs():
    mgr = get_mgr()
    content = build_diagnostic_log_text(mgr, log_dir=LOG_DIR)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return send_file(
        BytesIO(content.encode("utf-8-sig")),
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name=f"星临图志助手-日志-{stamp}.txt",
    )


@app.route("/api/progress/reset", methods=["POST"])
def api_reset_progress():
    mgr = get_mgr()
    data = request.get_json(force=True) or {}
    mode = data.get("mode", "missing_only")
    lock = getattr(mgr, "_lock", nullcontext())
    with lock:
        if mgr.running is True:
            return jsonify({"ok": False, "msg": "任务运行中，请先停止任务再清空缓存。"}), 409
        ds = mgr.bot.dex_store
        if mode == "all":
            ds.records.clear()
            ds.dex_scan_completed = False
            ds.last_scan_at = ""
            ds.last_warehouse_scan_at = ""
            logger.info("已清除图鉴缓存和扫描时间。")
        else:
            for rec in ds.records.values():
                rec["missing_in_box"] = False
            logger.info("已重置小屋暂缺标记。")
        ds.save()
    return jsonify({"ok": True})


@app.route("/api/config", methods=["POST"])
def api_save_config():
    mgr = get_mgr()
    data = request.get_json(force=True) or {}
    try:
        with mgr._lock:
            if mgr.running:
                return jsonify({"ok": False, "msg": "任务运行中，请先停止任务再修改设置。"}), 409
            cfg = mgr.save_config(data)
    except ValueError as exc:
        return jsonify({"ok": False, "msg": str(exc)}), 400
    logger.info("配置已保存。目标次数=%d 预设小队=%d", cfg["target_skill_casts"], cfg["team_preset_number"])
    return jsonify({"ok": True, "config": cfg})


@app.route("/api/start", methods=["POST"])
def api_start():
    mgr = get_mgr()
    data = request.get_json(force=True) or {}
    semi_auto = bool(data.get("semi_auto", False))
    raw_batches = data.get("max_batches", 0)
    if isinstance(raw_batches, bool):
        return jsonify({"ok": False, "msg": "组数上限请填写 0 或正整数。"}), 400
    try:
        max_batches = int(raw_batches)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "msg": "组数上限请填写 0 或正整数。"}), 400
    if max_batches < 0:
        return jsonify({"ok": False, "msg": "组数上限不能为负数。"}), 400
    ok, msg = mgr.start_farming(max_batches=max_batches, semi_auto=semi_auto)
    return jsonify({"ok": ok, "msg": msg})


@app.route("/api/scan_dex", methods=["POST"])
def api_scan_dex():
    mgr = get_mgr()
    data = request.get_json(force=True) or {}
    full_rescan = bool(data.get("full_rescan", False))
    ok, msg = mgr.start_dex_scan(full_rescan=full_rescan)
    return jsonify({"ok": ok, "msg": msg})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    mgr = get_mgr()
    mgr.stop()
    logger.warning("已提交停止请求。")
    return jsonify({"ok": True})


@app.route("/api/scan_kibo_boxes", methods=["POST"])
def api_scan_kibo_boxes():
    ok, msg = get_mgr().start_dex_scan(scan_boxes=True)
    return jsonify({"ok": ok, "msg": msg})


@app.route("/api/preview")
def api_preview():
    mgr = get_mgr()
    if mgr.running is True:
        return jsonify({"ok": False, "msg": "任务运行中，请先停止任务再使用画面诊断。"}), 409
    frame, rect = mgr.bot.capture.grab()
    if frame is None or rect is None:
        return jsonify({"ok": False, "msg": "未检测到可见的《蓝色星原：旅谣》游戏窗口"})
    try:
        st = mgr.bot.vision.detect_screen_state(frame)
    except EmergencyStopException:
        mgr.stop_event.clear()
        mgr.bot.ctrl.clear_stop_latch()
        st = mgr.bot.vision.detect_screen_state(frame)
    q_ready, q_ratio = mgr.bot.vision.is_kibo_skill_q_ready(frame)
    # 在生成任何可导出的图片前遮住左下角 UID，兼容带黑边的窗口画面。
    preview = frame.copy()
    height, width = preview.shape[:2]
    preview[int(height * 0.82):, :int(width * 0.20)] = 0
    small = cv2.resize(preview, (960, 540), interpolation=cv2.INTER_AREA)
    ok_enc, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok_enc:
        return jsonify({"ok": False, "msg": "未能生成已遮挡 UID 的预览，请重试。"})
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return jsonify(
        {
            "ok": True,
            "state": st.value,
            "q_ready": q_ready,
            "q_ratio": round(q_ratio, 3),
            "resolution": f"{rect.client_width}×{rect.client_height}",
            "image": f"data:image/jpeg;base64,{b64}",
        }
    )


@app.route("/api/elevate", methods=["POST"])
def api_elevate():
    mgr = get_mgr()
    if mgr.running:
        return jsonify({"ok": False, "msg": "请先停止当前任务，再以管理员身份运行。"})
    exe, *args = _launcher_command()
    params = subprocess.list2cmdline([*args, "--restarted"])
    ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, str(APP_DIR), 1)
    if ret > 32:
        threading.Timer(0.2, _shutdown_assistant, args=(mgr,)).start()
        return jsonify({"ok": True})
    return jsonify({"ok": False, "msg": "UAC 管理员授权被取消"})


def main() -> None:
    setup_file_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--restarted", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-window", "--no-browser", action="store_true", help="只启动本机服务")
    parser.add_argument("--migrate-from", type=Path, help="从另一个助手目录导入缺少的设置、进度和缓存")
    args = parser.parse_args()

    if args.restarted:
        deadline = time.monotonic() + 5
        while is_port_in_use(PORT) and time.monotonic() < deadline:
            time.sleep(0.15)

    if is_port_in_use(PORT):
        if args.migrate_from:
            win32api.MessageBox(0, "请先关闭正在运行的星临图志助手，再迁移存档。", APP_WINDOW_TITLE, win32con.MB_ICONWARNING)
        elif not args.no_window and not focus_assistant_window(APP_WINDOW_TITLE):
            win32api.MessageBox(0, "助手服务已在运行。请先关闭已有实例，再打开此窗口。", APP_WINDOW_TITLE, win32con.MB_ICONINFORMATION)
        return

    if not args.no_window and not has_webview2_runtime():
        choice = win32api.MessageBox(
            0, "此电脑需要安装 Microsoft WebView2 运行时。是否打开微软下载页面？",
            APP_WINDOW_TITLE, win32con.MB_YESNO | win32con.MB_ICONINFORMATION,
        )
        if choice == win32con.IDYES:
            webbrowser.open(WEBVIEW2_DOWNLOAD_URL)
        return

    if args.migrate_from:
        if not args.migrate_from.is_dir():
            win32api.MessageBox(0, "找不到指定的旧版助手目录。", APP_WINDOW_TITLE, win32con.MB_ICONWARNING)
            return
        copied = migrate_user_data(args.migrate_from, USER_DIR)
        logger.info("存档迁移完成。导入文件数=%d", len(copied))

    mgr = get_mgr()
    logger.info("助手已就绪。权限=%s", "管理员" if is_admin() else "普通用户")

    with make_server(HOST, PORT, app, threaded=True) as server:
        if args.no_window:
            server.serve_forever()
            return
        threading.Thread(target=server.serve_forever, name="assistant-http", daemon=True).start()
        try:
            run_desktop_window(APP_WINDOW_TITLE, APP_URL, APP_ICON, USER_DIR / "webview")
        except Exception as exc:
            logger.exception("桌面窗口启动失败，已回退到系统浏览器打开界面。错误=%s", exc)
            webbrowser.open(APP_URL)
            win32api.MessageBox(
                0,
                f"内置窗口启动失败，已自动改用默认浏览器打开助手页面：\n{APP_URL}\n\n"
                f"（错误详情：{exc}）\n使用完毕后关闭此提示框即可退出助手。",
                APP_WINDOW_TITLE,
                win32con.MB_ICONWARNING,
            )
        finally:
            _stop_assistant(mgr)
            server.shutdown()


if __name__ == "__main__":
    main()
