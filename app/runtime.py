"""
星临图志助手任务运行调度管理器：
- 管理配置 (`user_data/config.json`)、图鉴进度 (`ProgressStore`)、模板与粗到精匹配器；
- 前后台日志分层：界面实时日志框仅接收 `azur.ui` 清爽中文进度，后台完整技术日志与堆栈写入 `user_data/logs/runtime.log`；
- 支持奇波词表在线热更新 (`sync_online_catalog()`) 与模块级在线热重载 (`hot_reload()`)。
"""
from __future__ import annotations

import importlib
import json
import logging
import threading
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.overlay import GameHudOverlay
from app.paths import USER_DIR, prepare_user_data
from engine.capture import DEFAULT_WINDOW_TITLES, WindowCapture
from engine.input import InputEngine
from engine.matcher import VisionMatcher
from engine.runner import TaskContext
from engine.timer import EmergencyStopError
from engine.ui_log import UI_LOGGER_NAME, UserLogBuffer, format_clean_user_error, ui_log
import game.catalog
import game.kibo_matcher
import game.pages
import game.store
import tasks.ensure_1080p
import tasks.farm_skills
import tasks.launch_game
import tasks.scan_boxes
import tasks.scan_dex
import tasks.team_helper

logger = logging.getLogger("azur.runtime")

TASK_CN_NAMES: dict[str, str] = {
    "farm_skills": "自动刷奇波技能",
    "semi_auto": "半自动刷指定小队",
    "scan_boxes": "扫描奇波小屋",
    "scan_dex": "扫描星临图志图鉴",
    "ensure_1080p": "校准游戏画面分辨率",
    "launch_game": "启动游戏并进入大世界",
}


def ensure_completion_sound_wav(wav_path: Path) -> Path:
    """生成清脆柔和的三音上行风铃提示音 (`C5 -> E5 -> G5/C6`, 44.1kHz 16-bit PCM WAV)。"""
    if wav_path.is_file() and wav_path.stat().st_size > 1024:
        return wav_path
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 44100
    dur = 0.82
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float64)
    mix = np.zeros_like(t)
    notes = (
        (0.00, 523.25, 0.22, 6.5),   # C5
        (0.11, 659.25, 0.22, 6.0),   # E5
        (0.22, 783.99, 0.26, 4.4),   # G5
        (0.22, 1046.50, 0.11, 5.2),  # C6 泛音光泽
    )
    for start_s, freq, amp, decay in notes:
        dt = t - start_s
        active = dt >= 0.0
        local_t = dt[active]
        attack = np.minimum(1.0, local_t / 0.008) ** 2
        env = attack * np.exp(-decay * local_t)
        tone = np.sin(2.0 * np.pi * freq * local_t) + 0.18 * np.sin(2.0 * np.pi * (freq * 2.0) * local_t)
        mix[active] += amp * env * tone

    fade_out = np.clip((dur - t) / 0.04, 0.0, 1.0)
    pcm = np.clip(mix * fade_out, -0.95, 0.95)
    samples = (pcm * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return wav_path


DEFAULT_CONFIG: dict[str, Any] = {
    "window_titles": list(DEFAULT_WINDOW_TITLES),
    "auto_launch_game": True,
    "game_exe_path": "",
    "team_preset_number": 10,
    "target_skill_casts": 50,
    "suliu_stage_level": 1,
    "ui_theme": "light",  # "light" | "dark"
    "guide_dismissed": False,
    "play_sound_on_complete": True,
    "input_mode": "foreground",
    "capture_prefer_background": True,
    "show_progress_overlay": False,
    "anti_detect_rest_breaks": True,
    "dynamic_slot_refill": True,
    "enable_dev_bridge": False,
    "auto_set_1080p_in_game": True,
    "auto_use_displayed_tier_if_higher": False,
    "extra_safety_runs": 0,
    "kibo_box_start": None,
    "kibo_box_end": None,
    "max_kibo_boxes": 60,
    "max_dex_pages": 16,
    "hotkeys": {
        "open_team": "l",
        "dismount": "t",
        "kibo_skill": "q",
        "char_1": "1",
        "char_2": "2",
        "char_3": "3",
        "move_forward": "w",
        "sprint": "shift",
        "pause_or_back": "esc",
        "emergency_stop": ["F10"],
    },
}


class AssistantRuntime:
    def __init__(self, root_dir: Path, user_dir: Optional[Path] = None) -> None:
        self.root_dir = root_dir
        self.user_dir = user_dir or USER_DIR
        if user_dir is None:
            prepare_user_data(self.user_dir)
        else:
            self.user_dir.mkdir(parents=True, exist_ok=True)
        (self.user_dir / "logs" / "errors").mkdir(parents=True, exist_ok=True)

        # 前端日志缓冲区仅挂载到 `azur.ui`，与后台 root logger 技术日志严格分层隔离
        self.log_buffer = UserLogBuffer()
        front_logger = logging.getLogger(UI_LOGGER_NAME)
        front_logger.setLevel(logging.INFO)
        for old_h in list(front_logger.handlers):
            if isinstance(old_h, UserLogBuffer):
                front_logger.removeHandler(old_h)
        front_logger.addHandler(self.log_buffer)

        self.config_path = self.user_dir / "config.json"
        self.config = self._load_config()

        self.capture = WindowCapture(self.config.get("window_titles", DEFAULT_WINDOW_TITLES))
        self.stop_event = threading.Event()
        self.input = InputEngine(
            self.capture,
            mode="foreground",
            stop_keys=self.config.get("hotkeys", {}).get("emergency_stop", ["F10"]),
            stop_event=self.stop_event,
        )
        self.matcher = VisionMatcher(
            root_dir / "assets" / "ui_templates",
            abort_checker=self.input.check_stop,
        )
        self.catalog = game.catalog.KiboCatalog(
            root_dir / "data" / "kibo_db.json",
            user_db_path=self.user_dir / "data" / "kibo_db.json",
        )
        self.store = game.store.ProgressStore(self.user_dir / "data" / "dex_status.json")
        self.kibo_matcher = game.kibo_matcher.CoarseToFineKiboMatcher(
            self.catalog,
            self.matcher,
            root_dir / "assets" / "pixel_sprites",
            self.user_dir / "auto_dex",
        )
        self.navigator = game.pages.build_azur_navigator(hotkeys=self.config.get("hotkeys"))

        self.overlay = GameHudOverlay(enabled=bool(self.config.get("show_progress_overlay", False)))

        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self.running = False
        self.task_type = "idle"
        self.live_state: dict[str, Any] = {
            "phase": "待机就绪",
            "detail": (
                "已加载图鉴与小屋进度，随时可按页码就近换队刷技能。"
                if self.store.has_valid_cache(self.catalog.all_kibos)
                else "首次运行点击「开始刷技能」将自动完成图鉴与零卸宠小屋扫描。"
            ),
            "run_idx": 0,
            "total_runs": 0,
            "current_batch": [],
            "last_error": "",
        }
        ui_log(f"助手已就绪（当前词表共收录 {len(self.catalog.all_kibos)} 种奇波），运行中按 F10 可随时停止。")

    def _load_config(self) -> dict[str, Any]:
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        if self.config_path.is_file():
            try:
                saved = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    hk = {**cfg["hotkeys"], **(saved.get("hotkeys") or {})}
                    cfg.update(saved)
                    cfg["hotkeys"] = hk
            except Exception as exc:
                logger.warning("读取 config.json 失败，使用默认设置: %s", exc)
        cfg["input_mode"] = "foreground"
        try:
            cfg["suliu_stage_level"] = max(1, min(7, int(cfg.get("suliu_stage_level") or 1)))
        except (TypeError, ValueError):
            cfg["suliu_stage_level"] = 1
        if cfg.get("ui_theme") not in ("light", "dark"):
            cfg["ui_theme"] = "light"
        cfg["auto_set_1080p_in_game"] = True
        cfg["anti_detect_rest_breaks"] = True
        cfg["dynamic_slot_refill"] = True
        cfg["auto_launch_game"] = bool(cfg.get("auto_launch_game", True))
        raw_exe = str(cfg.get("game_exe_path") or "").strip()
        if raw_exe:
            resolved_exe = tasks.launch_game.resolve_game_exe_path(raw_exe)
            if resolved_exe is not None:
                cfg["game_exe_path"] = str(resolved_exe)
        else:
            detected_exe = tasks.launch_game.detect_game_exe_path()
            if detected_exe is not None:
                cfg["game_exe_path"] = str(detected_exe)
        cfg["guide_dismissed"] = bool(cfg.get("guide_dismissed", False))
        cfg["play_sound_on_complete"] = bool(cfg.get("play_sound_on_complete", True))
        cfg["show_progress_overlay"] = bool(cfg.get("show_progress_overlay", False))
        self._write_config(cfg)
        return cfg

    def _write_config(self, cfg: dict[str, Any]) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if "target_skill_casts" in patch and int(patch["target_skill_casts"]) in (25, 50):
            self.config["target_skill_casts"] = int(patch["target_skill_casts"])
        if "suliu_stage_level" in patch:
            try:
                self.config["suliu_stage_level"] = max(1, min(7, int(patch["suliu_stage_level"])))
            except (TypeError, ValueError):
                pass
        if "team_preset_number" in patch:
            num = max(1, min(10, int(patch["team_preset_number"])))
            self.config["team_preset_number"] = num
        if "ui_theme" in patch and patch["ui_theme"] in ("light", "dark"):
            self.config["ui_theme"] = str(patch["ui_theme"])
        if "guide_dismissed" in patch:
            self.config["guide_dismissed"] = bool(patch["guide_dismissed"])
        if "play_sound_on_complete" in patch:
            self.config["play_sound_on_complete"] = bool(patch["play_sound_on_complete"])
        if "auto_launch_game" in patch:
            self.config["auto_launch_game"] = bool(patch["auto_launch_game"])
        if "game_exe_path" in patch:
            raw_p = str(patch["game_exe_path"] or "").strip().strip('"')
            if not raw_p:
                self.config["game_exe_path"] = ""
            else:
                resolved_p = tasks.launch_game.resolve_game_exe_path(raw_p)
                self.config["game_exe_path"] = str(resolved_p) if resolved_p is not None else raw_p
        self.config["input_mode"] = "foreground"
        self.input.mode = "foreground"
        if "show_progress_overlay" in patch:
            val = bool(patch["show_progress_overlay"])
            self.config["show_progress_overlay"] = val
            self.overlay.set_enabled(val)
        if "anti_detect_rest_breaks" in patch:
            self.config["anti_detect_rest_breaks"] = bool(patch["anti_detect_rest_breaks"])
        if "dynamic_slot_refill" in patch:
            self.config["dynamic_slot_refill"] = bool(patch["dynamic_slot_refill"])
        if "auto_set_1080p_in_game" in patch:
            self.config["auto_set_1080p_in_game"] = bool(patch["auto_set_1080p_in_game"])
        if "enable_dev_bridge" in patch:
            self.config["enable_dev_bridge"] = bool(patch["enable_dev_bridge"])
        if "kibo_box_start" in patch:
            v = patch["kibo_box_start"]
            self.config["kibo_box_start"] = max(1, int(v)) if v else None
        if "kibo_box_end" in patch:
            v = patch["kibo_box_end"]
            self.config["kibo_box_end"] = max(1, int(v)) if v else None
        s_val = self.config.get("kibo_box_start")
        e_val = self.config.get("kibo_box_end")
        if s_val and e_val and int(s_val) > int(e_val):
            self.config["kibo_box_end"] = int(s_val)
        if isinstance(patch.get("hotkeys"), dict):
            for k, v in patch["hotkeys"].items():
                if k in self.config["hotkeys"] and v:
                    self.config["hotkeys"][k] = v
            self.input.update_stop_keys(self.config["hotkeys"].get("emergency_stop", ["F10"]))
            self.navigator = game.pages.build_azur_navigator(hotkeys=self.config.get("hotkeys"))

        self._write_config(self.config)
        return self.config

    def sync_online_catalog(self) -> dict[str, Any]:
        """从 `promilia.wiki` 在线同步最新奇波图鉴词表与缺失头像至 `user_data`，并即时热刷新内存词表。"""
        if self.running:
            raise RuntimeError("任务运行中不能同步词表，请先停止当前任务。")
        res = game.catalog.sync_catalog_from_wiki(
            self.user_dir,
            bundled_db_path=self.root_dir / "data" / "kibo_db.json",
            bundled_sprites_dir=self.root_dir / "assets" / "pixel_sprites",
            bundled_thumbs_dir=self.root_dir / "assets" / "wiki_thumbs",
        )
        self.catalog = game.catalog.KiboCatalog(
            self.root_dir / "data" / "kibo_db.json",
            user_db_path=self.user_dir / "data" / "kibo_db.json",
        )
        self.kibo_matcher = game.kibo_matcher.CoarseToFineKiboMatcher(
            self.catalog,
            self.matcher,
            self.root_dir / "assets" / "pixel_sprites",
            self.user_dir / "auto_dex",
        )
        added = res.get("added") or []
        if added:
            ui_log(f"奇波词表已更新：共 {len(self.catalog.all_kibos)} 种（新增 {', '.join(added)}）。")
        else:
            ui_log(f"奇波词表已是最新（共 {len(self.catalog.all_kibos)} 种）。")
        return res

    def hot_reload(self) -> dict[str, Any]:
        """在不重启管理员服务的前提下，在线重载 UI 模板、页面图与全部任务模块。"""
        if self.running:
            raise RuntimeError("任务运行中不能执行热重载，请先停止任务。")
        import engine.capture
        import engine.input
        import engine.matcher
        import engine.navigator
        import engine.runner
        import engine.timer

        for mod in (
            engine.timer,
            engine.capture,
            engine.input,
            engine.matcher,
            engine.navigator,
            engine.runner,
            game.catalog,
            game.store,
            game.kibo_matcher,
            game.pages,
            tasks.ensure_1080p,
            tasks.launch_game,
            tasks.team_helper,
            tasks.scan_boxes,
            tasks.scan_dex,
            tasks.farm_skills,
        ):
            importlib.reload(mod)

        self.capture.__class__ = engine.capture.WindowCapture
        self.capture._hwnd = None
        self.input.__class__ = engine.input.InputEngine
        self.store.__class__ = game.store.ProgressStore

        tpl_cnt = self.matcher.reload_templates()
        self.config = self._load_config()
        self.catalog = game.catalog.KiboCatalog(
            self.root_dir / "data" / "kibo_db.json",
            user_db_path=self.user_dir / "data" / "kibo_db.json",
        )
        self.store.load()
        self.kibo_matcher = game.kibo_matcher.CoarseToFineKiboMatcher(
            self.catalog,
            self.matcher,
            self.root_dir / "assets" / "pixel_sprites",
            self.user_dir / "auto_dex",
        )
        self.navigator = game.pages.build_azur_navigator(hotkeys=self.config.get("hotkeys"))
        import sys as _sys

        rt_mod = importlib.reload(_sys.modules[__name__])
        self.__class__ = rt_mod.AssistantRuntime
        logger.info("在线热重载完成：已加载 %d 张 1080p UI 模板与最新页面图规则。", tpl_cnt)
        return {"ok": True, "templates": tpl_cnt}

    def _on_task_status(self, payload: dict[str, Any]) -> None:
        self.live_state.update(payload)
        self.live_state["last_error"] = ""
        geom = self.capture.get_geometry(self.capture._hwnd or 0)
        if geom is not None:
            self.overlay.attach_game(geom.hwnd)
        self.overlay.update(self.live_state)

    def make_task_context(self) -> TaskContext:
        return TaskContext(
            capture=self.capture,
            input=self.input,
            matcher=self.matcher,
            navigator=self.navigator,
            config=self.config,
            error_log_dir=self.user_dir / "logs" / "errors",
            status_callback=self._on_task_status,
        )

    def start_task(self, kind: str, **kwargs: Any) -> tuple[bool, str]:
        with self._lock:
            if self.running:
                return False, "已有任务正在运行中，请先停止当前任务。"
            self.running = True
            self.task_type = kind
            self.stop_event.clear()
            self.input.clear_stop_latch()
            cn_name = TASK_CN_NAMES.get(kind, kind)
            self.live_state.update(
                {
                    "phase": "准备启动",
                    "detail": f"正在准备执行：{cn_name}...",
                    "run_idx": 0,
                    "total_runs": 0,
                    "current_batch": [],
                    "last_error": "",
                }
            )
            self._worker = threading.Thread(
                target=self._worker_entry,
                args=(kind, kwargs),
                name=f"azur-task-{kind}",
                daemon=True,
            )
            self._worker.start()
            return True, "任务已启动"

    def play_completion_sound(self) -> None:
        """异步播放清脆柔和的任务完成提示音（不阻塞工作线程或界面线程）。"""
        try:
            import winsound

            wav_path = ensure_completion_sound_wav(self.user_dir / "cache" / "task_done.wav")
            winsound.PlaySound(
                str(wav_path),
                winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
            )
        except Exception as exc:
            logger.debug("播放完成提示音跳过: %s", exc)

    def stop_task(self) -> None:
        self.stop_event.set()
        self.input.release_all()

    def _worker_entry(self, kind: str, kwargs: dict[str, Any]) -> None:
        ctx = self.make_task_context()
        self.input.arm_hotkeys()
        cn_name = TASK_CN_NAMES.get(kind, kind)
        try:
            ui_log(f"开始执行：{cn_name}")
            geom = self.capture.find_window(include_minimized=True)
            launched_now = False
            if geom is None and (bool(self.config.get("auto_launch_game", True)) or kind == "launch_game"):
                tasks.launch_game.LaunchGameTask(
                    ctx,
                    on_path_detected=lambda p: self.update_config({"game_exe_path": p}),
                ).execute()
                launched_now = True
                geom = self.capture.find_window(include_minimized=True)
            if geom is None:
                raise RuntimeError("未检测到《蓝色星原：旅谣》窗口，请确认游戏已启动或在设置中开启自动启动游戏。")
            if geom.is_minimized:
                logger.info("检测到游戏窗口处于最小化状态，正在自动恢复窗口...")
                ui_log("检测到游戏窗口处于最小化状态，正在自动唤醒窗口...")
                geom = self.capture.ensure_foreground(settle_sec=0.45)
            self.overlay.attach_game(geom.hwnd)

            # 若游戏窗口虽已打开，但当前停留在「开始旅程」标题画面（如刚启动或隔夜重连退回标题页），自动点击进入大世界
            if not launched_now:
                if kind == "launch_game":
                    tasks.launch_game.LaunchGameTask(
                        ctx,
                        on_path_detected=lambda p: self.update_config({"game_exe_path": p}),
                    ).execute()
                elif bool(self.config.get("auto_launch_game", True)):
                    probe_frame = ctx.grab()
                    if self.navigator.detect_page_name(probe_frame, self.matcher) == "UNKNOWN" and tasks.launch_game.is_on_title_screen(
                        probe_frame, self.matcher
                    ):
                        logger.info("检测到游戏当前停留在标题画面，先自动点击「开始旅程」进入大世界...")
                        tasks.launch_game.LaunchGameTask(
                            ctx,
                            on_path_detected=lambda p: self.update_config({"game_exe_path": p}),
                        ).execute()

            if kind == "launch_game":
                self.live_state.update({"phase": "游戏已就绪", "detail": "已自动拉起游戏并进入大世界。"})
                if self.config.get("play_sound_on_complete", True):
                    self.play_completion_sound()
                return

            if kind == "ensure_1080p":
                tasks.ensure_1080p.Ensure1080pWindowedTask(ctx, return_overworld=True).execute()
                self.live_state.update({"phase": "分辨率已校准", "detail": "游戏已切换为标准分辨率模式。"})
                if self.config.get("play_sound_on_complete", True):
                    self.play_completion_sound()
                return

            if self.config.get("auto_set_1080p_in_game", True):
                ok_1080, cur_desc = tasks.ensure_1080p.is_strict_1080p_windowed(ctx)
                if not ok_1080:
                    logger.info("当前游戏窗口为 %s，先自动进入游戏设置校准为标准分辨率...", cur_desc)
                    tasks.ensure_1080p.Ensure1080pWindowedTask(
                        ctx,
                        return_overworld=(kind == "semi_auto"),
                    ).execute()

            if kind == "farm_skills":
                task = tasks.farm_skills.SkillFarmTask(
                    ctx,
                    self.catalog,
                    self.store,
                    self.kibo_matcher,
                    max_batches=int(kwargs.get("max_batches", 0) or 0),
                )
            elif kind == "semi_auto":
                task = tasks.farm_skills.SemiAutoTask(ctx, self.store)
            elif kind == "scan_boxes":
                s_box = kwargs.get("start_box", self.config.get("kibo_box_start")) or 1
                e_box = kwargs.get("end_box", self.config.get("kibo_box_end")) or 0
                task = tasks.scan_boxes.WarehouseScanTask(
                    ctx,
                    self.catalog,
                    self.store,
                    self.kibo_matcher,
                    start_box=int(s_box),
                    end_box=int(e_box),
                )
            elif kind == "scan_dex":
                full = bool(kwargs.get("full", False))
                task = tasks.scan_dex.DexScanTask(
                    ctx,
                    self.catalog,
                    self.store,
                    self.kibo_matcher,
                    skip_known_completed=not full,
                )
            else:
                raise ValueError(f"未知任务类型: {kind}")

            task.execute()
            if self.config.get("play_sound_on_complete", True):
                self.play_completion_sound()
        except EmergencyStopError as stop_exc:
            logger.warning("任务已停止: %s", stop_exc)
            clean_stop = format_clean_user_error(stop_exc) or "已手动停止当前任务。"
            ui_log("已手动停止当前任务。")
            self.live_state.update({"phase": "已手动停止", "detail": clean_stop, "current_batch": []})
        except Exception as exc:
            logger.exception("任务执行中止 (%s): %s", kind, exc)
            clean_err = format_clean_user_error(exc)
            ui_log(f"运行中止：{clean_err}")
            self.live_state.update(
                {
                    "phase": "运行出错",
                    "detail": clean_err,
                    "last_error": clean_err,
                }
            )
        finally:
            self.input.disarm_hotkeys()
            self.input.release_all()
            self.input.clear_stop_latch()
            self.overlay.attach_game(0)
            with self._lock:
                self.running = False
                self.task_type = "idle"
