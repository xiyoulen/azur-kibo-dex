import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from core.bot import AzurKiboBot, DexCatalogStore, DungeonDefeatReached, KiboFarmTask, WarehouseScanKibo
from core.capture import GameCapture, WindowRect
from core.input_ctrl import EmergencyStopException, InputController
from core.user_data import load_user_config
from core.vision import KIBO_BOX_COL_X, KIBO_BOX_ROW_PILL_Y, KIBO_BOX_ROW_SPRITE_Y, KiboMeta, ScreenState, VisionEngine


class CodeReviewFixTests(unittest.TestCase):
    def test_switching_target_from_25_to_50_resumes_farming_and_updates_status(self):
        import web_ui

        meta = KiboMeta(no="4", sort_key=4.0, id="500004", name="焰哞哞", element="火", race="", stage="", role="", special=False)
        with tempfile.TemporaryDirectory() as directory:
            store = DexCatalogStore(Path(directory) / "dex_status.json")
            # 既测试新格式 (is_completed=False, 25/25)，也测试旧版存档残留 (is_completed=True, current_casts=25, displayed_target=25)
            store.upsert_record("4", "焰哞哞", owned=True, is_completed=True, current_casts=25, displayed_target=25)

            self.assertEqual(store.get_pending_tasks([meta], target_casts=25, auto_higher_tier=False, extra_runs=0), [])
            pending_50 = store.get_pending_tasks([meta], target_casts=50, auto_higher_tier=False, extra_runs=0)
            self.assertEqual(len(pending_50), 1)
            self.assertEqual(pending_50[0].needed_runs, 25)

            mgr = SimpleNamespace(
                bot=SimpleNamespace(dex_store=store, vision=SimpleNamespace(all_kibos=[meta])),
                live_state={}, running=False, config={"target_skill_casts": 50},
            )
            with patch.object(web_ui, "get_mgr", return_value=mgr):
                items = web_ui.app.test_client().get("/api/kibos").get_json()["items"]
            self.assertEqual(items[0]["status"], "pending")

            # 游戏内真正满 50 次金底完成时，50 次目标下应仍视为已完成
            store.upsert_record("4", "焰哞哞", owned=True, is_completed=True, current_casts=50, displayed_target=50)
            self.assertEqual(store.get_pending_tasks([meta], target_casts=50, auto_higher_tier=False, extra_runs=0), [])

    def test_load_user_config_merges_missing_defaults_and_raises_box_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg_path = Path(directory) / "config.json"
            cfg_path.write_text(json.dumps({"team_preset_number": 7, "hotkeys": {"open_team": "k"}}), encoding="utf-8")
            merged = load_user_config(cfg_path)
            self.assertEqual(merged["team_preset_number"], 7)
            self.assertEqual(merged["hotkeys"]["open_team"], "k")
            self.assertEqual(merged["hotkeys"]["dismount"], "t")
            self.assertGreaterEqual(merged["max_kibo_boxes"], 60)
            self.assertTrue(merged["show_progress_overlay"])

    def test_save_config_validates_all_editable_hotkeys_and_rejects_bad_max_batches(self):
        import web_ui

        with tempfile.TemporaryDirectory() as directory:
            mgr = web_ui.BotRuntimeManager.__new__(web_ui.BotRuntimeManager)
            mgr.cfg_path = Path(directory) / "config.json"
            mgr.config = load_user_config(None)
            mgr._lock = threading.Lock()
            mgr.running = False
            mgr.bot = SimpleNamespace(reload_config=Mock(), capture=SimpleNamespace(progress_overlay=None))

            with self.assertRaises(ValueError):
                mgr.save_config({"hotkeys": {"open_team": "非法按键"}})
            with self.assertRaises(ValueError):
                mgr.save_config({"hotkeys": {"kibo_skill": "ctrl+q"}})
            with self.assertRaises(ValueError):
                mgr.save_config({"hotkeys": {"move_forward": "ww"}})

            saved = mgr.save_config({"hotkeys": {"open_team": " K ", "kibo_skill": "E", "unknown_key": "x"}})
            self.assertEqual(saved["hotkeys"]["open_team"], "k")
            self.assertEqual(saved["hotkeys"]["kibo_skill"], "e")
            self.assertNotIn("unknown_key", saved["hotkeys"])

            with patch.object(web_ui, "get_mgr", return_value=mgr):
                client = web_ui.app.test_client()
                self.assertEqual(client.post("/api/start", json={"max_batches": -1}).status_code, 400)
                self.assertEqual(client.post("/api/start", json={"max_batches": "abc"}).status_code, 400)
                self.assertEqual(client.post("/api/start", json={"max_batches": True}).status_code, 400)

    def test_preview_blocks_while_running_and_recovers_from_stale_stop_exception(self):
        import web_ui

        frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
        mgr = SimpleNamespace(
            running=True,
            stop_event=threading.Event(),
            bot=SimpleNamespace(
                capture=SimpleNamespace(grab=Mock(return_value=(frame, SimpleNamespace(client_width=1280, client_height=720)))),
                vision=SimpleNamespace(
                    detect_screen_state=Mock(side_effect=[EmergencyStopException("stale"), ScreenState.OVERWORLD]),
                    is_kibo_skill_q_ready=Mock(return_value=(False, 0.0)),
                ),
                ctrl=SimpleNamespace(clear_stop_latch=Mock()),
            ),
        )
        with patch.object(web_ui, "get_mgr", return_value=mgr):
            client = web_ui.app.test_client()
            self.assertEqual(client.get("/api/preview").status_code, 409)
            mgr.running = False
            mgr.stop_event.set()
            resp = client.get("/api/preview")
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.get_json()["ok"])
            self.assertFalse(mgr.stop_event.is_set())
            mgr.bot.ctrl.clear_stop_latch.assert_called_once()

    def test_read_kibo_box_cards_normalizes_ocr_typos_and_disambiguates_homonyms(self):
        vision = VisionEngine.__new__(VisionEngine)
        k4 = SimpleNamespace(no="4", name="焰哞哞")
        k12 = SimpleNamespace(no="12", name="苗鸡")
        k12a = SimpleNamespace(no="12A", name="苗鸡")
        vision.all_kibos = [k4, k12, k12a]
        vision.kibos_by_no = {"4": k4, "12": k12, "12A": k12a}
        vision.ocr_line = Mock(side_effect=[("焰啤啤", 0.90), ("苗鸡", 0.95)] + [("", 0.0)] * 28)
        vision._score_box_slots_by_pixel_sprite = Mock(
            side_effect=lambda frame, meta, slots=None: {(0, 1): 0.84 if meta.no == "12A" else 0.42}
        )

        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        cards = vision.read_kibo_box_cards(frame, {"4", "12", "12A"})
        self.assertEqual({no for no, _, _ in cards}, {"4", "12A"})

    def test_arm_hotkeys_reentrant_does_not_clear_triggered_latch(self):
        ev = threading.Event()
        cap = GameCapture(["蓝色星原"])
        ctrl = InputController(cap, stop_keys=["F10"], dry_run=True, stop_event=ev)
        try:
            ctrl.arm_hotkeys()
            ctrl._trigger_hotkey_latch("F10")
            # 重复调用 arm_hotkeys() 不得擦除已触发的急停锁存
            ctrl.arm_hotkeys()
            self.assertTrue(ctrl._hotkey_latched)
            with self.assertRaises(EmergencyStopException):
                ctrl.check_stop()
        finally:
            ctrl.disarm_hotkeys()
            ctrl.clear_stop_latch()

    def test_grab_handles_overlay_dwm_flush_error_and_null_dc_safely(self):
        capture = GameCapture.__new__(GameCapture)
        capture._hwnd = 42
        rect = WindowRect(42, "Game", 0, 0, 2560, 1440)
        capture.get_window_rect = Mock(return_value=rect)
        capture._grab_print_window = Mock(return_value=None)

        @contextmanager
        def broken_hide():
            raise RuntimeError("DwmFlush failed")
            yield  # pragma: no cover

        capture.progress_overlay = Mock(hide_for_desktop_capture=broken_hide)
        frame, returned_rect = capture.grab()
        self.assertIsNone(frame)
        self.assertEqual(returned_rect, rect)

        with patch("win32gui.GetWindowDC", return_value=0):
            self.assertIsNone(GameCapture._grab_print_window(rect))
            self.assertIsNone(GameCapture._grab_win32_bitblt(rect))

    def test_walk_forward_stops_immediately_on_dungeon_defeat(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.hk_forward = "w"
        bot.hk_sprint = "shift"
        bot.ctrl = Mock()
        bot.vision = Mock(
            is_dungeon_defeat=Mock(side_effect=[False, True]),
            is_dungeon_results=Mock(return_value=False),
            is_dungeon_combat_active=Mock(return_value=False),
        )
        bot.grab_frame = Mock(return_value=object())

        with self.assertRaises(DungeonDefeatReached):
            bot._walk_forward_until_combat()
        bot.ctrl.key_up.assert_called_once_with("w")

    def test_ensure_esc_menu_open_retries_swallowed_esc_key(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.hk_esc = "esc"
        bot.ctrl = Mock()
        bot.capture = Mock()
        bot.vision = Mock()
        overworld, menu = object(), object()
        bot.wait_for_states = Mock(side_effect=[(None, overworld), (ScreenState.ESC_MENU, menu)])
        bot.vision.detect_screen_state.return_value = ScreenState.OVERWORLD

        result = bot._ensure_esc_menu_open()
        self.assertIs(result, menu)
        self.assertEqual(bot.ctrl.press_key.call_count, 2)
        bot.capture.ensure_foreground.assert_called_once()

    def test_dex_card_switch_reclicks_when_ocr_empty_and_selection_unchanged(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock(prof={"micro_break_prob": 0.0})
        bot.vision = Mock()
        bot.vision.kibos_by_no = {"1": object(), "2": object()}
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_DETAIL
        previous = np.zeros((84, 520, 3), dtype=np.uint8)
        same_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        switched_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        bot._wait_dex_title_changed = Mock(side_effect=[(False, same_frame), (True, switched_frame)])
        bot._wait_dex_detail_settled = Mock(return_value=same_frame)
        bot.vision.inspect_dex_detail_bottom_strip.side_effect = [
            (610, [831]),
            (610, [831]),
            (831, [1052]),
        ]
        bot.vision.read_dex_crop_title.return_value = ("", "")

        frame, _ = bot._switch_dex_detail_card(previous, previous[:, :, 0], 610, 831, include_right_edge=False)
        self.assertIs(frame, switched_frame)
        self.assertEqual(bot.ctrl.click_ref.call_count, 2)

    def test_restore_warehouse_kibo_waits_for_quick_team_slots_to_settle(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock(prof={"micro_break_prob": 0.0})
        bot.vision = Mock()
        bot._emit_status = Mock()
        overview, early, settled = object(), object(), object()
        sprite = np.eye(59, 85, dtype=np.uint8) * 255
        saved = WarehouseScanKibo(1, 5, (407, 672), {0, 1}, sprite)
        bot._open_team_overview = Mock(return_value=overview)
        bot._switch_to_preset_team = Mock(return_value=overview)
        bot._open_quick_team = Mock(return_value=early)
        bot._quick_team_frame = Mock(return_value=settled)
        bot._leave_warehouse_quick_team = Mock()
        # 首帧淡入只读到空槽，第二帧恢复为完整已占槽位，不应误报“编队槽位已变化”
        bot.vision.read_quick_team_occupied_slots.side_effect = [set(), {0, 1}]

        bot._restore_warehouse_scan_kibo(saved)
        bot._leave_warehouse_quick_team.assert_called_once_with(settled, confirm=False)

    def test_open_pause_menu_supports_pre_combat_and_cast_survives_single_frame_flicker(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.hk_esc = "esc"
        bot.hk_skill = "q"
        bot.ctrl = Mock()
        bot.ctrl.prof = {"double_tap_prob": 0.0}
        bot.vision = Mock()
        pre_combat, pause, f1, f2, f3 = object(), object(), object(), object(), object()
        bot.wait_for_states = Mock(side_effect=[
            (ScreenState.DUNGEON_PRE_COMBAT, pre_combat),
            (ScreenState.DUNGEON_PAUSE, pause),
        ])
        self.assertIs(bot._open_pause_menu(), pause)
        bot.ctrl.press_key.assert_called_once_with("esc", post_delay=0.55)

        bot._wait_for_skill_frame = Mock(side_effect=[f1, f2, f3])
        bot.vision.is_kibo_skill_q_ready.side_effect = [(False, 0.0), (True, 0.9), (False, 0.1)]
        self.assertTrue(bot._cast_kibo_skill_verified(0))

    def test_run_recovers_from_transient_error_and_stops_on_non_recoverable_error(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock(prof={"micro_break_prob": 0.0})
        bot.vision = Mock(all_kibos=[object()])
        bot.dex_store = Mock(last_warehouse_scan_at="2026-12-11 10:00:00")
        bot.dex_store.has_valid_cache.return_value = True
        bot.target_casts = 50
        bot.auto_higher_tier = False
        bot.extra_runs = 0
        bot._emit_status = Mock()
        bot.return_to_overworld = Mock()

        task = SimpleNamespace(meta=SimpleNamespace(no="4", name="焰哞哞"))
        bot.dex_store.get_pending_tasks.side_effect = [[task], [task], []]
        bot._equip_pending_from_warehouse = Mock(side_effect=[RuntimeError("偶发界面切换超时"), [task]])
        bot.enter_dungeon_with_preset_team = Mock()
        bot.run_dungeon_skill_loop = Mock()

        bot.run(max_batches=1)
        bot.return_to_overworld.assert_called_once()
        bot.enter_dungeon_with_preset_team.assert_called_once_with(current_batch=[task])
        bot.run_dungeon_skill_loop.assert_called_once_with([task])

        # 非可恢复配置错误应立即停止，不自动重试
        bot.return_to_overworld.reset_mock()
        bot.dex_store.get_pending_tasks.side_effect = [[task]]
        bot._equip_pending_from_warehouse = Mock(
            side_effect=RuntimeError("目标编队正在使用。换奇波前，请先在游戏中启用另一支探索队伍。")
        )
        with self.assertRaisesRegex(RuntimeError, "正在使用"):
            bot.run(max_batches=1)
        bot.return_to_overworld.assert_not_called()

    def test_click_ref_skips_when_window_missing_and_keeps_still_when_jitter_false(self):
        cap = Mock()
        cap.ensure_foreground.return_value = None
        ctrl = InputController(cap, stop_keys=["F10"], dry_run=False)
        ctrl._send_mouse = Mock()
        ctrl.sleep = Mock()
        try:
            ctrl.click_ref(100, 100, jitter=False)
            ctrl._send_mouse.assert_not_called()

            cap.ensure_foreground.return_value = WindowRect(1, "Game", 0, 0, 2560, 1440)
            ctrl._wind_mouse_move = Mock()
            ctrl.get_cursor_pos = Mock(return_value=(100, 100))
            with patch("core.input_ctrl.random.random", return_value=0.0):
                ctrl.click_ref(100, 100, jitter=False, post_delay=0.0)
            # jitter=False 时只允许按下和抬起，不得在按住期间插入额外 MOVE 事件触发 ScrollRect 拖动
            self.assertEqual(ctrl._send_mouse.call_count, 2)
        finally:
            ctrl.disarm_hotkeys()

    def test_status_badges_use_the_same_detection(self):
        vision = VisionEngine.__new__(VisionEngine)
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        y = KIBO_BOX_ROW_PILL_Y[0]
        x_mount, x_home = KIBO_BOX_COL_X[1], KIBO_BOX_COL_X[4]
        for x in (x_mount, x_home):
            frame[y - 28 : y - 9, x - 72 : x + 53] = (224, 212, 195)
            frame[y - 24 : y - 14, x - 49 : x - 38] = (165, 125, 85)
        labels = [
            (x_mount, y - 19, "骑乘中", 0.92, None),
            (x_home, y - 19, "家国中", 0.88, None),
        ]
        self.assertEqual(vision._read_kibo_box_badged_slots(frame, labels), {(0, 1), (0, 4)})

    def test_mount_and_homeland_kibos_are_available_for_equipping(self):
        vision = VisionEngine.__new__(VisionEngine)
        k_mount = SimpleNamespace(no="126", name="烈豹")
        k_home = SimpleNamespace(no="116", name="落星猫")
        vision.all_kibos = [k_mount, k_home]
        vision.kibos_by_no = {"126": k_mount, "116": k_home}
        vision.abort_checker = None

        frame = np.full((1440, 2560, 3), 150, dtype=np.uint8)
        y = KIBO_BOX_ROW_PILL_Y[0]
        x_mount, x_home = KIBO_BOX_COL_X[1], KIBO_BOX_COL_X[4]
        for x in (x_mount, x_home):
            frame[y - 28 : y - 9, x - 72 : x + 53] = (224, 212, 195)
            frame[y - 24 : y - 14, x - 49 : x - 38] = (165, 125, 85)

        vision.ocr_line = Mock(return_value=("", 0.0))
        vision.ocr_roi = Mock(return_value=[
            (x_mount, y - 19, "骑乘中", 0.94, None),
            (x_home, y - 19, "家园中", 0.95, None),
        ])

        def fake_scores(_frame, meta, slots=None):
            out = {}
            for slot in (slots or []):
                if slot == (0, 1):
                    out[slot] = 0.78 if meta.no == "126" else 0.35
                elif slot == (0, 4):
                    out[slot] = 0.76 if meta.no == "116" else 0.32
            return out

        vision._score_box_slots_by_pixel_sprite = Mock(side_effect=fake_scores)

        avail, ambig, unread = vision.read_kibo_box_inventory(frame)
        self.assertEqual(avail, {"126", "116"})
        self.assertEqual(ambig, set())
        self.assertEqual(unread, 0)

        cards = vision.read_kibo_box_cards(frame, {"126", "116"})
        self.assertEqual(cards, [
            ("126", x_mount - 8, KIBO_BOX_ROW_SPRITE_Y[0]),
            ("116", x_home - 8, KIBO_BOX_ROW_SPRITE_Y[0]),
        ])
        home_point = (x_home - 8, KIBO_BOX_ROW_SPRITE_Y[0])
        self.assertEqual(vision.read_kibo_box_cards(frame, {"116"}, at=home_point), [("116", *home_point)])

    def test_noisy_empty_slot_not_unreadable_and_lookalike_only_marks_plausible_ambiguous(self):
        vision = VisionEngine.__new__(VisionEngine)
        k83 = SimpleNamespace(no="83", name="霜刃狼")
        k83a = SimpleNamespace(no="83A", name="乌尔")
        k4 = SimpleNamespace(no="4", name="焰哞哞")
        vision.all_kibos = [k83, k83a, k4]
        vision.kibos_by_no = {"83": k83, "83A": k83a, "4": k4}
        vision.abort_checker = None
        vision.ocr_line = Mock(return_value=("", 0.0))
        vision.ocr_roi = Mock(return_value=[])

        frame = np.full((1440, 2560, 3), 180, dtype=np.uint8)
        # 槽位 (0,0)：空槽但半透明背景有强棋盘格纹理（无深色名牌底板），不得误判为 unreadable
        sx0, sy0 = KIBO_BOX_COL_X[0], KIBO_BOX_ROW_SPRITE_Y[0]
        frame[sy0 - 25 : sy0 + 28 : 2, sx0 - 36 : sx0 + 28 : 2] = 40
        # 槽位 (0,1)：有深色名牌底板，但在 83 / 83A 之间像素分差不足 -> 仅这 2 只进 ambiguous，unreadable 仍为 0
        x1, y1 = KIBO_BOX_COL_X[1], KIBO_BOX_ROW_PILL_Y[0]
        frame[y1 - 8 : y1 + 9, x1 - 42 : x1 + 28] = 45

        def fake_scores(_frame, meta, slots=None):
            return {
                slot: (0.87 if meta.no == "83" else 0.76 if meta.no == "83A" else 0.20)
                for slot in (slots or [])
            }

        vision._score_box_slots_by_pixel_sprite = Mock(side_effect=fake_scores)
        avail, ambig, unread = vision.read_kibo_box_inventory(frame)
        self.assertEqual(avail, set())
        self.assertEqual(ambig, {"83", "83A"})
        self.assertEqual(unread, 0)

    def test_warehouse_scan_auto_unlocks_evolved_form_and_marks_missing_juvenile(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.capture = Mock()
        bot.ctrl = Mock()
        bot._emit_status = Mock()
        bot.target_casts = 50
        k4 = SimpleNamespace(no="4", name="焰哞哞")
        k5 = SimpleNamespace(no="5", name="焰牛牛")
        bot.vision = Mock(all_kibos=[k4, k5], kibos_by_no={"4": k4, "5": k5})
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)

        @contextmanager
        def fake_screen():
            yield frame, False

        bot._warehouse_scan_screen = fake_screen
        bot._wait_for_kibo_box_grid = Mock(return_value=frame)
        bot._enable_kibo_box_names = Mock(return_value=frame)
        bot._turn_kibo_box_page = Mock(return_value=None)
        bot._new_warehouse_reader = Mock(return_value=bot.vision)
        # 幼年体 4 已进化不见了，仓库中实锤扫描到新形态 5（此前图鉴缓存为 owned=False）
        bot.vision.read_kibo_box_inventory.return_value = ({"5"}, set(), 0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dex_status.json"
            bot.dex_store = DexCatalogStore(path)
            bot.dex_store.upsert_record("4", "焰哞哞", owned=True, current_casts=3)
            bot.dex_store.upsert_record("5", "焰牛牛", owned=False, current_casts=0)
            bot.dex_store.save()

            summary = bot.scan_kibo_warehouse()
            self.assertEqual(summary["missing"], 1)
            self.assertEqual(summary["unreadable"], 0)
            records = DexCatalogStore(path).records
            self.assertTrue(records["4"]["missing_in_box"])
            self.assertTrue(records["5"]["owned"])
            self.assertFalse(records["5"]["missing_in_box"])
            self.assertFalse(records["5"]["missing_in_box"])

    def test_grayscale_sprite_fallback_recovers_color_shifted_shiny_slot(self):
        vision = VisionEngine.__new__(VisionEngine)
        k76 = SimpleNamespace(no="76", name="啵啵丁")
        k71 = SimpleNamespace(no="71", name="小音浮")
        vision.all_kibos = [k76, k71]
        vision.kibos_by_no = {"76": k76, "71": k71}
        vision.abort_checker = None
        vision.ocr_line = Mock(return_value=("", 0.0))
        vision.ocr_roi = Mock(return_value=[])

        frame = np.full((1440, 2560, 3), 180, dtype=np.uint8)
        x, y = KIBO_BOX_COL_X[7], KIBO_BOX_ROW_PILL_Y[2]
        frame[y - 8 : y + 9, x - 42 : x + 28] = 45

        def fake_scores(_frame, meta, slots=None, grayscale=False):
            if not grayscale:
                # 异色导致彩色匹配分过低
                return {slot: (0.42 if meta.no == "76" else 0.39) for slot in (slots or [])}
            # 灰度结构匹配分显著领先
            return {slot: (0.84 if meta.no == "76" else 0.56) for slot in (slots or [])}

        vision._score_box_slots_by_pixel_sprite = Mock(side_effect=fake_scores)
        avail, ambig, unread = vision.read_kibo_box_inventory(frame)
        self.assertEqual(avail, {"76"})
        self.assertEqual(ambig, set())
        self.assertEqual(unread, 0)

    def test_detect_screen_state_falls_back_to_overworld_hud_on_noisy_background(self):
        vision = VisionEngine.__new__(VisionEngine)
        vision.ocr = object()
        vision.is_dungeon_defeat = Mock(return_value=False)
        vision.is_dungeon_results = Mock(return_value=False)
        vision.is_kibo_sort_modal = Mock(return_value=False)
        vision.match_ui_template = Mock(
            side_effect=lambda _f, name, _roi=None: (0.58, (2410, 235)) if name == "overworld_team_L_badge" else (0.10, (0, 0))
        )
        vision.ocr_roi = Mock(return_value=[
            (2404, 870, "骑乘", 0.95, None),
            (2394, 968, "星结奇波", 0.99, None),
        ])
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        self.assertEqual(vision.detect_screen_state(frame), ScreenState.OVERWORLD)

    def test_prepare_warehouse_scan_detaches_when_all_three_kibos_share_same_box(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock(prof={"micro_break_prob": 0.0})
        bot.vision = Mock()
        p1, p2, p3 = (601, 672), (803, 672), (997, 672)
        initial, detached = object(), object()
        bot._select_quick_team_slot = Mock(return_value=initial)
        bot._confirm_kibo_box_number = Mock(return_value=(1, initial))
        bot._quick_team_frame = Mock(return_value=detached)
        bot.vision.read_kibo_box_number.return_value = 1
        # 初始 3 个槽位的奇波都在第 1 屋，点击第一张暗卡后成功卸下第 0 槽
        bot.vision.read_quick_team_occupied_slots.side_effect = [{0, 1, 2}, {1, 2}, {1, 2}]
        bot.vision.read_quick_team_equipped_cards.side_effect = [
            {p1, p2, p3}, {p1, p2, p3}, {p1, p2, p3},  # 3 个槽位首轮筛查均 len(cards)==3
            {p1, p2, p3},                              # 二轮进入多卡同页暂卸
            {p2, p3}, {p2, p3},                        # 点击 p1 后连续 2 帧确认已卸下
        ]
        bot._warehouse_card_sprite = Mock(return_value=np.ones((59, 85), dtype=np.uint8))

        last, saved = bot._prepare_warehouse_scan_kibo(initial)
        self.assertIs(last, detached)
        self.assertIsNotNone(saved)
        self.assertEqual(saved.slot, 0)
        self.assertEqual(saved.box, 1)
        self.assertEqual(saved.point, p1)
        bot.ctrl.click_ref.assert_called_once_with(*p1, jitter=False, post_delay=0.45)

    def test_large_warehouse_with_two_unreadable_slots_still_updates_home_and_missing(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.capture = Mock()
        bot.ctrl = Mock()
        bot._emit_status = Mock()
        bot.target_casts = 50
        k1 = SimpleNamespace(no="1", name="小芽狐")
        k2 = SimpleNamespace(no="2", name="蓬尾狐")
        k4 = SimpleNamespace(no="4", name="焰哞哞")
        bot.vision = Mock(all_kibos=[k1, k2, k4], kibos_by_no={"1": k1, "2": k2, "4": k4})
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)

        @contextmanager
        def fake_screen():
            yield frame, False

        bot._warehouse_scan_screen = fake_screen
        bot._wait_for_kibo_box_grid = Mock(return_value=frame)
        bot._enable_kibo_box_names = Mock(return_value=frame)
        # 模拟 4 页小屋扫描，第 1 页和第 4 页各残留 1 个未识别槽位（总 unreadable=2）
        bot._turn_kibo_box_page = Mock(side_effect=[frame, frame, frame, None])
        bot._new_warehouse_reader = Mock(return_value=bot.vision)
        bot.vision.read_kibo_box_inventory.side_effect = [
            ({"1"}, set(), 1),
            ({"4"}, set(), 0),
            (set(), set(), 0),
            (set(), set(), 1),
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dex_status.json"
            bot.dex_store = DexCatalogStore(path)
            bot.dex_store.upsert_record("1", "小芽狐", owned=True)
            bot.dex_store.upsert_record("2", "蓬尾狐", owned=True)
            bot.dex_store.upsert_record("4", "焰哞哞", owned=True)
            bot.dex_store.save()

            summary = bot.scan_kibo_warehouse()
            self.assertEqual(summary["pages"], 4)
            self.assertEqual(summary["unreadable"], 2)
            self.assertEqual(summary["missing"], 1)
            self.assertEqual(summary["unresolved"], 0)
            records = DexCatalogStore(path).records
            self.assertFalse(records["4"]["missing_in_box"])
            self.assertTrue(records["2"]["missing_in_box"])

    def test_partial_warehouse_range_updates_recognized_only_without_marking_missing(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.capture = Mock()
        bot.ctrl = Mock()
        bot._emit_status = Mock()
        bot.target_casts = 50
        bot.kibo_box_start = 3
        bot.kibo_box_end = 4
        k1 = SimpleNamespace(no="1", name="小芽狐")
        k2 = SimpleNamespace(no="2", name="蓬尾狐")
        k4 = SimpleNamespace(no="4", name="焰哞哞")
        k9 = SimpleNamespace(no="9", name="彩蝶")
        bot.vision = Mock(all_kibos=[k1, k2, k4, k9], kibos_by_no={"1": k1, "2": k2, "4": k4, "9": k9})
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        started_with = []

        @contextmanager
        def fake_screen(start_box: int = 1):
            started_with.append(start_box)
            yield frame, False

        bot._warehouse_scan_screen = fake_screen
        bot._wait_for_kibo_box_grid = Mock(return_value=frame)
        bot._enable_kibo_box_names = Mock(return_value=frame)
        # 指定 3~4 屋：第 3 屋翻到第 4 屋后，不再调用向第 5 屋翻页
        bot._turn_kibo_box_page = Mock(side_effect=[frame])
        bot._new_warehouse_reader = Mock(return_value=bot.vision)
        bot.vision.read_kibo_box_inventory.side_effect = [
            ({"1", "9"}, set(), 0),
            ({"4"}, set(), 0),
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dex_status.json"
            bot.dex_store = DexCatalogStore(path)
            bot.dex_store.upsert_record("1", "小芽狐", owned=True, missing_in_box=True)
            bot.dex_store.upsert_record("2", "蓬尾狐", owned=True)
            bot.dex_store.upsert_record("4", "焰哞哞", owned=True)
            bot.dex_store.save()

            summary = bot.scan_kibo_warehouse()
            self.assertEqual(started_with, [3])
            self.assertEqual(summary["pages"], 2)
            self.assertEqual(summary["restored"], 1)
            self.assertEqual(summary["missing"], 0)
            self.assertEqual(summary["unresolved"], 1)
            bot._turn_kibo_box_page.assert_called_once()
            records = DexCatalogStore(path).records
            self.assertFalse(records["1"]["missing_in_box"])
            self.assertFalse(records["4"]["missing_in_box"])
            self.assertTrue(records["9"]["owned"])
            # 第 2 只不在第 3~4 屋内，局部扫描绝不能误标为小屋暂缺
            self.assertFalse(records["2"]["missing_in_box"])

    def test_large_warehouse_dynamic_unreadable_threshold(self):
        for total_unreadable, expect_missing in [(8, 1), (12, 0)]:
            with self.subTest(total_unreadable=total_unreadable):
                bot = AzurKiboBot.__new__(AzurKiboBot)
                bot.capture = Mock()
                bot.ctrl = Mock()
                bot._emit_status = Mock()
                bot.target_casts = 50
                bot.kibo_box_start = 0
                bot.kibo_box_end = 0
                k1 = SimpleNamespace(no="1", name="小芽狐")
                k2 = SimpleNamespace(no="2", name="蓬尾狐")
                k4 = SimpleNamespace(no="4", name="焰哞哞")
                bot.vision = Mock(all_kibos=[k1, k2, k4], kibos_by_no={"1": k1, "2": k2, "4": k4})
                frame = np.zeros((1440, 2560, 3), dtype=np.uint8)

                @contextmanager
                def fake_screen():
                    yield frame, False

                bot._warehouse_scan_screen = fake_screen
                bot._wait_for_kibo_box_grid = Mock(return_value=frame)
                bot._enable_kibo_box_names = Mock(return_value=frame)
                bot._turn_kibo_box_page = Mock(side_effect=[frame] * 19 + [None])
                bot._new_warehouse_reader = Mock(return_value=bot.vision)
                page_results = [(set(), set(), 0) for _ in range(20)]
                page_results[0] = ({"1", "4"}, set(), total_unreadable)
                bot.vision.read_kibo_box_inventory.side_effect = page_results

                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "dex_status.json"
                    bot.dex_store = DexCatalogStore(path)
                    bot.dex_store.upsert_record("1", "小芽狐", owned=True)
                    bot.dex_store.upsert_record("2", "蓬尾狐", owned=True)
                    bot.dex_store.upsert_record("4", "焰哞哞", owned=True)
                    bot.dex_store.save()

                    summary = bot.scan_kibo_warehouse()
                    self.assertEqual(summary["pages"], 20)
                    self.assertEqual(summary["missing"], expect_missing)
                    records = DexCatalogStore(path).records
                    self.assertFalse(records["4"]["missing_in_box"])
                    self.assertEqual(records["2"]["missing_in_box"], bool(expect_missing))

    def test_web_config_validates_kibo_box_range(self):
        import web_ui

        with tempfile.TemporaryDirectory() as directory:
            mgr = web_ui.BotRuntimeManager.__new__(web_ui.BotRuntimeManager)
            mgr.cfg_path = Path(directory) / "config.json"
            mgr.config = {
                "target_skill_casts": 50,
                "team_preset_number": 10,
                "kibo_box_start": 0,
                "kibo_box_end": 0,
                "show_progress_overlay": True,
                "hotkeys": {"open_team": "l", "dismount": "t", "kibo_skill": "q", "move_forward": "w", "emergency_stop": ["F10"]},
            }
            mgr.bot = SimpleNamespace(reload_config=Mock())
            mgr.running = False

            mgr.save_config({"kibo_box_start": None, "kibo_box_end": None})
            self.assertIsNone(mgr.config["kibo_box_start"])
            self.assertIsNone(mgr.config["kibo_box_end"])

            mgr.save_config({"kibo_box_start": 3, "kibo_box_end": 10})
            self.assertEqual(mgr.config["kibo_box_start"], 3)
            self.assertEqual(mgr.config["kibo_box_end"], 10)

            with self.assertRaises(ValueError):
                mgr.save_config({"kibo_box_start": 10, "kibo_box_end": 3})
            with self.assertRaises(ValueError):
                mgr.save_config({"kibo_box_start": 0, "kibo_box_end": None})
            with self.assertRaises(ValueError):
                mgr.save_config({"kibo_box_start": -1, "kibo_box_end": None})

    def test_export_diagnostic_log_includes_tail_and_sanitizes_sensitive_info(self):
        import web_ui

        with tempfile.TemporaryDirectory() as directory:
            log_dir = Path(directory)
            (log_dir / "runtime.log").write_text(
                "[12:00:00] [ERROR] path=C:\\Users\\Alice\\Desktop\\test UID:14517474266 boom\n",
                encoding="utf-8",
            )
            fake_mgr = SimpleNamespace(
                running=False,
                task_type="idle",
                live_state={"phase": "出错", "detail": "未能进入副本"},
                config={"target_skill_casts": 50, "team_preset_number": 8, "hotkeys": {"open_team": "l"}},
                bot=SimpleNamespace(
                    capture=SimpleNamespace(find_game_window=lambda: None),
                    dex_store=SimpleNamespace(records={}, last_scan_at="", last_warehouse_scan_at=""),
                ),
            )
            text = web_ui.build_diagnostic_log_text(fake_mgr, log_dir=log_dir)
            self.assertIn("星临图志助手 诊断日志", text)
            self.assertIn("C:\\Users\\<user>\\Desktop\\test", text)
            self.assertIn("UID:<hidden>", text)
            self.assertNotIn("Alice", text)
            self.assertNotIn("14517474266", text)

            with patch.object(web_ui, "get_mgr", return_value=fake_mgr), patch.object(web_ui, "LOG_DIR", log_dir):
                resp = web_ui.app.test_client().get("/api/logs/export")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("attachment;", resp.headers.get("Content-Disposition", ""))
            self.assertIn("未能进入副本", resp.data.decode("utf-8-sig"))

    def test_ridu_hub_ocr_fallback_and_dynamic_clicks(self):
        # 1. ridu_hub_center 失配时，通过高分辨率分块区域出现「塑流圜影」且左上角非关卡标题兜底识别为 RIDU_HUB
        ve = VisionEngine.__new__(VisionEngine)
        ve.ocr = object()
        ve.match_ui_template = Mock(side_effect=lambda frame, name, roi: (0.90, (100, 50)) if name == "ridu_header" else (0.20, None))
        ve.ocr_roi = Mock(side_effect=lambda frame, roi: [(1280, 740, "塑流圜影", 0.92, [])] if roi == (980, 420, 1700, 1180) else [])
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        self.assertEqual(ve.detect_screen_state(frame), ScreenState.RIDU_HUB)

        # 关卡页即使左上角标题未识别到，只要卡片带罗马数字 I/II 绝不能误判成 RIDU_HUB
        ve.ocr_roi = Mock(side_effect=lambda frame, roi: [(520, 900, "塑流圜影 l", 0.92, [])] if roi == (180, 420, 1100, 1180) else [])
        self.assertEqual(ve.detect_screen_state(frame), ScreenState.STAGE_CARDS)

        # 2. _open_fixed_dungeon_branch 动态点击 OCR 定位到的居中「塑流圜影」入口
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock(prof={"micro_break_prob": 0.0})
        bot.vision = Mock()
        bot.vision.ocr_roi.side_effect = lambda f, roi: [(1280, 740, "塑流圜影", 0.94, [])] if roi == (980, 420, 1700, 1180) else []
        hub, cards = object(), object()
        bot.wait_for_states = Mock(side_effect=[(ScreenState.RIDU_HUB, hub), (ScreenState.STAGE_CARDS, cards)])
        self.assertEqual(bot._open_fixed_dungeon_branch(), (ScreenState.STAGE_CARDS, cards))
        bot.ctrl.click_ref.assert_called_once_with(1280, 740, jitter=False, post_delay=0.40)

        # 3. 委托页「日渡尘影」带装饰前缀（如 A日渡尘影）且偏左时，分块 ROI 仍能定位并按卡片相对位置点击
        bot2 = AzurKiboBot.__new__(AzurKiboBot)
        bot2.ctrl = Mock()
        bot2.vision = Mock()
        c1, c2, h2 = object(), object(), object()
        bot2.grab_frame = Mock(side_effect=[c2, h2])
        bot2.vision.detect_screen_state.side_effect = lambda f: ScreenState.RIDU_HUB if f is h2 else ScreenState.COMMISSION_PAGE
        bot2.vision.ocr_roi.side_effect = lambda f, roi: [(1200, 700, "A日渡尘影", 0.95, [])] if roi == (1150, 560, 2100, 960) else []
        self.assertEqual(bot2._enter_ridu_from_commissions(c1), (ScreenState.RIDU_HUB, h2))
        bot2.ctrl.click_ref.assert_called_once_with(1200, 790, jitter=False, post_delay=0.65, box_w=180, box_h=170)

    def test_overworld_hud_fallback_works_when_team_hotkey_rebound_and_esc_buttons_locate_dynamically(self):
        # 1. 改过编队快捷键导致 L 徽章分数极低 (0.10) 时，右下角大世界 HUD 兜底仍应识别为 OVERWORLD
        ve = VisionEngine.__new__(VisionEngine)
        ve.ocr = object()
        ve.match_ui_template = Mock(return_value=(0.10, None))
        ve.ocr_roi = Mock(return_value=[(2400, 960, "骑乘", 0.92, []), (2400, 1020, "动作表情", 0.91, [])])
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        self.assertEqual(ve.detect_screen_state(frame), ScreenState.OVERWORLD)

        # 2. Esc 菜单按钮位置偏移时优先点击模板匹配中心点，失配则回退默认坐标
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.vision = Mock()
        bot.vision.match_ui_template.return_value = (0.88, (1520, 1295))
        self.assertEqual(
            bot._locate_esc_menu_button(frame, "esc_menu_dex_btn", (800, 1180, 2450, 1420), (1790, 1297)),
            (1520, 1295),
        )
        bot.vision.match_ui_template.return_value = (0.40, (999, 999))
        self.assertEqual(
            bot._locate_esc_menu_button(frame, "esc_menu_dex_btn", (800, 1180, 2450, 1420), (1790, 1297)),
            (1790, 1297),
        )

    def test_warehouse_scan_records_box_pages_and_equip_jumps_or_rescans_on_miss(self):
        # 1. 扫描小屋时记录每只奇波所在的页码 box_pages
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.capture = Mock()
        bot.ctrl = Mock()
        bot._emit_status = Mock()
        bot.target_casts = 50
        bot.kibo_box_start = 0
        bot.kibo_box_end = 0
        k1 = KiboMeta(no="1", sort_key=1.0, id="500001", name="小芽狐", element="木", race="", stage="", role="", special=False)
        k2 = KiboMeta(no="2", sort_key=2.0, id="500002", name="蓬尾狐", element="木", race="", stage="", role="", special=False)
        bot.vision = Mock(all_kibos=[k1, k2], kibos_by_no={"1": k1, "2": k2})
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)

        @contextmanager
        def fake_screen():
            yield frame, False

        bot._warehouse_scan_screen = fake_screen
        bot._wait_for_kibo_box_grid = Mock(return_value=frame)
        bot._enable_kibo_box_names = Mock(return_value=frame)
        bot._turn_kibo_box_page = Mock(side_effect=[frame, frame, None])
        bot._new_warehouse_reader = Mock(return_value=bot.vision)
        bot.vision.read_kibo_box_inventory.side_effect = [
            ({"1"}, set(), 0),
            ({"2"}, set(), 0),
            ({"1"}, set(), 0),
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dex_status.json"
            bot.dex_store = DexCatalogStore(path)
            bot.dex_store.upsert_record("1", "小芽狐", owned=True)
            bot.dex_store.upsert_record("2", "蓬尾狐", owned=True)
            bot.dex_store.save()

            bot.scan_kibo_warehouse()
            reloaded = DexCatalogStore(path).records
            self.assertEqual(reloaded["1"]["box_pages"], [1, 3])
            self.assertEqual(reloaded["2"]["box_pages"], [2])

            # 2. 缓存页码失效（模拟用户整理过小屋）：跳到第 5 页未命中 -> 自动重扫一次刷新到第 2 页 -> 直达第 2 页成功装备
            equip_bot = AzurKiboBot.__new__(AzurKiboBot)
            equip_bot.ctrl = Mock()
            equip_bot._emit_status = Mock()
            equip_bot.max_kibo_boxes = 20
            equip_bot.target_casts = 50
            equip_bot.auto_higher_tier = False
            equip_bot.extra_runs = 0
            equip_bot.dex_store = DexCatalogStore(path)
            equip_bot.dex_store.upsert_record("2", "蓬尾狐", owned=True, box_pages=[5])
            equip_bot.dex_store.upsert_record("1", "小芽狐", owned=True, is_completed=True, current_casts=50, displayed_target=50)
            equip_bot.vision = Mock(all_kibos=[k1, k2])
            equip_bot.vision.is_quick_team_kibo_picker.return_value = True
            equip_bot.vision.read_quick_team_equipped_cards.side_effect = [
                set(),           # 第 5 页首次检查（缓存未命中）
                set(),           # 重扫后直达第 2 页查找卡片时未装备
                {(600, 700)},    # 点击后确认暗卡已装备
            ]
            equip_bot.vision.read_quick_team_occupied_slots.return_value = {0}
            equip_bot._open_team_overview = Mock(return_value=frame)
            equip_bot._switch_to_preset_team = Mock(return_value=frame)
            equip_bot._open_quick_team = Mock(return_value=frame)
            equip_bot._fill_quick_team_characters = Mock(return_value=frame)
            equip_bot._clear_quick_team = Mock(return_value=frame)
            equip_bot._quick_team_frame = Mock(return_value=frame)
            moved_pages = []
            equip_bot._move_quick_team_to_page = Mock(side_effect=lambda f, p: (moved_pages.append(p) or f))
            equip_bot._wait_for_kibo_box_grid = Mock(return_value=frame)
            equip_bot._enable_kibo_box_names = Mock(return_value=frame)
            equip_bot._finish_quick_team = Mock(side_effect=lambda eq: eq)
            # 第 5 页空（缓存失效） -> 触发重扫更新 box_pages=[2] -> 第 2 页找到 NO.2
            equip_bot.vision.read_kibo_box_cards.side_effect = [
                [],
                [("2", 600, 700)],
            ]

            def fake_rescan(start_box=1, end_box=0):
                equip_bot.dex_store.records["2"]["box_pages"] = [2]
                return {"pages": 2, "restored": 0, "missing": 0, "unresolved": 0, "unreadable": 0}

            equip_bot.scan_kibo_warehouse = Mock(side_effect=fake_rescan)
            pending = [KiboFarmTask(meta=k2, current_casts=0, goal_casts=50, needed_runs=50)]
            equipped = equip_bot._equip_pending_from_warehouse(pending)

            self.assertEqual([t.meta.no for t in equipped], ["2"])
            self.assertEqual(moved_pages, [5, 2])
            equip_bot.scan_kibo_warehouse.assert_called_once_with(start_box=1, end_box=0)

    def test_pick_equip_start_page_continues_from_last_page_and_skips_unequippable_page_one(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        k1 = KiboMeta(no="43", sort_key=43.0, id="500043", name="木灵苞", element="木", race="", stage="", role="", special=False)
        k2 = KiboMeta(no="133", sort_key=133.0, id="500133", name="水岩灵", element="水", race="", stage="", role="", special=False)
        bot.dex_store = SimpleNamespace(records={
            "43": {"box_pages": [1, 15]},
            "133": {"box_pages": [6, 16]},
        })
        bot._last_equip_page = 6
        bot._skipped_equip_pages = {("43", 1)}
        pending = [
            KiboFarmTask(meta=k1, current_casts=0, goal_casts=50, needed_runs=50),
            KiboFarmTask(meta=k2, current_casts=0, goal_casts=50, needed_runs=50),
        ]
        start_page, expected = bot._pick_equip_start_page(pending)
        self.assertEqual(start_page, 6)
        self.assertEqual(expected, {"133"})

    def test_enter_dungeon_confirms_incomplete_team_prompt(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock(prof={"micro_break_prob": 0.0})
        bot.vision = Mock()
        bot._emit_status = Mock()
        bot.return_to_overworld = Mock()
        bot._ensure_esc_menu_open = Mock(return_value=np.zeros((10, 10, 3), dtype=np.uint8))
        bot._enter_ridu_from_commissions = Mock(return_value=(ScreenState.RIDU_HUB, np.zeros((10, 10, 3), dtype=np.uint8)))
        bot._open_fixed_dungeon_branch = Mock(return_value=(ScreenState.STAGE_CARDS, np.zeros((10, 10, 3), dtype=np.uint8)))
        bot._select_stage_preset_team = Mock(return_value=8)
        bot.wait_for_states = Mock(return_value=(ScreenState.STAGE_PREP, np.zeros((10, 10, 3), dtype=np.uint8)))
        bot.vision.ocr_roi.return_value = [(600, 720, "塑流圜影I", 0.99, None)]

        dlg_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        bot._run_one_way_transition = Mock(side_effect=[
            (ScreenState.COMMISSION_PAGE, np.zeros((10, 10, 3), dtype=np.uint8)),
            (ScreenState.STAGE_PREP, np.zeros((10, 10, 3), dtype=np.uint8)),
            (ScreenState.STAGE_PRESET_LIST, np.zeros((10, 10, 3), dtype=np.uint8)),
            (ScreenState.TEAM_EXIT_DIALOG, dlg_frame),
            (ScreenState.DUNGEON_COMBAT, np.zeros((10, 10, 3), dtype=np.uint8)),
        ])

        bot.enter_dungeon_with_preset_team()

        last_call = bot._run_one_way_transition.call_args_list[-1]
        self.assertEqual(last_call.args[1], ScreenState.TEAM_EXIT_DIALOG)
        last_call.args[3](dlg_frame)
        bot.ctrl.click_ref.assert_called_with(1677, 882, post_delay=0.8, box_w=170, box_h=38)

    def test_read_kibo_box_cards_recovers_unbadged_ocr_typo_via_sprite(self):
        vision = VisionEngine.__new__(VisionEngine)
        k112 = KiboMeta(no="112", sort_key=112.0, id="500112", name="兔耳鳐", element="水", race="", stage="", role="", special=False)
        k113 = KiboMeta(no="113", sort_key=113.0, id="500113", name="飞鳐", element="水", race="", stage="", role="", special=False)
        vision.all_kibos = [k112, k113]
        vision.kibos_by_no = {"112": k112, "113": k113}
        vision.abort_checker = None
        vision._has_kibo_status_badge = Mock(return_value=False)
        vision.ocr_line = Mock(side_effect=[("兔耳瑶", 0.62)] + [("", 0.0)] * 29)
        vision._score_box_slots_by_pixel_sprite = Mock(
            side_effect=lambda frame, meta, slots=None, grayscale=False: {(0, 0): 0.60 if meta.no == "112" else 0.30}
        )

        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        cards = vision.read_kibo_box_cards(frame, {"112"})
        self.assertEqual([(no, x, y) for no, x, y in cards], [("112", KIBO_BOX_COL_X[0] - 8, KIBO_BOX_ROW_SPRITE_Y[0])])

    def test_equip_full_traversal_empty_triggers_warehouse_rescan(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        k57 = KiboMeta(no="57", sort_key=57.0, id="500057", name="加多利", element="木", race="", stage="", role="", special=False)
        task = KiboFarmTask(meta=k57, current_casts=0, goal_casts=50, needed_runs=50)

        bot.ctrl = Mock()
        bot.vision = Mock(all_kibos=[k57])
        bot.vision.read_kibo_box_cards.return_value = []
        bot.vision.read_quick_team_equipped_cards.return_value = set()
        bot.dex_store = Mock()
        bot.dex_store.records = {"57": {"owned": True, "current_casts": 0, "box_pages": []}}
        bot.dex_store.get_pending_tasks.return_value = []
        bot.target_casts = 50
        bot.auto_higher_tier = False
        bot.extra_runs = 0
        bot.max_kibo_boxes = 20
        bot._last_equip_page = 1
        bot._skipped_equip_pages = set()
        bot._emit_status = Mock()
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        bot.vision.is_quick_team_kibo_picker.return_value = True
        bot._open_team_overview = Mock(return_value=frame)
        bot._switch_to_preset_team = Mock(return_value=frame)
        bot._open_quick_team = Mock(return_value=frame)
        bot._fill_quick_team_characters = Mock(return_value=frame)
        bot._clear_quick_team = Mock(return_value=frame)
        bot._quick_team_frame = Mock(return_value=frame)
        bot._move_quick_team_to_page = Mock(side_effect=lambda f, page: f)
        bot._wait_for_kibo_box_grid = Mock(side_effect=lambda f, page, **kw: f)
        bot._enable_kibo_box_names = Mock(side_effect=lambda f, page, **kw: f)
        bot._turn_kibo_box_page = Mock(return_value=None)
        bot._finish_quick_team = Mock(return_value=[])
        bot.scan_kibo_warehouse = Mock()

        self.assertEqual(bot._equip_pending_from_warehouse([task]), [])
        bot.scan_kibo_warehouse.assert_called_once_with(start_box=1, end_box=0)
        bot._finish_quick_team.assert_called_once_with([])

    def test_wait_for_kibo_box_grid_accepts_low_contrast_empty_slots_on_last_page(self):
        frame = np.full((1440, 2560, 3), 120, dtype=np.uint8)
        for y in KIBO_BOX_ROW_PILL_Y:
            for x in KIBO_BOX_COL_X:
                # 模拟空槽仅有一条极浅的底座边缘（约 3.5% 像素 > 20，低于旧阈值 7%）
                frame[y:y + 2, x - 35:x + 35] = 175
        edges = VisionEngine.read_kibo_box_grid_edges(frame)
        self.assertIsNotNone(edges)

    def test_semi_auto_round_skips_warehouse_equip_and_drops_empty_slot(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock(prof={"micro_break_prob": 0.0})
        bot.vision = Mock()
        bot.dex_store = Mock(records={})
        bot.target_casts = 2
        bot.extra_runs = 0
        bot.cfg = {"team_preset_number": 8}
        bot._emit_status = Mock()
        bot.enter_dungeon_with_preset_team = Mock()
        bot.return_to_overworld = Mock()
        bot._wait_for_dungeon_spawn_ready = Mock()
        bot._walk_forward_until_combat = Mock()
        bot._switch_to_character = Mock()
        # 第 1、2 轮：1、2 号位放技能成功，3 号位连续 2 轮未就绪（False）-> 第 3 轮起自动跳过 3 号位
        bot.target_casts = 3
        bot._cast_kibo_skill_verified = Mock(side_effect=[True, True, False, True, True, False, True, True])
        bot._open_pause_menu = Mock(return_value=np.zeros((10, 10, 3), dtype=np.uint8))
        bot._run_one_way_transition = Mock(return_value=(ScreenState.DUNGEON_PRE_COMBAT, np.zeros((10, 10, 3), dtype=np.uint8)))

        bot.run_semi_auto_round()

        bot.enter_dungeon_with_preset_team.assert_called_once()
        self.assertEqual(bot._cast_kibo_skill_verified.call_count, 8)
        bot.ctrl.arm_hotkeys.assert_called_once()
        bot.ctrl.disarm_hotkeys.assert_called_once()

    def test_centered_window_bounds_accounts_for_high_dpi_work_area(self):
        from core.desktop_window import _centered_window_bounds

        fake_user32 = SimpleNamespace(
            SetProcessDPIAware=Mock(),
            GetDpiForSystem=Mock(return_value=144),
        )
        with (
            patch("core.desktop_window.ctypes.windll", SimpleNamespace(user32=fake_user32)),
            patch("core.desktop_window.win32api.MonitorFromPoint", return_value=1),
            patch("core.desktop_window.win32api.GetMonitorInfo", return_value={"Work": (0, 0, 2560, 1368)}),
        ):
            bounds = _centered_window_bounds()
        self.assertEqual(bounds, {"x": 213, "y": 46, "width": 1280, "height": 820})

    def test_kibo_box_names_toggle_detects_off_state_on_1080p_upscaled_frame(self):
        frame = np.full((1440, 2560, 3), 130, dtype=np.uint8)
        x, y = 710, 1350
        # 模拟 1080p 放大后的浅灰白色左滑块（最小通道约 212，部分边缘低于 228）
        frame[y - 6:y + 7, x + 6:x + 22] = (212, 214, 216)
        frame[y - 6:y + 7, x + 29:x + 41] = (128, 132, 136)
        self.assertIs(VisionEngine.read_kibo_box_names_toggle(frame, quick=True), False)

    def test_unblock_bundled_dlls_removes_zone_identifier_ads(self):
        import os
        from core.desktop_window import unblock_bundled_dlls

        with tempfile.TemporaryDirectory() as tmp:
            dll = Path(tmp) / "_internal" / "pythonnet" / "runtime" / "Python.Runtime.dll"
            dll.parent.mkdir(parents=True, exist_ok=True)
            dll.write_bytes(b"MZ")
            ads = f"{dll}:Zone.Identifier"
            with open(ads, "w", encoding="utf-8") as fh:
                fh.write("[ZoneTransfer]\nZoneId=3\n")
            self.assertTrue(os.path.exists(ads))
            removed = unblock_bundled_dlls(Path(tmp))
            self.assertEqual(removed, 1)
            self.assertFalse(os.path.exists(ads))

    def test_page_chevrons_reject_solid_bright_background_and_guard_left_click(self):
        import cv2
        # 模拟站在雪地/强光背景下打开快捷编队：整片背景均为 248 亮白色，不应误判为存在左/右翻页箭头
        snow = np.full((1440, 2560, 3), 248, dtype=np.uint8)
        self.assertFalse(VisionEngine.has_previous_quick_team_character_page(snow))
        self.assertFalse(VisionEngine.has_previous_kibo_box(snow, quick=True))
        self.assertFalse(VisionEngine.has_next_kibo_box(snow, quick=True))

        # 画出真实的左箭头 `<`（灰色模糊底 + 白色三段折线笔画，位于 x=160..171），角色与奇波小屋均应正常识别为 True
        real_bg = np.full((1440, 2560, 3), 155, dtype=np.uint8)
        cv2.line(real_bg, (171, 879), (160, 892), (250, 250, 250), 3)
        cv2.line(real_bg, (160, 892), (171, 905), (250, 250, 250), 3)
        self.assertTrue(VisionEngine.has_previous_quick_team_character_page(real_bg))
        self.assertTrue(VisionEngine.has_previous_kibo_box(real_bg, quick=True))

        # 当处于第 1 页（左侧无 `<` 箭头）但页码偶发被误读为 11 时，_move_quick_team_to_page(1) 绝不空点左边
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = VisionEngine.__new__(VisionEngine)
        bot._confirm_kibo_box_number = Mock(return_value=(11, snow))
        self.assertIs(bot._move_quick_team_to_page(snow, 1), snow)
        bot.ctrl.click_ref.assert_not_called()

        # 当处于第 20 页（左侧有 `<` 箭头 x=160..171）回翻第 1 页时，正常连点 19 次左箭头回第 1 页
        bot._quick_team_frame = Mock(return_value=snow)
        bot._confirm_kibo_box_number = Mock(side_effect=[(20, real_bg), (1, snow)])
        self.assertIs(bot._move_quick_team_to_page(real_bg, 1), snow)
        self.assertEqual(bot.ctrl.click_ref.call_count, 19)

    def test_read_kibo_box_cards_recovers_truncated_single_char_complex_kanji_name(self):
        ve = VisionEngine.__new__(VisionEngine)
        m185 = SimpleNamespace(no="185", name="小狮鹫")
        m100 = SimpleNamespace(no="100", name="滚地犰")
        ve.all_kibos = [m185, m100]
        ve.kibos_by_no = {"185": m185, "100": m100}
        ve.abort_checker = None
        ve._has_kibo_status_badge = Mock(return_value=False)

        # 模拟「小狮鹫」位于 (1, 2) 槽位，但单行 OCR 漏掉生僻字「狮鹫」仅返回高置信度单字「小」
        def fake_ocr_line(_frame, roi):
            from core.vision import KIBO_BOX_COL_X, KIBO_BOX_ROW_PILL_Y
            if roi == (KIBO_BOX_COL_X[2] - 58, KIBO_BOX_ROW_PILL_Y[1] - 18, KIBO_BOX_COL_X[2] + 76, KIBO_BOX_ROW_PILL_Y[1] + 18):
                return ("小", 0.987)
            return ("", 0.0)

        def fake_sprite_scores(_frame, meta, slots=None, **_kwargs):
            target_slots = set(slots or ())
            if (1, 2) not in target_slots:
                return {}
            return {(1, 2): 0.573 if meta.no == "185" else 0.440}

        ve.ocr_line = fake_ocr_line
        ve._score_box_slots_by_pixel_sprite = fake_sprite_scores
        frame = np.full((1440, 2560, 3), 140, dtype=np.uint8)
        cards = ve.read_kibo_box_cards(frame, {"185"})
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0][0], "185")

    def test_read_kibo_box_number_handles_mangled_wu_char_and_page1_window_glare(self):
        import cv2
        ve = VisionEngine.__new__(VisionEngine)

        # 1. 深色底条中「屋」字贴着小房子底角被误读为「区/营/菱」时，直接从底条稳定读取，不退回半透明顶标
        for raw_title, expected in [("奇波小区1号", 1), ("奇波小营1号", 1), ("奇波小菱20号", 20)]:
            ve.ocr_line = Mock(side_effect=[(raw_title, 0.85)])
            self.assertEqual(ve.read_kibo_box_number(object(), quick=False), expected)

        # 2. 玩家自定义小屋名且第 1 页顶标 `01` 与小房子斜窗粘连误读为 `11` / `21` 时，若左侧无 `<` 且右侧有 `>`，修正回 1
        page1 = np.full((1440, 2560, 3), 150, dtype=np.uint8)
        cv2.line(page1, (2455, 879), (2466, 892), (250, 250, 250), 3)
        cv2.line(page1, (2466, 892), (2455, 905), (250, 250, 250), 3)
        for misread in ("11", "21"):
            ve.ocr_line = Mock(side_effect=[("常用坐骑", 0.92), (misread, 0.86)])
            self.assertEqual(ve.read_kibo_box_number(page1, quick=False), 1)

        # 3. 真正处于第 11 页（左右均有翻页箭头）时，保留真实读数 11
        page11 = page1.copy()
        cv2.line(page11, (105, 879), (94, 892), (250, 250, 250), 3)
        cv2.line(page11, (94, 892), (105, 905), (250, 250, 250), 3)
        ve.ocr_line = Mock(side_effect=[("常用坐骑", 0.92), ("11", 0.86)])
        self.assertEqual(ve.read_kibo_box_number(page11, quick=False), 11)

    def test_dungeon_results_templates_are_sharp_and_excluded_during_active_combat(self):
        import cv2
        # 1. 仓库中的两张副本结算模板必须具备清晰文字边缘（防止误入空白渐变色块模板）
        root = Path(__file__).resolve().parent.parent
        for tpl_name in ("dungeon_results_title.png", "dungeon_results_return.png"):
            im = cv2.imread(str(root / "assets" / "ui_templates" / tpl_name))
            self.assertIsNotNone(im, tpl_name)
            self.assertTrue(VisionEngine._template_has_sharp_edges(im), f"{tpl_name} lacks sharp UI edges")

        # 2. 只要左上角副本退出 HUD 仍在画面上，is_dungeon_results 必须返回 False
        ve = VisionEngine.__new__(VisionEngine)
        ve.match_ui_template = Mock(side_effect=lambda _f, name, _roi=None: (
            (0.92, (65, 60)) if name == "dungeon_exit_hud" else (0.95, (1800, 490))
        ))
        combat_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        self.assertFalse(ve.is_dungeon_results(combat_frame))

        # 3. _wait_for_skill_frame 偶遇单帧误判但二次复核仍为战斗界面时，不抛出 DungeonResultsReached
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.grab_frame = Mock(return_value=combat_frame)
        bot.vision = Mock()
        bot.vision.detect_screen_state.side_effect = [
            ScreenState.DUNGEON_RESULTS,
            ScreenState.DUNGEON_COMBAT,
            ScreenState.DUNGEON_COMBAT,
        ]
        bot.vision.read_downed_party_slots.return_value = set()
        self.assertIs(bot._wait_for_skill_frame(), combat_frame)


if __name__ == "__main__":
    unittest.main()
