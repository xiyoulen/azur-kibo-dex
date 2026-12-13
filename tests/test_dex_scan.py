import base64
import logging
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.bot import AzurKiboBot, DexCatalogStore
from core.vision import ScreenState, VisionEngine


class DexScanTests(unittest.TestCase):
    def test_grid_flip_waits_through_animation_without_clicking_again(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_GRID
        original = np.zeros((1440, 2560, 3), dtype=np.uint8)
        animating = np.full_like(original, 40)
        turned = np.full_like(original, 90)
        bot.grab_frame = Mock(side_effect=[original, animating, turned, turned])

        changed, frame = bot._advance_dex_grid(original)

        self.assertTrue(changed)
        self.assertIs(frame, turned)
        bot.ctrl.click_ref.assert_called_once()

    def test_title_keeps_confirmed_new_number_even_when_name_matches_an_old_entry(self):
        vision = VisionEngine.__new__(VisionEngine)
        known = SimpleNamespace(no="200A", name="星星彩狐")
        vision.kibos_by_no = {known.no: known}
        vision.match_kibo_name = Mock(return_value=(known, 0.95))
        vision.ocr_line = Mock(return_value=("NO.201 星彩狐", 0.99))
        vision.ocr_roi = Mock(return_value=[(100, 32, "NO.201 星彩狐", 0.99, None)])
        vision._read_dex_reward_progress = Mock()

        self.assertEqual(vision.parse_captured_dex_crops(object(), object()), "201")
        vision._read_dex_reward_progress.assert_not_called()

        vision.ocr_roi.return_value = [(100, 32, "NO.202 星彩狐", 0.99, None)]
        self.assertIsNone(vision.parse_captured_dex_crops(object(), object()))

    def test_catalog_saves_known_entries_with_newer_tail_and_rejects_out_of_order_records(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "dex_status.json"
            bot = AzurKiboBot.__new__(AzurKiboBot)
            bot.dex_store = DexCatalogStore(cache_path)
            bot.target_casts, bot.auto_higher_tier = 50, False
            bot.ctrl = Mock()
            bot.return_to_overworld = Mock()
            bot._emit_status = Mock()
            known = SimpleNamespace(no="200A", name="原有条目")
            bot.vision = SimpleNamespace(all_kibos=[known], kibos_by_no={known.no: known})
            progress = SimpleNamespace(
                no=known.no, is_completed=False, current_casts=12,
                displayed_target=25, reward_progress={},
            )

            def completed_jobs(*entries):
                jobs = []
                for entry in entries:
                    job = Future()
                    job.set_result((entry, None))
                    jobs.append(job)
                return jobs

            bot._capture_dex_crops_foreground = Mock(return_value=completed_jobs(progress, "200B", "201"))
            result = bot.scan_full_dex_catalog()

            self.assertEqual(result["owned"], 1)
            self.assertEqual(result["unregistered_tail"], 2)
            self.assertEqual(set(bot.dex_store.records), {known.no})
            self.assertEqual(DexCatalogStore(cache_path).records[known.no]["current_casts"], 12)
            original = cache_path.read_bytes()

            bot._capture_dex_crops_foreground.return_value = completed_jobs("201", progress)
            with self.assertRaisesRegex(RuntimeError, "未收录的编号之后"):
                bot.scan_full_dex_catalog()
            self.assertEqual(cache_path.read_bytes(), original)

    def test_dex_capture_stops_after_two_confirmed_appended_numbers(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot._emit_status = Mock()
        bot.max_dex_pages = 16
        bot.vision.kibos_by_no = {"200A": object()}
        bot.vision.read_dex_crop_title.return_value = ("200A", "已收录条目")
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_DETAIL
        bot.vision.find_unlocked_dex_grid_slots_fast.return_value = [(0, 0, 310, 340, 0.20)]
        frames = [object(), object(), object()]
        bot.vision.inspect_dex_detail_bottom_strip.side_effect = lambda frame, **_: {
            frames[0]: (610, [831]),
            frames[1]: (831, [1052]),
            frames[2]: (1052, []),
        }[frame]
        bot.open_dex_grid_from_first_page = Mock(return_value=frames[0])
        bot._click_grid_card_into_detail = Mock(return_value=frames[0])
        bot._wait_dex_detail_settled = Mock(return_value=frames[0])
        bot._wait_dex_title_changed = Mock(side_effect=[(True, frames[1]), (True, frames[2])])

        def crops(frame, **_):
            title = np.zeros((84, 520, 3), dtype=np.uint8)
            offset = frames.index(frame) * 130
            title[:, offset:offset + 130:4] = 255
            return title, None, None

        bot.vision.extract_dex_detail_crops.side_effect = crops
        jobs = [Future(), Future(), Future()]
        for job, result in zip(jobs, (object(), "201", "202")):
            job.set_result((result, None))

        self.assertEqual(bot._capture_dex_crops_foreground(Mock(side_effect=jobs)), jobs)
        self.assertEqual(bot.ctrl.click_ref.call_count, 2)
        bot.ctrl.drag_carousel_no_fling_ref.assert_not_called()

    def test_settling_detail_ignores_transition_frame(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        detail = np.zeros((1440, 2560, 3), dtype=np.uint8)
        transition, stable = detail.copy(), detail.copy()
        bot.grab_frame = Mock(side_effect=[transition, stable])
        bot.vision.detect_screen_state.side_effect = [ScreenState.UNKNOWN, ScreenState.DEX_DETAIL]

        self.assertIs(bot._wait_dex_detail_settled(detail), stable)

    def test_title_change_ignores_animation_that_settles_back_on_old_card(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_DETAIL
        old = np.zeros((1440, 2560, 3), dtype=np.uint8)
        flash, new = old.copy(), old.copy()
        flash[292:376, 85:605] = 255
        new[292:376, 85:605:2] = 120
        bot.grab_frame = Mock(side_effect=[flash, new])
        bot._wait_dex_detail_settled = Mock(side_effect=[old, new])

        switched, frame = bot._wait_dex_title_changed(old[292:376, 85:605, 0])

        self.assertTrue(switched)
        self.assertIs(frame, new)

    def test_card_switch_accepts_a_new_number_when_title_pixels_are_too_similar(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot.vision.kibos_by_no = {"23": object(), "24": object()}
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_DETAIL
        previous, switched = np.zeros((84, 520, 3), dtype=np.uint8), np.zeros((1440, 2560, 3), dtype=np.uint8)
        bot._wait_dex_title_changed = Mock(return_value=(False, switched))
        bot._wait_dex_detail_settled = Mock(return_value=switched)
        bot.vision.inspect_dex_detail_bottom_strip.return_value = (831, [1052])
        bot.vision.read_dex_crop_title.side_effect = [("23", "旧条目"), ("24", "新条目")]

        frame, number = bot._switch_dex_detail_card(
            previous, previous[:, :, 0], 610, 831, include_right_edge=False,
        )

        self.assertIs(frame, switched)
        self.assertEqual(number, "24")
        bot.ctrl.click_ref.assert_called_once()

    def test_card_switch_waits_when_border_moved_before_the_title(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot.vision.kibos_by_no = {"23": object(), "24": object()}
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_DETAIL
        previous, switched = np.zeros((84, 520, 3), dtype=np.uint8), np.zeros((1440, 2560, 3), dtype=np.uint8)
        bot._wait_dex_title_changed = Mock(side_effect=[(False, switched), (True, switched)])
        bot._wait_dex_detail_settled = Mock(return_value=switched)
        bot.vision.inspect_dex_detail_bottom_strip.return_value = (831, [1052])
        bot.vision.read_dex_crop_title.return_value = ("23", "旧条目")

        frame, _ = bot._switch_dex_detail_card(
            previous, previous[:, :, 0], 610, 831, include_right_edge=False,
        )

        self.assertIs(frame, switched)
        bot.ctrl.click_ref.assert_called_once()

    def test_dex_selected_border_ignores_gold_on_nearby_card_art(self):
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        gold = (100, 180, 225)
        cyan = (225, 225, 50)
        frame[1150:1156, 1113:1298] = gold
        frame[1150:1156, 1337:1539] = gold
        frame[1350:1357, 1376:1531] = gold
        frame[1185:1211, 1519:1546] = cyan
        frame[1185:1211, 1741:1768] = cyan

        selected, cards = VisionEngine.__new__(VisionEngine).inspect_dex_detail_bottom_strip(frame)

        self.assertIsNotNone(selected)
        self.assertEqual([x for x in cards if x > selected + 105], [1706])

    def test_opens_dex_from_icon_above_caption(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.capture = Mock()
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot.grab_frame = Mock(return_value=object())
        bot.vision.detect_screen_state.return_value = ScreenState.ESC_MENU
        bot.wait_for_states = Mock(return_value=(ScreenState.DEX_GRID, object()))

        bot.open_dex_grid_from_first_page()

        bot.ctrl.click_ref.assert_called_once_with(1790, 1297, jitter=False, post_delay=0.30)

    def test_grid_card_retries_quickly_when_original_card_is_still_visible(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        grid, detail = object(), object()
        bot.grab_frame = Mock(return_value=grid)
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_GRID
        bot.vision.find_unlocked_dex_grid_slots_fast.return_value = [(0, 0, 314, 344, 0.2)]
        bot.wait_for_states = Mock(side_effect=[(None, grid), (ScreenState.DEX_DETAIL, detail)])

        self.assertIs(bot._click_grid_card_into_detail(314, 344), detail)

        self.assertEqual(bot.ctrl.click_ref.call_count, 2)
        self.assertLess(bot.wait_for_states.call_args_list[0].kwargs["timeout"], 1.0)
        bot.ctrl.sleep.assert_not_called()

    def test_grid_card_waits_through_transition_before_clicking_again(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        transition, detail = object(), object()
        bot.grab_frame = Mock(return_value=transition)
        bot.vision.detect_screen_state.return_value = ScreenState.UNKNOWN
        bot.wait_for_states = Mock(side_effect=[(None, transition), (ScreenState.DEX_DETAIL, detail)])

        self.assertIs(bot._click_grid_card_into_detail(314, 344), detail)

        bot.ctrl.click_ref.assert_called_once()
        self.assertGreater(bot.wait_for_states.call_args_list[1].kwargs["timeout"], 1.0)

    def test_late_detail_continues_scan_and_retries_ignored_carousel_drag(self):
        rng = np.random.default_rng(0)
        first = np.zeros((1440, 2560, 3), dtype=np.uint8)
        first[1178:1308, 480:2110] = rng.integers(0, 256, (130, 1630, 3), dtype=np.uint8)
        next_card = first.copy()
        next_card[1178:1308, 480:2110] = rng.integers(0, 256, (130, 1630, 3), dtype=np.uint8)
        next_card[292:376:2, 85:605:2] = 255
        settled_frames = iter([first, first, next_card, next_card, next_card])

        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot.max_dex_pages = 1
        bot.open_dex_grid_from_first_page = Mock(return_value=first)
        bot._click_grid_card_into_detail = Mock(return_value=None)
        bot.wait_for_states = Mock(return_value=(ScreenState.DEX_DETAIL, first))
        bot._capture_dex_crops_via_grid_fallback = Mock(side_effect=AssertionError('Late detail frame sent scan back to grid'))
        bot._wait_dex_detail_settled = Mock(side_effect=lambda frame, **kwargs: frame)
        bot.grab_frame = Mock(side_effect=lambda: next(settled_frames))
        bot._emit_status = Mock()
        bot._wait_dex_title_changed = Mock(return_value=(True, next_card))
        bot.vision.detect_screen_state.return_value = ScreenState.DEX_DETAIL
        bot.vision.find_unlocked_dex_grid_slots_fast.return_value = [(0, 0, 310, 340, 0.2)]
        bot.vision.kibos_by_no = {"1": object()}
        bot.vision.read_dex_crop_title.side_effect = [("", ""), ("1", "小芽狐")]

        def inspect_strip(frame, **kwargs):
            if frame is first:
                return 610, []
            if bot.ctrl.click_ref.called:
                return 831, []
            return 610, [831]

        bot.vision.inspect_dex_detail_bottom_strip.side_effect = inspect_strip
        title = first[292:376, 85:605].copy()
        title[:, 1::4] = 255
        second_title = next_card[292:376, 85:605].copy()
        second_title[:, 3::4] = 180
        bot.vision.extract_dex_detail_crops.side_effect = lambda frame, **kwargs: (
            title if frame is first else second_title, None, None
        )

        submit_crop = Mock(side_effect=lambda *crops: Future())
        captures = bot._capture_dex_crops_foreground(submit_crop)

        self.assertEqual(len(captures), 2)
        self.assertEqual(submit_crop.call_count, 2)
        self.assertEqual(bot.vision.read_dex_crop_title.call_count, 2)
        self.assertEqual(bot.ctrl.drag_carousel_no_fling_ref.call_count, 4)

    def test_kibo_list_request_does_not_discard_in_memory_progress(self):
        with patch("logging.FileHandler", return_value=logging.NullHandler()):
            import web_ui

        with tempfile.TemporaryDirectory() as directory:
            store = DexCatalogStore(Path(directory) / "dex_status.json")
            store.upsert_record("1", "小芽狐", owned=True, current_casts=1, reward_progress={"bond": "1/5"})
            store.save()
            store.upsert_record("1", "小芽狐", owned=True, current_casts=2)
            meta = SimpleNamespace(no="1", id=1, name="小芽狐", element="木", stage=1, special=False)
            mgr = SimpleNamespace(
                bot=SimpleNamespace(dex_store=store, vision=SimpleNamespace(all_kibos=[meta])),
                live_state={}, running=True, config={},
            )

            with patch.object(web_ui, "get_mgr", return_value=mgr):
                response = web_ui.app.test_client().get("/api/kibos")

            self.assertEqual(response.get_json()["items"][0]["casts"], 2)
            self.assertEqual(response.get_json()["items"][0]["reward_progress"], {"bond": "1/5"})
            self.assertEqual(store.records["1"]["current_casts"], 2)

            store.records["1"]["missing_in_box"] = True
            mgr.live_state["current_batch"] = [{"no": "1"}]
            with patch.object(web_ui, "get_mgr", return_value=mgr):
                client = web_ui.app.test_client()
                self.assertEqual(client.get("/api/kibos").get_json()["items"][0]["status"], "active")
                self.assertEqual(client.post("/api/progress/reset", json={"mode": "missing_only"}).status_code, 409)
                mgr.running = False
                self.assertTrue(client.post("/api/progress/reset", json={"mode": "missing_only"}).get_json()["ok"])
            self.assertFalse(store.records["1"]["missing_in_box"])
            self.assertEqual(store.records["1"]["current_casts"], 2)

    def test_preview_redacts_uid_before_encoding(self):
        with patch("logging.FileHandler", return_value=logging.NullHandler()):
            import web_ui

        frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
        mgr = Mock()
        mgr.bot.capture.grab.return_value = (frame, SimpleNamespace(client_width=1280, client_height=720))
        mgr.bot.vision.detect_screen_state.return_value = ScreenState.OVERWORLD
        mgr.bot.vision.is_kibo_skill_q_ready.return_value = (False, 0)
        with patch.object(web_ui, "get_mgr", return_value=mgr):
            result = web_ui.app.test_client().get("/api/preview").get_json()

        jpeg = base64.b64decode(result["image"].split(",", 1)[1])
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(int(image[-45:, :160].max()), 0)
        self.assertEqual(int(image[250, 480].min()), 255)
        self.assertEqual(int(frame.min()), 255)

    def test_missing_record_is_unscanned_even_after_manual_edits(self):
        with patch("logging.FileHandler", return_value=logging.NullHandler()):
            import web_ui

        with tempfile.TemporaryDirectory() as directory:
            store = DexCatalogStore(Path(directory) / "dex_status.json")
            store.upsert_record("1", "小芽狐", owned=True, current_casts=4)
            store.upsert_record("2", "蓬尾狐", owned=False)
            store.dex_scan_completed = True
            store.last_scan_at = "手动编辑"
            entries = [
                SimpleNamespace(no=str(i), id=i, name=name, element="木", stage=1, special=False)
                for i, name in enumerate(("小芽狐", "蓬尾狐", "焰哞哞"), start=1)
            ]
            mgr = SimpleNamespace(
                bot=SimpleNamespace(dex_store=store, vision=SimpleNamespace(all_kibos=entries)),
                live_state={}, running=False, config={},
            )
            with patch.object(web_ui, "get_mgr", return_value=mgr):
                result = web_ui.app.test_client().get("/api/kibos").get_json()

            self.assertTrue(result["has_cache"])
            self.assertEqual([item["status"] for item in result["items"]], ["pending", "unowned", "unscanned"])

    def test_scan_starts_ocr_during_capture_and_only_publishes_complete_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache_path = root / "data" / "dex_status.json"
            old_store = DexCatalogStore(cache_path)
            old_store.upsert_record("1", "小芽狐", owned=True, current_casts=2, missing_in_box=True)
            old_store.upsert_record("2", "蓬尾狐", owned=True, current_casts=1)
            old_store.records["2"]["pasture_only"] = True
            old_store.dex_scan_completed = True
            old_store.last_scan_at = "2026-12-09 12:57:11"
            old_store.save()
            previous_cache = cache_path.read_bytes()
            migrated = DexCatalogStore(cache_path)
            tasks = migrated.get_pending_tasks(
                [SimpleNamespace(no="2")], target_casts=50, auto_higher_tier=False, extra_runs=0,
            )
            self.assertEqual([task.meta.no for task in tasks], ["2"])

            bot = AzurKiboBot.__new__(AzurKiboBot)
            bot.root_dir = root
            bot.dex_store = old_store
            bot.ctrl = Mock()
            bot.vision = Mock()
            bot.target_casts = 50
            bot.auto_higher_tier = False
            bot.return_to_overworld = Mock()
            bot._emit_status = Mock()
            first = SimpleNamespace(no="1", name="小芽狐")
            second = SimpleNamespace(no="2", name="蓬尾狐")
            bot.vision.all_kibos = [first, second]
            bot.vision.kibos_by_no = {km.no: km for km in bot.vision.all_kibos}
            progress = SimpleNamespace(no="1", is_completed=False, current_casts=4, displayed_target=10, reward_progress={"bond": "1/5"})
            second_progress = SimpleNamespace(no="2", is_completed=False, current_casts=1, displayed_target=3, reward_progress={})
            first_capture, second_capture, sprite = object(), object(), object()
            first_started = Event()

            def parse_crop(title, row):
                if title is first_capture:
                    first_started.set()
                    return progress
                return second_result

            def capture(submit_crop):
                first_started.clear()
                first_job = submit_crop(first_capture, None, sprite)
                self.assertTrue(first_started.wait(timeout=2.0), "first crop OCR must start before capture finishes")
                self.assertEqual(cache_path.read_bytes(), previous_cache)
                bot.vision.cache_auto_pixel_template_from_patch.assert_not_called()
                return [first_job, submit_crop(second_capture, None, None)]

            bot._capture_dex_crops_foreground = Mock(side_effect=capture)
            bot.vision.parse_captured_dex_crops.side_effect = parse_crop

            self.assertTrue(old_store.has_valid_cache(bot.vision.all_kibos))
            second_result = None
            with self.assertLogs("azur_kibo_bot", level="WARNING"), self.assertRaisesRegex(RuntimeError, "1 / 2"):
                bot.scan_full_dex_catalog()

            self.assertEqual(cache_path.read_bytes(), previous_cache)
            self.assertTrue(bot.dex_store.records["1"]["missing_in_box"])
            bot.vision.cache_auto_pixel_template_from_patch.assert_not_called()

            second_result = second_progress
            result = bot.scan_full_dex_catalog()

            self.assertEqual(result["owned"], 2)
            self.assertTrue(bot.dex_store.has_valid_cache(bot.vision.all_kibos))
            reloaded = DexCatalogStore(cache_path)
            self.assertEqual(reloaded.records, bot.dex_store.records)
            self.assertEqual(reloaded.records["1"]["current_casts"], 4)
            self.assertEqual(reloaded.records["1"]["reward_progress"], {"bond": "1/5"})
            self.assertTrue(reloaded.records["1"]["missing_in_box"])
            self.assertNotIn("pasture_only", reloaded.records["2"])
            bot.vision.cache_auto_pixel_template_from_patch.assert_called_once_with(sprite, "1")


if __name__ == "__main__":
    unittest.main()
