import unittest
from threading import Event
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from core.bot import AzurKiboBot, DexCatalogStore, DungeonResultsReached, KiboFarmTask, WarehouseScanKibo
from core.vision import KIBO_BOX_COL_X, KIBO_BOX_ROW_PILL_Y, KIBO_BOX_ROW_SPRITE_Y, ScreenState, VisionEngine


class WarehouseTests(unittest.TestCase):
    def test_farming_prepares_missing_catalog_and_warehouse_before_equipping(self):
        bot = self.make_bot()
        bot.target_casts = 25
        bot.auto_higher_tier = False
        bot.extra_runs = 0
        task = object()
        bot.vision.all_kibos = [object()]
        calls = []
        bot.dex_store = Mock(last_warehouse_scan_at="")
        bot.dex_store.has_valid_cache.return_value = False
        bot.dex_store.get_pending_tasks.return_value = [task]
        bot.scan_full_dex_catalog = Mock(side_effect=lambda **_: calls.append("dex"))
        bot.scan_kibo_warehouse = Mock(side_effect=lambda: calls.append("warehouse") or {"pages": 3})
        bot._equip_pending_from_warehouse = Mock(side_effect=lambda _: calls.append("equip") or [])

        bot.run(max_batches=1)

        self.assertEqual(calls, ["dex", "warehouse", "equip"])

    def test_farming_reuses_catalog_after_warehouse_scan_was_interrupted(self):
        bot = self.make_bot()
        bot.target_casts = 25
        bot.auto_higher_tier = False
        bot.extra_runs = 0
        bot.vision.all_kibos = [object()]
        bot.dex_store = Mock(last_warehouse_scan_at="")
        bot.dex_store.has_valid_cache.return_value = True
        bot.dex_store.get_pending_tasks.return_value = []
        bot.scan_full_dex_catalog = Mock()
        bot.scan_kibo_warehouse = Mock(return_value={"pages": 3})

        bot.run()

        bot.scan_full_dex_catalog.assert_not_called()
        bot.scan_kibo_warehouse.assert_called_once_with()

    def test_dungeon_defeat_retries_only_when_progress_remains(self):
        bot = self.make_bot()
        defeat, spawn, overworld = object(), object(), object()
        bot.wait_for_states = Mock(side_effect=[
            (ScreenState.DUNGEON_DEFEAT, defeat), (ScreenState.DUNGEON_PRE_COMBAT, spawn),
            (ScreenState.DUNGEON_DEFEAT, defeat), (ScreenState.OVERWORLD, overworld),
        ])
        bot._handle_dungeon_defeat(True)
        bot._handle_dungeon_defeat(False)
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(1555, 1066), (1006, 1066)])

    def test_equipped_card_with_lower_side_occluded_still_has_glowing_border(self):
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        x, y = KIBO_BOX_COL_X[0], KIBO_BOX_ROW_SPRITE_Y[0]
        cyan = (240, 228, 160)
        frame[y-25:y+24, x-77:x-63] = cyan
        frame[y-25:y+24, x+63:x+77] = cyan
        frame[y+67:y+91, x-25:x+25] = cyan
        vision = VisionEngine.__new__(VisionEngine)
        self.assertEqual(vision.read_quick_team_equipped_cards(frame), {(x-8, y)})

    def test_farming_uses_three_current_page_cards_in_display_order(self):
        bot = self.make_bot()
        bot.max_kibo_boxes = 3
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock()
        self.mock_quick_team(bot)
        bot.vision.read_kibo_box_number.return_value = 2
        bot._turn_kibo_box_page = Mock()
        tasks = [SimpleNamespace(meta=SimpleNamespace(no=str(no))) for no in (1, 4, 80)]
        bot.vision.read_kibo_box_cards.side_effect = [
            ([('80', 800, 672), ('4', 997, 672), ('1', 1191, 672)], set()),
            ([('4', 997, 672), ('1', 1191, 672)], set()),
            ([('1', 1191, 672)], set()),
        ]
        bot.vision.read_quick_team_occupied_slots.side_effect = [{0}, {0, 1}, {0, 1, 2}]
        bot.vision.read_quick_team_equipped_cards.side_effect = [set(), {(800, 672)}, {(800, 672)}, {(997, 672)}, {(997, 672)}, {(1191, 672)}]

        equipped = bot._equip_pending_from_warehouse(tasks)

        self.assertEqual(equipped, list(reversed(tasks)))
        bot._select_quick_team_slot.assert_not_called()
        self.assertEqual([c.args for c in bot.ctrl.click_ref.call_args_list], [
            (1937, 1335), (984, 392), (800, 672), (2180, 150), (997, 672), (2180, 150), (1191, 672), (2180, 150),
        ])
        bot._turn_kibo_box_page.assert_not_called()

    def test_farming_fills_remaining_slot_from_next_page(self):
        bot = self.make_bot()
        bot.max_kibo_boxes = 3
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock()
        self.mock_quick_team(bot)
        bot.vision.read_kibo_box_number.return_value = 1
        bot._turn_kibo_box_page = Mock(side_effect=[object(), None])
        tasks = [SimpleNamespace(meta=SimpleNamespace(no=str(no))) for no in (1, 4, 80)]
        bot.vision.read_kibo_box_cards.side_effect = [
            ([('80', 800, 672)], set()), ([], set()), ([('4', 997, 672)], set()), ([], set()),
        ]
        bot.vision.read_quick_team_occupied_slots.side_effect = [{0}, {0, 1}]
        bot.vision.read_quick_team_equipped_cards.side_effect = [set(), {(800, 672)}, set(), set(), {(997, 672)}, set()]

        self.assertEqual(bot._equip_pending_from_warehouse(tasks), [tasks[2], tasks[1]])
        bot._select_quick_team_slot.assert_not_called()

    def test_farming_retries_closing_panel_without_clicking_the_pet_again(self):
        bot = self.make_bot()
        bot.max_kibo_boxes = 1
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock()
        self.mock_quick_team(bot)
        task = SimpleNamespace(meta=SimpleNamespace(no='4'))
        bot.vision.read_kibo_box_cards.return_value = ([('4', 989, 672)], set())
        bot.vision.read_quick_team_occupied_slots.return_value = {0}
        bot.vision.read_quick_team_equipped_cards.side_effect = [set(), set(), set(), {(989, 672)}]

        ticks = iter(i * 0.2 for i in range(20))
        with patch('core.bot.time.perf_counter', side_effect=ticks):
            self.assertEqual(bot._equip_pending_from_warehouse([task]), [task])
        points = [call.args for call in bot.ctrl.click_ref.call_args_list]
        self.assertEqual(points.count((989, 672)), 1)
        self.assertEqual(points.count((2180, 150)), 1)
        self.assertEqual(points.count((2300, 175)), 1)

    def test_farming_returns_to_first_page_before_looking_for_candidates(self):
        bot = self.make_bot()
        bot.max_kibo_boxes = 2
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock()
        self.mock_quick_team(bot)
        bot._turn_kibo_box_page = Mock(return_value=None)
        bot.vision.read_kibo_box_number.return_value = 2
        target = SimpleNamespace(meta=SimpleNamespace(no='4'))
        first_page = object()
        bot._move_quick_team_to_page = Mock(return_value=first_page)
        bot.vision.read_kibo_box_cards.return_value = ([('4', 997, 672)], set())
        bot.vision.read_quick_team_occupied_slots.return_value = {0}
        bot.vision.read_quick_team_equipped_cards.side_effect = [set(), {(997, 672)}]

        self.assertEqual(bot._equip_pending_from_warehouse([target]), [target])
        bot._move_quick_team_to_page.assert_called_once_with(bot._quick_team_frame.return_value, 1)
        bot.vision.read_kibo_box_cards.assert_called_once_with(first_page, {'4'})
        bot._turn_kibo_box_page.assert_not_called()

    def test_farming_retries_swallowed_card_click_on_the_same_page(self):
        bot = self.make_bot()
        bot.max_kibo_boxes = 1
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock()
        self.mock_quick_team(bot)
        bot._turn_kibo_box_page = Mock(return_value=None)
        card = ('4', 989, 672)
        point = card[1:]
        bot.vision.read_kibo_box_number.return_value = 1
        bot.vision.read_kibo_box_cards.return_value = ([card], set())
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_QUICK

        def received_click():
            return sum(call.args == point for call in bot.ctrl.click_ref.call_args_list) == 2

        bot.vision.read_quick_team_occupied_slots.side_effect = lambda _: {0} if received_click() else set()
        bot.vision.read_quick_team_equipped_cards.side_effect = lambda _: {point} if received_click() else set()
        task = SimpleNamespace(meta=SimpleNamespace(no=card[0]))
        with patch('core.bot.time.perf_counter', side_effect=(i * 0.25 for i in range(300))):
            result = bot._equip_pending_from_warehouse([task])

        self.assertEqual(result, [task])
        self.assertTrue(received_click())

    def mock_quick_team(self, bot):
        bot.vision.read_quick_team_character_slots.return_value = (set(), {0, 1, 2})
        bot.vision.match_ui_template.return_value = (0.99, (1937, 1335))
        bot._quick_team_frame = Mock(return_value=object())
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_QUICK, bot._quick_team_frame.return_value))
        bot._clear_quick_team = Mock(side_effect=lambda frame: frame)
        bot._select_quick_team_slot = Mock(side_effect=lambda frame, slot, **kwargs: frame)
        bot._move_quick_team_to_page = Mock(side_effect=lambda frame, page: frame)
        bot._wait_for_kibo_box_grid = Mock(side_effect=lambda frame, page, **kwargs: frame)
        bot._finish_quick_team = Mock(side_effect=lambda equipped: equipped)

    def test_fill_quick_team_prefers_first_characters_and_only_uses_empty_slots(self):
        bot = self.make_bot()
        first, picker, updated, next_picker, complete = [object() for _ in range(5)]
        bot._quick_team_frame = Mock(side_effect=[picker, updated, updated, next_picker, complete, complete])
        bot.vision.read_quick_team_character_slots.side_effect = [
            ({0, 2}, {1}), ({2}, {0, 1}), ({2}, {0, 1}), (set(), {0, 1, 2}), (set(), {0, 1, 2}),
        ]
        bot.vision.is_quick_team_character_picker.return_value = True
        bot.vision.has_previous_quick_team_character_page.return_value = False
        bot.vision.quick_team_character_cards.return_value = [(395, 924), (787, 924), (983, 924)]

        self.assertIs(bot._fill_quick_team_characters(first), complete)
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [
            (867, 332), (395, 924), (1697, 332), (787, 924),
        ])

    def test_fill_quick_team_waits_out_transient_missing_empty_slot_after_click(self):
        bot = self.make_bot()
        first, picker, unstable, filled, next_picker, complete = [object() for _ in range(6)]
        bot._quick_team_frame = Mock(side_effect=[
            picker, unstable, unstable, filled, filled, next_picker, complete, complete,
        ])
        bot.vision.read_quick_team_character_slots.side_effect = lambda frame: {
            first: ({0, 2}, {1}), picker: ({0, 2}, {1}), unstable: (set(), {0, 1}),
            filled: ({2}, {0, 1}), next_picker: ({2}, {0, 1}), complete: (set(), {0, 1, 2}),
        }[frame]
        bot.vision.is_quick_team_character_picker.return_value = True
        bot.vision.has_previous_quick_team_character_page.return_value = False
        bot.vision.quick_team_character_cards.return_value = [(395, 710), (591, 710)]

        self.assertIs(bot._fill_quick_team_characters(first), complete)
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [
            (867, 332), (395, 710), (1697, 332), (591, 710),
        ])

    def test_quick_team_clicks_pet_when_character_picker_only_has_glow(self):
        bot = self.make_bot()
        characters, warehouse = object(), object()
        bot._quick_team_frame = Mock(return_value=warehouse)
        bot.vision.quick_team_slot_selected.return_value = True
        bot.vision.is_quick_team_kibo_picker.side_effect = [False, True]

        self.assertIs(bot._select_quick_team_slot(characters, 0), warehouse)
        bot.ctrl.click_ref.assert_called_once_with(993, 460, jitter=False, post_delay=0.32)

    def test_farming_stops_before_changing_kibos_if_any_character_slot_is_unknown(self):
        bot = self.make_bot()
        frame = object()
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock()
        bot._open_quick_team = Mock(return_value=frame)
        bot.vision.read_quick_team_character_slots.return_value = (set(), {1, 2})
        bot._clear_quick_team = Mock()

        with patch('core.bot.time.perf_counter', side_effect=[0, 11]), self.assertRaisesRegex(RuntimeError, '看不清'):
            bot._equip_pending_from_warehouse([object()])

        bot._clear_quick_team.assert_not_called()
        bot.ctrl.click_ref.assert_not_called()

    def test_quick_team_showing_names_does_not_click_the_first_slot_again(self):
        bot = self.make_bot()
        bot.max_kibo_boxes = 3
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock()
        self.mock_quick_team(bot)
        bot._turn_kibo_box_page = Mock()
        off, on = object(), object()
        bot._move_quick_team_to_page.return_value = off
        bot._move_quick_team_to_page.side_effect = None
        bot.vision.read_kibo_box_number.return_value = 1
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_QUICK
        bot.vision.read_kibo_box_names_toggle.side_effect = lambda frame, **_: frame is on
        bot.grab_frame.side_effect = [off, on]
        bot.vision.read_kibo_box_cards.return_value = ([('4', 989, 672)], set())
        bot.vision.read_quick_team_equipped_cards.side_effect = [set(), {(989, 672)}]
        bot.vision.read_quick_team_occupied_slots.return_value = {0}
        task = SimpleNamespace(meta=SimpleNamespace(no='4'))

        self.assertEqual(bot._equip_pending_from_warehouse([task]), [task])
        bot._select_quick_team_slot.assert_not_called()
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [
            (1937, 1335), (984, 392), (723, 1350), (989, 672), (2180, 150),
        ])
        bot._turn_kibo_box_page.assert_not_called()

    def test_names_switch_retries_only_after_confirming_it_is_still_off(self):
        bot = self.make_bot()
        off, fading, on = object(), object(), object()
        bot.vision.detect_screen_state.return_value = ScreenState.KIBO_BOX_GRID
        bot.vision.read_kibo_box_number.return_value = 1
        bot.vision.read_kibo_box_names_toggle.side_effect = lambda view, **_: {
            off: False, fading: None, on: True,
        }[view]
        bot._wait_for_kibo_box_grid = Mock(return_value=on)
        clicks = []

        def grab():
            if len(clicks) == 2:
                return on
            if len(clicks) == 1 and bot.grab_frame.call_count < 5:
                return fading
            return off

        bot.grab_frame.side_effect = grab
        bot.ctrl.click_ref.side_effect = lambda *point, **_: clicks.append((point, bot.grab_frame.call_count))
        with patch('core.bot.time.perf_counter', side_effect=(i * 0.25 for i in range(100))):
            self.assertIs(bot._enable_kibo_box_names(off, 1, quick=False), on)

        self.assertEqual([point for point, _ in clicks], [(1009, 1302)] * 2)
        self.assertGreaterEqual(clicks[1][1], 6)

    def test_names_switch_waits_for_late_on_signal_without_toggling_back(self):
        bot = self.make_bot()
        off, shifting, on = object(), object(), object()
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_QUICK
        bot.vision.read_kibo_box_number.return_value = 1
        bot.vision.read_kibo_box_names_toggle.side_effect = lambda view, **_: {
            off: False, shifting: None, on: True,
        }[view]
        bot.grab_frame.side_effect = [off, shifting, shifting, shifting, on]
        bot._wait_for_kibo_box_grid = Mock(return_value=on)

        with patch('core.bot.time.perf_counter', side_effect=(i * 0.9 for i in range(100))):
            self.assertIs(bot._enable_kibo_box_names(off, 1, quick=True), on)

        bot.ctrl.click_ref.assert_called_once_with(723, 1350, jitter=False, post_delay=0.35)

    def test_names_switch_never_retries_on_a_different_warehouse_page(self):
        bot = self.make_bot()
        first, second = object(), object()
        bot.vision.detect_screen_state.return_value = ScreenState.KIBO_BOX_GRID
        bot.vision.read_kibo_box_number.side_effect = lambda view: 1 if view is first else 2
        bot.vision.read_kibo_box_names_toggle.return_value = False
        bot.grab_frame.side_effect = lambda: second if bot.ctrl.click_ref.called else first

        with patch('core.bot.time.perf_counter', side_effect=(i * 0.25 for i in range(100))):
            with self.assertRaisesRegex(RuntimeError, '第 1 页奇波小屋'):
                bot._enable_kibo_box_names(first, 1, quick=False)

        bot.ctrl.click_ref.assert_called_once()

    def test_names_toggle_recognizes_both_warehouse_layouts(self):
        for quick, (x, y) in ((True, (710, 1350)), (False, (954, 1302))):
            with self.subTest(quick=quick):
                frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
                self.assertIsNone(VisionEngine.read_kibo_box_names_toggle(frame, quick=quick))
                frame[y - 6:y + 7, x + 6:x + 22] = 250
                frame[y - 6:y + 7, x + 29:x + 41] = 138
                self.assertIs(VisionEngine.read_kibo_box_names_toggle(frame, quick=quick), False)
                frame[y - 6:y + 7, x + 29:x + 41] = 250
                self.assertIsNone(VisionEngine.read_kibo_box_names_toggle(frame, quick=quick))
                frame[y - 11:y + 12, x + 46:x + 69] = (67, 190, 250)
                self.assertIs(VisionEngine.read_kibo_box_names_toggle(frame, quick=quick), True)

    def test_quick_team_clears_each_occupied_slot_by_clicking_dark_cards(self):
        bot = self.make_bot()
        bot.max_kibo_boxes = 2
        frame = object()
        self.mock_quick_team(bot)
        bot.vision.read_quick_team_occupied_slots.side_effect = [
            {0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {1, 2}, {1, 2}, {2}, {2}, set(), set(), set(),
        ]
        bot.vision.read_quick_team_equipped_cards.side_effect = [
            {(1377, 672), (989, 672), (1571, 672)}, {(1377, 672), (989, 672), (1571, 672)},
            {(989, 672), (1571, 672)}, {(1571, 672)},
        ]

        AzurKiboBot._clear_quick_team(bot, frame)

        self.assertEqual([c.args[1] for c in bot._select_quick_team_slot.call_args_list], [0, 1, 2])
        self.assertTrue(all(c.kwargs['reopen'] for c in bot._select_quick_team_slot.call_args_list))
        self.assertEqual([c.args for c in bot.ctrl.click_ref.call_args_list], [(989, 672), (989, 672), (989, 672), (1571, 672)])
        bot._move_quick_team_to_page.assert_not_called()

    def test_quick_team_page_burst_checks_remaining_distance(self):
        bot = self.make_bot()
        first, intermediate, target = object(), object(), object()
        bot._quick_team_frame = Mock(side_effect=[intermediate, target])
        bot._confirm_kibo_box_number = Mock(side_effect=[(5, first), (2, intermediate), (1, target)])

        self.assertIs(bot._move_quick_team_to_page(first, 1), target)

        self.assertEqual([c.args for c in bot.ctrl.click_ref.call_args_list], [(185, 892)] * 5)
        self.assertEqual(bot._confirm_kibo_box_number.call_count, 3)

    def test_quick_team_waits_for_dark_card_to_appear_before_unloading(self):
        bot = self.make_bot()
        self.mock_quick_team(bot)
        dark = (989, 672)
        bot.vision.read_quick_team_occupied_slots.side_effect = [{1}, {1}, set(), set()]
        bot.vision.read_quick_team_equipped_cards.side_effect = [set()] * 5 + [{dark}]

        AzurKiboBot._clear_quick_team(bot, object())

        self.assertGreater(bot.vision.read_quick_team_equipped_cards.call_count, 4)
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [dark])

    def test_equipped_grid_retries_dismissal_when_panel_still_obscures_cards(self):
        bot = self.make_bot()
        blocked, clear = object(), object()
        bot.grab_frame.side_effect = [blocked, clear, clear]
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_QUICK
        edges = np.zeros((30, 2, 2), dtype=np.int16)
        bot.vision.read_kibo_box_grid_edges.side_effect = [None, None, edges, edges]
        bot.vision.read_kibo_box_number.return_value = 1

        with patch("core.bot.time.perf_counter", side_effect=[0.0, 0.1, 0.7, 0.9]):
            self.assertIs(bot._wait_for_kibo_box_grid(blocked, 1, dismiss_panel=True), clear)

        self.assertEqual(bot.ctrl.click_ref.call_args.args, (2300, 175))

    def test_quick_team_continues_when_initial_frame_misses_second_pet(self):
        bot = self.make_bot()
        self.mock_quick_team(bot)
        occupied = iter(({0, 2}, {1, 2}, {1, 2}, {2}, {2}, set(), set(), set()))
        bot.vision.read_quick_team_occupied_slots.side_effect = lambda _: next(occupied)
        bot.vision.read_quick_team_equipped_cards.side_effect = [{(989, 672)}, {(1183, 672)}, {(1377, 672)}]

        AzurKiboBot._clear_quick_team(bot, object())

        self.assertEqual([call.args[1] for call in bot._select_quick_team_slot.call_args_list], [0, 1, 2])
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(989, 672), (1183, 672), (1377, 672)])

    def make_bot(self):
        bot = AzurKiboBot.__new__(AzurKiboBot)
        bot.ctrl = Mock()
        bot.vision = Mock()
        bot.vision.read_kibo_box_names_toggle.return_value = True
        bot.vision.read_kibo_box_pasture_slots.return_value = set()
        bot.vision.is_kibo_pasture_prompt.return_value = False
        bot.vision.is_team_blocked_by_flight.return_value = False
        bot.vision.is_flying_mount_hud.return_value = False
        bot._emit_status = Mock()
        bot.return_to_overworld = Mock()
        bot.grab_frame = Mock()
        bot.hk_team = 'l'
        bot.hk_dismount = 't'
        bot.hk_esc = 'esc'
        return bot

    def test_team_fallback_clicks_team_icon(self):
        bot = self.make_bot()
        bot.wait_for_states = Mock(side_effect=[
            (None, object()),
            (ScreenState.ESC_MENU, object()),
            (ScreenState.TEAM_OVERVIEW, object()),
        ])
        bot._switch_to_preset_team = Mock()

        bot._open_team_overview()

        bot.ctrl.click_ref.assert_called_once_with(1795, 60, jitter=False, post_delay=1.1)

    def test_preset_switch_scrolls_and_confirms_target_header(self):
        bot = self.make_bot()
        bot.cfg = {}
        overview, first_rows, last_rows, target = object(), object(), object(), object()
        bot.vision.get_current_team_header.side_effect = lambda frame: '第十小队' if frame is target else '第一小队'
        bot.vision.match_ui_template.return_value = (0.99, (2357, 62))
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_PRESET_LIST, first_rows))
        bot.grab_frame.side_effect = [last_rows, target]
        bot.vision.detect_screen_state.side_effect = [ScreenState.TEAM_PRESET_LIST, ScreenState.TEAM_OVERVIEW]
        bot.vision.read_team_preset_rows.side_effect = [{1: 280, 4: 1130}, {8: 280, 10: 848}]

        self.assertIs(bot._switch_to_preset_team(overview), target)
        bot.ctrl.drag_ref.assert_called_once()
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(2357, 62), (570, 848)])

    def test_active_team_quick_button_allows_scan_but_blocks_farming(self):
        bot = self.make_bot()
        frame, quick = object(), object()
        bot.vision.match_ui_template.return_value = (0.99, (2308, 1335))
        bot._quick_team_frame = Mock(return_value=quick)
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_QUICK, quick))

        self.assertIs(bot._open_quick_team(frame), quick)
        bot.ctrl.click_ref.assert_called_once_with(2308, 1335, jitter=False, post_delay=0.45)
        bot.ctrl.click_ref.reset_mock()
        with self.assertRaisesRegex(RuntimeError, '正在使用'):
            bot._open_quick_team(frame, allow_active=False)
        bot.ctrl.click_ref.assert_not_called()

    def test_open_quick_team_waits_for_button_after_overview_title_appears(self):
        bot = self.make_bot()
        early, ready, quick = object(), object(), object()
        bot.grab_frame.side_effect = [ready, quick]
        bot.vision.detect_screen_state.side_effect = [ScreenState.TEAM_OVERVIEW, ScreenState.TEAM_QUICK]
        bot.vision.match_ui_template.side_effect = [(0.3, (0, 0)), (0.99, (1940, 1334))]

        self.assertIs(bot._open_quick_team(early, allow_active=False), quick)

        bot.ctrl.click_ref.assert_called_once_with(1940, 1334, jitter=False, post_delay=0.45)

    def test_return_to_world_waits_through_same_page_after_esc(self):
        bot = self.make_bot()
        del bot.return_to_overworld
        menu, fading, black, world = [object() for _ in range(4)]
        bot.grab_frame.side_effect = [menu, fading, black, world]
        bot.vision.detect_screen_state.side_effect = [
            ScreenState.ESC_MENU, ScreenState.ESC_MENU, ScreenState.UNKNOWN, ScreenState.OVERWORLD,
        ]

        bot.return_to_overworld()

        self.assertEqual(bot.ctrl.press_key.call_count, 1)

    def test_preset_switch_corrects_team_nine_with_right_arrow(self):
        bot = self.make_bot()
        bot.cfg = {}
        first, drawer, ninth, tenth = object(), object(), object(), object()
        headings = {first: '第一小队', ninth: '第九小队', tenth: '第十小队'}
        bot.vision.get_current_team_header.side_effect = headings.get
        bot.vision.match_ui_template.return_value = (0.99, (2357, 62))
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_PRESET_LIST, drawer))
        bot.grab_frame.side_effect = [ninth] * 5 + [tenth]
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_OVERVIEW
        bot.vision.read_team_preset_rows.return_value = {10: 848}

        self.assertIs(bot._switch_to_preset_team(first), tenth)
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(2357, 62), (570, 848), (2405, 725)])

    def test_preset_switch_stops_when_team_header_does_not_change(self):
        bot = self.make_bot()
        bot.cfg = {}
        overview, drawer = object(), object()
        bot.vision.get_current_team_header.return_value = '第一小队 01'
        bot.vision.match_ui_template.return_value = (0.99, (2357, 62))
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_PRESET_LIST, drawer))
        bot.grab_frame.return_value = drawer
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_PRESET_LIST
        bot.vision.read_team_preset_rows.return_value = {10: 848}

        with patch('core.bot.time.perf_counter', side_effect=(i * 0.25 for i in range(300))):
            with self.assertRaisesRegex(RuntimeError, '未能跳转到 第十小队'):
                bot._switch_to_preset_team(overview)
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(2357, 62), (570, 848), (570, 848), (570, 848)])
        bot.ctrl.drag_ref.assert_not_called()

    def test_preset_arrow_retries_when_same_team_is_still_confirmed(self):
        bot = self.make_bot()
        bot.cfg = {}
        first, drawer, ninth, tenth = object(), object(), object(), object()
        bot.vision.get_current_team_header.side_effect = {
            first: '第一小队', ninth: '第九小队', tenth: '第十小队',
        }.__getitem__
        bot.vision.match_ui_template.return_value = (0.99, (2357, 62))
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_PRESET_LIST, drawer))
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_OVERVIEW
        bot.vision.read_team_preset_rows.return_value = {10: 848}
        arrow = (2405, 725)
        arrow_clicks = lambda: sum(call.args == arrow for call in bot.ctrl.click_ref.call_args_list)
        bot.grab_frame.side_effect = lambda: tenth if arrow_clicks() >= 2 else ninth

        with patch('core.bot.time.perf_counter', side_effect=(i * 0.25 for i in range(300))):
            self.assertIs(bot._switch_to_preset_team(first), tenth)

        self.assertEqual(arrow_clicks(), 2)

    def test_stage_preset_scrolls_back_to_configured_team_instead_of_team_ten(self):
        bot = self.make_bot()
        bot.cfg = {'team_preset_number': 2, 'team_preset_name': '第二小队'}
        last_rows, first_rows = object(), object()
        bot.grab_frame.return_value = first_rows
        bot.vision.detect_screen_state.return_value = ScreenState.STAGE_PRESET_LIST
        bot.vision.read_team_preset_rows.side_effect = [{8: 402, 9: 686, 10: 968}, {1: 280, 2: 564, 3: 847}, {2: 564}]
        bot.vision.is_stage_preset_row_selected.side_effect = [False, True]
        bot.wait_for_states = Mock(side_effect=[(ScreenState.STAGE_PRESET_LIST, first_rows), (ScreenState.STAGE_PREP, object())])

        self.assertEqual(bot._select_stage_preset_team(last_rows), 2)
        bot.ctrl.drag_ref.assert_called_once_with(570, 385, 570, 925, post_delay=0.36)
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(993, 564), (2490, 58)])

    def test_stage_preset_already_selected_only_returns(self):
        bot = self.make_bot()
        bot.cfg = {'team_preset_number': 2}
        bot.vision.read_team_preset_rows.return_value = {2: 564}
        bot.vision.is_stage_preset_row_selected.return_value = True
        bot.wait_for_states = Mock(return_value=(ScreenState.STAGE_PREP, object()))

        self.assertEqual(bot._select_stage_preset_team(object()), 2)
        bot.ctrl.click_ref.assert_called_once_with(2490, 58, jitter=False, post_delay=0.35)

    def test_team_hotkey_dismounts_once_after_flight_blocks_opening(self):
        bot = self.make_bot()
        bot.reload_config({'hotkeys': {'dismount': 'f8'}})
        flying, on_foot, team = object(), object(), object()
        bot.grab_frame.side_effect = [flying, flying, on_foot, team]
        bot.vision.detect_screen_state.return_value = ScreenState.OVERWORLD
        bot.vision.is_team_blocked_by_flight.side_effect = lambda frame: frame is flying
        bot.vision.is_flying_mount_hud.side_effect = lambda frame: frame is flying
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_OVERVIEW, team))

        self.assertIs(bot._open_team_overview(), team)
        self.assertEqual([call.args[0] for call in bot.ctrl.press_key.call_args_list], ['l', 'f8', 'l'])
        self.assertEqual(bot.ctrl.press_key.call_args_list[1].kwargs['hold'], 0.08)

    def test_farming_stops_before_selecting_a_different_stage(self):
        bot = self.make_bot()
        cards = object()
        bot._enter_ridu_from_commissions = Mock(return_value=(ScreenState.RIDU_HUB, object()))
        transitions = iter([
            (ScreenState.ESC_MENU, object()),
            (ScreenState.COMMISSION_PAGE, object()),
            (ScreenState.RIDU_HUB, object()),
            (ScreenState.STAGE_CARDS, cards),
        ])
        bot.wait_for_states = Mock(side_effect=lambda *args, **kwargs: next(transitions, (ScreenState.STAGE_CARDS, cards)))
        bot.grab_frame.return_value = cards
        bot.vision.detect_screen_state.return_value = ScreenState.STAGE_CARDS
        bot.vision.ocr_roi.return_value = [
            (480, 1050, '塑流圆影II', 0.98, None),
            (990, 1158, '汐变圜影I', 0.98, None),
        ]

        with patch('core.bot.time.perf_counter', side_effect=(i * 0.25 for i in range(300))):
            with self.assertRaisesRegex(RuntimeError, '找不到「塑流圜影 I」'):
                bot.enter_dungeon_with_preset_team()
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(2262, 1145), (520, 780)])

    def test_warehouse_detach_waits_for_the_empty_slot_after_one_click(self):
        bot = self.make_bot()
        self.mock_quick_team(bot)
        point = (989, 672)
        frame = object()
        still_equipped, empty = object(), object()
        bot._quick_team_frame.side_effect = [still_equipped, still_equipped, empty, empty]
        bot._confirm_kibo_box_number = Mock(return_value=(5, frame))
        bot.vision.read_kibo_box_number.return_value = 5
        bot.vision.read_quick_team_occupied_slots.side_effect = lambda current: set() if current is empty else {0}
        bot.vision.read_quick_team_equipped_cards.side_effect = lambda current: set() if current is empty else {point}
        bot._warehouse_card_sprite = Mock(return_value=np.ones((59, 85), dtype=np.uint8))

        last, saved = bot._prepare_warehouse_scan_kibo(frame)

        self.assertIs(last, empty)
        self.assertEqual(saved.point, point)
        bot.ctrl.click_ref.assert_called_once_with(*point, jitter=False, post_delay=0.45)

    def test_dungeon_branch_retries_swallowed_click_only_when_back_on_hub(self):
        bot = self.make_bot()
        hub, cards = object(), object()
        bot.wait_for_states = Mock(side_effect=[
            (ScreenState.RIDU_HUB, hub), (None, hub),
            (ScreenState.RIDU_HUB, hub), (ScreenState.STAGE_CARDS, cards),
        ])
        self.assertEqual(bot._open_fixed_dungeon_branch(), (ScreenState.STAGE_CARDS, cards))
        self.assertEqual([call.args for call in bot.ctrl.click_ref.call_args_list], [(520, 780), (520, 780)])

    def test_ridu_commission_waits_for_card_to_stop_moving(self):
        bot = self.make_bot()
        closed, black, moving, settled, hub = [object() for _ in range(5)]
        bot.grab_frame.side_effect = [closed, black, moving, settled, settled, hub]
        bot.vision.detect_screen_state.side_effect = lambda view: {
            black: ScreenState.UNKNOWN, hub: ScreenState.RIDU_HUB,
        }.get(view, ScreenState.COMMISSION_PAGE)
        bot.vision.ocr_roi.side_effect = lambda view, _: {
            closed: [(1465, 1387, '星协集会', 0.99, [])],
            moving: [(2232, 723, '日渡尘影', 0.98, [])],
            settled: [(2248, 725, '日渡尘影', 0.98, [])],
        }.get(view, [])
        clicked = []
        bot.ctrl.click_ref.side_effect = lambda *point, **_: clicked.append((point, bot.grab_frame.call_count))

        self.assertEqual(bot._enter_ridu_from_commissions(closed), (ScreenState.RIDU_HUB, hub))

        self.assertEqual(clicked, [((1465, 1387), 1), ((2180, 830), 5)])

    def test_ridu_commission_retries_each_control_only_when_it_is_visible(self):
        bot = self.make_bot()
        closed, ready, hub = [object() for _ in range(3)]
        clicks = []
        bot.ctrl.click_ref.side_effect = lambda *point, **_: clicks.append(point)
        bot.grab_frame.side_effect = lambda: (
            hub if clicks.count((2180, 830)) == 2 else
            ready if clicks.count((1465, 1387)) == 2 else closed
        )
        bot.vision.detect_screen_state.side_effect = lambda view: (
            ScreenState.RIDU_HUB if view is hub else ScreenState.COMMISSION_PAGE
        )
        bot.vision.ocr_roi.side_effect = lambda view, _: {
            closed: [(1465, 1387, '星协集会', 0.99, [])],
            ready: [(2248, 725, '日渡尘影', 0.98, [])],
        }.get(view, [])

        with patch('core.bot.time.perf_counter', side_effect=(i * 0.25 for i in range(150))):
            self.assertEqual(bot._enter_ridu_from_commissions(closed), (ScreenState.RIDU_HUB, hub))

        self.assertEqual(clicks, [(1465, 1387)] * 2 + [(2180, 830)] * 2)

    def test_dungeon_waits_for_stage_title_after_start_button_has_appeared(self):
        bot = self.make_bot()
        esc, commission, hub, cards, early, prep, drawer, spawn = [object() for _ in range(8)]
        bot._enter_ridu_from_commissions = Mock(return_value=(ScreenState.RIDU_HUB, hub))
        bot.grab_frame.side_effect = [esc, commission, hub, cards, early, prep, drawer, prep, spawn]
        bot.vision.detect_screen_state.side_effect = {
            esc: ScreenState.ESC_MENU,
            commission: ScreenState.COMMISSION_PAGE,
            hub: ScreenState.RIDU_HUB,
            cards: ScreenState.STAGE_CARDS,
            early: ScreenState.STAGE_PREP,
            prep: ScreenState.STAGE_PREP,
            drawer: ScreenState.STAGE_PRESET_LIST,
            spawn: ScreenState.DUNGEON_PRE_COMBAT,
        }.__getitem__
        bot.vision.ocr_roi.side_effect = lambda frame, _: [(400, 1000, '塑流圆影I', 0.98, None)] if frame is cards else []
        bot.vision.ocr_line.side_effect = lambda frame, _: ('塑流圆影I' if frame is prep else '', 0.99)
        bot._select_stage_preset_team = Mock(return_value=10)

        bot.enter_dungeon_with_preset_team()

        clicks = [item.args for item in bot.ctrl.click_ref.call_args_list]
        self.assertEqual(clicks.count((400, 780)), 1)
        self.assertEqual(clicks[-2:], [(1572, 1207), (2021, 1207)])
        bot.ctrl.drag_ref.assert_not_called()
        bot._select_stage_preset_team.assert_called_once_with(drawer)

    def test_transition_does_not_reclick_when_target_appears_during_recheck(self):
        bot = self.make_bot()
        source, transition, target = object(), object(), object()
        bot.wait_for_states = Mock(side_effect=[(None, transition), (ScreenState.STAGE_PREP, target)])
        click = Mock()

        self.assertEqual(bot._run_one_way_transition(
            source, ScreenState.STAGE_CARDS, {ScreenState.STAGE_PREP}, click, timeout=2.0,
        ), (ScreenState.STAGE_PREP, target))
        click.assert_called_once_with(source)

    def test_clear_mid_round_reenters_and_retries_only_unconfirmed_slots(self):
        bot = self.make_bot()
        bot.ctrl.prof = {'micro_break_prob': 0}
        bot._wait_for_dungeon_spawn_ready = Mock()
        bot._walk_forward_until_combat = Mock()
        bot._switch_to_character = Mock()
        bot._cast_kibo_skill_verified = Mock(side_effect=[True, DungeonResultsReached, True, True])
        bot._open_pause_menu = Mock(side_effect=DungeonResultsReached)
        bot._return_from_dungeon_results = Mock()
        bot.enter_dungeon_with_preset_team = Mock()
        bot.wait_for_states = Mock(return_value=(ScreenState.OVERWORLD, object()))
        bot.dex_store = Mock(records={str(i): {} for i in range(3)})
        tasks = [KiboFarmTask(SimpleNamespace(no=str(i), name=f'奇波{i}'), 24, 25, 1) for i in range(3)]

        bot.run_dungeon_skill_loop(tasks)

        self.assertEqual([c.args[0] for c in bot._cast_kibo_skill_verified.call_args_list], [0, 1, 1, 2])
        self.assertEqual([task.current_casts for task in tasks], [25, 25, 25])
        self.assertEqual(bot._return_from_dungeon_results.call_count, 2)
        bot.enter_dungeon_with_preset_team.assert_called_once_with(current_batch=tasks)
        bot.ctrl.click_ref.assert_not_called()

    def test_results_clicks_verified_return_and_waits_for_exit(self):
        bot = self.make_bot()
        results = object()
        bot.wait_for_states = Mock(side_effect=[(ScreenState.DUNGEON_RESULTS, results), (ScreenState.STAGE_CARDS, object())])
        bot.vision.is_dungeon_results.return_value = True
        bot.vision.match_dungeon_results_return.return_value = (0.99, (1687, 1259))

        bot._return_from_dungeon_results()

        bot.ctrl.click_ref.assert_called_once_with(1687, 1259, jitter=False, post_delay=0.45)
        self.assertIn(ScreenState.STAGE_CARDS, bot.wait_for_states.call_args.args[0])

    def test_pasture_label_applies_to_its_slot_only(self):
        vision = VisionEngine.__new__(VisionEngine)
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        y = KIBO_BOX_ROW_SPRITE_Y[0]
        left, right = KIBO_BOX_COL_X[:2]
        vision.ocr_roi = Mock(return_value=[(left, y, '家 园 中', .95, None), (right, y, '牧场适性', .95, None)])
        cards = [(0, 0, left, y, 1.0, 'OCR'), (0, 1, right, y, 1.0, 'OCR')]
        self.assertEqual(vision.read_kibo_box_pasture_slots(frame, cards), {(0, 0)})

    def test_home_badge_protects_slot_without_readable_text(self):
        vision = VisionEngine.__new__(VisionEngine)
        vision.ocr_roi = Mock(return_value=[])
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        left, right = KIBO_BOX_COL_X[:2]
        y = KIBO_BOX_ROW_PILL_Y[0]
        for x in (left, right):
            frame[y - 28 : y - 9, x - 72 : x + 53] = (224, 212, 195)
        frame[y - 24 : y - 14, left - 49 : left - 38] = (165, 125, 85)
        cards = [(0, 0, left, y, 0.68, 'Sprite'), (0, 1, right, y, 1.0, 'OCR')]

        self.assertEqual(vision.read_kibo_box_pasture_slots(frame, cards), {(0, 0)})

    def test_visible_next_arrow_with_stalled_page_is_an_error(self):
        bot = self.make_bot()
        frame = object()
        bot.grab_frame.return_value = frame
        bot.wait_for_states = Mock(return_value=(ScreenState.KIBO_BOX_GRID, frame))
        bot.vision.detect_screen_state.return_value = ScreenState.KIBO_BOX_GRID
        bot.vision.read_kibo_box_number.return_value = 2
        bot.vision.has_next_kibo_box.return_value = True

        ticks = iter(i * 0.5 for i in range(80))
        with patch('core.bot.time.perf_counter', side_effect=ticks), self.assertRaisesRegex(RuntimeError, '从奇波小屋 2 翻到 3'):
            bot._turn_kibo_box_page(frame, 2, step=1)

        self.assertEqual(bot.ctrl.click_ref.call_count, 3)

    def test_quick_team_page_transition_waits_for_late_page_number_after_one_click(self):
        bot = self.make_bot()
        old, new = object(), object()
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_QUICK, old))
        bot.grab_frame.side_effect = [old, old, new, new, new]
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_QUICK
        bot.vision.read_kibo_box_number.side_effect = [1, 1, 1, None, 2, 2]

        self.assertIs(bot._turn_kibo_box_page(old, 1, step=1, quick=True), new)
        bot.ctrl.click_ref.assert_called_once()

    def test_warehouse_retries_swallowed_arrow_click_on_confirmed_old_page(self):
        bot = self.make_bot()
        old, new = object(), object()
        bot.wait_for_states = Mock(return_value=(ScreenState.KIBO_BOX_GRID, old))
        bot._confirm_kibo_box_number = Mock(return_value=(2, old))
        bot.grab_frame.side_effect = lambda: new if bot.ctrl.click_ref.call_count >= 2 else old
        bot.vision.detect_screen_state.return_value = ScreenState.KIBO_BOX_GRID
        bot.vision.read_kibo_box_number.side_effect = lambda frame: 2 if frame is old else 3
        bot.vision.has_next_kibo_box.return_value = True
        ticks = iter(i * 0.5 for i in range(80))

        with patch('core.bot.time.perf_counter', side_effect=ticks):
            self.assertIs(bot._turn_kibo_box_page(old, 2, step=1), new)

        self.assertEqual(bot.ctrl.click_ref.call_count, 2)

    def test_quick_team_does_not_click_if_target_page_already_arrived(self):
        bot = self.make_bot()
        new = object()
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_QUICK, new))
        bot.grab_frame.return_value = new
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_QUICK
        bot.vision.read_kibo_box_number.return_value = 2

        self.assertIs(bot._turn_kibo_box_page(object(), 1, step=1, quick=True), new)
        bot.ctrl.click_ref.assert_not_called()

    def test_warehouse_turn_reuses_verified_page_and_checks_arrival(self):
        bot = self.make_bot()
        old, new = object(), object()
        bot.wait_for_states = Mock(return_value=(ScreenState.TEAM_QUICK, old))
        bot.grab_frame.side_effect = [old, new, new]
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_QUICK
        bot.vision.read_kibo_box_number.side_effect = [1, 1, 2, 2]
        bot._confirm_kibo_box_number = Mock()

        self.assertIs(bot._turn_kibo_box_page(old, 1, step=1, quick=True, verified=True), new)
        bot._confirm_kibo_box_number.assert_not_called()
        bot.ctrl.click_ref.assert_called_once_with(2374, 892, jitter=False, post_delay=0.04)

    def test_warehouse_page_two_is_reconfirmed_after_transient_read_of_21(self):
        bot = self.make_bot()
        frame = object()
        bot.wait_for_states = Mock(return_value=(ScreenState.KIBO_BOX_GRID, frame))
        bot.grab_frame.return_value = frame
        bot.vision.detect_screen_state.return_value = ScreenState.KIBO_BOX_GRID
        bot.vision.read_kibo_box_number.side_effect = [21, 2, 2, 3, 3]

        self.assertIs(bot._turn_kibo_box_page(frame, 2, step=1), frame)
        bot.ctrl.click_ref.assert_called_once()

    def test_open_warehouse_waits_for_initial_page_to_settle_before_rewinding(self):
        bot = self.make_bot()
        frame = object()
        bot._open_team_kibo_slot = Mock(return_value=frame)
        bot.grab_frame.return_value = frame
        bot.vision.detect_screen_state.return_value = ScreenState.KIBO_BOX_GRID
        bot.vision.read_kibo_box_number.side_effect = [2, 21, 21]
        bot._turn_kibo_box_page = Mock(return_value=frame)

        self.assertIs(bot._open_kibo_box_page(0, 20), frame)
        bot._turn_kibo_box_page.assert_called_once_with(frame, 21, step=-1)

    def test_open_warehouse_expands_lower_right_arrow_before_rewinding_to_first_page(self):
        bot = self.make_bot()
        collapsed, grid = object(), object()
        bot._open_team_kibo_slot = Mock(return_value=collapsed)
        bot.vision.detect_screen_state.return_value = ScreenState.TEAM_SLOT_VIEW
        bot.vision.match_ui_template.return_value = (0.99, (2172, 1305))
        bot.wait_for_states = Mock(return_value=(ScreenState.KIBO_BOX_GRID, grid))
        bot._confirm_kibo_box_number = Mock(return_value=(3, grid))
        bot._turn_kibo_box_page = Mock(return_value=grid)

        self.assertIs(bot._open_kibo_box_page(1, 1), grid)
        bot.ctrl.click_ref.assert_called_once_with(2172, 1305, jitter=False, post_delay=0.40)
        bot._confirm_kibo_box_number.assert_called_once_with(grid)
        self.assertEqual([call.args[1] for call in bot._turn_kibo_box_page.call_args_list], [3, 2])

    def test_inventory_identifies_covered_home_pet_without_a_same_page_copy(self):
        vision = VisionEngine.__new__(VisionEngine)
        vision.all_kibos = [SimpleNamespace(no='1', name='小芽狐'), SimpleNamespace(no='4', name='焰哞哞')]
        vision.kibos_by_no = {pet.no: pet for pet in vision.all_kibos}
        vision.abort_checker = None
        vision.ocr_line = Mock(return_value=('', 0))
        vision.ocr_roi = Mock(return_value=[(KIBO_BOX_COL_X[0], KIBO_BOX_ROW_PILL_Y[0], '家园中', 0.99, None)])
        vision._score_box_slots_by_pixel_sprite = Mock(side_effect=lambda frame, pet, slots: {(0, 0): 0.84 if pet.no == '4' else 0.55})

        frame = np.full((1440, 2560, 3), 150, dtype=np.uint8)
        self.assertEqual(vision.read_kibo_box_inventory(frame), (set(), {'4'}, set(), 0))

    def test_warehouse_waits_for_all_slots_and_stable_grid_before_capture(self):
        bot = self.make_bot()
        bot.vision.read_kibo_box_grid_edges.side_effect = VisionEngine.read_kibo_box_grid_edges
        bot.vision.read_kibo_box_number.return_value = 2
        blank = np.zeros((1440, 2560, 3), dtype=np.uint8)
        settled = blank.copy()
        for y in KIBO_BOX_ROW_PILL_Y:
            for x in KIBO_BOX_COL_X:
                settled[y:y + 24:2, x - 25:x + 25] = 200
        incomplete = settled.copy()
        incomplete[1100:] = 0
        moving = np.roll(settled, 1, axis=0)
        bot.grab_frame = Mock(side_effect=[blank, incomplete, moving, settled, settled])

        self.assertIs(bot._wait_for_kibo_box_grid(blank, 2), settled)
        self.assertEqual(bot.grab_frame.call_count, 5)
        bot.vision.read_kibo_box_number.assert_called_once_with(settled, quick=True)

    def test_warehouse_scan_reads_every_page_and_updates_all_owned_without_equipping(self):
        bot = self.make_bot()
        bot.capture = Mock()
        bot.max_kibo_boxes = 1
        overview = object()
        bot._open_team_overview = Mock(return_value=overview)
        bot._switch_to_preset_team = Mock(return_value=overview)
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        bot.vision.find_team_empty_kibo.return_value = (503, 780)
        bot.vision.read_quick_team_character_slots.return_value = (set(), {0, 1, 2})
        bot._open_kibo_box_page = Mock(return_value=frame)
        quick = object()
        bot._open_quick_team = Mock(return_value=quick)
        bot._leave_warehouse_quick_team = Mock(return_value=overview)
        bot._wait_for_kibo_box_grid = Mock(side_effect=lambda frame, _, **kwargs: frame)
        bot._new_warehouse_reader = Mock(return_value=bot.vision)
        started, proceed = Event(), Event()

        def read_first(snapshot):
            started.set()
            if not proceed.wait(2):
                raise AssertionError('Scanner waited for OCR before trying to turn the page.')
            return {'1'}, set(), set(), 0

        def turn_first(*args, **kwargs):
            self.assertTrue(started.wait(2))
            return frame

        def read_second(snapshot):
            proceed.set()
            return set(), {'4'}, set(), 0

        bot._turn_kibo_box_page = Mock(side_effect=lambda *a, **kw: turn_first() if a[1] == 1 else None)
        reads = iter((read_first, read_second))
        bot.vision.read_kibo_box_inventory.side_effect = lambda shot: next(reads)(shot)
        with TemporaryDirectory() as directory, patch('core.bot.os.cpu_count', return_value=8):
            path = Path(directory) / 'dex_status.json'
            bot.dex_store = DexCatalogStore(path)
            bot.dex_store.upsert_record('1', '小芽狐', owned=True, current_casts=12, missing_in_box=True)
            bot.dex_store.upsert_record('2', '蓬尾狐', owned=True, current_casts=3)
            bot.dex_store.upsert_record('3', '奇波3', owned=False)
            bot.dex_store.upsert_record('4', '焰哞哞', owned=True)

            self.assertEqual(bot.scan_kibo_warehouse(), {
                'pages': 2, 'restored': 1, 'missing': 1, 'home': 1, 'unresolved': 0, 'unreadable': 0,
            })

            records = DexCatalogStore(path).records
            self.assertFalse(records['1']['missing_in_box'])
            self.assertEqual(records['1']['current_casts'], 12)
            self.assertTrue(records['2']['missing_in_box'])
            self.assertEqual(records['2']['current_casts'], 3)
            self.assertTrue(records['4']['pasture_only'])
            self.assertFalse(records['3']['owned'])
            bot.ctrl.click_ref.assert_not_called()
            bot._switch_to_preset_team.assert_called_once_with(overview)
            bot._open_quick_team.assert_called_once_with(overview, allow_active=False)
            bot._leave_warehouse_quick_team.assert_called_once_with(quick, confirm=False)
            bot._open_kibo_box_page.assert_called_once_with(0, 1)
            self.assertFalse(bot._turn_kibo_box_page.call_args.kwargs["quick"])
            bot.return_to_overworld.assert_called_once_with()

    def test_warehouse_scan_restores_temporary_slot_after_capture_error(self):
        bot = self.make_bot()
        overview, quick, grid = object(), object(), object()
        saved = WarehouseScanKibo(1, 5, (407, 672), {0, 1}, np.ones((59, 85), dtype=np.uint8))
        bot._open_team_overview = Mock(return_value=overview)
        bot._switch_to_preset_team = Mock(return_value=overview)
        bot._open_quick_team = Mock(return_value=quick)
        bot.vision.read_quick_team_character_slots.return_value = (set(), {0, 1, 2})
        bot._prepare_warehouse_scan_kibo = Mock(return_value=(quick, saved))
        bot._leave_warehouse_quick_team = Mock(return_value=overview)
        bot._find_warehouse_scan_entrance = Mock(return_value=None)
        bot.vision.find_team_empty_kibo.return_value = (1158, 780)
        bot._open_kibo_box_page = Mock(return_value=grid)
        bot._restore_warehouse_scan_kibo = Mock()

        with self.assertRaisesRegex(RuntimeError, "翻页失败"):
            with bot._warehouse_scan_screen() as (frame, quick_layout):
                self.assertIs(frame, grid)
                self.assertFalse(quick_layout)
                raise RuntimeError("翻页失败")

        bot._leave_warehouse_quick_team.assert_called_once_with(quick, confirm=True)
        bot._restore_warehouse_scan_kibo.assert_called_once_with(saved)

    def test_warehouse_scan_returns_to_overworld_without_reequipping_after_capture(self):
        bot = self.make_bot()
        overview, quick, grid = object(), object(), object()
        saved = WarehouseScanKibo(1, 5, (407, 672), {0, 1}, np.ones((59, 85), dtype=np.uint8))
        bot._open_team_overview = Mock(return_value=overview)
        bot._switch_to_preset_team = Mock(return_value=overview)
        bot._open_quick_team = Mock(return_value=quick)
        bot.vision.read_quick_team_character_slots.return_value = (set(), {0, 1, 2})
        bot._prepare_warehouse_scan_kibo = Mock(return_value=(quick, saved))
        bot._leave_warehouse_quick_team = Mock(return_value=overview)
        bot._find_warehouse_scan_entrance = Mock(return_value=None)
        bot.vision.find_team_empty_kibo.return_value = (1158, 780)
        bot._open_kibo_box_page = Mock(return_value=grid)
        bot._restore_warehouse_scan_kibo = Mock()

        with bot._warehouse_scan_screen() as (frame, quick_layout):
            self.assertIs(frame, grid)
            self.assertFalse(quick_layout)

        bot._leave_warehouse_quick_team.assert_called_once_with(quick, confirm=True)
        bot.return_to_overworld.assert_called_once_with()
        bot._restore_warehouse_scan_kibo.assert_not_called()

    def test_warehouse_fills_roles_on_configured_team_before_using_empty_kibo_slot(self):
        bot = self.make_bot()
        initial, target, quick, filled, committed, grid = [object() for _ in range(6)]
        bot._open_team_overview = Mock(return_value=initial)
        bot._switch_to_preset_team = Mock(return_value=target)
        bot._open_quick_team = Mock(return_value=quick)
        bot.vision.read_quick_team_character_slots.return_value = ({0, 2}, {1})
        bot.vision.read_quick_team_occupied_slots.return_value = {1}
        bot._fill_quick_team_characters = Mock(return_value=filled)
        bot._leave_warehouse_quick_team = Mock(return_value=committed)
        bot._find_warehouse_scan_entrance = Mock(side_effect=[None, 0])
        bot._open_kibo_box_page = Mock(return_value=grid)

        with bot._warehouse_scan_screen() as (frame, quick_layout):
            self.assertIs(frame, grid)
            self.assertFalse(quick_layout)

        bot._switch_to_preset_team.assert_called_once_with(initial)
        bot._open_quick_team.assert_called_once_with(target, allow_active=False)
        bot._fill_quick_team_characters.assert_called_once_with(quick, empty={0, 2})
        bot._leave_warehouse_quick_team.assert_called_once_with(filled, confirm=True)
        bot._open_kibo_box_page.assert_called_once_with(0, 1)

    def test_warehouse_stops_if_configured_team_cannot_be_confirmed(self):
        bot = self.make_bot()
        bot._open_team_overview = Mock()
        bot._switch_to_preset_team = Mock(side_effect=RuntimeError("未找到目标小队"))
        bot._open_quick_team = Mock()

        with self.assertRaisesRegex(RuntimeError, "未找到目标小队"), bot._warehouse_scan_screen():
            self.fail("扫描只能从目标小队开始")

        bot._open_quick_team.assert_not_called()

    def test_warehouse_waits_for_overview_controls_after_confirming_new_characters(self):
        bot = self.make_bot()
        overview, quick, filled, transition, settled, grid = [object() for _ in range(6)]
        bot._open_team_overview = Mock(return_value=overview)
        bot._switch_to_preset_team = Mock(side_effect=lambda frame: frame)
        bot._fill_quick_team_characters = Mock(return_value=filled)
        bot._open_kibo_box_page = Mock(return_value=grid)
        bot.grab_frame.side_effect = [quick, quick, transition, transition, settled]
        states = {
            quick: ScreenState.TEAM_QUICK,
            transition: ScreenState.TEAM_OVERVIEW,
            settled: ScreenState.TEAM_OVERVIEW,
        }
        bot.vision.detect_screen_state.side_effect = states.__getitem__
        bot.vision.match_ui_template.side_effect = lambda frame, *_: (
            (0.99, (1940, 1334)) if frame in (overview, settled) else (0.30, (0, 0))
        )
        bot.vision.read_quick_team_character_slots.return_value = ({0}, {1, 2})
        bot.vision.read_quick_team_occupied_slots.return_value = {1, 2}
        bot.vision.find_team_empty_kibo.side_effect = lambda frame, slot: (
            (503, 780) if frame is settled and slot == 0 else None
        )

        with bot._warehouse_scan_screen() as (frame, quick_layout):
            self.assertIs(frame, grid)
            self.assertFalse(quick_layout)

        self.assertEqual([item.args for item in bot.ctrl.click_ref.call_args_list], [(1940, 1334), (2278, 1330)])
        bot._open_kibo_box_page.assert_called_once_with(0, 1)
        self.assertEqual([item.args for item in bot._switch_to_preset_team.call_args_list], [(overview,), (settled,)])

    def test_warehouse_reopens_and_checks_preset_if_confirm_returns_to_overworld(self):
        bot = self.make_bot()
        filled, overworld, transition, ready, preset = [object() for _ in range(5)]
        bot._open_team_overview = Mock(return_value=transition)
        bot._switch_to_preset_team = Mock(return_value=preset)
        bot.grab_frame.side_effect = [overworld, transition, ready]
        bot.vision.detect_screen_state.side_effect = [
            ScreenState.OVERWORLD, ScreenState.TEAM_OVERVIEW, ScreenState.TEAM_OVERVIEW,
        ]
        bot.vision.match_ui_template.side_effect = lambda frame, *_: (
            (0.30, (0, 0)) if frame is transition else (0.99, (1940, 1334))
        )

        self.assertIs(bot._leave_warehouse_quick_team(filled, confirm=True), preset)

        bot.ctrl.click_ref.assert_called_once_with(2278, 1330, jitter=False, post_delay=0.54)
        bot._open_team_overview.assert_called_once_with()
        bot._switch_to_preset_team.assert_called_once_with(ready)

    def test_farming_waits_for_slots_before_confirming_and_controls_before_leaving(self):
        bot = self.make_bot()
        quick, unsettled, occupied, early, overview = [object() for _ in range(5)]
        bot.grab_frame.side_effect = [quick, unsettled, occupied, early, overview]
        bot.vision.detect_screen_state.side_effect = [
            ScreenState.TEAM_QUICK, ScreenState.TEAM_QUICK, ScreenState.TEAM_QUICK,
            ScreenState.TEAM_OVERVIEW, ScreenState.TEAM_OVERVIEW,
        ]
        bot.vision.read_quick_team_occupied_slots.side_effect = [set(), {0}]
        bot.vision.match_ui_template.side_effect = [(0.22, (0, 0)), (0.99, (1940, 1334))]
        equipped = [object()]

        self.assertIs(bot._finish_quick_team(equipped), equipped)

        bot.ctrl.click_ref.assert_called_once_with(2278, 1330, jitter=False, post_delay=0.54)
        bot.return_to_overworld.assert_called_once_with()

    def test_warehouse_restore_refuses_to_click_if_original_card_changed(self):
        bot = self.make_bot()
        overview, frame = object(), object()
        sprite = np.eye(59, 85, dtype=np.uint8) * 255
        saved = WarehouseScanKibo(1, 5, (407, 672), {0, 1}, sprite)
        bot._open_team_overview = Mock(return_value=overview)
        bot._switch_to_preset_team = Mock(return_value=overview)
        bot._open_quick_team = Mock(return_value=frame)
        bot._select_quick_team_slot = Mock(return_value=frame)
        bot._move_quick_team_to_page = Mock(return_value=frame)
        bot._wait_for_kibo_box_grid = Mock(return_value=frame)
        bot._warehouse_card_sprite = Mock(return_value=np.zeros((69, 95), dtype=np.uint8))
        bot.vision.read_quick_team_occupied_slots.return_value = {0}

        with self.assertRaisesRegex(RuntimeError, "无法确认第 5 页的原奇波"):
            bot._restore_warehouse_scan_kibo(saved)

        bot._move_quick_team_to_page.assert_called_once_with(frame, 5)
        bot.ctrl.click_ref.assert_not_called()

    def test_warehouse_scan_with_unreadable_slot_preserves_unconfirmed_flags(self):
        bot = self.make_bot()
        bot.capture = Mock()
        bot._open_team_overview = Mock()
        bot.vision.find_team_empty_kibo.return_value = None
        bot._switch_to_preset_team = Mock(return_value=object())
        self.mock_quick_team(bot)
        bot._prepare_warehouse_scan_kibo = Mock(return_value=(bot._quick_team_frame.return_value, None))
        bot._leave_warehouse_quick_team = Mock(return_value=object())
        bot._move_quick_team_to_page = Mock(return_value=np.zeros((1440, 2560, 3), dtype=np.uint8))
        bot._wait_for_kibo_box_grid = Mock(side_effect=lambda frame, _, **kwargs: frame)
        bot._new_warehouse_reader = Mock(return_value=bot.vision)
        bot._turn_kibo_box_page = Mock(return_value=None)
        bot.vision.read_kibo_box_inventory.return_value = ({'1'}, set(), set(), 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'dex_status.json'
            bot.dex_store = DexCatalogStore(path)
            bot.dex_store.upsert_record('1', '小芽狐', owned=True, missing_in_box=True)
            bot.dex_store.upsert_record('2', '蓬尾狐', owned=True)

            self.assertEqual(bot.scan_kibo_warehouse(), {
                'pages': 1, 'restored': 1, 'missing': 0, 'home': 0, 'unresolved': 1, 'unreadable': 1,
            })
            self.assertFalse(DexCatalogStore(path).records['2']['missing_in_box'])

    def test_warehouse_scan_excludes_home_slots_and_ambiguous_names(self):
        vision = VisionEngine.__new__(VisionEngine)
        vision.all_kibos = [SimpleNamespace(no=no, name=name) for no, name in (
            ('1', '小芽狐'), ('2', '蓬尾狐'), ('12', '苗鸡'), ('12A', '苗鸡'),
        )]
        vision.ocr_line = Mock(side_effect=[('小芽狐', 1.0), ('蓬尾狐', 1.0), ('苗鸡', 1.0)] + [('', 0)] * 27)
        vision.read_kibo_box_pasture_slots = Mock(return_value={(0, 0)})

        cards, home = vision.read_kibo_box_cards(object(), {'1', '2', '12'})

        self.assertEqual({no for no, _, _ in cards}, {'2'})
        self.assertEqual(home, {'1'})
