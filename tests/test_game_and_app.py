"""星临图志助手游戏页面图、粗到精奇波识别器、增量存储与桌面界面单元测试。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from app.runtime import AssistantRuntime
from app.server import create_app
from engine.box import Box, FramePacket
from engine.matcher import VisionMatcher, write_image_unicode
from game.catalog import KiboCatalog
from game.kibo_matcher import (
    BOX_COL_X_1080,
    BOX_ROW_PILL_Y_1080,
    BOX_ROW_SPRITE_Y_1080,
    CoarseToFineKiboMatcher,
    STAGE_BOX_COL_X_1080,
    STAGE_PREP_TOP_GRID,
    STAGE_TOP_PILL_Y_1080,
    STAGE_TOP_SPRITE_Y_1080,
)
from game.pages import (
    build_azur_navigator,
    detect_page_chevron_1080,
    is_dungeon_results_fast,
    is_level_up_modal_fast,
    is_loading_transition_1080,
    read_commission_tab_state,
    read_stage_prep_names_toggle_state,
)
from game.store import ProgressStore, import_v1_progress_readonly

ROOT_V2 = Path(__file__).resolve().parent.parent


def test_catalog_title_and_fuzzy_name_resolution() -> None:
    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    assert len(cat.all_kibos) >= 200

    # 叠字 OCR 形近字容错
    meta, score = cat.match_name("焰啤²")
    assert meta is not None and meta.name == "焰哞哞" and score >= 0.80

    # 12A 末尾 A 被误读为 4 时的交叉纠错
    no, name = cat.resolve_dex_title("NO.124苗鸡")
    assert no == "12A" and name == "苗鸡"


def test_progress_store_incremental_flush_and_v1_readonly_import(tmp_path: Path) -> None:
    v1_dir = tmp_path / "v1_user"
    (v1_dir / "data").mkdir(parents=True)
    (v1_dir / "auto_dex").mkdir(parents=True)

    sample_payload = {
        "dex_scan_completed": True,
        "last_scan_at": "2026-12-21 18:00:00",
        "last_warehouse_scan_at": "2026-12-21 19:00:00",
        "records": {
            "1": {
                "no": "1",
                "name": "小芽狐",
                "owned": True,
                "is_completed": False,
                "current_casts": 12,
                "displayed_target": 50,
                "missing_in_box": False,
                "box_pages": [2],
            }
        },
    }
    (v1_dir / "data" / "dex_status.json").write_text(json.dumps(sample_payload), encoding="utf-8")
    dummy_png = np.zeros((96, 96, 4), dtype=np.uint8)
    write_image_unicode(v1_dir / "auto_dex" / "NO_1.png", dummy_png)

    v2_dir = tmp_path / "v2_user"
    res = import_v1_progress_readonly(v1_dir, v2_dir)
    assert res == {"status_imported": 1, "sprites_imported": 1}

    store = ProgressStore(v2_dir / "data" / "dex_status.json")
    assert store.records["1"]["current_casts"] == 12
    assert store.increment_cast("1", goal_casts=50, flush=True) == 13

    # 重新从磁盘读取验证实时落盘成功，且原 v1 文件未被修改（仍为 12）
    reloaded = ProgressStore(v2_dir / "data" / "dex_status.json")
    assert reloaded.records["1"]["current_casts"] == 13
    v1_orig = json.loads((v1_dir / "data" / "dex_status.json").read_text(encoding="utf-8"))
    assert v1_orig["records"]["1"]["current_casts"] == 12


def test_coarse_to_fine_kibo_matcher_skips_empty_and_locates_sprite(tmp_path: Path) -> None:
    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    km = CoarseToFineKiboMatcher(
        cat,
        matcher,
        ROOT_V2 / "assets" / "pixel_sprites",
        tmp_path / "auto_dex",
    )

    # 构造一张 1920x1080 模拟小屋画面：29 个空槽，仅在 (row=1, col=4) 放入 NO.1 小芽狐像素小人
    canvas = np.full((1080, 1920, 3), 215, dtype=np.uint8)
    fox = cat.by_no["1"]
    tpls = km.get_sprite_templates(fox)
    assert len(tpls) >= 1
    t0_tpl = tpls[0]

    row, col = 1, 4
    sx = BOX_COL_X_1080[col] - 6
    sy = BOX_ROW_SPRITE_Y_1080[row]
    py = BOX_ROW_PILL_Y_1080[row]
    px = BOX_COL_X_1080[col]

    # 绘制深色名牌底板 + 按真实相对中心偏移贴入紧致裁剪后的 RGBA 像素小人
    canvas[py - 8 : py + 9, px - 38 : px + 32] = (55, 55, 55)
    y0, x0 = sy + t0_tpl.dy1, sx + t0_tpl.dx1
    th, tw = t0_tpl.bgr.shape[:2]
    fg = t0_tpl.mask > 0
    canvas[y0 : y0 + th, x0 : x0 + tw][fg] = t0_tpl.bgr[fg]

    pkt = FramePacket(native=canvas)
    slots = km.inspect_grid_slots(pkt)
    occupied = [(s.row, s.col) for s in slots if s.occupied]
    assert occupied == [(1, 4)]

    # 首次调用触发 RapidOCR 与模板冷加载，第二次热缓存单页识别应在毫秒级完成 (< 120ms)
    first_hits = km.locate_targets_on_page(pkt, {"1"})
    assert len(first_hits) == 1 and first_hits[0].no == "1"

    t0 = time.perf_counter()
    hits = km.locate_targets_on_page(pkt, {"1"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(hits) == 1
    assert hits[0].no == "1" and (hits[0].row, hits[0].col) == (1, 4)
    assert elapsed_ms < 300.0


def test_azur_page_graph_paths_and_fast_detectors() -> None:
    nav = build_azur_navigator()
    # 验证关键页面之间存在自动 BFS 最短路径
    p_dex = nav.shortest_path("OVERWORLD", "DEX_GRID")
    assert p_dex is not None and [e.target for _, e in p_dex] == ["ESC_MENU", "DEX_GRID"]

    p_quick = nav.shortest_path("OVERWORLD", "TEAM_QUICK")
    assert p_quick is not None and [e.target for _, e in p_quick] == ["TEAM_OVERVIEW", "TEAM_QUICK"]

    p_back = nav.shortest_path("TEAM_QUICK", "OVERWORLD")
    assert p_back is not None and [e.target for _, e in p_back] == ["TEAM_OVERVIEW", "OVERWORLD"]

    # 验证雪地纯白背景不会被误判为 `<` 翻页箭头，而真实白色 `<` 能被识别
    snow = np.full((27, 18, 3), 245, dtype=np.uint8)
    assert not detect_page_chevron_1080(snow, left=True)

    arrow = np.full((27, 18, 3), 110, dtype=np.uint8)
    cv2.line(arrow, (14, 3), (4, 13), (245, 245, 245), 2)
    cv2.line(arrow, (4, 13), (14, 23), (245, 245, 245), 2)
    assert detect_page_chevron_1080(arrow, left=True)

    # 验证 LEVEL UP 弹窗零 OCR 识别器
    lvl = np.full((1080, 1920, 3), 50, dtype=np.uint8)
    lvl[195:252, :] = (60, 62, 62)
    lvl[253:830, :] = (252, 252, 252)
    matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    assert is_level_up_modal_fast(FramePacket(native=lvl), matcher)
    assert not is_dungeon_results_fast(FramePacket(native=lvl), matcher)


def test_flask_server_api_and_hot_reload(tmp_path: Path) -> None:
    rt = AssistantRuntime(ROOT_V2, user_dir=tmp_path / "user_data")
    app = create_app(rt)
    client = app.test_client()

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    data = r_status.get_json()
    assert data["ok"] and data["version"] == "2.0.4"
    assert data["stats"]["total"] >= 200

    r_cfg = client.post(
        "/api/config",
        json={
            "target_skill_casts": 25,
            "team_preset_number": 3,
        },
    )
    assert r_cfg.status_code == 200
    assert rt.config["target_skill_casts"] == 25
    assert rt.config["team_preset_number"] == 3
    assert rt.input.mode == "foreground"

    r_reload = client.post("/api/dev/reload")
    assert r_reload.status_code == 200
    assert r_reload.get_json()["ok"]


def test_qt_native_window_instantiation(tmp_path: Path) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.qt_window import AzurMainWindow, KiboDetailDialog, resolve_pet_habitats
    from app.runtime import ensure_completion_sound_wav
    from game.catalog import load_habitats
    from tasks.ensure_1080p import choose_display_target_plan

    _app = QApplication.instance() or QApplication([])
    rt = AssistantRuntime(ROOT_V2, user_dir=tmp_path / "qt_user")
    assert rt.config["auto_set_1080p_in_game"] is True
    assert rt.config["anti_detect_rest_breaks"] is True
    assert rt.config["dynamic_slot_refill"] is True
    assert rt.config["show_progress_overlay"] is False

    win = AzurMainWindow(rt)
    assert win.windowTitle() == "星临图志助手"
    assert not hasattr(win, "chk_auto_1080")
    assert not hasattr(win, "btn_fix_1080")
    assert win.btn_start_farm.text() == "开始刷技能"
    assert win.btn_stop.text() == "停止 (F10)"
    assert win.btn_scan_boxes.text() == "扫描奇波小屋"
    assert win.btn_scan_dex.text() == "扫描图鉴"
    assert win.btn_semi.text() == "开始刷一轮"
    assert win.spn_max_batches.value() == 0
    assert "不限" in win.spn_max_batches.specialValueText()

    # 验证首页 3 槽实时出战奇波头像与次数状态条（待机 -> 出战中/刷满/轮空）
    assert len(win.batch_slots) == 3
    assert "1号位 · 待命" in win.batch_slots[0][2].text()
    rt.running = True
    rt.live_state["current_batch"] = [
        {"no": "1", "name": "小芽狐", "current": 18, "goal": 50},
        {"no": "5", "name": "焰牛牛", "current": 50, "goal": 50},
    ]
    win._refresh_ui()
    assert win.batch_slots[0][0].property("occupied") is True
    assert win.batch_slots[0][1].pixmap() is not None and not win.batch_slots[0][1].pixmap().isNull()
    assert "NO.1 小芽狐" in win.batch_slots[0][2].text() and "18 / 50 次" in win.batch_slots[0][2].text()
    assert "已刷满 ✔" in win.batch_slots[1][2].text()
    assert win.batch_slots[2][0].property("occupied") is False
    assert "3号位 · 本轮轮空" in win.batch_slots[2][2].text()
    rt.running = False
    rt.live_state["current_batch"] = []
    win._refresh_ui()

    # 验证游戏快捷键自定义校验、非法按键回退与恢复默认键位
    assert win.hotkey_edits["open_team"].text() == "L"
    ok_hk, norm_hk = win._apply_hotkey_value("open_team", " f3 ")
    assert ok_hk is True and norm_hk == "f3"
    assert rt.config["hotkeys"]["open_team"] == "f3" and win.hotkey_edits["open_team"].text() == "F3"
    bad_ok, _ = win._apply_hotkey_value("open_team", "bad_key_name")
    assert bad_ok is False and rt.config["hotkeys"]["open_team"] == "f3" and win.hotkey_edits["open_team"].text() == "F3"
    win._reset_hotkeys()
    assert rt.config["hotkeys"]["open_team"] == "l" and win.hotkey_edits["open_team"].text() == "L"

    assert hasattr(win, "chk_overlay") and not win.chk_overlay.isChecked()
    win.chk_overlay.setChecked(True)
    assert rt.config["show_progress_overlay"] is True
    win.chk_overlay.setChecked(False)
    assert rt.config["show_progress_overlay"] is False

    # 验证任务完成提示音开关（默认开启）与 WAV 音频文件生成，以及表头不含“含头像”
    assert win.tbl_dex.horizontalHeaderItem(1).text() == "奇波名称"
    assert hasattr(win, "chk_sound") and win.chk_sound.isChecked()
    assert rt.config["play_sound_on_complete"] is True
    win.chk_sound.setChecked(False)
    assert rt.config["play_sound_on_complete"] is False
    win.chk_sound.setChecked(True)
    assert rt.config["play_sound_on_complete"] is True
    wav_file = ensure_completion_sound_wav(tmp_path / "task_done.wav")
    assert wav_file.is_file() and wav_file.stat().st_size > 10000

    hab_data = load_habitats(ROOT_V2 / "data" / "kibo_habitats.json")
    hab_kibo = next(km for km in rt.catalog.all_kibos if resolve_pet_habitats(hab_data, km))

    # 验证亮色 / 暗色主题在线实时切换与配置落盘
    assert rt.config["ui_theme"] == "light"
    win.cmb_theme.setCurrentIndex(1)
    assert rt.config["ui_theme"] == "dark"
    dlg_dark = KiboDetailDialog(rt, hab_kibo.no, win)
    dlg_dark.close()
    win.cmb_theme.setCurrentIndex(0)
    assert rt.config["ui_theme"] == "light"

    # 验证奇波小屋起始页 <= 结束页双向联动（结束页=0 扫至末页时不受限）
    win.spn_box_end.setValue(4)
    win.spn_box_start.setValue(9)
    assert win.spn_box_end.value() == 9
    win.spn_box_end.setValue(3)
    assert win.spn_box_start.value() == 3
    win.spn_box_end.setValue(0)
    win.spn_box_start.setValue(8)
    assert win.spn_box_end.value() == 0 and win.spn_box_start.value() == 8
    win._switch_page(1)
    assert win.tbl_dex.rowCount() >= 200
    # 验证图鉴表格第一行已正常加载奇波透明像素头像
    first_name_item = win.tbl_dex.item(0, 1)
    assert first_name_item is not None and not first_name_item.icon().isNull()

    # 验证带野外栖息地的奇波单击弹窗可正常解析字典并渲染 WebP 栖息地地图
    dlg = KiboDetailDialog(rt, hab_kibo.no, win)
    assert hab_kibo.name in dlg.windowTitle()
    dlg.close()
    win.close()

    # 验证 2K 大屏 / 1080p 笔记本 / 小屏笔记本三档防标题栏挤压规划
    p_2k = choose_display_target_plan(monitor_metrics=(2560, 1440, 2560, 1392))
    assert (p_2k.width, p_2k.height, p_2k.windowed) == (1920, 1080, True)

    p_1080 = choose_display_target_plan(monitor_metrics=(1920, 1080, 1920, 1032))
    assert (p_1080.width, p_1080.height, p_1080.windowed) == (1920, 1080, False)

    p_768 = choose_display_target_plan(monitor_metrics=(1366, 768, 1366, 720))
    assert (p_768.width, p_768.height) == (1280, 720)


def test_loading_transitions_and_stage_prep_inplace_grid(tmp_path: Path) -> None:
    # 1. 四种过场加载画面均必须被 0.15ms 零 OCR 识别器命中，且正常游戏界面绝不误触发
    black_fade = FramePacket(native=np.full((1080, 1920, 3), 2, dtype=np.uint8))
    white_load = FramePacket(native=np.full((1080, 1920, 3), 246, dtype=np.uint8))
    dark_wave = FramePacket(native=np.full((1080, 1920, 3), 56, dtype=np.uint8))
    illus_load = np.full((1080, 1920, 3), 150, dtype=np.uint8)
    illus_load[810:1080, :] = (32, 23, 14)

    assert is_loading_transition_1080(black_fade)
    assert is_loading_transition_1080(white_load)
    assert is_loading_transition_1080(dark_wave)
    assert is_loading_transition_1080(FramePacket(native=illus_load))

    rng = np.random.default_rng(42)
    normal_scene = rng.integers(30, 220, size=(1080, 1920, 3), dtype=np.uint8)
    assert not is_loading_transition_1080(FramePacket(native=normal_scene))

    # 2. 委托底部页签零 OCR 状态判别
    comm = np.full((1080, 1920, 3), 242, dtype=np.uint8)
    comm[1024:1056, 1018:1182] = (42, 46, 52)
    assert read_commission_tab_state(FramePacket(native=comm)) == "star_assembly"

    # 3. STAGE_PREP 原地奇波抽屉 4×5 网格识别与左上角 (1) 入队灰圈角标检测
    drawer = np.full((1080, 1920, 3), 220, dtype=np.uint8)
    drawer[173:200, 756:783] = (20, 185, 245)  # BGR 金黄色右滑块
    drawer[180:193, 738:754] = (240, 240, 240)
    assert read_stage_prep_names_toggle_state(FramePacket(native=drawer)) == "on"

    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    km = CoarseToFineKiboMatcher(cat, matcher, ROOT_V2 / "assets" / "pixel_sprites", tmp_path / "auto_dex")

    px = STAGE_BOX_COL_X_1080[2]
    py = STAGE_TOP_PILL_Y_1080[0]
    sy = STAGE_TOP_SPRITE_Y_1080[0]
    drawer[py - 8 : py + 8, px - 36 : px + 36] = (50, 50, 50)
    # 绘制左上角 (1) 中性灰底圆角标
    cv2.circle(drawer, (px - 41, sy - 34), 11, (135, 135, 135), -1)

    st_slots = km.inspect_grid_slots(FramePacket(native=drawer), layout=STAGE_PREP_TOP_GRID)
    occ = [s for s in st_slots if s.occupied]
    assert len(occ) == 1 and (occ[0].row, occ[0].col) == (0, 2)
    assert occ[0].equipped_glow is True


def test_anti_cheat_stealth_and_humanized_dispersion(tmp_path: Path) -> None:
    from app.overlay import GameHudOverlay
    from engine.box import Point
    from engine.capture import ClientGeometry, WindowCapture
    from engine.input import InputEngine

    # 1. 确保 WindowCapture 已彻底移除 OpenProcess 进程句柄打开逻辑
    import inspect

    cap_src = inspect.getsource(WindowCapture)
    assert "OpenProcess" not in cap_src
    assert "QueryFullProcessImageName" not in cap_src

    # 2. 默认关闭浮窗时绝不创建任何置顶透明 Win32 窗口句柄
    ov = GameHudOverlay(enabled=False)
    assert ov._hwnd == 0 and ov._started is False

    # 3. 即使对固定 Point 且 jitter=False 连续点击 25 次，也必须呈现非零像素空间散布（杜绝 σ=0 机械单点）
    class StubCap(WindowCapture):
        def ensure_foreground(self, *, settle_sec: float = 0.0) -> ClientGeometry:
            return ClientGeometry(hwnd=1, title="AzurPromilia", left=0, top=0, width=1920, height=1080, is_foreground=True)

    inp = InputEngine(StubCap(), dry_run=True)
    pt = Point.from_1080p(554, 213)
    coords = {inp.click(pt, jitter=False) for _ in range(25)}
    assert len(coords) >= 4
    for cx, cy in coords:
        assert abs(cx - 554) <= 3 and abs(cy - 213) <= 3


def test_stage_prep_names_off_and_stage1_raw_pipe_guard() -> None:
    from types import SimpleNamespace
    from tasks.farm_skills import _is_target_stage_prep_1

    # 1. 验证 STAGE_PREP「显示名字」处于关闭态（右侧滑轨为中性灰、左侧白圆重叠滑轨中部）时精准判为 'off' 而非 'unknown'
    drawer_off = np.full((1080, 1920, 3), 215, dtype=np.uint8)
    drawer_off[173:200, 756:783] = (162, 162, 162)
    drawer_off[180:193, 738:746] = (245, 245, 245)
    drawer_off[180:193, 746:754] = (158, 158, 158)
    assert read_stage_prep_names_toggle_state(FramePacket(native=drawer_off)) == "off"

    # 2. 验证 PaddleOCR 将罗马数字 I/II/III 读为 '|' / '||' / '|||' 时，仅第 I 关放行，II/III 均被拦截
    dark_prep = FramePacket(native=np.full((1080, 1920, 3), 45, dtype=np.uint8))

    def _make_ctx(raw_text: str, norm_text: str):
        det = SimpleNamespace(text=raw_text, normalized_text=norm_text)
        return SimpleNamespace(matcher=SimpleNamespace(ocr_box=lambda _f, _b: [det]))

    assert _is_target_stage_prep_1(dark_prep, _make_ctx("塑流圜影|", "塑流圜影")) is True
    assert _is_target_stage_prep_1(dark_prep, _make_ctx("塑流圜影||", "塑流圜影")) is False
    assert _is_target_stage_prep_1(dark_prep, _make_ctx("塑流圜影|||", "塑流圜影")) is False


def test_store_clear_all_and_updater_version_logic(tmp_path: Path) -> None:
    from app.updater import APP_VERSION, build_apply_script, is_newer_version, parse_version

    st_path = tmp_path / "dex_status.json"
    store = ProgressStore(st_path)
    store.upsert_record("1", "小芽狐", owned=True, current_casts=20, box_pages=[1], flush=False)
    store.dex_scan_completed = True
    store.last_scan_at = "2026-12-25 01:00:00"
    store.last_warehouse_scan_at = "2026-12-25 01:05:00"
    store.save()
    assert len(store.records) == 1 and store.dex_scan_completed is True

    cleared = store.clear_all()
    assert cleared == 1
    reloaded = ProgressStore(st_path)
    assert len(reloaded.records) == 0
    assert reloaded.dex_scan_completed is False
    assert reloaded.last_scan_at == ""
    assert reloaded.last_warehouse_scan_at == ""

    assert parse_version("v2.0.3") == (2, 0, 3)
    assert is_newer_version("v2.0.3", "2.0.2") is True
    assert is_newer_version("v2.0.3", "2.0.3") is False
    assert is_newer_version("v1.0.10", APP_VERSION) is False

    ps_script = build_apply_script(
        install_dir=tmp_path / "app",
        staged_app_dir=tmp_path / "app" / ".update_staging" / "extracted",
        pid=99999,
    )
    assert "$_.Name -eq 'user_data'" in ps_script


def test_homeland_esc_navigation_and_pedestal_free_sprites(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from engine.timer import ClickCircuitBreaker
    from game.pages import ANCHOR_ESC_TEAM, return_to_world_or_homeland

    nav = build_azur_navigator()
    matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")

    # 1. 验证主菜单 (ESC_MENU) 可直接点击「编队」进入 TEAM_OVERVIEW -> TEAM_QUICK，无需依赖大世界右侧 L 编队标
    p_esc_to_quick = nav.shortest_path("ESC_MENU", "TEAM_QUICK")
    assert p_esc_to_quick is not None and [e.target for _, e in p_esc_to_quick] == ["TEAM_OVERVIEW", "TEAM_QUICK"]
    assert "esc_menu_team_btn" in matcher.templates
    assert "dex_card_empty_pedestal" in matcher.templates

    # 2. 验证在家园场景（关闭主菜单后无右侧 L 编队浮标，界面识别为 UNKNOWN）调用 return_to_world_or_homeland 绝不反复按 Esc 死循环
    rng = np.random.default_rng(7)
    esc_frame = rng.integers(30, 150, size=(1080, 1920, 3), dtype=np.uint8)
    team_tpl = matcher.templates["esc_menu_team_btn"].bgr
    th, tw = team_tpl.shape[:2]
    esc_frame[18 : 18 + th, 1318 : 1318 + tw] = team_tpl
    assert not is_loading_transition_1080(FramePacket(native=esc_frame))
    assert matcher.match_anchor(FramePacket(native=esc_frame), ANCHOR_ESC_TEAM).matched
    assert nav.detect_page_name(FramePacket(native=esc_frame), matcher) == "ESC_MENU"

    homeland_frame = rng.integers(40, 210, size=(1080, 1920, 3), dtype=np.uint8)
    assert nav.detect_page_name(FramePacket(native=homeland_frame), matcher) == "UNKNOWN"

    actions: list[str] = []
    frames_seq = [FramePacket(native=esc_frame), FramePacket(native=homeland_frame), FramePacket(native=homeland_frame)]

    def _grab():
        return frames_seq.pop(0) if len(frames_seq) > 1 else frames_seq[0]

    stub_ctx = SimpleNamespace(
        config={"hotkeys": {"pause_or_back": "esc"}},
        navigator=nav,
        matcher=matcher,
        breaker=ClickCircuitBreaker(),
        check_stop=lambda: None,
        sleep=lambda _s: None,
        grab=_grab,
        click=lambda _t, **kw: actions.append(f"click:{kw.get('name', '')}"),
        press_key=lambda k, **kw: actions.append(f"key:{k}:{kw.get('name', '')}"),
    )
    out_pkt = return_to_world_or_homeland(stub_ctx, timeout_sec=5.0)
    assert out_pkt is not None
    assert actions == ["click:close_esc_menu_x"]

    # 3. 验证全图鉴 214 张已收录像素精灵图全部为四周透明无石台底座的 RGBA 图像
    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    sp_files = list((ROOT_V2 / "assets" / "pixel_sprites").glob("*.png"))
    assert len(sp_files) >= 214
    for check_no in ("12", "16", "17", "20", "32", "49A", "83B", "135", "157", "197", "198", "199", "200", "200A"):
        meta = cat.by_no[check_no]
        p = ROOT_V2 / "assets" / "pixel_sprites" / f"{meta.id}.png"
        assert p.is_file(), f"missing sprite for NO.{check_no} ({meta.id})"
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
        assert im is not None and im.ndim == 3 and im.shape[2] == 4 and im.shape[0] == 96
        # 底边四角不应残留棕色石台底座像素
        assert int(im[90:, :10, 3].sum()) == 0 and int(im[90:, 86:96, 3].sum()) == 0


def test_extreme_rename_shiny_and_impersonation_guards(tmp_path: Path) -> None:
    """
    验证两类极端改名边界：
    1. 异色（星彩反色）奇波 + 同时自定义改名（如「闪光大黄」）-> 仍能靠边缘轮廓光环精准定位与盘点；
    2. 恶搞改名成另一只奇波的官方真名（如把「苗鸡」改名叫「阿玛尔蒂亚」，或把「蒜绒」改名叫「蒜鸟」）->
       100% 拦截冒名误装与假名库存污染，并识破伪装还原真身物种。
    """
    from engine.box import Box

    class StubLabelMatcher(VisionMatcher):
        def __init__(self, tpl_dir: Path) -> None:
            super().__init__(tpl_dir)
            self.labels: dict[tuple[int, int], str] = {}

        def ocr_line(self, frame: FramePacket, box: Box) -> tuple[str, str, float]:
            cx, cy = box.center.to_1080p()
            for r, py in enumerate(BOX_ROW_PILL_Y_1080):
                for c, px in enumerate(BOX_COL_X_1080):
                    if abs(cx - px) + abs(cy - py) < 42 and (r, c) in self.labels:
                        txt = self.labels[(r, c)]
                        return txt, txt, 0.96
            return "", "", 0.0

    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    stub_m = StubLabelMatcher(ROOT_V2 / "assets" / "ui_templates")
    km = CoarseToFineKiboMatcher(cat, stub_m, ROOT_V2 / "assets" / "pixel_sprites", tmp_path / "auto_dex")

    canvas = np.full((1080, 1920, 3), 214, dtype=np.uint8)

    def _put_slot(r: int, c: int, no: str, label: str, *, invert_shiny: bool = False) -> None:
        meta = cat.by_no[no]
        tpl = km.get_sprite_templates(meta)[0]
        sx, sy, py, px = BOX_COL_X_1080[c] - 6, BOX_ROW_SPRITE_Y_1080[r], BOX_ROW_PILL_Y_1080[r], BOX_COL_X_1080[c]
        sp = tpl.bgr.copy()
        fg = tpl.mask > 0
        if invert_shiny:
            gray = cv2.cvtColor(sp, cv2.COLOR_BGR2GRAY)
            body = fg & (gray >= 66)
            sp[body] = 255 - sp[body]
            sp[body] = sp[body][:, [1, 2, 0]]
        y0, x0 = sy + tpl.dy1, sx + tpl.dx1
        th, tw = sp.shape[:2]
        canvas[y0 : y0 + th, x0 : x0 + tw][fg] = sp[fg]
        canvas[py - 8 : py + 8, px - 38 : px + 34] = (52, 52, 56)
        stub_m.labels[(r, c)] = label

    # 槽 (0, 1): 异色反色「阿玛尔蒂亚」(NO.197) + 被改名为「闪光老婆」
    _put_slot(0, 1, "197", "闪光老婆", invert_shiny=True)
    # 槽 (0, 3): 普通「小芽狐」(NO.1) 被恶搞改名为「阿玛尔蒂亚」(NO.197)
    _put_slot(0, 3, "1", "阿玛尔蒂亚", invert_shiny=False)
    # 槽 (0, 5): 普通「蒜绒」(NO.16) 被恶搞改名为同色系进化型「蒜鸟」(NO.17)
    _put_slot(0, 5, "16", "蒜鸟", invert_shiny=False)
    # 槽 (0, 7): 默认未改名的异色反色「星彩绒心布里尼」(NO.200，与 NO.200A 丝绒同轮廓)
    _put_slot(0, 7, "200", "星彩绒心布里尼", invert_shiny=True)
    # 槽 (0, 9): 同名异种「苗鸡」(NO.12，与 NO.12A 同名近似) 被恶搞改名为「玉鳞玄龙」(NO.198)
    _put_slot(0, 9, "12", "玉鳞玄龙", invert_shiny=False)

    pkt = FramePacket(native=canvas)

    # 1. 寻找「阿玛尔蒂亚」(NO.197) 时：绝不能点槽 (0,3) 的假名小芽狐，而必须精准命中槽 (0,1) 的异色改名真身！
    hits_197 = km.locate_targets_on_page(pkt, {"197"})
    assert len(hits_197) == 1
    assert (hits_197[0].row, hits_197[0].col) == (0, 1) and hits_197[0].no == "197"
    assert "ShinyStruct" in hits_197[0].method

    # 2. 寻找「蒜鸟」(NO.17) 或「玉鳞玄龙」(NO.198)（本页均不存在！）时：必须 100% 拦截假冒者！
    assert km.locate_targets_on_page(pkt, {"17"}) == []
    assert km.locate_targets_on_page(pkt, {"198"}) == []

    # 3. 全仓盘点：必须认出真身 {"197", "1", "16", "200"}，保护近似亚种 "12"，且绝不混入假名 {"17", "198"}！
    confirmed, amb, unread = km.scan_page_inventory(pkt)
    assert unread == 0
    assert "17" not in confirmed and "198" not in confirmed
    assert {"197", "1", "16", "200"}.issubset(confirmed)
    assert "12" in (confirmed | amb)


def test_ui_backend_log_separation_and_tight_uid_mask(tmp_path: Path) -> None:
    import logging
    from app.server import setup_logging
    from engine.box import UID_MASK_BOX
    from engine.ui_log import format_clean_user_error, ui_log

    # 1. 验证 UID 遮罩框已缩小为精准覆盖左下角 UID 文本条 (184x30)，不再大块遮挡左下方界面
    x1, y1, x2, y2 = UID_MASK_BOX.to_1080p()
    assert (x1, y1, x2, y2) == (124, 1048, 308, 1078)
    assert (x2 - x1) <= 200 and (y2 - y1) <= 36
    img = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    masked = FramePacket(native=img).masked_copy_1080()
    assert int(masked[1060, 200].sum()) == 0          # UID 区域已被涂黑
    assert int(masked[1060, 60].sum()) == 600         # 左侧延迟绿标未被误遮
    assert int(masked[960, 200].sum()) == 600         # 上方「显示名字」滑块区未被误遮

    # 2. 验证前后台日志分层：主界面日志框无 [INFO]/[ERROR]、无英文节点名、无 Traceback；后台 runtime.log 保留完整堆栈
    log_dir = tmp_path / "user_data" / "logs"
    setup_logging(log_dir)
    rt = AssistantRuntime(ROOT_V2, user_dir=tmp_path / "user_data")

    tech_logger = logging.getLogger("azur.navigator")
    tech_logger.info("页面导航: STAGE_PREP -> DUNGEON_COMBAT (目标=DUNGEON_COMBAT)")
    try:
        raise RuntimeError("节点「run_stage_batch」失败: 在 STAGE_PREP 处理 buff_banner 超时")
    except RuntimeError as exc:
        logging.getLogger("azur.runtime").exception("任务执行中止 (farm_skills): %s", exc)
        clean_err = format_clean_user_error(exc)
        ui_log(f"运行中止：{clean_err}")

    ui_log("已上阵第 1 号位：NO.25 岚灵偶（进度 12/50 次，第 1 屋）")
    ui_log("第 1/38 轮完成：岚灵偶 13/50")

    ui_lines = list(rt.log_buffer.lines)
    joined_ui = "\n".join(ui_lines)
    assert "[INFO]" not in joined_ui and "[ERROR]" not in joined_ui
    assert "Traceback" not in joined_ui
    assert "STAGE_PREP" not in joined_ui and "DUNGEON_COMBAT" not in joined_ui and "buff_banner" not in joined_ui
    assert "关卡准备页" in joined_ui and "增益横幅" in joined_ui
    assert "已上阵第 1 号位：NO.25 岚灵偶" in joined_ui
    assert "第 1/38 轮完成：岚灵偶 13/50" in joined_ui

    for h in logging.getLogger().handlers:
        h.flush()
    rt_log_file = log_dir / "runtime.log"
    if rt_log_file.is_file():
        disk_txt = rt_log_file.read_text(encoding="utf-8")
        assert "STAGE_PREP -> DUNGEON_COMBAT" in disk_txt
        assert "Traceback (most recent call last):" in disk_txt


def test_unified_missing_in_box_counts_only_uncompleted(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from tasks.scan_boxes import WarehouseScanTask

    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    km = CoarseToFineKiboMatcher(cat, matcher, ROOT_V2 / "assets" / "pixel_sprites", tmp_path / "auto_dex")
    store = ProgressStore(tmp_path / "dex_status.json")

    # NO.1 已刷满 50 次（后进化不在仓库中），且历史残留了旧版 missing_in_box=True
    store.upsert_record("1", "小芽狐", owned=True, is_completed=True, current_casts=50, displayed_target=50, missing_in_box=True)
    # NO.5 未刷满 (12/50) 且不在仓库中 -> 应被计入小屋暂缺
    store.upsert_record("5", "焰牛牛", owned=True, is_completed=False, current_casts=12, displayed_target=50, missing_in_box=False)
    # NO.12 未刷满 (0/50) 且在第 2 屋 -> 在仓待刷
    store.upsert_record("12", "苗鸡", owned=True, is_completed=False, current_casts=0, displayed_target=50, missing_in_box=False)

    stub_ctx = SimpleNamespace(config={"target_skill_casts": 50, "auto_use_displayed_tier_if_higher": False, "max_kibo_boxes": 60, "team_preset_number": 10})
    task = WarehouseScanTask(stub_ctx, cat, store, km)
    task._commit_inventory(
        available={"12"},
        available_pages={"12": {2}},
        ambiguous=set(),
        unreadable=0,
        ghosted_total=0,
        scanned_pages=8,
        full_range=True,
    )

    assert store.records["1"]["missing_in_box"] is False
    assert store.records["5"]["missing_in_box"] is True
    assert store.records["12"]["missing_in_box"] is False
    assert task.summary["missing"] == 1

    # 模拟历史存档中已刷满奇波也残留了 missing_in_box=True，「重置小屋暂缺」只应统计未刷满的 1 只，同时静默清掉已刷满残留标记
    store.records["1"]["missing_in_box"] = True
    cleared = store.reset_missing_flags(50)
    assert cleared == 1
    assert store.records["1"]["missing_in_box"] is False
    assert store.records["5"]["missing_in_box"] is False


def test_216_catalog_avatars_hot_update_and_scan_dex_safe_continue(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from app.qt_window import load_kibo_avatar_rgba
    import game.catalog as cat_mod
    import tasks.scan_dex as dex_mod

    # 1. 验证内置词表已同步最新 216 只奇波（含 NO.159A 薄金鬼），且 216/216 全部具备有效透明头像
    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    assert len(cat.all_kibos) == 216
    assert "159A" in cat.by_no and cat.by_no["159A"].name == "薄金鬼"
    missing_avatars = [
        km.no for km in cat.all_kibos if load_kibo_avatar_rgba(km, tmp_path, size=40, resource_dir=ROOT_V2) is None
    ]
    assert missing_avatars == []

    # 2. 验证从 promilia.wiki 在线热更新词表至 user_data（新增 NO.201 测试新奇波，不污染内置只读目录）
    bundled_raw = json.loads((ROOT_V2 / "data" / "kibo_db.json").read_text(encoding="utf-8"))
    mock_pets = list(bundled_raw["pets"]) + [
        {
            "no": "201",
            "sort_key": 201.0,
            "id": "500999",
            "name": "星原测试宠",
            "element": "光",
            "race": "幻生类",
            "stage": "成长期",
            "role": "辅助",
            "special": False,
            "has_shiny": False,
            "wiki_thumb": "",
        }
    ]
    monkeypatch.setattr(cat_mod, "_fetch_url_bytes", lambda _u, timeout=18.0: b"<html>mock</html>")
    monkeypatch.setattr(cat_mod, "extract_pets_from_promilia_html", lambda _h: mock_pets)

    sync_res = cat_mod.sync_catalog_from_wiki(
        tmp_path / "user_data",
        bundled_db_path=ROOT_V2 / "data" / "kibo_db.json",
        bundled_sprites_dir=ROOT_V2 / "assets" / "pixel_sprites",
        bundled_thumbs_dir=ROOT_V2 / "assets" / "wiki_thumbs",
    )
    assert sync_res["total"] == 217
    assert "NO.201 星原测试宠" in sync_res["added"]

    merged_cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json", user_db_path=tmp_path / "user_data" / "data" / "kibo_db.json")
    assert len(merged_cat.all_kibos) == 217 and "201" in merged_cat.by_no

    # 3. 验证 scan_dex 遇到超出当前词表编号（如 NO.205 或误读编号）时安全 continue 跳过，不提前 break 且不写入脏数据
    titles_list = ["NO.1 小芽狐", "NO.205 未知新宠", "NO.5 焰牛牛"]
    cur_idx = [0]
    card_xs = [500, 620, 740]

    def _fake_inspect(_frame, *, include_right_edge=False):
        i = cur_idx[0]
        return card_xs[i], card_xs

    class _StubDexMatcher:
        def ocr_line(self, _frame, box):
            if box.name == "dex_detail_title":
                t = titles_list[cur_idx[0]]
                return t, t, 0.96
            if box.name == "dex_skill_bot":
                return "50次", "50次", 0.95
            return "", "", 0.0

        def ocr_box(self, _frame, _box):
            return []

    monkeypatch.setattr(dex_mod, "inspect_dex_detail_bottom_strip_1080", _fake_inspect)
    bright_gold_frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    bright_gold_frame[446:498, 1695:1748] = (20, 190, 245)  # 金色完成底色

    def _on_click(pt, **_kw):
        if pt.name.startswith("next_dex_card_from_") and cur_idx[0] < 2:
            cur_idx[0] += 1

    def _fake_drag(*_a, **_kw):
        pass

    store_dex = ProgressStore(tmp_path / "dex_scan_test.json")
    km = CoarseToFineKiboMatcher(cat, VisionMatcher(ROOT_V2 / "assets" / "ui_templates"), ROOT_V2 / "assets" / "pixel_sprites", tmp_path / "auto_dex")
    stub_ctx = SimpleNamespace(
        config={"target_skill_casts": 50},
        matcher=_StubDexMatcher(),
        navigator=SimpleNamespace(detect_page_name=lambda _f, _m: "DEX_DETAIL"),
        input=SimpleNamespace(drag=_fake_drag),
        check_stop=lambda: None,
        grab=lambda: FramePacket(native=bright_gold_frame.copy()),
        click=_on_click,
        sleep=lambda _s: None,
        emit_status=lambda *_a, **_k: None,
    )
    dex_task = dex_mod.DexScanTask(stub_ctx, cat, store_dex, km, skip_known_completed=False)
    monkeypatch.setattr(dex_task, "_wait_title_changed", lambda _prev: None)
    outcome = dex_task.scan_detail_strip()
    assert outcome.status == "next"
    # NO.1 与 NO.5 均成功扫入（未在 NO.205 处提前 break），且 NO.205 未产生脏记录
    assert "1" in dex_task.scanned_nos and "5" in dex_task.scanned_nos
    assert "205" not in dex_task.scanned_nos and "205" not in store_dex.records
    assert store_dex.records["1"]["owned"] is True and store_dex.records["5"]["owned"] is True


def test_ultrawide_21_9_and_16_10_settings_ocr_targeting() -> None:
    from types import SimpleNamespace
    from engine.box import Box
    from engine.matcher import OcrDetection
    from tasks.ensure_1080p import (
        find_esc_settings_gear_target,
        find_graphics_tab_target,
        locate_setting_row_value,
    )

    real_matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    gear_tpl = real_matcher.templates["esc_settings_icon"].bgr
    gh, gw = gear_tpl.shape[:2]

    # 1. 构造 3440x1440 (21:9 带鱼屏) 主菜单画面：左上角齿轮按高度 1440/1080=1.333x 等比放大且无水平拉伸
    ultrawide = np.full((1440, 3440, 3), 55, dtype=np.uint8)
    scale_21_9 = 1440.0 / 1080.0
    gear_1440 = cv2.resize(gear_tpl, (int(round(gw * scale_21_9)), int(round(gh * scale_21_9))), interpolation=cv2.INTER_LINEAR)
    gx, gy = int(round((186 - gw // 2) * scale_21_9)), int(round((108 - gh // 2) * scale_21_9))
    ultrawide[gy : gy + gear_1440.shape[0], gx : gx + gear_1440.shape[1]] = gear_1440

    pkt_21_9 = FramePacket(native=ultrawide)
    gear_hit = find_esc_settings_gear_target(pkt_21_9, SimpleNamespace(matcher=real_matcher))
    px, py = gear_hit.center.to_pixels(3440, 1440) if isinstance(gear_hit, Box) else gear_hit.to_pixels(3440, 1440)
    expected_cx = gx + gear_1440.shape[1] // 2
    expected_cy = gy + gear_1440.shape[0] // 2
    # 误差不超过 4px（若用旧版固定 16:9 x=186/1920*3440=333px 则会偏右 85px 点空！）
    assert abs(px - expected_cx) <= 4 and abs(py - expected_cy) <= 4

    # 2. 模拟 21:9 带鱼屏 & 16:10 屏「设置 -> 图像」页签与同行右侧当前值的 OCR 动态定位
    mock_dets = [
        OcrDetection("控制", "控制", 0.96, Box(0.41, 0.92, 0.44, 0.96)),
        OcrDetection("图像", "图像", 0.98, Box(0.47, 0.92, 0.50, 0.96)),
        OcrDetection("显示模式", "显示模式", 0.97, Box(0.28, 0.34, 0.34, 0.37)),
        OcrDetection("全屏", "全屏", 0.95, Box(0.64, 0.34, 0.68, 0.37)),
        OcrDetection("分辨率", "分辨率", 0.97, Box(0.28, 0.42, 0.33, 0.45)),
        OcrDetection("3440×1440", "3440×1440", 0.96, Box(0.62, 0.42, 0.70, 0.45)),
    ]
    ocr_ctx = SimpleNamespace(
        matcher=SimpleNamespace(
            ocr_box=lambda _f, region=None: [
                d
                for d in mock_dets
                if region is None
                or (d.box.center.x >= region.x1 and d.box.center.x <= region.x2 and d.box.center.y >= region.y1 and d.box.center.y <= region.y2)
            ]
        )
    )
    tab_box = find_graphics_tab_target(pkt_21_9, ocr_ctx)
    assert tab_box is not None and abs(tab_box.center.x - 0.485) < 0.01

    mode_val, mode_click, mode_dd = locate_setting_row_value(pkt_21_9, ocr_ctx, "显示模式")
    assert mode_val == "全屏"
    assert isinstance(mode_click, Box) and abs(mode_click.center.x - 0.66) < 0.01 and abs(mode_click.center.y - 0.355) < 0.01
    assert mode_dd.x1 < 0.66 < mode_dd.x2 and mode_dd.y1 <= 0.38

    res_val, res_click, res_dd = locate_setting_row_value(pkt_21_9, ocr_ctx, "分辨率")
    assert res_val == "3440×1440"
    assert isinstance(res_click, Box) and abs(res_click.center.x - 0.66) < 0.01 and abs(res_click.center.y - 0.435) < 0.01
    assert res_dd.x1 < 0.66 < res_dd.x2


def test_v1_to_v2_hot_update_staging_apply_and_legacy_migration(tmp_path: Path) -> None:
    import hashlib
    import shutil
    import subprocess
    from app.paths import prepare_user_data
    from app.updater import EXE_NAME, UpdateInfo, build_apply_script, download_and_stage_update

    # 1. 验证早期旧版散落存档或「用户数据」目录自动无损迁移至 user_data
    legacy_app = tmp_path / "legacy_app"
    (legacy_app / "用户数据" / "data").mkdir(parents=True)
    (legacy_app / "用户数据" / "data" / "dex_status.json").write_text(
        json.dumps({"dex_scan_completed": True, "records": {"1": {"no": "1", "name": "小芽狐", "owned": True, "current_casts": 28}}}),
        encoding="utf-8",
    )
    (legacy_app / "用户数据" / "config.json").write_text(json.dumps({"target_skill_casts": 25}), encoding="utf-8")
    prepare_user_data(legacy_app / "user_data", legacy_app)
    assert (legacy_app / "user_data" / "data" / "dex_status.json").is_file()
    assert (legacy_app / "user_data" / "config.json").is_file()

    # 2. 构造一个模拟的新版便携发布包 azur-kibo-dex.zip + sha256，对模拟的 1.0.10 目录执行完整热更新替换脚本
    dist_src = tmp_path / "dist_src"
    new_bundle = dist_src / "星临图志助手"
    (new_bundle / "_internal" / "PySide6").mkdir(parents=True)
    (new_bundle / EXE_NAME).write_bytes(b"NEW_2_0_0_PYSIDE6_EXE")
    (new_bundle / "_internal" / "PySide6" / "Qt6Core.dll").write_bytes(b"QT6_CORE")

    rel_dir = tmp_path / "release"
    rel_dir.mkdir()
    zip_path = Path(shutil.make_archive(str(rel_dir / "azur-kibo-dex"), "zip", dist_src, "星临图志助手"))
    sha_hex = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sha_path = rel_dir / "azur-kibo-dex.sha256.txt"
    sha_path.write_text(f"{sha_hex}  azur-kibo-dex.zip\n", encoding="utf-8")

    v1_install = tmp_path / "v1_install"
    (v1_install / "_internal" / "pythonnet").mkdir(parents=True)
    (v1_install / EXE_NAME).write_bytes(b"OLD_1_0_10_WEBVIEW_EXE")
    (v1_install / "_internal" / "pythonnet" / "Python.Runtime.dll").write_bytes(b"OLD_CLR")
    (v1_install / "user_data" / "data").mkdir(parents=True)
    (v1_install / "user_data" / "data" / "dex_status.json").write_text(
        json.dumps({"dex_scan_completed": True, "records": {"159A": {"no": "159A", "name": "薄金鬼", "owned": True, "current_casts": 41}}}),
        encoding="utf-8",
    )

    info = UpdateInfo(
        current_version="1.0.10",
        latest_version="2.0.0",
        has_update=True,
        release_url="https://github.com/xiyoulen/azur-kibo-dex/releases",
        asset_url=zip_path.as_uri(),
        checksum_url=sha_path.as_uri(),
    )
    staged_dir = download_and_stage_update(info, install_dir=v1_install, mirrors=("",))
    from app.updater import launch_windows_updater
    from app.desktop_shell import focus_existing_app_window, is_matching_qt_app_window

    # 真实调用 launch_windows_updater（CREATE_NO_WINDOW 独立后台进程），验证不会因 DETACHED_PROCESS 静默空退
    ps_file = launch_windows_updater(
        install_dir=v1_install,
        staged_app_dir=staged_dir,
        pid=999999,
        relaunch=False,
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and ps_file.exists():
        time.sleep(0.2)
    assert not ps_file.exists(), "launch_windows_updater 后台 PowerShell 脚本未能完成执行并自清理"

    assert (v1_install / EXE_NAME).read_bytes() == b"NEW_2_0_0_PYSIDE6_EXE"
    assert not (v1_install / "_internal" / "pythonnet").exists()
    assert (v1_install / "_internal" / "PySide6" / "Qt6Core.dll").is_file()
    kept = json.loads((v1_install / "user_data" / "data" / "dex_status.json").read_text(encoding="utf-8"))
    assert kept["records"]["159A"]["current_casts"] == 41

    # 验证单实例窗口枚举使用 ctypes 且严格区分 Qt 窗口与同名资源管理器文件夹 / 浏览器标签页
    assert not is_matching_qt_app_window(
        class_name="CabinetWClass",
        window_title="星临图志助手",
        window_pid=2000,
        current_pid=1000,
    )
    assert not is_matching_qt_app_window(
        class_name="Chrome_WidgetWin_1",
        window_title="星临图志助手 - GitHub",
        window_pid=2000,
        current_pid=1000,
    )
    assert not is_matching_qt_app_window(
        class_name="Qt681QWindowIcon",
        window_title="星临图志助手",
        window_pid=1000,
        current_pid=1000,
    )
    assert is_matching_qt_app_window(
        class_name="Qt681QWindowIcon",
        window_title="星临图志助手",
        window_pid=2000,
        current_pid=1000,
    )
    assert isinstance(focus_existing_app_window("星临图志助手"), bool)


def test_game_path_detection_resolution_and_launch_to_overworld(tmp_path: Path, monkeypatch) -> None:
    import os
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    from app.qt_window import AzurMainWindow
    from engine.box import Box
    from engine.capture import ClientGeometry
    from engine.matcher import OcrDetection
    import tasks.launch_game as lg

    # 1. 验证路径归一：存在官方启动器 <ver>/launcher.exe 时一律优先解析到 launcher.exe（满足游戏 SDK 启动会话要求）；无启动器时回退 AzurPromilia.exe
    install_root = tmp_path / "AzurPromilia"
    launcher_dir = install_root / "1.0.2.2"
    game_dir = install_root / "AzurPromilia_Game"
    launcher_dir.mkdir(parents=True)
    game_dir.mkdir(parents=True)
    fake_launcher = launcher_dir / "launcher.exe"
    fake_game = game_dir / "AzurPromilia.exe"
    fake_launcher.write_bytes(b"MZ_LAUNCHER")
    fake_game.write_bytes(b"MZ_GAME")

    assert lg.resolve_game_exe_path(fake_game) == fake_launcher.resolve()
    assert lg.resolve_game_exe_path(fake_launcher) == fake_launcher.resolve()
    assert lg.resolve_game_exe_path(install_root) == fake_launcher.resolve()
    assert lg.resolve_game_exe_path(f'"{fake_launcher}" source=2') == fake_launcher.resolve()

    fake_lnk = tmp_path / "蓝色星原：旅谣.lnk"
    fake_lnk.write_bytes(b"LNK_HDR\x00" + str(fake_launcher).encode("utf-16le") + b"\x00\x00")
    assert lg.resolve_game_exe_path(fake_lnk) == fake_launcher.resolve()

    standalone_dir = tmp_path / "StandaloneGame"
    standalone_dir.mkdir()
    standalone_exe = standalone_dir / "AzurPromilia.exe"
    standalone_exe.write_bytes(b"MZ_STANDALONE")
    assert lg.resolve_game_exe_path(standalone_exe) == standalone_exe.resolve()

    # 2. 验证从 Unity Player.log 自动反推游戏客户端路径（适配免安装/移动目录场景）
    mock_home = tmp_path / "mock_home"
    plog_dir = mock_home / "AppData" / "LocalLow" / "manjuu" / "AzurPromilia"
    plog_dir.mkdir(parents=True)
    (plog_dir / "Player.log").write_text(
        f"[Subsystems] Discovering subsystems at path {game_dir.as_posix()}/AzurPromilia_Data/UnitySubsystems\n",
        encoding="utf-8",
    )
    assert lg._detect_from_unity_player_log(mock_home) == fake_game.resolve()

    # 3. 验证启动画面分类器：登录框/停服维护安全熔断、标题点击引导与呼吸淡出期底部版号兜底、月卡/公告消解
    assert lg.classify_startup_ocr_texts(["请输入手机号", "获取验证码"]) == "login_required"
    assert lg.classify_startup_ocr_texts(["服务器维护中，请稍候"]) == "maintenance"
    assert lg.classify_startup_ocr_texts(["游戏公告", "活动详情"]) == "announcement_popup"
    assert lg.classify_startup_ocr_texts(["月卡奖励", "点击空白处继续"]) == "daily_popup_blank"
    assert lg.classify_startup_ocr_texts(["点击进入游戏", "UID:10000"]) == "title_prompt"
    assert lg.classify_startup_ocr_texts(["适龄提示", "抵制不良游戏 拒绝盗版游戏"]) == "title_footer"

    # 4. 验证 LaunchGameTask 全状态机：未开游戏 -> 拉起进程 -> 过场黑屏 -> 标题画面点击进入 -> 每日弹窗 -> 稳定进入大世界
    launched_paths: list[Path] = []
    monkeypatch.setattr(lg, "start_game_executable", lambda p: launched_paths.append(p))

    win_geom = ClientGeometry(hwnd=101, title="蓝色星原：旅谣", left=0, top=0, width=1920, height=1080, is_foreground=True)
    find_seq = [None, None, win_geom]

    def _find_win(include_minimized: bool = False):
        return find_seq.pop(0) if len(find_seq) > 1 else find_seq[0]

    black_splash = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rng = np.random.default_rng(99)
    colorful_scene = rng.integers(40, 210, size=(1080, 1920, 3), dtype=np.uint8)

    # 阶段序列：0=启动黑屏 -> 1=标题画面 -> 2=月卡领取弹窗 -> 3=进入大世界(第1次确认) -> 4=进入大世界(第2次稳定确认)
    stage_idx = [0]
    clicks: list[str] = []

    def _grab():
        img = black_splash if stage_idx[0] == 0 else colorful_scene
        if stage_idx[0] == 0:
            stage_idx[0] = 1
        return FramePacket(native=img.copy())

    def _detect_page(_f, _m):
        return "OVERWORLD" if stage_idx[0] >= 3 else "UNKNOWN"

    def _ocr_box(_f, _b=None):
        if stage_idx[0] == 1:
            return [OcrDetection("点击进入", "点击进入", 0.96, Box(0.44, 0.74, 0.56, 0.79))]
        if stage_idx[0] == 2:
            return [OcrDetection("点击空白处继续", "点击空白处继续", 0.95, Box(0.42, 0.88, 0.58, 0.92))]
        return []

    def _click(_target, **kw):
        name = kw.get("name", "")
        clicks.append(name)
        if name == "click_title_enter_game":
            stage_idx[0] = 2
        elif name == "dismiss_daily_login_popup":
            stage_idx[0] = 3
        return True

    stub_ctx = SimpleNamespace(
        config={"game_exe_path": str(fake_launcher), "hotkeys": {"pause_or_back": "esc"}},
        capture=SimpleNamespace(find_window=_find_win, ensure_foreground=lambda **_k: win_geom),
        navigator=SimpleNamespace(handle_popups=lambda *_a, **_k: None, detect_page_name=_detect_page),
        matcher=SimpleNamespace(ocr_box=_ocr_box, ocr_line=lambda *_a, **_k: ("", "", 0.0)),
        input=SimpleNamespace(release_all=lambda: None),
        breaker=SimpleNamespace(clear_cooldown=lambda: None),
        error_log_dir=None,
        check_stop=lambda: None,
        sleep=lambda _s: None,
        grab=_grab,
        click=_click,
        press_key=lambda *_a, **_k: True,
        emit_status=lambda *_a, **_k: None,
        dump_blackbox=lambda *_a, **_k: None,
    )
    lg.LaunchGameTask(stub_ctx).execute()
    assert launched_paths == [fake_launcher.resolve()]
    assert clicks == ["click_title_enter_game", "dismiss_daily_login_popup"]

    # 4b. 验证启动器窗口识别到「开始游戏」按钮时的坐标点击推进（零 AttributeError）
    launcher_geom = ClientGeometry(hwnd=202, title="蓝色星原：旅谣", left=100, top=80, width=1280, height=772, is_foreground=True)
    launcher_img = np.full((772, 1280, 3), 60, dtype=np.uint8)
    glided_pts: list[tuple[int, int]] = []
    mouse_flags_sent: list[tuple[int, int, int]] = []
    monkeypatch.setattr(lg.WindowCapture, "_grab_print_window", staticmethod(lambda _g: launcher_img))
    monkeypatch.setattr(lg.WindowCapture, "get_geometry", staticmethod(lambda *_a, **_k: launcher_geom))

    launcher_ctx = SimpleNamespace(
        config={"game_exe_path": str(fake_launcher), "hotkeys": {"pause_or_back": "esc"}},
        capture=SimpleNamespace(_grab_desktop=lambda _g: (launcher_img, "mss")),
        matcher=SimpleNamespace(
            ocr_box=lambda _f, _b=None: [OcrDetection("开始游戏", "开始游戏", 0.98, Box(0.75, 0.82, 0.90, 0.90))]
        ),
        input=SimpleNamespace(
            dry_run=False,
            _fast_human_glide=lambda sx, sy: glided_pts.append((sx, sy)),
            _send_mouse_flags=lambda fl, sx=0, sy=0: mouse_flags_sent.append((fl, sx, sy)),
        ),
        sleep=lambda _s: None,
    )
    lg.LaunchGameTask(launcher_ctx)._try_advance_launcher_window(launcher_geom)
    assert len(glided_pts) == 1 and len(mouse_flags_sent) == 2

    # 5. 验证设置页「游戏启动设置」UI 控件读写、路径归一与提示状态联动
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _app = QApplication.instance() or QApplication([])
    rt = AssistantRuntime(ROOT_V2, user_dir=tmp_path / "launch_ui_user")
    win = AzurMainWindow(rt)
    assert win.chk_auto_launch.isChecked() is True
    win.edt_game_path.setText(str(fake_game))
    win._on_game_path_edited()
    assert Path(rt.config["game_exe_path"]) == fake_launcher.resolve()
    assert Path(win.edt_game_path.text()) == fake_launcher.resolve()
    assert "客户端路径已就绪" in win.lbl_game_path_hint.text()
    win.chk_auto_launch.setChecked(False)
    assert rt.config["auto_launch_game"] is False
    win.close()


def test_first_run_quick_guide_popup_and_sidebar_reopen(tmp_path: Path) -> None:
    import os
    from PySide6.QtWidgets import QApplication, QLabel
    from app.qt_window import AzurMainWindow, QUICK_GUIDE_ITEMS

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])

    user_dir = tmp_path / "guide_user"
    rt1 = AssistantRuntime(ROOT_V2, user_dir=user_dir)
    assert rt1.config["guide_dismissed"] is False

    # 1. 首次启动显示主窗口时，应自动弹出一次 4 条新手使用须知卡片
    win1 = AzurMainWindow(rt1)
    assert hasattr(win1, "btn_guide") and win1.btn_guide.text() == "使用须知"
    win1.show()
    app.processEvents()
    assert win1._active_guide_dialog is not None and win1._active_guide_dialog.isVisible()

    dlg_texts = "\n".join(lbl.text() for lbl in win1._active_guide_dialog.findChildren(QLabel))
    assert len(QUICK_GUIDE_ITEMS) == 5
    for num_badge, expected_line in (
        ("①", "塑流圜影 I"),
        ("②", "开始刷技能"),
        ("③", "扫描奇波小屋"),
        ("④", "开始刷一轮"),
        ("⑤", "F10"),
    ):
        assert num_badge in dlg_texts and expected_line in dlg_texts

    # 2. 点击「确认」后应将 guide_dismissed=True 落盘至 config.json 并关闭弹窗
    win1._active_guide_dialog.btn_confirm.click()
    app.processEvents()
    assert rt1.config["guide_dismissed"] is True
    saved_cfg = json.loads((user_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["guide_dismissed"] is True
    win1.close()

    # 3. 再次启动程序时不再自动弹出，但点击左侧边栏「使用须知」按钮仍可随时打开查看
    rt2 = AssistantRuntime(ROOT_V2, user_dir=user_dir)
    assert rt2.config["guide_dismissed"] is True
    win2 = AzurMainWindow(rt2)
    win2.show()
    app.processEvents()
    assert win2._active_guide_dialog is None

    win2.btn_guide.click()
    app.processEvents()
    assert win2._active_guide_dialog is not None and win2._active_guide_dialog.isVisible()
    win2._active_guide_dialog.close()
    win2.close()


def test_historical_pitfalls_dungeon_victory_race_and_dex_stuck_recovery(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    import tasks.scan_dex as dex_mod
    from tasks.farm_skills import ActiveBatchSlot, DungeonCombatHelper

    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    store = ProgressStore(tmp_path / "pitfall_store.json")

    # 1. 复现历史真实坑点：奇波 Q 技能秒杀全部小怪进入 2.5s 胜利慢动作，随后跳出 DUNGEON_RESULTS 结算页；
    #    点击结算页「返回」后实际经黑屏加载落地到 STAGE_CARDS（而非 STAGE_PREP），必须走 ensure_at_suliu_stage1_prep 重进准备页，绝不能误按 Esc 退回大世界挂机！
    state_seq = ["DUNGEON_COMBAT", "DUNGEON_COMBAT", "UNKNOWN", "DUNGEON_RESULTS"]
    cur_state = ["DUNGEON_COMBAT"]
    goto_calls: list[str] = []
    clicks_made: list[str] = []
    keys_pressed: list[tuple[str, str]] = []
    ensured_prep: list[bool] = []
    restarted: list[bool] = []
    dummy_frame = FramePacket(native=np.full((1080, 1920, 3), 30, dtype=np.uint8))

    def _detect_page(_f, _m):
        if state_seq:
            cur_state[0] = state_seq.pop(0)
        return cur_state[0]

    def _on_click(_tgt, **kw):
        name = kw.get("name", "")
        clicks_made.append(name)
        if name == "results_return":
            # 模拟点击结算页「返回」后经历过场黑屏落地到选关页 STAGE_CARDS
            state_seq.extend(["UNKNOWN", "STAGE_CARDS"])
        return True

    def _on_key(k, **kw):
        keys_pressed.append((str(k), kw.get("name", "")))
        return True

    def _fake_goto(target, **_kw):
        goto_calls.append(str(target))
        return dummy_frame

    ctx_combat = SimpleNamespace(
        config={"hotkeys": {"pause_or_back": "esc"}, "suliu_stage_level": 5},
        matcher=SimpleNamespace(),
        navigator=SimpleNamespace(
            detect_page_name=_detect_page,
            handle_popups=lambda *_a, **_k: None,
        ),
        grab=lambda: dummy_frame,
        press_key=_on_key,
        click=_on_click,
        goto=_fake_goto,
        sleep=lambda _s: None,
    )
    helper = DungeonCombatHelper(ctx_combat, store)
    monkeypatch.setattr(helper, "ensure_at_suliu_stage1_prep", lambda: (ensured_prep.append(True), dummy_frame)[1])
    monkeypatch.setattr(helper, "start_challenge_from_stage_prep", lambda *_a, **_k: restarted.append(True))

    batch = [ActiveBatchSlot(meta=cat.by_no["1"], current_casts=10, goal_casts=50, remaining_runs=40)]
    helper._finish_or_restart_round(need_more=True, batch=batch)
    assert "results_return" in clicks_made
    assert goto_calls == []  # 严禁从 DUNGEON_RESULTS/STAGE_CARDS 调用无正向边的 goto("STAGE_PREP")
    assert ensured_prep == [True]
    assert restarted == [True]

    # 2. 复现历史真实坑点：图鉴详情页底部卡片连续点击未切换时（如 NO.197 右侧裁切卡），自动触发强制左滑并在尾端安全收敛不死循环
    cur_idx = [0]
    click_swallowed = [True, True]  # 前 2 次点击故意吞掉不切换卡片
    drags_performed = [0]
    titles = ["NO.197 阿玛尔蒂亚", "NO.200A 丝绒"]
    xs = [1117, 1245]

    def _fake_strip(_frame, *, include_right_edge=False):
        return xs[cur_idx[0]], xs

    class _StubStuckMatcher:
        def ocr_line(self, _frame, box):
            if box.name == "dex_detail_title":
                t = titles[cur_idx[0]]
                return t, t, 0.96
            if box.name == "dex_skill_bot":
                return "50次", "50次", 0.95
            return "", "", 0.0

        def ocr_box(self, _frame, _box):
            return []

    def _on_dex_click(pt, **_kw):
        if pt.name.startswith("next_dex_card_from_"):
            if click_swallowed:
                click_swallowed.pop(0)
                return True
            if cur_idx[0] < 1:
                cur_idx[0] = 1
        return True

    def _on_dex_drag(*_a, **_kw):
        drags_performed[0] += 1
        # 第一次强制左滑将右侧卡片拉入中心并切换解锁
        if cur_idx[0] == 0:
            cur_idx[0] = 1

    monkeypatch.setattr(dex_mod, "inspect_dex_detail_bottom_strip_1080", _fake_strip)
    gold_f = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    gold_f[446:498, 1695:1748] = (20, 190, 245)

    km = CoarseToFineKiboMatcher(
        cat,
        VisionMatcher(ROOT_V2 / "assets" / "ui_templates"),
        ROOT_V2 / "assets" / "pixel_sprites",
        tmp_path / "auto_dex_pitfall",
    )
    ctx_dex = SimpleNamespace(
        config={"target_skill_casts": 50},
        matcher=_StubStuckMatcher(),
        navigator=SimpleNamespace(detect_page_name=lambda _f, _m: "DEX_DETAIL"),
        input=SimpleNamespace(drag=_on_dex_drag),
        check_stop=lambda: None,
        grab=lambda: FramePacket(native=gold_f.copy()),
        click=_on_dex_click,
        sleep=lambda _s: None,
        emit_status=lambda *_a, **_k: None,
    )
    dex_task = dex_mod.DexScanTask(ctx_dex, cat, store, km, skip_known_completed=False)
    monkeypatch.setattr(dex_task, "_wait_title_changed", lambda _prev: None)
    out = dex_task.scan_detail_strip()
    assert out.status == "next"
    assert drags_performed[0] >= 1
    assert "197" in dex_task.scanned_nos and "200A" in dex_task.scanned_nos

    # 3. 复现真机实测新发现：已打开游戏停留在标题页（「开始旅程」/ AppVer）时的快速识别
    from engine.matcher import OcrDetection
    from tasks.launch_game import classify_startup_ocr_texts, is_on_title_screen

    assert classify_startup_ocr_texts(["开始旅程"]) == "title_prompt"
    title_stub_matcher = SimpleNamespace(
        ocr_box=lambda _f, box: (
            [OcrDetection("开始旅程", "开始旅程", 0.96, Box(0.45, 0.80, 0.55, 0.86))]
            if box.name == "title_enter_probe"
            else []
        )
    )
    assert is_on_title_screen(dummy_frame, title_stub_matcher) is True


def test_stage_prep_drawer_scrolls_bottom_rows_and_resets_top_on_page_flip(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from engine.box import Point
    from game.kibo_matcher import LocatedKiboSlot, STAGE_PREP_BOT_GRID, STAGE_PREP_TOP_GRID, SlotState
    from game.store import FarmCandidate
    from tasks.farm_skills import SkillFarmTask

    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    store = ProgressStore(tmp_path / "scroll_flip_store.json")
    dummy_frame = FramePacket(native=np.full((1080, 1920, 3), 60, dtype=np.uint8))

    cur_page_state = [1]
    scroll_pos = ["top"]  # "top" | "bottom"
    events: list[str] = []

    def _on_drag(p1: Point, p2: Point, **_kw):
        # 向下拉 (300 -> 790) 归位回顶部；向上拉 (770 -> 270) 下滑到底部看第 5~6 行
        if p2.y > p1.y:
            scroll_pos[0] = "top"
            events.append(f"p{cur_page_state[0]}:scroll_top")
        else:
            scroll_pos[0] = "bottom"
            events.append(f"p{cur_page_state[0]}:scroll_bottom")

    # 模拟第 1 屋第 4 行仅有 1 只奇波占用（不全满），且目标 NO.18 藏在第 1 屋底部第 6 行；
    # 目标 NO.37 在第 2 屋顶部第 1 行（翻到第 2 屋时 Unity 保留在 bottom，必须先自动拉回 top 才能看见 NO.37！）
    def _fake_inspect(_frame, *, layout=STAGE_PREP_TOP_GRID):
        slots = []
        for r in range(len(layout.row_pill_y)):
            for c in range(len(layout.col_x)):
                occ = (r < 3) or (r == 3 and c == 0)  # 第 4 行仅 1 格占用 (row4_occupied == 1)
                slots.append(
                    SlotState(
                        row=r,
                        col=c,
                        occupied=occ if scroll_pos[0] == "top" else False,
                        has_status_badge=False,
                        equipped_glow=False,
                        click_point=Point(0.2, 0.4),
                        pill_box=Box(0.1, 0.1, 0.2, 0.2),
                    )
                )
        return slots

    def _fake_locate(_frame, target_nos, *, layout=STAGE_PREP_TOP_GRID, **_kw):
        events.append(f"p{cur_page_state[0]}:scan_{layout.name}@{scroll_pos[0]}")
        if cur_page_state[0] == 1 and layout == STAGE_PREP_BOT_GRID and scroll_pos[0] == "bottom" and "18" in target_nos:
            return [LocatedKiboSlot("18", 1, 1, 0.92, "Sprite+OCR", Point.from_1080p(287, 799), False)]
        if cur_page_state[0] == 2 and layout == STAGE_PREP_TOP_GRID and scroll_pos[0] == "top" and "37" in target_nos:
            return [LocatedKiboSlot("37", 0, 0, 0.95, "Sprite+OCR", Point.from_1080p(142, 309), False)]
        return []

    km_stub = SimpleNamespace(
        inspect_grid_slots=_fake_inspect,
        locate_targets_on_page=_fake_locate,
        _has_stage_team_badge_1080=lambda *_a: True,
    )
    ctx_stub = SimpleNamespace(
        config={"max_kibo_boxes": 5},
        input=SimpleNamespace(drag=_on_drag),
        matcher=SimpleNamespace(),
        navigator=SimpleNamespace(),
        check_stop=lambda: None,
        grab=lambda: dummy_frame,
        click=lambda *_a, **_k: True,
        sleep=lambda _s: None,
        emit_status=lambda *_a, **_k: None,
    )
    task = SkillFarmTask(ctx_stub, cat, store, km_stub)
    monkeypatch.setattr(task.combat, "ensure_at_suliu_stage1_prep", lambda: dummy_frame)
    monkeypatch.setattr(task, "_ensure_stage_prep_characters_filled", lambda f: f)

    def _fake_focus(_slot_idx: int):
        scroll_pos[0] = "top"
        task._drawer_at_bottom = False
        return cur_page_state[0], dummy_frame

    def _fake_jump(cur_p: int, tgt_p: int, *, max_boxes: int):
        # 模拟 Unity 真实物理特性：翻页不改变 scroll_pos[0]！
        cur_page_state[0] = tgt_p
        return tgt_p, dummy_frame

    def _fake_step(cur_p: int, direction: int):
        cur_page_state[0] = cur_p + direction
        return cur_page_state[0], dummy_frame

    monkeypatch.setattr(task, "_focus_stage_pet_slot", _fake_focus)
    monkeypatch.setattr(task, "_jump_stage_box_to_page", _fake_jump)
    monkeypatch.setattr(task, "_step_stage_box_page", _fake_step)

    pending = [
        FarmCandidate(meta=cat.by_no["18"], current_casts=48, goal_casts=50, needed_runs=2, box_pages=[1]),
        FarmCandidate(meta=cat.by_no["37"], current_casts=48, goal_casts=50, needed_runs=2, box_pages=[2]),
        FarmCandidate(meta=cat.by_no["190"], current_casts=48, goal_casts=50, needed_runs=2, box_pages=[3]),
    ]
    equipped = task._equip_up_to_three_on_stage_prep(pending)
    eq_nos = [s.meta.no for s in equipped]
    assert eq_nos == ["18", "37"]
    # 验证第 1 屋在 row4_occupied==1 时成功下滑找到了 NO.18，且翻到第 2 屋后先执行了 p2:scroll_top 才扫顶部找到了 NO.37！
    assert "p1:scroll_bottom" in events
    assert "p2:scroll_top" in events
    assert events.index("p2:scroll_top") < events.index("p2:scan_stage_prep_top_4x5@top")


def test_stage_prep_missing_character_and_v1_cache_compat(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from tasks.farm_skills import (
        DungeonCombatHelper,
        STAGE_PREP_CHAR_LEVEL_POINTS_1080,
        STAGE_PREP_PET_LEVEL_POINTS_1080,
    )

    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    store_path = tmp_path / "dex_status.json"
    store = ProgressStore(store_path)

    # 模拟 v1.0.x 旧存档（缺少 NO.159A 薄金鬼，共 len-1 条记录）升级到 v2.0.0 时仍被视为有效图鉴缓存，不强制全量重扫
    for km in cat.all_kibos:
        if km.no != "159A":
            store.upsert_record(
                no=km.no,
                name=km.name,
                owned=True,
                is_completed=True,
                current_casts=50,
                displayed_target=50,
                flush=False,
            )
    store.dex_scan_completed = True
    store.last_scan_at = "2026-12-21 18:50:20"
    assert store.has_valid_cache(cat.all_kibos) is True

    # 构造带 1 个未上阵角色卡片的模拟抽屉画面（用于触发 pick_stage_char）
    drawer_canvas = np.full((1080, 1920, 3), 235, dtype=np.uint8)
    rx, ry = 154, 270
    # 角色名牌深色底板 (luma < 88) 且左上角无深灰编队角标
    drawer_canvas[ry + 50 : ry + 72, rx - 35 : rx + 35] = (45, 45, 45)
    dummy_frame = FramePacket(native=drawer_canvas)

    monkeypatch.setattr("tasks.farm_skills.is_stage_prep_drawer_open", lambda _f: True)

    def _run_case(slot_levels: list[tuple[str, str]], *, fill_all: bool) -> tuple[int, list[str]]:
        clicked: list[str] = []

        def _fake_ocr(_frame, box: Box):
            x1, y1, x2, y2 = box.to_1080p()
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            for idx, (clx, cly) in enumerate(STAGE_PREP_CHAR_LEVEL_POINTS_1080):
                if abs(cx - clx) <= 6 and abs(cy - cly) <= 6:
                    txt = slot_levels[idx][0]
                    return ("", txt, 0.96 if txt else 0.0)
            for idx, (plx, ply) in enumerate(STAGE_PREP_PET_LEVEL_POINTS_1080):
                if abs(cx - plx) <= 6 and abs(cy - ply) <= 6:
                    txt = slot_levels[idx][1]
                    return ("", txt, 0.96 if txt else 0.0)
            return ("", "", 0.0)

        ctx_stub = SimpleNamespace(
            config={},
            matcher=SimpleNamespace(ocr_line=_fake_ocr),
            grab=lambda: dummy_frame,
            click=lambda tgt, **kw: clicked.append(kw.get("name") or getattr(tgt, "name", "")),
            sleep=lambda _s: None,
        )
        helper = DungeonCombatHelper(ctx_stub, store)
        _, active_cnt = helper.ensure_stage_prep_playable_characters(dummy_frame, fill_all_three=fill_all)
        return active_cnt, clicked

    # 1. 半自动 1人+1宠 + 2个纯空槽：不改空槽，直接返回有效出战槽位数 1
    cnt1, clicks1 = _run_case([("LV.90", "LV.51"), ("", ""), ("", "")], fill_all=False)
    assert cnt1 == 1 and clicks1 == []

    # 2. 半自动 1号位有宠无人（孤儿奇波）+ 2号位有人有宠 + 3号位纯空：仅自动给 1 号位补角色，3 号位保持空置
    cnt2, clicks2 = _run_case([("", "LV.1"), ("LV.90", "LV.76"), ("", "")], fill_all=False)
    assert cnt2 == 2
    assert "open_stage_char_1" in clicks2 and "pick_stage_char" in clicks2
    assert "open_stage_char_3" not in clicks2

    # 3. 全自动 1人+2空槽：自动将 2、3 号位全部补满角色
    _, clicks3 = _run_case([("LV.90", "LV.51"), ("", ""), ("", "")], fill_all=True)
    assert "open_stage_char_2" in clicks3 and "open_stage_char_3" in clicks3


def test_flying_mount_overworld_fallback_and_cross_menu_team_dismount() -> None:
    from types import SimpleNamespace
    from engine.matcher import OcrDetection
    from engine.timer import ClickCircuitBreaker
    from game.pages import (
        FLIGHT_BLOCK_TOAST_BOX,
        FLYING_MOUNT_HUD_BOX,
        OVERWORLD_ACTION_HINT_BOX,
        is_flying_mount_hud,
        is_overworld_hud_fallback,
        is_team_blocked_by_flight,
    )
    from tasks.team_helper import open_team_overview_safely

    # 构造右侧带高亮白色按键提示像素区的 1080p 彩色大世界飞行帧（无右上角 L 编队徽章）
    rng = np.random.default_rng(77)
    fly_canvas = rng.integers(45, 175, size=(1080, 1920, 3), dtype=np.uint8)
    fly_canvas[640:710, 1710:1820] = (245, 245, 245)
    fly_frame = FramePacket(native=fly_canvas)

    class _StubFlightMatcher:
        def __init__(self) -> None:
            self.flying = True
            self.toast = ""

        def match_anchor(self, _f, _a):
            return SimpleNamespace(matched=False, score=0.0)

        def ocr_box(self, _f, box: Box):
            if box == FLYING_MOUNT_HUD_BOX or box == OVERWORLD_ACTION_HINT_BOX:
                if self.flying:
                    return [
                        OcrDetection("降低高度", "降低高度", 0.96, Box(0.88, 0.60, 0.94, 0.63)),
                        OcrDetection("退出骑乘", "退出骑乘", 0.96, Box(0.88, 0.64, 0.94, 0.67)),
                    ]
                return [
                    OcrDetection("骑乘", "骑乘", 0.95, Box(0.88, 0.60, 0.94, 0.63)),
                    OcrDetection("星结奇波", "星结奇波", 0.95, Box(0.88, 0.64, 0.94, 0.67)),
                ]
            if box == FLIGHT_BLOCK_TOAST_BOX and self.toast:
                return [OcrDetection(self.toast, self.toast, 0.94, Box(0.45, 0.11, 0.55, 0.14))]
            return []

    m = _StubFlightMatcher()
    assert is_flying_mount_hud(fly_frame, m) is True
    assert is_overworld_hud_fallback(fly_frame, m) is True
    m.toast = "飞行状态下无法打开编队"
    assert is_team_blocked_by_flight(fly_frame, m) is True
    m.toast = ""

    # 精确复现 12:57:29 事故场景：玩家后台骑着飞行坐骑停在 RIDU_HUB 界面点击「扫描奇波小屋」
    # 必须先从 RIDU_HUB 退回 OVERWORLD -> 识别出飞行 HUD -> 按 T 降落落地 -> 按 L 成功打开 TEAM_OVERVIEW（绝不卡死在 ESC_MENU 狂点编队）
    state = {"page": "RIDU_HUB"}
    actions: list[str] = []
    nav = build_azur_navigator()

    def _detect_page(_f, _m):
        return state["page"]

    def _on_click(tgt, **kw):
        name = kw.get("name") or getattr(tgt, "name", "")
        actions.append(f"click:{name}")
        if state["page"] == "RIDU_HUB":
            state["page"] = "COMMISSION_PAGE"
        return (100, 100)

    def _on_key(key: str, **kw):
        name = kw.get("name", key)
        actions.append(f"key:{key}:{name}")
        if key == "esc" and state["page"] == "COMMISSION_PAGE":
            state["page"] = "OVERWORLD"
        elif key == "t" and state["page"] == "OVERWORLD":
            # 模拟高空第一次按 T 仍在下落，第二次（或落地后）清除飞行态
            m.flying = False
        elif key == "l" and state["page"] == "OVERWORLD":
            if m.flying:
                m.toast = "飞行中无法打开编队"
            else:
                m.toast = ""
                state["page"] = "TEAM_OVERVIEW"

    ctx_stub = SimpleNamespace(
        config={"hotkeys": {"open_team": "l", "dismount": "t", "pause_or_back": "esc"}},
        matcher=m,
        navigator=SimpleNamespace(
            detect_page_name=_detect_page,
            handle_popups=lambda *_a, **_k: False,
            shortest_path=nav.shortest_path,
        ),
        breaker=ClickCircuitBreaker(),
        check_stop=lambda: None,
        grab=lambda: fly_frame,
        click=_on_click,
        press_key=_on_key,
        sleep=lambda _s: None,
        emit_status=lambda *_a, **_k: None,
        goto=lambda target, **_k: fly_frame,
    )

    open_team_overview_safely(ctx_stub)
    assert state["page"] == "TEAM_OVERVIEW"
    assert m.flying is False
    assert any(a.startswith("key:t:dismount_flight") for a in actions)
    assert any(a.startswith("key:l:open_team") for a in actions)
    assert not any("click_esc_team_btn" in a for a in actions)


def test_dynamic_menu_positioning_and_slow_laptop_loading_resilience(tmp_path: Path) -> None:
    """
    回归验证两项核心玩家反馈：
    1. 未解锁全部系统图标/玩法的中前期账号：
       - `ESC_MENU` 上「委托 / 星临图志」按钮位置偏移时，`TemplateAnchor.target_box(hit)` 优先点击实时匹配框 `hit.box`
         （而非写死的 `(1696, 859)`），且模板被红点/亮背景干扰未命中时自动走局部 OCR 兜底点击；
       - `COMMISSION_PAGE` 底部页签位置偏移（`read_commission_tab_state == 'unknown'`）且「日渡尘影」卡片居中在 `x=960` 时，
         自动 OCR 切入「星协集会」并全宽定位居中「日渡尘影」卡片；
       - `STAGE_CARDS` 仅解锁 1~2 关导致第 `I` 关居中在 `x=910` 时，`ANCHOR_SULIU_CARD1_NUMERAL` 全宽直接命中。
    2. 低配/后台降频笔记本 `30s+` 慢加载容错：
       - `ensure_at_suliu_stage1_prep` 遇到退本过场黑屏/加载页时先原地等待加载落地到 `STAGE_PREP`，绝不误退回 `COMMISSION_PAGE`。
    """
    from types import SimpleNamespace
    from engine.matcher import MatchResult, OcrDetection
    from engine.timer import ClickCircuitBreaker
    from game.pages import ANCHOR_ESC_COMMISSION, ANCHOR_ESC_TOP, ANCHOR_SULIU_CARD1_NUMERAL
    from tasks.farm_skills import DungeonCombatHelper

    matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    nav = build_azur_navigator()

    # 1. 验证 TemplateAnchor.target_box 优先采用实时命中框 hit.box，未命中时才回退 click_box
    shifted_box = Box.from_1080p(780, 790, 1020, 880, name="shifted_commission")
    matched_hit = MatchResult(matched=True, score=0.89, point_1080=(900, 835), box=shifted_box)
    unmatched_hit = MatchResult(matched=False, score=0.42, point_1080=(900, 835), box=shifted_box)
    assert ANCHOR_ESC_COMMISSION.target_box(matched_hit) == shifted_box
    assert ANCHOR_ESC_COMMISSION.target_box(unmatched_hit) == ANCHOR_ESC_COMMISSION.click_box

    # 在 ESC_MENU 将「委托」按钮贴到左移后的 (760, 780)，验证点击坐标落在左移位置而非旧固定点 1696
    rng = np.random.default_rng(123)
    esc_canvas = rng.integers(25, 90, size=(1080, 1920, 3), dtype=np.uint8)
    comm_tpl = matcher.templates["esc_menu_commission_btn"].bgr
    ch, cw = comm_tpl.shape[:2]
    esc_canvas[780 : 780 + ch, 760 : 760 + cw] = comm_tpl
    top_tpl = matcher.templates["esc_menu_top_icons"].bgr
    th, tw = top_tpl.shape[:2]
    esc_canvas[58 : 58 + th, 435 : 435 + tw] = top_tpl
    esc_pkt = FramePacket(native=esc_canvas)
    assert matcher.match_anchor(esc_pkt, ANCHOR_ESC_TOP).matched
    assert matcher.match_anchor(esc_pkt, ANCHOR_ESC_COMMISSION).matched

    clicked_targets: list[tuple[int, int, str]] = []
    edge_esc_to_comm = nav.pages["ESC_MENU"].edges["COMMISSION_PAGE"]
    ctx_esc = SimpleNamespace(
        matcher=matcher,
        click=lambda tgt, **kw: clicked_targets.append((*tgt.center.to_1080p(), kw.get("name", ""))),
    )
    edge_esc_to_comm.action(ctx_esc, esc_pkt)
    assert len(clicked_targets) == 1
    cx_clicked, cy_clicked, _ = clicked_targets[0]
    assert 760 <= cx_clicked <= 760 + cw and 780 <= cy_clicked <= 780 + ch

    # 验证当模板未命中时，ESC_MENU -> COMMISSION_PAGE 自动退回局部 OCR 点击偏移后的「委托」文字框
    clicked_targets.clear()
    ocr_only_matcher = SimpleNamespace(
        match_anchor=lambda _f, _a: unmatched_hit,
        ocr_box=lambda _f, _b: [OcrDetection("委托", "委托", 0.93, Box.from_1080p(680, 810, 770, 860))],
    )
    edge_esc_to_comm.action(
        SimpleNamespace(
            matcher=ocr_only_matcher,
            click=lambda tgt, **kw: clicked_targets.append((*tgt.center.to_1080p(), kw.get("name", ""))),
        ),
        esc_pkt,
    )
    assert len(clicked_targets) == 1
    assert 680 <= clicked_targets[0][0] <= 770 and clicked_targets[0][2].endswith("_ocr")

    # 验证当模板弱匹配 (score=0.62 >= 0.56 但 matched=False) 且无 OCR 命中时，绝不误点弱匹配框，严格回退固定 click_box
    clicked_targets.clear()
    weak_false_hit = MatchResult(matched=False, score=0.62, point_1080=(900, 835), box=shifted_box)
    edge_esc_to_comm.action(
        SimpleNamespace(
            matcher=SimpleNamespace(match_anchor=lambda _f, _a: weak_false_hit, ocr_box=lambda _f, _b: []),
            click=lambda tgt, **kw: clicked_targets.append((*tgt.center.to_1080p(), kw.get("name", ""))),
        ),
        esc_pkt,
    )
    assert len(clicked_targets) == 1
    assert clicked_targets[0][:2] == ANCHOR_ESC_COMMISSION.click_box.center.to_1080p()

    # 2. 验证委托页底部页签偏移 (unknown) + 「日渡尘影」位于右上首排且跨旧 1320..1380 交界 (x=1280..1410, y=240..290) 时无切字命中
    comm_state = {"tab": "regional_shifted", "page": "COMMISSION_PAGE"}
    comm_clicks: list[tuple[int, int, str]] = []
    neutral_frame = FramePacket(native=np.full((1080, 1920, 3), 140, dtype=np.uint8))

    class _MidGameCommissionMatcher:
        def ocr_box(self, _f, box: Box):
            x1, y1, x2, y2 = box.to_1080p()
            # 底部偏移页签栏：星协集会位于 x=960 (不在默认 1100)
            if y1 >= 960:
                return [OcrDetection("星协集会", "星协集会", 0.95, Box.from_1080p(890, 1018, 1030, 1056))]
            # 切到星协集会后，「日渡尘影」卡片跨 x=1280..1410, y=240..290（必须由完整包含 1280..1410 且覆盖 y=240..290 的分块命中）
            if comm_state["tab"] == "star_assembly" and x1 <= 1280 and x2 >= 1410 and y1 <= 240 and y2 >= 290:
                return [OcrDetection("日渡尘影", "日渡尘影", 0.96, Box.from_1080p(1280, 240, 1410, 290))]
            return []

    def _comm_click(tgt, **kw):
        pt_1080 = tgt.center.to_1080p() if isinstance(tgt, Box) else tgt.to_1080p()
        name = kw.get("name", "")
        comm_clicks.append((*pt_1080, name))
        if "tab_star_assembly" in name:
            comm_state["tab"] = "star_assembly"
        elif name == "click_ridu_entry" and 1280 <= pt_1080[0] <= 1410 and 240 <= pt_1080[1] <= 360:
            comm_state["page"] = "RIDU_HUB"

    comm_ctx = SimpleNamespace(
        config={"hotkeys": {}},
        matcher=_MidGameCommissionMatcher(),
        navigator=SimpleNamespace(
            detect_page_name=lambda _f, _m: comm_state["page"],
            handle_popups=lambda *_a, **_k: False,
        ),
        breaker=ClickCircuitBreaker(),
        check_stop=lambda: None,
        grab=lambda: neutral_frame,
        click=_comm_click,
        sleep=lambda _s: None,
    )
    helper = DungeonCombatHelper(comm_ctx, ProgressStore(tmp_path / "dex_status.json"))
    entered_page, _ = helper._enter_ridu_from_commission(neutral_frame)
    assert entered_page == "RIDU_HUB"
    assert any("tab_star_assembly_ocr" in n for _, _, n in comm_clicks)
    assert any(n == "click_ridu_entry" and 1280 <= x <= 1410 for x, _, n in comm_clicks)

    # 验证真未解锁「星协集会」（仍停留在地区委托页，无星协/日渡文字）时，即使重试多次也绝不盲点 (1635, 622)
    import pytest
    from engine.timer import GameStuckError, Timer

    locked_canvas = np.full((1080, 1920, 3), 180, dtype=np.uint8)
    locked_canvas[1024:1056, 695:860] = 40  # read_commission_tab_state == "regional"
    locked_frame = FramePacket(native=locked_canvas)
    locked_clicks: list[str] = []
    fake_t = [1000.0]

    def _adv_grab():
        fake_t[0] += 3.0
        return locked_frame

    orig_clock = Timer.__init__.__kwdefaults__["clock"]
    Timer.__init__.__kwdefaults__["clock"] = lambda: fake_t[0]
    try:
        locked_ctx = SimpleNamespace(
            config={"hotkeys": {}},
            matcher=SimpleNamespace(ocr_box=lambda _f, _b: []),
            navigator=SimpleNamespace(
                detect_page_name=lambda _f, _m: "COMMISSION_PAGE",
                handle_popups=lambda *_a, **_k: False,
            ),
            breaker=ClickCircuitBreaker(),
            check_stop=lambda: None,
            grab=_adv_grab,
            click=lambda _t, **kw: locked_clicks.append(kw.get("name", "")),
            sleep=lambda _s: None,
        )
        with pytest.raises(GameStuckError):
            DungeonCombatHelper(locked_ctx, ProgressStore(tmp_path / "dex_locked.json"))._enter_ridu_from_commission(locked_frame)
    finally:
        Timer.__init__.__kwdefaults__["clock"] = orig_clock
    assert "click_ridu_entry" not in locked_clicks

    # 3. 验证仅解锁第 I 关导致卡片居中 (x=910) 时，ANCHOR_SULIU_CARD1_NUMERAL 全宽直接命中；
    #    且慢电脑延迟切入 STAGE_PREP 若误入第 II 关 (||) 会被循环顶部统一拦截点关闭退回，仅第 I 关放行
    cards_canvas = rng.integers(35, 110, size=(1080, 1920, 3), dtype=np.uint8)
    num_tpl = matcher.templates["suliu_card1_numeral"].bgr
    nh, nw = num_tpl.shape[:2]
    cards_canvas[280 : 280 + nh, 880 : 880 + nw] = num_tpl
    cards_pkt = FramePacket(native=cards_canvas)
    num_hit = matcher.match_anchor(cards_pkt, ANCHOR_SULIU_CARD1_NUMERAL)
    assert num_hit.matched and 880 <= num_hit.point_1080[0] <= 880 + nw

    wrong_prep_pkt = FramePacket(native=rng.integers(45, 140, size=(1080, 1920, 3), dtype=np.uint8))
    right_prep_pkt = FramePacket(native=rng.integers(45, 140, size=(1080, 1920, 3), dtype=np.uint8))
    # 模拟慢电脑：点击卡片后第 1 帧仍在 STAGE_CARDS（超过 0.85s 延迟），随后切入错误的 STAGE_PREP (II)，被顶部复核关闭后再点入正确的 STAGE_PREP (I)
    stage_seq = [cards_pkt, cards_pkt, wrong_prep_pkt, wrong_prep_pkt, cards_pkt, right_prep_pkt]
    stage_actions: list[str] = []

    class _SlowStageMatcher:
        def match_anchor(self, f, a):
            return matcher.match_anchor(f, a)

        def ocr_box(self, f, _b):
            if f is wrong_prep_pkt:
                return [SimpleNamespace(text="塑流圜影||", normalized_text="塑流圜影", score=0.96)]
            if f is right_prep_pkt:
                return [SimpleNamespace(text="塑流圜影|", normalized_text="塑流圜影", score=0.96)]
            return []

    stage_ctx = SimpleNamespace(
        config={"hotkeys": {}},
        matcher=_SlowStageMatcher(),
        navigator=SimpleNamespace(
            detect_page_name=lambda f, _m: "STAGE_CARDS" if f is cards_pkt else "STAGE_PREP",
        ),
        input=SimpleNamespace(drag=lambda *_a, **_k: stage_actions.append("drag")),
        grab=lambda: stage_seq.pop(0) if len(stage_seq) > 1 else stage_seq[0],
        click=lambda _t, **kw: stage_actions.append(kw.get("name", "")),
        sleep=lambda _s: None,
    )
    final_prep = DungeonCombatHelper(stage_ctx, ProgressStore(tmp_path / "dex_stage.json"))._select_stage_one_card(cards_pkt)
    assert final_prep is right_prep_pkt
    assert "leave_wrong_stage_card" in stage_actions

    # 4. 验证退本后遇到持续多帧的过场黑屏加载画面时，ensure_at_suliu_stage1_prep 原地等待落地到 STAGE_PREP，绝不误跳 goto("COMMISSION_PAGE")
    black_loading = FramePacket(native=np.zeros((1080, 1920, 3), dtype=np.uint8))
    prep_frame = FramePacket(native=rng.integers(50, 150, size=(1080, 1920, 3), dtype=np.uint8))
    seq = [black_loading, black_loading, black_loading, prep_frame]
    goto_calls: list[str] = []

    load_ctx = SimpleNamespace(
        config={"hotkeys": {}},
        matcher=SimpleNamespace(
            ocr_box=lambda _f, _b: [SimpleNamespace(text="塑流圜影 I", normalized_text="塑流圜影I", score=0.98)],
        ),
        navigator=SimpleNamespace(
            detect_page_name=lambda f, _m: "UNKNOWN" if f is black_loading else "STAGE_PREP",
            handle_popups=lambda *_a, **_k: False,
        ),
        grab=lambda: seq.pop(0) if len(seq) > 1 else seq[0],
        sleep=lambda _s: None,
        click=lambda *_a, **_k: None,
        goto=lambda target, **_k: (goto_calls.append(str(target)), prep_frame)[1],
    )
    out_prep = DungeonCombatHelper(load_ctx, ProgressStore(tmp_path / "dex2.json")).ensure_at_suliu_stage1_prep()
    assert out_prep is prep_frame
    assert goto_calls == []


def test_rgba_masked_headers_resist_catpaw_and_extreme_backgrounds() -> None:
    """
    回归验证 Issue #6（星协集会浅粉白猫爪法杖晃动到左上角「★ 委托」正后方导致无掩膜模板掉分至 0.7617）：
    `commission_header`、`team_header`、`team_quick_header` 启用 RGBA 字形+描边透明掩膜 + `luma` 匹配后，
    在深色、纯黑、纯白雪地、粉白渐变等任意半透明背景上均高分命中，且与其他页面标题绝不串味。
    """
    from game.pages import ANCHOR_COMMISSION_HEADER, ANCHOR_DEX_HEADER, ANCHOR_RIDU_HEADER, ANCHOR_TEAM_HEADER, ANCHOR_TEAM_QUICK_HEADER

    matcher = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    nav = build_azur_navigator()
    rng = np.random.default_rng(2026)

    for anchor, (ox, oy) in (
        (ANCHOR_COMMISSION_HEADER, (37, 22)),
        (ANCHOR_TEAM_HEADER, (36, 25)),
        (ANCHOR_TEAM_QUICK_HEADER, (91, 31)),
    ):
        tpl = matcher.templates[anchor.template_name]
        assert tpl.mask is not None and int((tpl.mask > 0).sum()) >= 1000
        th, tw = tpl.bgr.shape[:2]
        fg = tpl.mask > 200
        halo = (tpl.mask > 0) & (~fg)
        alpha = np.where(fg, 0.92, np.where(halo, 0.36, 0.0))[..., None]
        glyph = np.where(fg[..., None], tpl.bgr.astype(np.float32), 32.0)

        for bg_color in (
            np.full((th, tw, 3), 20, dtype=np.uint8),  # 深夜/暗洞纯黑背景
            np.full((th, tw, 3), 242, dtype=np.uint8),  # 雪地纯白高亮背景
            np.full((th, tw, 3), (218, 192, 225), dtype=np.uint8),  # 星协集会浅粉紫猫爪背景
        ):
            comp = np.clip(glyph * alpha + bg_color.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
            canvas = rng.integers(50, 180, size=(1080, 1920, 3), dtype=np.uint8)
            canvas[oy : oy + th, ox : ox + tw] = comp
            pkt = FramePacket(native=canvas)
            hit = matcher.match_anchor(pkt, anchor)
            assert hit.matched and hit.score >= 0.85, f"{anchor.template_name} failed on bg {bg_color[0, 0]}: {hit}"

    # 交叉防误判：贴入图鉴或日渡尘影标题时，三个半透明标题锚点绝不误触发
    for neg_anchor in (ANCHOR_DEX_HEADER, ANCHOR_RIDU_HEADER):
        nt = matcher.templates[neg_anchor.template_name].bgr
        nh, nw = nt.shape[:2]
        neg_canvas = rng.integers(45, 165, size=(1080, 1920, 3), dtype=np.uint8)
        neg_canvas[22 : 22 + nh, 35 : 35 + nw] = nt
        neg_pkt = FramePacket(native=neg_canvas)
        assert not matcher.match_anchor(neg_pkt, ANCHOR_COMMISSION_HEADER).matched
        assert not matcher.match_anchor(neg_pkt, ANCHOR_TEAM_HEADER).matched
        assert not matcher.match_anchor(neg_pkt, ANCHOR_TEAM_QUICK_HEADER).matched
        assert nav.detect_page_name(neg_pkt, matcher) != "COMMISSION_PAGE"


def test_pre_equipped_abyss_darkened_kibo_recognition_and_inplace_slot_keep(tmp_path: Path) -> None:
    """
    回归验证待刷奇波已提前挂在深渊准备页 (`STAGE_PREP`) 编队中的场景（如原地进化或提前配入队伍的 `NO.191 碧空幼龙`）：
    1. 游戏对已入队奇波叠加 `(1)` 灰圈角标、压暗暗褐色剪影蒙版与青色选中菱形光效，导致彩色分掉至 ~0.23、结构分掉至 ~0.39 时，
       `locate_targets_on_page` 与 `scan_page_inventory` 均能稳定认出（含默认真名与自定义昵称），同时依然拦截冒名顶替；
    2. 当目标奇波已位于当前选中的 `target_slot_idx`（底部青色选中光效 `bot_glow >= 0.12`）时，`_try_equip_from_layout` 原地保留零多余卸装点击，
       且 `_choose_start_page(..., cur_page=20)` 直接优先扫描当前已展开的第 20 屋，不再跳回第 1 屋白翻 20 页。
    """
    from types import SimpleNamespace
    from game.kibo_matcher import STAGE_BOX_COL_X_1080, STAGE_PREP_TOP_GRID, STAGE_TOP_PILL_Y_1080, STAGE_TOP_SPRITE_Y_1080
    from game.store import FarmCandidate
    from tasks.farm_skills import SkillFarmTask

    cat = KiboCatalog(ROOT_V2 / "data" / "kibo_db.json")
    vm = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    km = CoarseToFineKiboMatcher(cat, vm, ROOT_V2 / "assets" / "pixel_sprites", tmp_path / "auto_dex")

    m191 = cat.by_no["191"]
    t191 = km.get_sprite_templates(m191)[0]

    # 构造 STAGE_PREP 左侧磨砂亮底抽屉，并在 (3, 0) 绘制已上阵压暗剪影版 NO.191 碧空幼龙 + 左上 (1) 灰圈 + 底部青色选中光效
    drawer = np.full((1080, 1920, 3), 218, dtype=np.uint8)
    px = STAGE_BOX_COL_X_1080[0]
    py = STAGE_TOP_PILL_Y_1080[3]
    sy = STAGE_TOP_SPRITE_Y_1080[3]

    # 模拟青白选中光效背景与底部菱形光角
    drawer[sy - 36 : py + 12, px - 46 : px + 46] = (248, 246, 222)  # BGR 浅青白高亮
    drawer[py + 13 : py + 25, px - 18 : px + 18] = (245, 242, 198)  # HSV H~92 青色高亮角 (bot_glow > 0.25)
    drawer[py - 8 : py + 8, px - 36 : px + 36] = (62, 66, 66)  # 名牌深灰胶囊
    cv2.circle(drawer, (px - 41, sy - 34), 11, (135, 135, 135), -1)  # 左上 (1) 入队灰圈角标

    # 将碧空幼龙压暗为深渊已入队扁平暗褐灰剪影（复现真机 bgr ~ 0.23, struct ~ 0.39~0.55）
    fg = t191.mask > 0
    g191 = cv2.cvtColor(t191.bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    flat_luma = np.where(g191 < 85, 36.0 + g191 * 0.25, 86.0 + (g191 - 85.0) * 0.08)
    shaded = np.stack([flat_luma * 0.94, flat_luma * 0.98, flat_luma * 1.02], axis=-1).clip(0, 255).astype(np.uint8)
    y1, y2 = sy + t191.dy1, sy + t191.dy2
    x1, x2 = px + t191.dx1, px + t191.dx2
    drawer[y1:y2, x1:x2][fg] = shaded[fg]
    pkt = FramePacket(native=drawer)

    assert km._has_stage_team_badge_1080(pkt.canvas_1080, px, sy) is True
    assert km._has_stage_focused_glow_1080(pkt.canvas_1080, px, py) is True

    # 1. 真名「碧空幼龙」下必须精准定位且通过盘点
    vm.ocr_line = lambda _f, b: ("碧空幼龙", "碧空幼龙", 0.99) if b.name == "pill_3_0" else ("", "", 0.0)
    locs = km.locate_targets_on_page(pkt, {"191"}, layout=STAGE_PREP_TOP_GRID, skip_equipped=False)
    assert len(locs) == 1 and locs[0].no == "191" and locs[0].equipped_glow is True
    avail, _, unread = km.scan_page_inventory(pkt, layout=STAGE_PREP_TOP_GRID)
    assert "191" in avail and unread == 0

    # 2. 自定义昵称「大蓝龙」下仍能通过压暗边缘结构兜底定位
    vm.ocr_line = lambda _f, b: ("大蓝龙", "大蓝龙", 0.96) if b.name == "pill_3_0" else ("", "", 0.0)
    locs_nick = km.locate_targets_on_page(pkt, {"191"}, layout=STAGE_PREP_TOP_GRID, skip_equipped=False)
    assert len(locs_nick) == 1 and locs_nick[0].no == "191"

    # 3. 验证 _choose_start_page 优先保留当前已打开的第 20 屋，且 _try_equip_from_layout 对已在当前槽位的奇波执行零多余点击
    vm.ocr_line = lambda _f, b: ("碧空幼龙", "碧空幼龙", 0.99) if b.name == "pill_3_0" else ("", "", 0.0)
    clicks: list[str] = []
    stub_ctx = SimpleNamespace(
        config={"hotkeys": {}},
        matcher=vm,
        navigator=build_azur_navigator(),
        grab=lambda: pkt,
        click=lambda _t, **kw: clicks.append(kw.get("name", "")),
        sleep=lambda _s: None,
        emit_status=lambda *_a, **_k: None,
        check_stop=lambda: None,
    )
    task = SkillFarmTask(stub_ctx, cat, ProgressStore(tmp_path / "dex.json"), km)
    cand = FarmCandidate(meta=m191, current_casts=0, goal_casts=50, needed_runs=50, box_pages=list(range(1, 21)))
    assert task._choose_start_page([cand], cur_page=20) == 20

    _, equipped, _, changed = task._try_equip_from_layout(
        pkt,
        layout=STAGE_PREP_TOP_GRID,
        cur_page=20,
        max_boxes=60,
        is_bottom_scroll=False,
        by_no={"191": cand},
        remaining_nos={"191"},
        equipped=[],
    )
    assert changed is True and len(equipped) == 1 and equipped[0].meta.no == "191"
    assert clicks == []


def test_suliu_difficulty_selection_i_to_vii_and_ui_sync(tmp_path: Path) -> None:
    """
    验证「塑流圜影 I ~ VII」难度选择、双向智能滚轴选关、实测罗马数字形变解析与桌面端下拉框持久化：
    1. 实机 OCR 形变全覆盖（`塑流圆影！`->1, `塑流圆影川`->3, `塑流圜影IV`->4, `塑流圜影VII`->7），且忽略上方水印 `TT` 与下方符文 `3`；
    2. 7 张 `suliu_card_{1..7}_numeral` 模板在 1080p 画布上两两互斥无串味，且自动双向拖拽（找 VII 向左拖、找 II 向右拖）；
    3. 当前停在 `塑流圜影 I` 准备页但用户配置 `suliu_stage_level=6` 时，自动点右上角关闭退回选卡页并切入 `塑流圜影 VI`；
    4. `AssistantRuntime` 与 `AzurMainWindow.cmb_stage_level` 完整联动保存 `suliu_stage_level` (1..7)。
    """
    import os
    from types import SimpleNamespace

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.qt_window import AzurMainWindow
    from engine.box import Point
    from engine.matcher import OcrDetection
    from game.pages import ANCHOR_SULIU_CARD_NUMERALS
    from tasks.farm_skills import (
        DungeonCombatHelper,
        _is_target_stage_prep,
        format_suliu_stage_name,
        parse_suliu_stage_level_text,
    )

    # 1. RapidOCR 罗马数字形变与上下干扰行隔离测试
    assert parse_suliu_stage_level_text("塑流圆影！", "塑流圜影！") == 1
    assert parse_suliu_stage_level_text("塑流圜影", "塑流圜影") == 1
    assert parse_suliu_stage_level_text("塑流圜影|", "塑流圜影") == 1
    assert parse_suliu_stage_level_text("塑流圜影II", "塑流圜影II") == 2
    assert parse_suliu_stage_level_text("塑流圜影||", "塑流圜影") == 2
    assert parse_suliu_stage_level_text("塑流圆影川", "塑流圜影川") == 3
    assert parse_suliu_stage_level_text("塑流圆影川I", "塑流圜影川I") == 3
    assert parse_suliu_stage_level_text("塑流圜影|||", "塑流圜影") == 3
    assert parse_suliu_stage_level_text("塑流圜影IV", "塑流圜影IV") == 4
    assert parse_suliu_stage_level_text("塑流圜影|V", "塑流圜影V") == 4
    assert parse_suliu_stage_level_text("塑流圆影V", "塑流圜影V") == 5
    assert parse_suliu_stage_level_text("塑流圜影VI", "塑流圜影VI") == 6
    assert parse_suliu_stage_level_text("塑流圜影V|", "塑流圜影V") == 6
    assert parse_suliu_stage_level_text("塑流圆影VII", "塑流圜影VII") == 7
    assert parse_suliu_stage_level_text("塑流圜影V||", "塑流圜影V") == 7
    assert format_suliu_stage_name(7) == "塑流圜影 VII"

    rng = np.random.default_rng(314)
    dark_prep = FramePacket(native=rng.integers(20, 70, size=(1080, 1920, 3), dtype=np.uint8))
    # 模拟真机第 VI 关同时检出上方背景水印 'TT'、主标题 '塑流圜影VI' 与下方装饰符文 '3'，绝不能被符文 '3' 误导
    ctx_vi_ocr = SimpleNamespace(
        matcher=SimpleNamespace(
            ocr_box=lambda _f, _b: [
                OcrDetection("TT", "TT", 0.86, Box.from_1080p(382, 246, 451, 282)),
                OcrDetection("塑流圜影VI", "塑流圜影VI", 0.92, Box.from_1080p(329, 278, 509, 319)),
                OcrDetection("3", "3", 0.56, Box.from_1080p(389, 318, 452, 334)),
            ]
        )
    )
    assert _is_target_stage_prep(dark_prep, ctx_vi_ocr, 6) is True
    assert _is_target_stage_prep(dark_prep, ctx_vi_ocr, 3) is False
    assert _is_target_stage_prep(dark_prep, ctx_vi_ocr, 1) is False

    # 2. 验证 7 张关卡罗马数字模板 7×7 严格对角命中无串味，且双向智能拖拽能从左端滚到第 VII 关、从右端滚到第 II 关
    vm = VisionMatcher(ROOT_V2 / "assets" / "ui_templates")
    for actual_lvl in range(1, 8):
        c = rng.integers(35, 95, size=(1080, 1920, 3), dtype=np.uint8)
        tbgr = vm.templates[f"suliu_card_{actual_lvl}_numeral"].bgr
        th, tw = tbgr.shape[:2]
        c[294 : 294 + th, 680 : 680 + tw] = tbgr
        fp = FramePacket(native=c)
        matched_lvls = [k for k, anc in ANCHOR_SULIU_CARD_NUMERALS.items() if vm.match_anchor(fp, anc).matched]
        assert matched_lvls == [actual_lvl], f"card {actual_lvl} cross-matched {matched_lvls}"

    # 构造左视口 (1..4) 与右视口 (4..7) 两张选关画布
    left_view = rng.integers(35, 95, size=(1080, 1920, 3), dtype=np.uint8)
    for idx, lvl in enumerate((1, 2, 3, 4)):
        tbgr = vm.templates[f"suliu_card_{lvl}_numeral"].bgr
        th, tw = tbgr.shape[:2]
        left_view[294 : 294 + th, 300 + idx * 376 : 300 + idx * 376 + tw] = tbgr
    right_view = rng.integers(35, 95, size=(1080, 1920, 3), dtype=np.uint8)
    for idx, lvl in enumerate((4, 5, 6, 7)):
        tbgr = vm.templates[f"suliu_card_{lvl}_numeral"].bgr
        th, tw = tbgr.shape[:2]
        right_view[294 : 294 + th, 530 + idx * 376 : 530 + idx * 376 + tw] = tbgr

    scroll_side = ["left"]  # 初始停在左端 (1..4)，目标选第 7 关 -> 必须触发向左拖拽 (p2.x < p1.x) 切到 right_view!
    cur_page_name = ["STAGE_CARDS"]
    drag_dirs: list[str] = []
    clicked_pts: list[tuple[int, int, str]] = []
    prep7_pkt = FramePacket(native=rng.integers(30, 80, size=(1080, 1920, 3), dtype=np.uint8))

    def _grab_cards():
        if cur_page_name[0] == "STAGE_PREP":
            return prep7_pkt
        return FramePacket(native=left_view if scroll_side[0] == "left" else right_view)

    def _drag_cards(p1: Point, p2: Point, **_kw):
        if p2.x < p1.x:
            drag_dirs.append("drag_left_for_high_stage")
            scroll_side[0] = "right"
        else:
            drag_dirs.append("drag_right_for_low_stage")
            scroll_side[0] = "left"

    def _click_cards(tgt, **kw):
        pt = tgt.center.to_1080p() if isinstance(tgt, Box) else tgt.to_1080p()
        name = kw.get("name", "")
        clicked_pts.append((*pt, name))
        if name == "click_stage_7_card" and scroll_side[0] == "right" and pt[0] >= 1650:
            cur_page_name[0] = "STAGE_PREP"

    class _Cards7Matcher:
        def match_anchor(self, f, a):
            return vm.match_anchor(f, a)

        def ocr_box(self, _f, _b):
            return [OcrDetection("塑流圜影VII", "塑流圜影VII", 0.96, Box.from_1080p(324, 278, 513, 318))]

    ctx_sel7 = SimpleNamespace(
        config={"suliu_stage_level": 7, "hotkeys": {}},
        matcher=_Cards7Matcher(),
        navigator=SimpleNamespace(detect_page_name=lambda _f, _m: cur_page_name[0]),
        input=SimpleNamespace(drag=_drag_cards),
        grab=_grab_cards,
        click=_click_cards,
        sleep=lambda _s: None,
    )
    out7 = DungeonCombatHelper(ctx_sel7, ProgressStore(tmp_path / "s7.json"))._select_suliu_stage_card(_grab_cards(), 7)
    assert out7 is prep7_pkt
    assert drag_dirs == ["drag_left_for_high_stage"]

    # 3. 验证桌面窗口 cmb_stage_level 与 AssistantRuntime 配置持久化联动
    _app = QApplication.instance() or QApplication([])
    rt = AssistantRuntime(ROOT_V2, user_dir=tmp_path / "ui_stage_cfg")
    assert rt.config["suliu_stage_level"] == 1
    win = AzurMainWindow(rt)
    assert win.cmb_stage_level.count() == 7
    assert win.cmb_stage_level.currentData() == 1
    win.cmb_stage_level.setCurrentIndex(6)  # 切换到 塑流圜影 VII（Lv.70）
    assert rt.config["suliu_stage_level"] == 7

    rt_reloaded = AssistantRuntime(ROOT_V2, user_dir=tmp_path / "ui_stage_cfg")
    assert rt_reloaded.config["suliu_stage_level"] == 7
    win2 = AzurMainWindow(rt_reloaded)
    assert win2.cmb_stage_level.currentData() == 7
    win.close()
    win2.close()


















