"""在 2560×1440 基准画面中识别界面状态、图鉴进度、小屋库存和战斗技能状态。"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from pathlib import Path
from typing import Callable, Collection, Optional

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from core.image_files import read_image, write_image

# 已知高频字形相近 OCR 混淆字符映射（如小字号下“哞”极易被识别为“啤”、“哗”或“²”）
OCR_CHAR_NORMALIZE = str.maketrans(
    {
        "啤": "哞",
        "哗": "哞",
        "眸": "哞",
        "²": "哞",
        "利": "莉",
        "圆": "圜",
        "０": "0",
        "１": "1",
        "２": "2",
        "３": "3",
        "４": "4",
        "５": "5",
        "６": "6",
        "７": "7",
        "８": "8",
        "９": "9",
        "／": "/",
    }
)


class ScreenState(str, Enum):
    UNKNOWN = "UNKNOWN"
    OVERWORLD = "OVERWORLD"
    ESC_MENU = "ESC_MENU"
    DEX_GRID = "DEX_GRID"
    DEX_DETAIL = "DEX_DETAIL"
    TEAM_OVERVIEW = "TEAM_OVERVIEW"
    TEAM_PRESET_LIST = "TEAM_PRESET_LIST"
    TEAM_QUICK = "TEAM_QUICK"
    TEAM_SLOT_VIEW = "TEAM_SLOT_VIEW"
    KIBO_BOX_GRID = "KIBO_BOX_GRID"
    KIBO_SORT_MODAL = "KIBO_SORT_MODAL"
    TEAM_EXIT_DIALOG = "TEAM_EXIT_DIALOG"
    COMMISSION_PAGE = "COMMISSION_PAGE"
    RIDU_HUB = "RIDU_HUB"
    STAGE_CARDS = "STAGE_CARDS"
    STAGE_PREP = "STAGE_PREP"
    STAGE_PRESET_LIST = "STAGE_PRESET_LIST"
    DUNGEON_BUFF_BANNER = "DUNGEON_BUFF_BANNER"
    DUNGEON_PRE_COMBAT = "DUNGEON_PRE_COMBAT"
    DUNGEON_COMBAT = "DUNGEON_COMBAT"
    DUNGEON_PAUSE = "DUNGEON_PAUSE"
    DUNGEON_RESULTS = "DUNGEON_RESULTS"
    DUNGEON_DEFEAT = "DUNGEON_DEFEAT"


@dataclass
class KiboMeta:
    no: str
    sort_key: float
    id: str
    name: str
    element: str
    race: str
    stage: str
    role: str
    special: bool


@dataclass
class DexCardSlot:
    no: str
    sort_key: float
    row: int
    col: int
    click_x: int
    click_y: int
    unlocked: bool
    cyan_ratio: float
    meta: Optional[KiboMeta]


@dataclass
class DexSkillProgress:
    no: str
    name: str
    is_completed: bool
    current_casts: int
    displayed_target: int
    raw_texts: list[str]
    gold_saturation: float
    reward_progress: dict[str, str] = field(default_factory=dict)


# 2560x1440 精确几何常量（由实录视频标定）
TEAM_QUICK_BUTTON_ROI = (1760, 1265, 2520, 1405)
TEAM_LIST_BUTTON_ROI = (2305, 12, 2420, 110)
DEX_COL_NO_X = [239, 561, 883, 1204, 1525, 1846, 2167]
DEX_ROW_NO_Y = [219, 595, 973]

KIBO_BOX_COL_X = [415, 609, 803, 997, 1191, 1385, 1579, 1772, 1966, 2159]
KIBO_BOX_ROW_PILL_Y = [730, 926, 1122]
KIBO_BOX_ROW_SPRITE_Y = [672, 868, 1064]
QUICK_TEAM_PET_POINTS = [(984, 392), (1405, 330), (1820, 393)]
QUICK_TEAM_LEVEL_POINTS = [(993, 460), (1411, 402), (1840, 463)]
QUICK_TEAM_CHARACTER_POINTS = [(867, 332), (1278, 270), (1697, 332)]


class VisionEngine:
    def __init__(
        self, root_dir: Path, abort_checker: Optional[Callable[[], None]] = None, *,
        ocr_threads: int = -1, auto_sprite_dir: Path | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.abort_checker = abort_checker
        self._ocr_lock = threading.Lock()
        self.ocr = RapidOCR(intra_op_num_threads=ocr_threads, inter_op_num_threads=ocr_threads)
        self._inventory_templates: dict[str, list[np.ndarray]] | None = {} if ocr_threads == 1 else None
        self.tpl_dir = root_dir / "assets" / "ui_templates"
        self.sprite_dir = root_dir / "assets" / "pixel_sprites"
        self.auto_sprite_dir = auto_sprite_dir if auto_sprite_dir is not None else self.sprite_dir / "auto_dex"
        self.auto_sprite_dir.mkdir(parents=True, exist_ok=True)

        self.templates: dict[str, np.ndarray] = {}
        for p in self.tpl_dir.glob("*.png"):
            im = read_image(p, cv2.IMREAD_COLOR)
            if im is not None:
                self.templates[p.stem] = im

        db_path = root_dir / "data" / "kibo_db.json"
        raw_db = json.loads(db_path.read_text(encoding="utf-8"))
        self.kibos_by_no: dict[str, KiboMeta] = {}
        self.kibos_by_name: dict[str, KiboMeta] = {}
        self.all_kibos: list[KiboMeta] = []
        for item in raw_db.get("pets", []):
            km = KiboMeta(
                no=str(item["no"]).upper(),
                sort_key=float(item["sort_key"]),
                id=str(item["id"]),
                name=str(item["name"]),
                element=str(item.get("element", "")),
                race=str(item.get("race", "")),
                stage=str(item.get("stage", "")),
                role=str(item.get("role", "")),
                special=bool(item.get("special", False)),
            )
            self.kibos_by_no[km.no] = km
            self.kibos_by_name[km.name] = km
            self.all_kibos.append(km)

    # -------------------- 基础 OCR 与模板工具 --------------------

    def ocr_roi(
        self, frame: np.ndarray, roi: Optional[tuple[int, int, int, int]] = None
    ) -> list[tuple[int, int, str, float, list[list[float]]]]:
        """返回 [(cx, cy, text, score, abs_box), ...]，坐标均已转换回 2560x1440 全局坐标。"""
        if roi is not None:
            x1, y1, x2, y2 = roi
            sub = frame[max(0, y1) : min(frame.shape[0], y2), max(0, x1) : min(frame.shape[1], x2)]
            ox, oy = max(0, x1), max(0, y1)
        else:
            sub = frame
            ox, oy = 0, 0
        if sub.size == 0:
            return []
        if self.abort_checker is not None:
            self.abort_checker()
        with self._ocr_lock:
            res, _ = self.ocr(sub, use_cls=False)
        if self.abort_checker is not None:
            self.abort_checker()
        out = []
        for box, txt, score in res or []:
            abs_box = [[pt[0] + ox, pt[1] + oy] for pt in box]
            cx = int(round(np.mean([pt[0] for pt in abs_box])))
            cy = int(round(np.mean([pt[1] for pt in abs_box])))
            out.append((cx, cy, str(txt).strip(), float(score), abs_box))
        return out

    def ocr_line(self, frame: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[str, float]:
        """使用 CRNN 识别指定区域内的单行文本，省略文本检测与方向分类。"""
        x1, y1, x2, y2 = roi
        sub = frame[max(0, y1) : min(frame.shape[0], y2), max(0, x1) : min(frame.shape[1], x2)]
        if sub.size == 0:
            return "", 0.0
        if self.abort_checker is not None:
            self.abort_checker()
        with self._ocr_lock:
            res, _ = self.ocr(sub, use_det=False, use_cls=False)
        if res and res[0]:
            txt, sc = res[0]
            return str(txt).strip(), float(sc)
        return "", 0.0

    def match_ui_template(
        self,
        frame: np.ndarray,
        tpl_name: str,
        roi: Optional[tuple[int, int, int, int]] = None,
    ) -> tuple[float, tuple[int, int]]:
        tpl = self.templates.get(tpl_name)
        if tpl is None:
            return 0.0, (0, 0)
        if roi is not None:
            x1, y1, x2, y2 = roi
            sub = frame[y1:y2, x1:x2]
            ox, oy = x1, y1
        else:
            sub = frame
            ox, oy = 0, 0
        if sub.shape[0] < tpl.shape[0] or sub.shape[1] < tpl.shape[1]:
            return 0.0, (0, 0)
        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        cx = ox + max_loc[0] + tpl.shape[1] // 2
        cy = oy + max_loc[1] + tpl.shape[0] // 2
        return float(max_val), (cx, cy)

    def match_kibo_name(self, raw_text: str, preferred_element: str = "") -> tuple[Optional[KiboMeta], float]:
        """利用 215 只公测奇波词表对 OCR 文本进行精确或模糊纠错匹配（例如 '焰啤啤' -> '焰哞哞'）。"""
        cleaned = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9·]", "", raw_text.translate(OCR_CHAR_NORMALIZE))
        cleaned = re.sub(r"^(?:NO|No|no|LV|Lv|lv)\.?\d+[A-Za-z]*", "", cleaned).strip()
        if not cleaned:
            return None, 0.0
        if cleaned in self.kibos_by_name:
            return self.kibos_by_name[cleaned], 1.0

        best_meta: Optional[KiboMeta] = None
        best_score = 0.0
        for km in self.all_kibos:
            if km.name in cleaned:
                return km, 0.96
            sim = SequenceMatcher(None, cleaned, km.name).ratio()
            # 首字一致且长度一致加权（如 焰²² / 焰啤啤 / 焰哗哗 -> 焰哞哞）
            if len(cleaned) == len(km.name) and cleaned[0] == km.name[0]:
                sim += 0.15
                if len(cleaned) == 3 and cleaned[1] == cleaned[2] and km.name[1] == km.name[2]:
                    sim += 0.25
            if preferred_element and km.element == preferred_element:
                sim += 0.06
            if sim > best_score:
                best_score = sim
                best_meta = km

        if best_score >= 0.68:
            return best_meta, min(1.0, best_score)
        return None, best_score

    # 全局界面状态识别。

    def detect_screen_state(self, frame: np.ndarray) -> ScreenState:
        if self.is_dungeon_defeat(frame):
            return ScreenState.DUNGEON_DEFEAT
        # 1. 时序暂停 (Esc 副本菜单)
        sc_pause, _ = self.match_ui_template(frame, "pause_title", (550, 580, 1050, 820))
        if sc_pause > 0.78:
            return ScreenState.DUNGEON_PAUSE

        # 根据页签亮度和生态记录标题区分图鉴网格与详情页。
        sc_dex, _ = self.match_ui_template(frame, "dex_header", (30, 15, 320, 120))
        if sc_dex > 0.78:
            tab_diff = float(frame[48:84, 980:1240].mean()) - float(frame[48:84, 1320:1580].mean())
            if tab_diff > 55.0:
                return ScreenState.DEX_DETAIL
        sc_ecology, _ = self.match_ui_template(frame, "dex_ecology_header", (1735, 490, 1920, 594))
        if sc_dex > 0.78 or sc_ecology > 0.83:
            if sc_dex > 0.52 and sc_ecology > 0.83:
                return ScreenState.DEX_DETAIL
            sc_tabs, _ = self.match_ui_template(frame, "dex_detail_top_tabs", (880, 20, 1680, 120))
            if sc_tabs > 0.72:
                return ScreenState.DEX_DETAIL
            if sc_dex > 0.78:
                return ScreenState.DEX_GRID

        # 主菜单与大世界 HUD。
        sc_esc_comm, _ = self.match_ui_template(frame, "esc_menu_commission_btn", (1400, 960, 2500, 1340))
        sc_esc_dex, _ = self.match_ui_template(frame, "esc_menu_dex_btn", (800, 1180, 2450, 1420))
        sc_esc_top, _ = self.match_ui_template(frame, "esc_menu_top_icons", (560, 65, 800, 160))
        if sc_esc_comm > 0.70 or sc_esc_dex > 0.72 or sc_esc_top > 0.76:
            return ScreenState.ESC_MENU

        sc_ow, _ = self.match_ui_template(frame, "overworld_team_L_badge", (2270, 180, 2540, 290))
        if sc_ow > 0.72:
            return ScreenState.OVERWORLD

        # 4. 委托页面 (纯模板 1ms)
        sc_comm, _ = self.match_ui_template(frame, "commission_header", (25, 15, 220, 120))
        if sc_comm > 0.78:
            return ScreenState.COMMISSION_PAGE

        # 5. 编队界面 (快捷编队 / 总览 / 槽位 / 奇波小屋3x10)
        sc_quick_header, _ = self.match_ui_template(frame, "team_quick_header", (100, 22, 293, 104))
        if sc_quick_header >= 0.80:
            return ScreenState.TEAM_QUICK
        sc_preset, _ = self.match_ui_template(frame, "preset_drawer_title", (60, 150, 280, 260))
        if sc_preset > 0.76:
            sc_list_icon, _ = self.match_ui_template(frame, "team_list_icon", TEAM_LIST_BUTTON_ROI)
            if sc_list_icon > 0.80:
                return ScreenState.TEAM_PRESET_LIST
        sc_team, _ = self.match_ui_template(frame, "team_header", (20, 15, 220, 120))
        if sc_team > 0.78:
            sc_quick, _ = self.match_ui_template(frame, "team_quick_btn", TEAM_QUICK_BUTTON_ROI)
            if sc_quick > 0.78:
                return ScreenState.TEAM_OVERVIEW
            sc_col, _ = self.match_ui_template(frame, "kibo_box_collapse_btn", (2110, 1250, 2235, 1360))
            sc_exp, _ = self.match_ui_template(frame, "kibo_box_expand_btn", (2110, 1250, 2235, 1360))
            if sc_col > 0.78 and sc_col >= sc_exp:
                return ScreenState.KIBO_BOX_GRID
            if sc_exp > 0.78 and sc_exp > sc_col:
                return ScreenState.TEAM_SLOT_VIEW
            return ScreenState.TEAM_OVERVIEW

        # 副本战斗、开战前画面及横幅。
        sc_dg_exit, _ = self.match_ui_template(frame, "dungeon_exit_hud", (20, 10, 135, 125))
        if sc_dg_exit > 0.76:
            sc_timer, _ = self.match_ui_template(frame, "dungeon_timer_left", (1110, 180, 1310, 270))
            if sc_timer > 0.72 or self.is_dungeon_combat_active(frame):
                return ScreenState.DUNGEON_COMBAT
            return ScreenState.DUNGEON_PRE_COMBAT

        sc_buff, _ = self.match_ui_template(frame, "buff_close_tip", (1100, 1330, 1460, 1420))
        if sc_buff > 0.72:
            return ScreenState.DUNGEON_BUFF_BANNER

        if self.is_dungeon_results(frame):
            return ScreenState.DUNGEON_RESULTS

        # 7. 编队未启用退出弹窗 & 整理小屋弹窗
        sc_dlg, _ = self.match_ui_template(frame, "dialog_tip_header", (680, 520, 880, 650))
        if sc_dlg > 0.76:
            return ScreenState.TEAM_EXIT_DIALOG

        if sc_preset > 0.76:
            return ScreenState.STAGE_PRESET_LIST

        if self.is_kibo_sort_modal(frame):
            return ScreenState.KIBO_SORT_MODAL

        # 日渡尘影入口、关卡列表及出战准备。
        sc_prep, _ = self.match_ui_template(frame, "stage_prep_start_btn", (1820, 1155, 2250, 1270))
        if sc_prep > 0.72:
            return ScreenState.STAGE_PREP

        sc_ridu, _ = self.match_ui_template(frame, "ridu_header", (25, 15, 260, 115))
        if sc_ridu > 0.74:
            sc_hub, _ = self.match_ui_template(frame, "ridu_hub_center", (1040, 480, 1520, 800))
            if sc_hub > 0.65 or self._looks_like_ridu_hub_by_ocr(frame):
                return ScreenState.RIDU_HUB
            return ScreenState.STAGE_CARDS

        # 兜底：大世界右上角“L 编队”在玩家改过编队快捷键或遇到高饱和发光背景（如紫色荧光树）时模板分可能很低，
        # 通过右下角大世界专属快捷提示栏（骑乘 / 星结奇波 / 动作表情 / 唤回奇波 / 退出骑乘）兜底识别。
        if getattr(self, "ocr", None) is not None:
            hud_items = self.ocr_roi(frame, (2200, 820, 2550, 1140))
            hud_text = "".join(t for _, _, t, sc, _ in hud_items if sc >= 0.65)
            hud_hits = sum(
                1 for kw in ("骑乘", "星结奇波", "动作表情", "唤回奇波", "退出骑乘", "降低高度")
                if kw in hud_text
            )
            if hud_hits >= 2:
                return ScreenState.OVERWORLD

        return ScreenState.UNKNOWN

    def _looks_like_ridu_hub_by_ocr(self, frame: np.ndarray) -> bool:
        """兜底识别日渡尘影主页：分块高分辨率 OCR，避免整屏降采样把「塑流圜影 I」的 I 吃掉而误判。"""
        if getattr(self, "ocr", None) is None:
            return False
        hdr_txt = "".join(t for _, _, t, _, _ in self.ocr_roi(frame, (60, 90, 620, 240)))
        if any(kw in hdr_txt for kw in ("塑流", "圜影", "汐变")):
            return False
        for roi in ((180, 420, 1100, 1180), (980, 420, 1700, 1180)):
            has_branch = False
            for _, _, txt, conf, _ in self.ocr_roi(frame, roi):
                norm = "".join(txt.split()).translate(str.maketrans("圆寰1l|！!Ⅰ", "圜圜IIIIII"))
                if conf < 0.60 or "塑流" not in norm:
                    continue
                if re.search(r"[I23456789V]+$", norm):
                    return False
                has_branch = True
            if has_branch:
                return True
        return False

    # -------------------- 模块一：星临图志（奇波图鉴）识别 --------------------

    def scan_dex_grid_page(self, frame: np.ndarray) -> list[DexCardSlot]:
        """识别图鉴当前页的卡片编号和解锁状态。"""
        cards: list[DexCardSlot] = []
        for row, cy in enumerate(DEX_ROW_NO_Y):
            for col, cx in enumerate(DEX_COL_NO_X):
                txt, sc = self.ocr_line(frame, (cx - 55, cy - 22, cx + 115, cy + 22))
                if not txt:
                    continue
                norm = txt.translate(OCR_CHAR_NORMALIZE).strip()
                m = re.search(r"N[O0o]\.?\s*(\d+[A-Za-z]*)", norm)
                if not m:
                    continue
                no_str = m.group(1).upper()

                bx1, by1 = max(0, cx + 120), max(0, cy - 35)
                bx2, by2 = min(2560, cx + 210), min(1440, cy + 40)
                badge = frame[by1:by2, bx1:bx2]
                cyan_ratio = 0.0
                if badge.size > 0:
                    b_hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
                    cyan_ratio = float(((b_hsv[:, :, 0] >= 78) & (b_hsv[:, :, 0] <= 108) & (b_hsv[:, :, 1] > 65)).mean())
                unlocked = cyan_ratio >= 0.10
                meta = self.kibos_by_no.get(no_str)
                sort_k = meta.sort_key if meta else self._fallback_sort_key(no_str)

                click_x = cx + 75
                click_y = cy + 125

                if unlocked:
                    self._cache_auto_pixel_template_from_dex(frame, cx, cy, no_str)

                cards.append(
                    DexCardSlot(
                        no=no_str,
                        sort_key=sort_k,
                        row=row,
                        col=col,
                        click_x=click_x,
                        click_y=click_y,
                        unlocked=unlocked,
                        cyan_ratio=cyan_ratio,
                        meta=meta,
                    )
                )

        cards.sort(key=lambda c: c.sort_key)
        return cards

    def _cache_auto_pixel_template_from_dex(self, frame: np.ndarray, no_cx: int, no_cy: int, no_str: str) -> None:
        out_p = self.auto_sprite_dir / f"NO_{no_str}.png"
        if out_p.exists():
            return
        y1, y2 = max(0, no_cy + 58), min(1440, no_cy + 168)
        x1, x2 = max(0, no_cx + 18), min(2560, no_cx + 140)
        patch = frame[y1:y2, x1:x2]
        if patch.shape[0] < 60 or patch.shape[1] < 60:
            return
        tw = int(round(patch.shape[1] * 120 / 168))
        th = int(round(patch.shape[0] * 120 / 168))
        scaled = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_NEAREST)
        hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
        fg_mask = ((hsv[:, :, 2] < 182) | (hsv[:, :, 1] >= 45)).astype(np.uint8) * 255
        rgba = np.dstack([scaled, fg_mask])
        write_image(out_p, rgba)

    def cache_auto_pixel_template_from_patch(self, sprite_patch: np.ndarray, no_str: str, src_card_w: int = 176) -> None:
        """从暂存的详情页底部小卡像素块离线生成 120px 比例透明前景模板（零前台耗时）。"""
        if sprite_patch is None or sprite_patch.shape[0] < 140 or sprite_patch.shape[1] < 155:
            return
        out_p = self.auto_sprite_dir / f"NO_{no_str.upper()}.png"
        if out_p.exists():
            previous = read_image(out_p, cv2.IMREAD_UNCHANGED)
            if previous is not None and previous.shape[0] >= 94 and previous.shape[1] >= 105:
                return
        tw = max(48, int(round(sprite_patch.shape[1] * 120 / max(100, src_card_w))))
        th = max(48, int(round(sprite_patch.shape[0] * 120 / max(100, src_card_w))))
        scaled = cv2.resize(sprite_patch, (tw, th), interpolation=cv2.INTER_NEAREST)
        hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
        fg_mask = ((hsv[:, :, 2] < 182) | (hsv[:, :, 1] >= 45)).astype(np.uint8) * 255
        rgba = np.dstack([scaled, fg_mask])
        write_image(out_p, rgba)

    def find_unlocked_dex_grid_slots_fast(self, frame: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """
        根据卡片右上角的青色徽章定位当前页已解锁的卡片。
        返回 [(row, col, click_x, click_y, cyan_ratio), ...]。
        """
        unlocked_slots: list[tuple[int, int, int, int, float]] = []
        for row, cy in enumerate(DEX_ROW_NO_Y):
            for col, cx in enumerate(DEX_COL_NO_X):
                bx1, by1 = max(0, cx + 120), max(0, cy - 35)
                bx2, by2 = min(2560, cx + 210), min(1440, cy + 40)
                badge = frame[by1:by2, bx1:bx2]
                if badge.size == 0:
                    continue
                b_hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
                cyan_ratio = float(((b_hsv[:, :, 0] >= 78) & (b_hsv[:, :, 0] <= 108) & (b_hsv[:, :, 1] > 65)).mean())
                if cyan_ratio >= 0.10:
                    unlocked_slots.append((row, col, cx + 75, cy + 125, cyan_ratio))
        return unlocked_slots

    def inspect_dex_detail_bottom_strip(
        self, frame: np.ndarray, include_right_edge: bool = False
    ) -> tuple[Optional[int], list[int]]:
        """
        根据颜色和连通域分析详情页底部卡片条。
          - `gold_cx`: 当前选中卡片（金色上下边框）的真实中心 X 坐标（含左边缘半截裁剪还原）；若已滑出左边界则为 None；
          - `unlocked_click_xs`: 当前视口安全区内所有已解锁卡片的点击中心 X 列表（升序）。
            默认仅采集完整露在视口内 [470..2088] 的卡片，将右侧半露卡片留给下一次零惯性定距滑动拉回左侧后再点；
            到达滚动范围右端后，传入 `include_right_edge=True` 将识别范围扩展至 2125。
        """
        x_min, x_max_gold = 470, 2125
        top_b = cv2.cvtColor(frame[1146:1173, x_min:x_max_gold], cv2.COLOR_BGR2HSV)
        bot_b = cv2.cvtColor(frame[1342:1375, x_min:x_max_gold], cv2.COLOR_BGR2HSV)
        top_gold = ((top_b[:, :, 0] >= 12) & (top_b[:, :, 0] <= 32) & (top_b[:, :, 1] > 55) & (top_b[:, :, 2] > 170)).astype(np.uint8)
        bot_gold = ((bot_b[:, :, 0] >= 12) & (bot_b[:, :, 0] <= 32) & (bot_b[:, :, 1] > 55) & (bot_b[:, :, 2] > 170)).astype(np.uint8)
        # 两条边框应落在同一列。仅在一侧出现的金色立绘或卡面装饰不能参与定位。
        gold_xs = np.flatnonzero((top_gold.sum(axis=0) >= 2) & (bot_gold.sum(axis=0) >= 2))
        runs = np.split(gold_xs, np.flatnonzero(np.diff(gold_xs) > 12) + 1)
        border = max(runs, key=len)
        gold_cx: Optional[int] = None
        if len(border) >= 24:
            g_left = int(border[0])
            g_right = int(border[-1])
            g_span = g_right - g_left
            # 若已选中卡左半截被左视口边界(x=470)裁掉，由金框右边缘向左推半卡宽(88px)还原真实中心，防止中心右偏跳过下一张卡
            if g_left <= 8 and g_span < 125:
                gold_cx = g_right + x_min - 88
            else:
                gold_cx = x_min + (g_left + g_right) // 2

        x_max_badge = 2125 if include_right_edge else 2088
        max_click_x = 2080 if include_right_edge else 2040
        strip_top = cv2.cvtColor(frame[1158:1226, x_min:x_max_badge], cv2.COLOR_BGR2HSV)
        cyan_m = ((strip_top[:, :, 0] >= 78) & (strip_top[:, :, 0] <= 108) & (strip_top[:, :, 1] > 65)).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        cyan_m = cv2.morphologyEx(cyan_m, cv2.MORPH_CLOSE, kernel)
        num, _, stats, centroids = cv2.connectedComponentsWithStats(cyan_m)

        raw_xs: list[int] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= 320:
                bx = int(round(float(centroids[i][0]) + x_min))
                click_x = max(492, min(max_click_x, bx - 48))
                raw_xs.append(click_x)
        raw_xs.sort()

        unlocked_click_xs: list[int] = []
        for cx in raw_xs:
            if not unlocked_click_xs or abs(cx - unlocked_click_xs[-1]) >= 95:
                unlocked_click_xs.append(cx)
        return gold_cx, unlocked_click_xs

    @staticmethod
    def extract_dex_detail_crops(
        frame: np.ndarray, gold_cx: Optional[int] = None
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        前台裁剪详情页，所有文字识别由后台处理：
          - title_crop: 左上 `NO.xxx 奇波名` (84x520)
          - records_crop: 右侧 `生态记录` 的技能、等级、六维和星结奖励
          - sprite_crop: 底部当前选中卡完整像素图区域，仅抓取完全露出的卡片
        """
        title_crop = frame[292:376, 85:605].copy()
        records_crop = frame[580:1050, 1778:2375].copy()
        sprite_crop: Optional[np.ndarray] = None
        if gold_cx is not None and 550 <= gold_cx <= 2045:
            sprite_crop = frame[1219:1362, gold_cx - 80:gold_cx + 80].copy()
        return title_crop, records_crop, sprite_crop

    def _resolve_dex_no_and_name(self, raw_title_text: str) -> tuple[str, str]:
        """从标题文本（如 'NO.12A苗鸡' / 'NO.4焰啤²'）解析并交叉校验标准图鉴编号与奇波名称。"""
        norm_t = raw_title_text.translate(OCR_CHAR_NORMALIZE).strip()
        m = re.search(r"N[O0o]\.?\s*([0-9IlOo]+[A-Za-z]?)\s*(.*)", norm_t)
        no_str = ""
        raw_name = norm_t
        if m:
            raw_no = m.group(1)
            raw_name = m.group(2).strip()
            # 编号数字位常见形近修正 (I/l -> 1, O/o -> 0)，保留末尾字母形态后缀 (如 11A, 12A)
            if raw_no and raw_no[-1].isalpha() and len(raw_no) >= 2 and raw_no[-1].upper() in {"A", "B", "C"}:
                num_part = raw_no[:-1].translate(str.maketrans({"I": "1", "l": "1", "O": "0", "o": "0"}))
                no_str = (num_part + raw_no[-1].upper()).strip()
            else:
                no_str = raw_no.translate(str.maketrans({"I": "1", "l": "1", "O": "0", "o": "0"})).upper().strip()

        matched_by_name, name_sim = self.match_kibo_name(raw_name) if raw_name else (None, 0.0)

        # 处理 '12A' 末尾 'A' 被误读为 '4' 的情况
        if no_str and no_str not in self.kibos_by_no and no_str.endswith("4"):
            alt_a = no_str[:-1] + "A"
            if alt_a in self.kibos_by_no and matched_by_name is not None and matched_by_name.no == alt_a and name_sim >= 0.76:
                no_str = alt_a

        meta = self.kibos_by_no.get(no_str) if no_str else None
        if meta is not None:
            # 若 OCR 名称极高置信匹配到另一只同前缀亚种（如 124 vs 12A 苗鸡），以亚种为准
            if (
                matched_by_name is not None
                and name_sim >= 0.92
                and matched_by_name.name != meta.name
                and no_str.endswith("4")
                and (no_str[:-1] + "A") == matched_by_name.no
            ):
                return matched_by_name.no, matched_by_name.name
            return meta.no, meta.name

        if self.is_dex_number_after_catalog(no_str, self.kibos_by_no):
            return no_str, raw_name
        if matched_by_name is not None and name_sim >= 0.76:
            return matched_by_name.no, matched_by_name.name
        return no_str, raw_name

    def read_dex_crop_title(self, title_crop: np.ndarray) -> tuple[str, str]:
        title, _ = self.ocr_line(title_crop, (10, 8, 485, 80))
        number, name = self._resolve_dex_no_and_name(title)
        if number in self.kibos_by_no:
            return number, name
        items = self.ocr_roi(title_crop)
        verified_no, verified_name = self._resolve_dex_no_and_name(" ".join(text for _, _, text, _, _ in items))
        if self.is_dex_number_after_catalog(verified_no, self.kibos_by_no) and verified_no != number:
            return "", ""
        return verified_no, verified_name

    def parse_captured_dex_crops(
        self,
        title_crop: np.ndarray,
        records_crop: np.ndarray,
        sprite_crop: Optional[np.ndarray] = None,
        hint_no: str = "",
        hint_name: str = "",
    ) -> DexSkillProgress | str | None:
        """解析已收录条目的进度。确认编号超出词表时，仅返回其编号。"""
        no_str = hint_no.upper().strip()
        kibo_name = hint_name.strip()

        if not no_str or not kibo_name:
            no_str, kibo_name = self.read_dex_crop_title(title_crop)

        if not no_str and not kibo_name:
            return None
        if self.is_dex_number_after_catalog(no_str, self.kibos_by_no):
            return no_str

        if no_str and sprite_crop is not None:
            self.cache_auto_pixel_template_from_patch(sprite_crop, no_str)

        reward_progress = self._read_dex_reward_progress(records_crop)
        row1_crop = records_crop[:102, 132:577] if records_crop.shape[0] >= 470 else records_crop
        end_patch = row1_crop[15:85, 350:420]
        gold_sat = float(cv2.cvtColor(end_patch, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) if end_patch.size else 0.0

        line_bot, _ = self.ocr_line(row1_crop, (20, 46, 235, 90))
        norm_bot = line_bot.translate(OCR_CHAR_NORMALIZE)

        # 金色背景表示技能次数已达到当前档位。
        if gold_sat >= 38.0:
            tier_m = re.search(r"(\d+)\s*次", norm_bot)
            disp_tgt = int(tier_m.group(1)) if tier_m else 50
            return DexSkillProgress(
                no=no_str,
                name=kibo_name,
                is_completed=True,
                current_casts=disp_tgt,
                displayed_target=disp_tgt,
                raw_texts=[line_bot] if line_bot else ["50次"],
                gold_saturation=gold_sat,
                reward_progress=reward_progress,
            )

        # 优先读取第二行中的当前次数和目标次数。
        frac_match = re.search(r"(\d+)\s*/\s*(\d+)", norm_bot)
        if frac_match:
            curr = int(frac_match.group(1))
            tgt = int(frac_match.group(2))
            return DexSkillProgress(
                no=no_str,
                name=kibo_name,
                is_completed=False,
                current_casts=curr,
                displayed_target=tgt,
                raw_texts=[line_bot],
                gold_saturation=gold_sat,
                reward_progress=reward_progress,
            )

        # 第二行无法解析时，读取第一行或检测进度区内的文本框。
        line_top, _ = self.ocr_line(row1_crop, (20, 12, 435, 52))
        raw_texts = [x for x in (line_top, line_bot) if x]
        joined = " ".join(raw_texts).translate(OCR_CHAR_NORMALIZE)
        frac_match = re.search(r"(\d+)\s*/\s*(\d+)", joined)
        if not frac_match:
            row1_ocr = self.ocr_roi(row1_crop)
            raw_texts = [t for _, _, t, _, _ in row1_ocr]
            joined = " ".join(raw_texts).translate(OCR_CHAR_NORMALIZE)
            frac_match = re.search(r"(\d+)\s*/\s*(\d+)", joined)

        tier_match = re.search(r"(\d+)\s*次", joined)
        displayed_target = int(tier_match.group(1)) if tier_match else 50

        if frac_match:
            curr = int(frac_match.group(1))
            tgt = int(frac_match.group(2))
            is_done = False
            displayed_target = max(displayed_target, tgt)
        else:
            is_done = gold_sat >= 38.0
            curr = displayed_target if is_done else 0

        return DexSkillProgress(
            no=no_str,
            name=kibo_name,
            is_completed=is_done,
            current_casts=curr,
            displayed_target=displayed_target,
            raw_texts=raw_texts,
            gold_saturation=gold_sat,
            reward_progress=reward_progress,
        )

    def _read_dex_reward_progress(self, crop: np.ndarray) -> dict[str, str]:
        if crop.shape[0] < 470:
            return {}
        progress: dict[str, str] = {}
        for key, roi, maximum, badge_y in (
            ("level", (152, 175, 290, 213), 999, 174),
            ("potential", (152, 318, 248, 354), 6, 302),
        ):
            text, _ = self.ocr_line(crop, roi)
            count = self._dex_reward_fraction(text, maximum)
            if count is None:
                items = self.ocr_roi(crop, roi)
                count = self._dex_reward_fraction(" ".join(item[2] for item in items), maximum)
            if count is not None:
                progress[key] = count
                continue
            badge = cv2.cvtColor(crop[badge_y - 17:badge_y + 17, 16:64], cv2.COLOR_BGR2HSV)
            green = cv2.inRange(badge, (38, 90, 115), (88, 255, 255))
            if cv2.countNonZero(green) / green.size >= 0.045:
                progress[key] = "已完成"

        text, confidence = self.ocr_line(crop, (362, 413, 587, 461))
        remaining = re.search(r"还可获取\s*([0-5])\s*次", text.translate(OCR_CHAR_NORMALIZE))
        if remaining and confidence >= 0.65:
            progress["bond"] = f"{5 - int(remaining[1])}/5"
        else:
            text, confidence = self.ocr_line(crop, (141, 412, 497, 464))
            if confidence >= 0.65 and "全部领取完成" in text:
                progress["bond"] = "5/5"
        return progress

    @staticmethod
    def _dex_reward_fraction(text: str, maximum: int) -> Optional[str]:
        match = re.search(r"(\d+)\s*/\s*(\d+)", text.translate(OCR_CHAR_NORMALIZE))
        if match:
            current, total = map(int, match.groups())
            if 0 < total <= maximum and current <= total:
                return f"{current}/{total}"
        return None

    def parse_dex_detail_progress(
        self, frame: np.ndarray, hint_no: str = "", hint_name: str = ""
    ) -> Optional[DexSkillProgress]:
        """裁剪完整画面后复用图鉴详情解析。"""
        title_crop, row1_crop, sprite_crop = self.extract_dex_detail_crops(frame)
        progress = self.parse_captured_dex_crops(
            title_crop, row1_crop, sprite_crop=sprite_crop, hint_no=hint_no, hint_name=hint_name
        )
        return progress if isinstance(progress, DexSkillProgress) else None

    # -------------------- 模块二：整理小屋、编队10 与 奇波小屋 3x10 匹配 --------------------

    def is_kibo_sort_modal(self, frame: np.ndarray) -> bool:
        panel = cv2.cvtColor(frame[335:405, 520:760], cv2.COLOR_BGR2HSV)
        if float(panel[:, :, 2].mean()) <= 212.0 or float(panel[:, :, 1].mean()) >= 24.0:
            return False
        title, _ = self.ocr_line(frame, (365, 318, 615, 400))
        return "整理" in title.replace(" ", "")

    def read_kibo_box_number(self, frame: np.ndarray, *, quick: bool = False) -> Optional[int]:
        name_area = (1155, 542, 1405, 581) if quick else (1145, 525, 1405, 561)
        name, confidence = self.ocr_line(frame, name_area)
        clean_name = re.sub(r"\s+", "", name.translate(OCR_CHAR_NORMALIZE))
        match = re.search(r"(?:奇波[\u4e00-\u9fa5]{1,3}|小[\u4e00-\u9fa5]|小屋)0*([1-9]\d?)号", clean_name)
        if not match:
            match = re.search(r"奇波小[\u4e00-\u9fa5]0*([1-9]\d?)(?=\D|$)", clean_name)
        if match and confidence >= 0.62:
            return int(match.group(1))

        number_area = (1263, 523, 1298, 545) if quick else (1263, 503, 1298, 525)
        text, confidence = self.ocr_line(frame, number_area)
        stripped = text.strip()
        if (confidence >= 0.70 and re.fullmatch(r"0*[1-9]\d?", stripped)) or (
            confidence >= 0.50 and re.fullmatch(r"0[1-9]", stripped)
        ):
            num = int(stripped)
            if (
                num in (11, 21)
                and isinstance(frame, np.ndarray)
                and frame.shape[0] >= 910
                and frame.shape[1] >= 2480
            ):
                lx = 166 if quick else 100
                left_patch = frame[875:910, lx - 11 : lx + 11]
                if (
                    left_patch.size > 0
                    and float(np.median(left_patch.min(axis=2))) < 200.0
                    and not self.has_previous_kibo_box(frame, quick=quick)
                    and self.has_next_kibo_box(frame, quick=quick)
                ):
                    return 1
            return num
        return None

    @staticmethod
    def _detect_page_chevron(patch: np.ndarray, *, left: bool) -> bool:
        """检测左右翻页箭头 `<` / `>`，同时校验笔画占比与背景反差，防止雪地/亮白背景整片误判为箭头。"""
        if not isinstance(patch, np.ndarray) or patch.size == 0:
            return False
        m = patch.min(axis=2)
        med = float(np.median(m))
        if float(m.max()) < 228.0 or (float(m.max()) - med) < 25.0:
            return False
        arrow = (m >= 230) & (m >= med + 22.0)
        frac = float(arrow.mean())
        if not (0.04 <= frac <= 0.42):
            return False
        if left:
            return bool(
                arrow[:9, 11:].any()
                and arrow[12:24, :10].any()
                and arrow[26:, 11:].any()
                and not arrow[14:21, 14:].all()
            )
        return bool(
            arrow[:9, :11].any()
            and arrow[12:24, 12:].any()
            and arrow[26:, :11].any()
            and not arrow[14:21, :8].all()
        )

    @classmethod
    def has_previous_kibo_box(cls, frame: np.ndarray, *, quick: bool = False) -> bool:
        if not isinstance(frame, np.ndarray):
            return True
        x = 166 if quick else 100
        return cls._detect_page_chevron(frame[875:910, x - 11 : x + 11], left=True)

    @classmethod
    def has_next_kibo_box(cls, frame: np.ndarray, *, quick: bool = False) -> bool:
        # 编队展开网格右侧箭头的上、中央和下三段白色笔画。
        if not isinstance(frame, np.ndarray):
            return False
        x = 2374 if quick else 2461
        return cls._detect_page_chevron(frame[875:910, x - 11 : x + 11], left=False)

    @staticmethod
    def read_kibo_box_grid_edges(frame: np.ndarray) -> Optional[np.ndarray]:
        """取 30 个槽位的名称和底座边缘。空槽也有底座，转场中未出现的槽位没有。"""
        left, top = 350, 700
        gray = cv2.cvtColor(frame[top:1160, left:2230], cv2.COLOR_BGR2GRAY)
        edges = cv2.Laplacian(gray, cv2.CV_16S)
        slots = np.stack([
            edges[y - top - 10:y - top + 38, x - left - 40:x - left + 50]
            for y in KIBO_BOX_ROW_PILL_Y for x in KIBO_BOX_COL_X
        ])
        if ((np.abs(slots) > 20).mean(axis=(1, 2)) < 0.025).any():
            return None
        return slots

    @staticmethod
    def _quick_team_glow(patch: np.ndarray) -> float:
        h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
        return float(((h >= 80) & (h <= 110) & (s >= 18) & (v >= 180)).mean())

    def quick_team_slot_selected(self, frame: np.ndarray, slot: int) -> bool:
        x, y = QUICK_TEAM_PET_POINTS[slot]
        if self._quick_team_glow(frame[y - 55:y + 52, x + 55:x + 78]) > 0.20:
            return True
        score, _ = self.match_ui_template(frame, "quick_team_empty_selected", (x - 38, y - 85, x + 56, y + 12))
        return score >= 0.72

    def read_quick_team_character_slots(self, frame: np.ndarray) -> tuple[set[int], set[int]]:
        """分别确认空位和已入队角色，转场或识别不清的槽位暂不归类。"""
        empty = set()
        occupied = set()
        for slot, (x, y) in enumerate(QUICK_TEAM_CHARACTER_POINTS):
            roi = (x - 44, y - 38, x + 45, y + 37)
            if any(self.match_ui_template(frame, name, roi)[0] >= 0.74 for name in (
                "quick_team_char_empty", "quick_team_char_empty_selected",
            )):
                empty.add(slot)
                continue
            level, confidence = self.ocr_line(frame, (x - 43, y + 106, x + 42, y + 149))
            if confidence >= 0.65 and re.fullmatch(r"LV\.?\d{1,3}", "".join(level.upper().split())):
                occupied.add(slot)
        return empty, occupied

    def is_quick_team_character_picker(self, frame: np.ndarray) -> bool:
        text, confidence = self.ocr_line(frame, (1180, 546, 1378, 580))
        return confidence >= 0.65 and "角色选择" in "".join(text.split())

    @staticmethod
    def quick_team_character_cards(frame: np.ndarray) -> list[tuple[int, int]]:
        cards = []
        for y in (710, 924, 1138):
            for x in range(395, 2160, 196):
                nameplate = cv2.cvtColor(frame[y + 66:y + 86, x - 38:x + 38], cv2.COLOR_BGR2GRAY)
                if (nameplate < 85).mean() >= 0.22 and (nameplate > 190).mean() >= 0.06:
                    cards.append((x, y))
        return cards

    @classmethod
    def has_previous_quick_team_character_page(cls, frame: np.ndarray) -> bool:
        if not isinstance(frame, np.ndarray):
            return False
        return cls._detect_page_chevron(frame[875:910, 155:177], left=True)

    def is_quick_team_kibo_picker(self, frame: np.ndarray) -> bool:
        title, _ = self.ocr_line(frame, (1145, 532, 1415, 591))
        title = re.sub(r"\s+", "", title)
        if "角色选择" in title:
            return False
        if "小屋" in title or "奇波小" in title or self.read_kibo_box_number(frame, quick=True) is not None:
            return True
        # 暂时读不到页码时，确认网格里显示的是奇波等级或名字。
        for row, col in ((0, 0), (0, 3), (1, 0), (2, 0)):
            x, y = KIBO_BOX_COL_X[col], KIBO_BOX_ROW_PILL_Y[row]
            text, confidence = self.ocr_line(frame, (x - 58, y - 14, x + 76, y + 14))
            if confidence >= 0.75 and (re.fullmatch(r"[Ll][Vv]\.?\s*\d+", text) or text in self.kibos_by_name):
                return True
        return False

    def read_quick_team_occupied_slots(self, frame: np.ndarray) -> set[int]:
        occupied = set()
        for slot, (x, y) in enumerate(QUICK_TEAM_LEVEL_POINTS):
            text, confidence = self.ocr_line(frame, (x - 18, y - 14, x + 37, y + 14))
            plate = cv2.cvtColor(frame[y - 7:y + 8, x + 16:x + 31], cv2.COLOR_BGR2GRAY)
            if confidence >= 0.62 and re.search(r"(?:[Ll][Vv]|[\u4e00-\u9fa5]{2})", text):
                occupied.add(slot)
            elif (plate < 110).mean() > 0.46 and (plate > 200).mean() > 0.08:
                # 徽章底板仍在，但文字可能被特效遮挡，按占用处理。
                occupied.add(slot)
        return occupied

    def find_team_empty_kibo(self, frame: np.ndarray, slot: int) -> Optional[tuple[int, int]]:
        left, right = ((360, 620), (1025, 1290), (1960, 2300))[slot]
        score, point = self.match_ui_template(frame, "team_empty_kibo", (left, 670, right, 900))
        return point if score >= 0.77 else None

    def read_quick_team_equipped_cards(self, frame: np.ndarray) -> set[tuple[int, int]]:
        """已携带的卡片具有左右两条青色高亮边和下部菱形亮边。"""
        return {
            (x - 8, y) for x in KIBO_BOX_COL_X for y in KIBO_BOX_ROW_SPRITE_Y
            if self._quick_team_glow(frame[y + 67:y + 91, x - 25:x + 25]) > 0.12
            and (
                (self._quick_team_glow(frame[y + 22:y + 77, x - 72:x - 49]) > 0.25
                 and self._quick_team_glow(frame[y + 22:y + 77, x + 48:x + 71]) > 0.25)
                or
                (self._quick_team_glow(frame[y - 25:y + 24, x - 77:x - 63]) > 0.45
                 and self._quick_team_glow(frame[y - 25:y + 24, x + 63:x + 77]) > 0.45)
            )
        }

    def get_current_team_header(self, frame: np.ndarray) -> str:
        items = self.ocr_roi(frame, (2040, 20, 2345, 105))
        return " ".join(t for _, _, t, _, _ in items)

    def read_team_preset_rows(self, frame: np.ndarray) -> dict[int, int]:
        """读取预设编队列表左侧的两位编号和行标题位置。"""
        rows = {}
        for _, y, text, score, _ in self.ocr_roi(frame, (129, 237, 203, 1160)):
            number = text.translate(OCR_CHAR_NORMALIZE).strip()
            if score >= 0.85 and re.fullmatch(r"[0-9]{2}", number) and int(number) > 0:
                rows[int(number)] = y
        return rows

    @staticmethod
    def is_stage_preset_row_selected(frame: np.ndarray, row_y: int) -> bool:
        badge = frame[row_y - 10:row_y + 11, 983:1004]
        hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (15, 75, 180), (38, 255, 255))
        return cv2.countNonZero(yellow) / yellow.size > 0.50

    def is_team_blocked_by_flight(self, frame: np.ndarray) -> bool:
        toast, confidence = self.ocr_line(frame, (1110, 160, 1450, 204))
        return confidence >= 0.65 and all(word in toast for word in ("飞行", "无法", "编队"))

    def is_flying_mount_hud(self, frame: np.ndarray) -> bool:
        exit_text, exit_confidence = self.ocr_line(frame, (2310, 894, 2436, 948))
        if exit_confidence < 0.65 or "退出骑乘" not in exit_text.replace(" ", ""):
            return False
        lower_text, confidence = self.ocr_line(frame, (2265, 846, 2401, 892))
        return confidence >= 0.65 and "降低高度" in lower_text.replace(" ", "")

    @staticmethod
    def read_kibo_box_names_toggle(frame: np.ndarray, *, quick: bool) -> bool | None:
        """读取「显示名字」开关。滑块或底色未就位时返回 None。"""
        x, y = (710, 1350) if quick else (954, 1302)
        left = frame[y - 6:y + 7, x + 6:x + 22]
        track = frame[y - 6:y + 7, x + 29:x + 41]
        right = frame[y - 11:y + 12, x + 46:x + 69]
        hsv_right = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
        gold = (cv2.inRange(hsv_right, (12, 90, 190), (38, 255, 255)) > 0).mean()
        if gold >= 0.32 and (track.min(axis=2) >= 208).mean() >= 0.55:
            return True
        gray_track = (track.min(axis=2) >= 85) & (track.max(axis=2) <= 185)
        if gold <= 0.06 and gray_track.mean() >= 0.80 and (left.min(axis=2) >= 208).mean() >= 0.55:
            return False
        return None

    def read_kibo_box_inventory(self, frame: np.ndarray) -> tuple[set[str], set[str], int]:
        """盘点一屋，区分已识别、同名及无法读出的有卡槽位。"""
        names: dict[str, set[str]] = {}
        for km in self.all_kibos:
            names.setdefault(km.name, set()).add(km.no)
        labels = self.ocr_roi(frame, (290, 555, 2260, 1185))
        badged_slots = self._read_kibo_box_badged_slots(frame, labels)
        by_slot: dict[tuple[int, int], set[str]] = {}
        hints: dict[tuple[int, int], list[str]] = {}
        for row, y in enumerate(KIBO_BOX_ROW_PILL_Y):
            for col, x in enumerate(KIBO_BOX_COL_X):
                texts = [self.ocr_line(frame, (x - 58, y - 18, x + 76, y + 18))]
                if (row, col) in badged_slots:
                    # 徽章横条位于 y-34..y-6，补一次避开徽章的紧贴下沿裁剪以提升名称可读率。
                    texts.append(self.ocr_line(frame, (x - 58, y - 9, x + 76, y + 16)))
                texts.extend((text, confidence) for lx, ly, text, confidence, _ in labels
                             if abs(lx - x) <= 78 and abs(ly - y) <= 14)
                confirmed: set[str] = set()
                for text, confidence in texts:
                    name = re.sub(r"\s+", "", text.translate(OCR_CHAR_NORMALIZE))
                    if name not in names:
                        name = re.sub(r"^(?:异色|闪光|星彩)", "", name)
                    if confidence >= 0.72:
                        confirmed.update(names.get(name, set()))
                if confirmed:
                    by_slot[row, col] = confirmed
                    continue
                # 空槽没有名称底板或像素小人；避免半透明背景边缘单靠 Laplacian 误判空槽为未识别槽位。
                caption = cv2.cvtColor(frame[y - 8:y + 9, x - 42:x + 28], cv2.COLOR_BGR2GRAY)
                caption_dark = float((caption < 100).mean())
                sprite_y = KIBO_BOX_ROW_SPRITE_Y[row]
                sprite = cv2.cvtColor(frame[sprite_y - 25:sprite_y + 28, x - 36:x + 28], cv2.COLOR_BGR2GRAY)
                edges = cv2.Laplacian(sprite, cv2.CV_16S)
                has_level = any(re.match(r"(?i)^lv\.?\s*\d+", text) for text, _ in texts)
                has_card = (
                    has_level
                    or caption_dark >= 0.32
                    or (caption_dark >= 0.16 and (np.abs(edges) > 38).mean() >= 0.08)
                    or (row, col) in badged_slots
                )
                if has_card:
                    by_slot[row, col] = set()
                    hints[row, col] = [text for text, score in texts if score >= 0.35 and re.search(r"[\u4e00-\u9fa5]{2}", text)]

        unresolved_slots = {slot for slot, nos in by_slot.items() if not nos}
        if unresolved_slots:
            scores: dict[tuple[int, int], list[tuple[float, str]]] = {slot: [] for slot in unresolved_slots}
            known_here = set().union(*by_slot.values())
            candidate_slots: dict[str, set[tuple[int, int]]] = {}
            likely: dict[tuple[int, int], set[str]] = {}
            for slot in unresolved_slots:
                ranked = sorted(
                    (max((SequenceMatcher(None, text, name).ratio() for text in hints[slot]), default=0.0), name)
                    for name in names
                )[-6:]
                likely[slot] = {no for sim, name in ranked if sim >= 0.66 for no in names[name]}
                candidates = known_here | {no for sim, name in ranked if sim >= 0.35 for no in names[name]}
                if slot in badged_slots or not likely[slot]:
                    candidates = self.kibos_by_no.keys()
                for no in candidates:
                    candidate_slots.setdefault(no, set()).add(slot)
            for no, slots in candidate_slots.items():
                if self.abort_checker is not None:
                    self.abort_checker()
                for slot, score in self._score_box_slots_by_pixel_sprite(frame, self.kibos_by_no[no], slots=slots).items():
                    scores[slot].append((score, no))
            for slot, matches in scores.items():
                matches.sort(reverse=True)
                if len(matches) >= 2:
                    best_score, no = matches[0]
                    margin = best_score - matches[1][0]
                    text_agrees = no in likely[slot]
                    if (
                        (text_agrees and best_score >= 0.52 and margin >= 0.08)
                        or (best_score >= 0.56 and margin >= 0.12)
                    ):
                        by_slot[slot] = {no}
                    elif best_score >= 0.55:
                        # 存在高置信候选但彼此分差不足（如近亲亚种）时，仅把这些候选标为待定，不触发全局一票否决。
                        plausible = {
                            cand_no for sc, cand_no in matches[:5] if sc >= max(0.48, best_score - 0.15)
                        } | likely[slot]
                        if len(plausible) >= 2:
                            by_slot[slot] = plausible

            # 彩色匹配仍未识别的槽位（如异色/星彩奇波同时被徽章遮挡名字），追加一次灰度模板兜底。
            still_unresolved = {slot for slot in unresolved_slots if not by_slot[slot]}
            if still_unresolved and isinstance(frame, np.ndarray):
                gray_scores: dict[tuple[int, int], list[tuple[float, str]]] = {slot: [] for slot in still_unresolved}
                for no, meta in self.kibos_by_no.items():
                    if self.abort_checker is not None:
                        self.abort_checker()
                    for slot, g_score in self._score_box_slots_by_pixel_sprite(
                        frame, meta, slots=still_unresolved, grayscale=True
                    ).items():
                        gray_scores[slot].append((g_score, no))
                for slot, matches in gray_scores.items():
                    matches.sort(reverse=True)
                    if len(matches) < 2:
                        continue
                    best_score, no = matches[0]
                    margin = best_score - matches[1][0]
                    text_agrees = no in likely[slot]
                    if (
                        (text_agrees and best_score >= 0.58 and margin >= 0.08)
                        or (best_score >= 0.68 and margin >= 0.12)
                    ):
                        by_slot[slot] = {no}
                    elif best_score >= 0.60:
                        plausible = {
                            cand_no for sc, cand_no in matches[:5] if sc >= max(0.54, best_score - 0.12)
                        } | likely[slot]
                        if len(plausible) >= 2:
                            by_slot[slot] = plausible

        available: set[str] = set()
        ambiguous: set[str] = set()
        unreadable = int(not by_slot and any("未解锁" in text or "已锁定" in text for _, _, text, _, _ in labels))
        for nos in by_slot.values():
            if not nos:
                unreadable += 1
            elif len(nos) > 1:
                ambiguous.update(nos)
            else:
                available.update(nos)
        return available, ambiguous, unreadable

    def read_kibo_box_cards(
        self, frame: np.ndarray, targets: set[str], *, at: tuple[int, int] | None = None,
    ) -> list[tuple[str, int, int]]:
        """按页面顺序返回已识别目标的位置。"""
        names: dict[str, list[str]] = {}
        for km in self.all_kibos:
            names.setdefault(km.name, []).append(km.no)
        target_names = {name: nos[0] for name, nos in names.items() if len(nos) == 1 and nos[0] in targets}
        ambiguous_target_names = {
            name: nos for name, nos in names.items() if len(nos) > 1 and any(no in targets for no in nos)
        }
        if not target_names and not ambiguous_target_names:
            return []

        slots: dict[tuple[int, int], str] = {}
        ambiguous_slots: dict[tuple[int, int], list[str]] = {}
        badged_unmatched_slots: set[tuple[int, int]] = set()
        fuzzy_likely: dict[tuple[int, int], set[str]] = {}
        unbadged_fallback_slots: set[tuple[int, int]] = set()
        is_image = isinstance(frame, np.ndarray)
        has_real_image = is_image and bool(frame.size and frame.max() > 0)
        for row, y in enumerate(KIBO_BOX_ROW_PILL_Y):
            for col, x in enumerate(KIBO_BOX_COL_X):
                if at is not None and at != (x - 8, KIBO_BOX_ROW_SPRITE_Y[row]):
                    continue
                has_badge = is_image and self._has_kibo_status_badge(frame, row, col)
                text, score = self.ocr_line(frame, (x - 58, y - 18, x + 76, y + 18))
                name = re.sub(r"\s+", "", text.translate(OCR_CHAR_NORMALIZE))
                if name not in names:
                    name = re.sub(r"^(?:异色|闪光|星彩)", "", name)
                if has_badge and (score < 0.75 or name not in names):
                    tight_text, tight_score = self.ocr_line(frame, (x - 58, y - 9, x + 76, y + 16))
                    tight_name = re.sub(r"\s+", "", tight_text.translate(OCR_CHAR_NORMALIZE))
                    if tight_name not in names:
                        tight_name = re.sub(r"^(?:异色|闪光|星彩)", "", tight_name)
                    if tight_score >= 0.75 and tight_name in names:
                        name, score = tight_name, tight_score
                if score < 0.75 or name not in names:
                    if has_badge:
                        badged_unmatched_slots.add((row, col))
                    elif is_image and getattr(self, "kibos_by_no", None):
                        likely_nos: set[str] = set()
                        hanzi = "".join(re.findall(r"[\u4e00-\u9fa5]", name))
                        if score >= 0.35 and len(hanzi) >= 2:
                            for cand_name, cand_nos in names.items():
                                if any(n in targets for n in cand_nos) and SequenceMatcher(None, name, cand_name).ratio() >= 0.66:
                                    likely_nos.update(n for n in cand_nos if n in targets)
                        elif score >= 0.75 and len(hanzi) == 1:
                            for cand_name, cand_nos in names.items():
                                if hanzi in cand_name and any(n in targets for n in cand_nos):
                                    likely_nos.update(n for n in cand_nos if n in targets)
                        if likely_nos:
                            fuzzy_likely[row, col] = likely_nos
                            unbadged_fallback_slots.add((row, col))
                        elif has_real_image and at is None:
                            caption = cv2.cvtColor(frame[y - 8:y + 9, x - 42:x + 28], cv2.COLOR_BGR2GRAY)
                            if float((caption < 100).mean()) >= 0.32:
                                unbadged_fallback_slots.add((row, col))
                    continue
                no = target_names.get(name)
                if no is not None:
                    slots[row, col] = no
                elif name in ambiguous_target_names:
                    ambiguous_slots[row, col] = ambiguous_target_names[name]

        # 徽章遮挡名字或生僻字 OCR 漏识的槽位，先筛目标像素模板，再全图鉴交叉复核确认，避免跳过待刷奇波。
        fallback_slots = badged_unmatched_slots | unbadged_fallback_slots
        if fallback_slots and is_image and getattr(self, "kibos_by_no", None):
            self._recover_box_slots_by_sprite(
                frame,
                targets,
                fallback_slots,
                slots,
                badged_slots=badged_unmatched_slots,
                fuzzy_likely=fuzzy_likely,
                grayscale=False,
            )
            remaining_fallback = fallback_slots - set(slots)
            if remaining_fallback:
                self._recover_box_slots_by_sprite(
                    frame,
                    targets,
                    remaining_fallback,
                    slots,
                    badged_slots=badged_unmatched_slots,
                    fuzzy_likely=fuzzy_likely,
                    grayscale=True,
                )

        # 同名亚种（如 12/12A 苗鸡、13/13A 菜鸡）借助像素模板高置信度区分；若无模板或分差不足则保持安全跳过。
        if ambiguous_slots and isinstance(frame, np.ndarray) and getattr(self, "kibos_by_no", None):
            slot_scores: dict[tuple[int, int], list[tuple[float, str]]] = {slot: [] for slot in ambiguous_slots}
            by_no: dict[str, set[tuple[int, int]]] = {}
            for slot, nos in ambiguous_slots.items():
                for no in nos:
                    if no in self.kibos_by_no:
                        by_no.setdefault(no, set()).add(slot)
            for no, slot_set in by_no.items():
                for slot, sp_score in self._score_box_slots_by_pixel_sprite(
                    frame, self.kibos_by_no[no], slots=slot_set
                ).items():
                    slot_scores[slot].append((sp_score, no))
            for slot, matches in slot_scores.items():
                if len(matches) < 2:
                    continue
                matches.sort(reverse=True)
                best_score, best_no = matches[0]
                if best_no in targets and best_score >= 0.58 and (best_score - matches[1][0]) >= 0.10:
                    slots[slot] = best_no

        return [
            (no, KIBO_BOX_COL_X[col] - 8, KIBO_BOX_ROW_SPRITE_Y[row])
            for (row, col), no in sorted(slots.items())
        ]

    def _recover_box_slots_by_sprite(
        self,
        frame: np.ndarray,
        targets: set[str],
        candidate_slots: set[tuple[int, int]],
        slots: dict[tuple[int, int], str],
        *,
        badged_slots: set[tuple[int, int]],
        fuzzy_likely: dict[tuple[int, int], set[str]],
        grayscale: bool,
    ) -> None:
        """对名称未直接命中的槽位先按目标像素筛查，再全图鉴交叉复核确认。"""
        base_thresh = 0.64 if grayscale else 0.56
        fuzzy_thresh = 0.58 if grayscale else 0.52
        target_hits: dict[tuple[int, int], tuple[float, str]] = {}
        score_kwargs = {"grayscale": True} if grayscale else {}
        for no in targets:
            meta = self.kibos_by_no.get(no)
            if meta is None:
                continue
            for slot, sp_score in self._score_box_slots_by_pixel_sprite(
                frame, meta, slots=candidate_slots, **score_kwargs
            ).items():
                likely_nos = fuzzy_likely.get(slot, ())
                thresh = fuzzy_thresh if no in likely_nos else base_thresh
                if sp_score >= thresh and sp_score > target_hits.get(slot, (0.0, ""))[0]:
                    target_hits[slot] = (sp_score, no)
        if not target_hits:
            return
        verify_slots = set(target_hits)
        verify_scores: dict[tuple[int, int], list[tuple[float, str]]] = {slot: [] for slot in verify_slots}
        for no, meta in self.kibos_by_no.items():
            if self.abort_checker is not None:
                self.abort_checker()
            for slot, sp_score in self._score_box_slots_by_pixel_sprite(
                frame, meta, slots=verify_slots, **score_kwargs
            ).items():
                verify_scores[slot].append((sp_score, no))
        for slot, matches in verify_scores.items():
            if len(matches) < 2:
                continue
            matches.sort(reverse=True)
            best_score, best_no = matches[0]
            margin = best_score - matches[1][0]
            if best_no not in targets:
                continue
            if slot not in badged_slots and best_no in fuzzy_likely.get(slot, ()):
                if best_score >= fuzzy_thresh and margin >= 0.08:
                    slots[slot] = best_no
            elif best_score >= base_thresh and margin >= 0.12:
                slots[slot] = best_no

    def find_kibo_in_box_page(
        self, frame: np.ndarray, target: KiboMeta, exclude_slots: set[tuple[int, int]] | None = None
    ) -> list[tuple[int, int, int, int, float, str]]:
        exclude = exclude_slots or set()
        candidates: dict[tuple[int, int], tuple[float, str]] = {}

        # 对当前页 30 个槽位的标签区域分别执行单行识别。
        for row, cy in enumerate(KIBO_BOX_ROW_PILL_Y):
            for col, cx in enumerate(KIBO_BOX_COL_X):
                if (row, col) in exclude:
                    continue
                txt, _ = self.ocr_line(frame, (cx - 58, cy - 18, cx + 76, cy + 18))
                if not txt or re.match(r"^(?:Lv|LV|lv)\.?\s*\d+$", txt):
                    continue
                matched, sim = self.match_kibo_name(txt, preferred_element=target.element)
                if matched and matched.name == target.name:
                    candidates[(row, col)] = (0.50 + 0.50 * sim, f"OCR({txt})")

        # 方法 B: 像素小人模板匹配
        sprite_scores = self._score_box_slots_by_pixel_sprite(frame, target)
        for (row, col), sp_score in sprite_scores.items():
            if (row, col) in exclude:
                continue
            if (row, col) in candidates:
                prev_sc, prev_m = candidates[(row, col)]
                candidates[(row, col)] = (min(1.0, prev_sc + 0.15 * sp_score), f"{prev_m}+Sprite({sp_score:.2f})")
            elif sp_score >= 0.62:
                candidates[(row, col)] = (sp_score, f"Sprite({sp_score:.2f})")

        ranked = []
        for (row, col), (sc, method) in candidates.items():
            ranked.append((row, col, KIBO_BOX_COL_X[col] - 8, KIBO_BOX_ROW_SPRITE_Y[row], sc, method))
        ranked.sort(key=lambda x: x[4], reverse=True)
        return ranked

    def _read_kibo_box_badged_slots(self, frame: np.ndarray, labels) -> set[tuple[int, int]]:
        labels = [
            (x, y) for x, y, text, confidence, _ in labels
            if confidence >= 0.50 and re.search(
                r"家[园国同]中|牧场(?:中|工作中|劳作中|占用)$|骑乘|坐骑|骑中|乘中|跨乘|跨取中|跨中",
                re.sub(r"\s+", "", text).translate(str.maketrans("場園國騎", "场园国骑")),
            )
        ]
        return {
            (row, col)
            for row, y in enumerate(KIBO_BOX_ROW_PILL_Y)
            for col, x in enumerate(KIBO_BOX_COL_X)
            if self._has_kibo_status_badge(frame, row, col)
            or any(abs(lx - x) <= 78 and abs(ly - y) <= 35 for lx, ly in labels)
        }

    @staticmethod
    def _kibo_badge_icon_blue_count(frame: np.ndarray, row: int, col: int) -> int:
        x, y = KIBO_BOX_COL_X[col], KIBO_BOX_ROW_PILL_Y[row]
        icon = frame[y - 30 : y - 7, x - 58 : x - 26]
        if icon.size == 0:
            return 0
        b, g, r = cv2.split(icon.astype(np.int16))
        blue_icon = (b - r >= 25) & (g - r >= 10) & (r <= 170) & (g >= 70)
        return int(np.count_nonzero(blue_icon))

    @classmethod
    def _has_kibo_status_badge(cls, frame: np.ndarray, row: int, col: int) -> bool:
        """检测名字上方的浅蓝状态横条（涵盖「家园中」与「骑乘中」）。"""
        x, y = KIBO_BOX_COL_X[col], KIBO_BOX_ROW_PILL_Y[row]
        badge = frame[y - 28 : y - 9, x - 72 : x + 53]
        if badge.size == 0:
            return False
        b, g, r = cv2.split(badge.astype(np.int16))
        pale = (b >= 195) & (g >= 182) & (r >= 158) & (b - r >= 6)
        if pale.mean() < 0.38 or pale.mean(axis=1).max() < 0.68:
            return False
        return cls._kibo_badge_icon_blue_count(frame, row, col) >= 55

    def _load_box_sprite_templates(self, target: KiboMeta) -> list[np.ndarray]:
        templates_bgra: list[np.ndarray] = []

        bwiki_p = self.sprite_dir / f"{target.id}.png"
        if bwiki_p.exists():
            sheet = read_image(bwiki_p, cv2.IMREAD_UNCHANGED)
            if sheet is not None and sheet.ndim == 3 and sheet.shape[2] == 4:
                h, w = sheet.shape[:2]
                n_frames = max(1, w // h)
                for fi in range(min(3, n_frames)):
                    f_crop = sheet[:, fi * h : (fi + 1) * h]
                    templates_bgra.append(cv2.resize(f_crop, (120, 120), interpolation=cv2.INTER_NEAREST))

        if templates_bgra:
            return templates_bgra
        auto_p = self.auto_sprite_dir / f"NO_{target.no}.png"
        if auto_p.exists():
            auto_im = read_image(auto_p, cv2.IMREAD_UNCHANGED)
            if auto_im is not None and auto_im.ndim == 3 and auto_im.shape[2] == 4:
                templates_bgra.append(auto_im)

        return templates_bgra

    def _score_box_slots_by_pixel_sprite(
        self, frame: np.ndarray, target: KiboMeta, *, slots: set[tuple[int, int]] | None = None,
        grayscale: bool = False,
    ) -> dict[tuple[int, int], float]:
        cache = self._inventory_templates
        if cache is None:
            templates_bgra = self._load_box_sprite_templates(target)
        else:
            if target.no not in cache:
                cache[target.no] = self._load_box_sprite_templates(target)
            templates_bgra = cache[target.no]
        if not templates_bgra:
            return {}

        scores: dict[tuple[int, int], float] = {}
        positions = slots if slots is not None else [(row, col) for row in range(3) for col in range(10)]
        for row, col in positions:
            sy = KIBO_BOX_ROW_SPRITE_Y[row]
            sx = KIBO_BOX_COL_X[col] - 8
            x1, y1 = max(0, sx - 80), max(0, sy - 80)
            x2, y2 = min(2560, sx + 80), min(1440, sy + 75)
            cell = frame[y1:y2, x1:x2]
            cell_cmp = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) if grayscale else cell
            has_badge = self._has_kibo_status_badge(frame, row, col)
            clipped_y2 = min(1440, KIBO_BOX_ROW_PILL_Y[row] - 34)
            clipped_cell = frame[y1:clipped_y2, x1:x2] if has_badge and clipped_y2 > y1 + 50 else None
            clipped_cmp = (
                cv2.cvtColor(clipped_cell, cv2.COLOR_BGR2GRAY)
                if (clipped_cell is not None and grayscale)
                else clipped_cell
            )
            best_sc = 0.0
            for tpl in templates_bgra:
                tpl_variants = [(tpl[:, :, :3], tpl[:, :, 3])]
                if grayscale:
                    # 灰度兜底同时尝试水平镜像，兼容部分奇波在小屋与图鉴朝向相反的情况。
                    tpl_variants.append((cv2.flip(tpl[:, :, :3], 1), cv2.flip(tpl[:, :, 3], 1)))
                for raw_bgr, raw_alpha in tpl_variants:
                    tpl_cmp = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY) if grayscale else raw_bgr
                    if cell_cmp.shape[0] >= raw_bgr.shape[0] and cell_cmp.shape[1] >= raw_bgr.shape[1]:
                        mask = (raw_alpha > 128).astype(np.uint8) * 255
                        if int((mask > 0).sum()) >= 80:
                            res = cv2.matchTemplate(cell_cmp, tpl_cmp, cv2.TM_CCOEFF_NORMED, mask=mask)
                            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                            _, mv, _, _ = cv2.minMaxLoc(res)
                            if mv > best_sc:
                                best_sc = float(mv)
                    if clipped_cmp is not None and clipped_cmp.shape[1] >= raw_bgr.shape[1]:
                        # 徽章横条盖住像素小人下半截时，裁剪掉底部遮挡区再匹配上半身模板。
                        keep_h = min(raw_bgr.shape[0], clipped_cmp.shape[0] - 8)
                        if keep_h >= 45:
                            sub_tpl_cmp = tpl_cmp[:keep_h, ...]
                            sub_mask = (raw_alpha[:keep_h, :] > 128).astype(np.uint8) * 255
                            if int((sub_mask > 0).sum()) >= 80:
                                res = cv2.matchTemplate(clipped_cmp, sub_tpl_cmp, cv2.TM_CCOEFF_NORMED, mask=sub_mask)
                                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                                _, mv, _, _ = cv2.minMaxLoc(res)
                                if mv > best_sc:
                                    best_sc = float(mv)
            scores[(row, col)] = best_sc
        return scores

    def read_kibo_popup_card_name(self, frame: np.ndarray) -> Optional[KiboMeta]:
        ocr_items = self.ocr_roi(frame, (250, 260, 2250, 580))
        for _, _, txt, sc, _ in ocr_items:
            if sc < 0.45:
                continue
            meta, sim = self.match_kibo_name(txt)
            if meta and sim >= 0.78:
                return meta
        return None

    # -------------------- 模块三 & 四：副本选关与战斗技能状态识别 --------------------

    def is_dungeon_defeat(self, frame: np.ndarray) -> bool:
        score, _ = self.match_ui_template(frame, "dungeon_defeat", (960, 340, 1620, 475))
        return score > 0.82

    @staticmethod
    def _template_has_sharp_edges(tpl: Optional[np.ndarray], min_laplacian: float = 4.0) -> bool:
        if not isinstance(tpl, np.ndarray) or tpl.size == 0:
            return False
        gray = cv2.cvtColor(tpl[:, :, :3], cv2.COLOR_BGR2GRAY) if tpl.ndim == 3 else tpl
        return float(np.abs(cv2.Laplacian(gray, cv2.CV_16S)).mean()) >= min_laplacian

    def is_dungeon_results(self, frame: np.ndarray) -> bool:
        # 只要左上角副本退出 HUD 仍在画面上，说明仍在副本内，绝不判定为结算页。
        if isinstance(frame, np.ndarray) and frame.shape[0] >= 130 and frame.shape[1] >= 140:
            if self.match_ui_template(frame, "dungeon_exit_hud", (20, 10, 135, 125))[0] > 0.72:
                return False
        templates = getattr(self, "templates", None)
        if isinstance(templates, dict) and not self._template_has_sharp_edges(templates.get("dungeon_results_title")):
            return False
        score, _ = self.match_ui_template(frame, "dungeon_results_title", (1530, 430, 2145, 565))
        if score > 0.78:
            return True
        if score > 0.58:
            ret_tpl = templates.get("dungeon_results_return") if isinstance(templates, dict) else None
            if not isinstance(templates, dict) or self._template_has_sharp_edges(ret_tpl):
                ret_sc, _ = self.match_ui_template(frame, "dungeon_results_return", (1540, 1215, 1820, 1300))
                if ret_sc > 0.84:
                    return True
        return False

    def read_downed_party_slots(self, frame: np.ndarray) -> set[int]:
        downed = set()
        for slot, y in enumerate((320, 433, 546)):
            hp = frame[y + 31:y + 37, 2252:2330]
            if (hp.min(axis=2) > 155).mean() > 0.06:
                continue
            if self.match_ui_template(frame, "dungeon_down", (2366, y-24, 2418, y+24))[0] > 0.58:
                downed.add(slot)
        return downed

    def match_dungeon_results_return(self, frame: np.ndarray) -> tuple[float, tuple[int, int]]:
        templates = getattr(self, "templates", None)
        if not isinstance(templates, dict) or self._template_has_sharp_edges(templates.get("dungeon_results_return")):
            score, pt = self.match_ui_template(frame, "dungeon_results_return", (1540, 1215, 1820, 1300))
            if score > 0.80:
                return score, pt
        if getattr(self, "ocr", None) is not None and isinstance(frame, np.ndarray) and frame.shape[0] >= 1320:
            for cx, cy, txt, conf, _ in self.ocr_roi(frame, (1480, 1180, 2100, 1330)):
                if conf >= 0.65 and "返回" in txt.replace(" ", ""):
                    return float(conf), (cx, cy)
        return 0.0, (0, 0)

    def is_dungeon_combat_active(self, frame: np.ndarray) -> bool:
        sc_timer, _ = self.match_ui_template(frame, "dungeon_timer_left", (1110, 180, 1310, 270))
        if sc_timer > 0.72:
            return True
        # 顶部倒计时黑底胶囊出现时明度显著低于天空背景 (未开怪天空 V≈125~170, 黑底胶囊 V≈55~85)
        timer_bg_v = float(cv2.cvtColor(frame[205:245, 1210:1360], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
        if timer_bg_v > 105.0:
            return False
        top_timer = self.ocr_roi(frame, (1120, 185, 1440, 265))
        for _, _, txt, _, _ in top_timer:
            if "剩余" in txt or re.search(r"0[0-5]\s*[:：]\s*\d{2}", txt):
                return True
        left_obj = self.ocr_roi(frame, (45, 390, 420, 480))
        for _, _, txt, _, _ in left_obj:
            if "击败敌人" in txt or "波次" in txt:
                return True
        return False

    def is_kibo_skill_q_ready(self, frame: np.ndarray) -> tuple[bool, float]:
        roi_q = frame[1265:1380, 2130:2250]
        hsv_q = cv2.cvtColor(roi_q, cv2.COLOR_BGR2HSV)
        bright_ratio = float((hsv_q[:, :, 2] > 235).mean())
        return bright_ratio >= 0.130, bright_ratio

    @staticmethod
    def is_dex_number_after_catalog(number: str, catalog: Collection[str]) -> bool:
        if not catalog or number in catalog or not re.fullmatch(r"[1-9][0-9]*[A-Z]?", number):
            return False
        sort_key = VisionEngine._fallback_sort_key
        return sort_key(number) > max(map(sort_key, catalog))

    @staticmethod
    def _fallback_sort_key(no_str: str) -> float:
        m = re.match(r"^(\d+)([A-Za-z]*)$", no_str.strip())
        if not m:
            return 9999.0
        base = int(m.group(1))
        suf = m.group(2).upper()
        return base + ((ord(suf[0]) - ord("A") + 1) * 0.01 if suf else 0.0)
