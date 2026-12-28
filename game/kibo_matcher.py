"""
奇波小屋网格「由粗到精 (Coarse-to-Fine)」极速识别器（1920×1080 标准窗口基准）。

同时支持两种游戏内奇波小屋布局：
1. `TEAM_QUICK_GRID`（大世界 `L -> 快速编队` 底部 `3×10` 全展开网格，单屏 30 槽，用于零卸宠极速全仓扫描）；
2. `STAGE_PREP_TOP_GRID` (`4×5`) + `STAGE_PREP_BOT_GRID` (`2×5`)（`塑流圜影 I` 关卡准备页左侧原地奇波抽屉，
   直接原地 1 键换宠开战 —— 零加载黑屏、零污染大世界预设编队、家园中/骑乘中奇波全部解锁可装备！）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from engine.box import Box, FramePacket, Point
from engine.matcher import VisionMatcher, read_image_unicode, write_image_unicode
from game.catalog import KiboCatalog, KiboMeta

# 1920×1080 快捷编队 3×10 标准几何坐标
BOX_COL_X_1080 = (311, 457, 602, 748, 893, 1039, 1184, 1329, 1475, 1619)
BOX_ROW_PILL_Y_1080 = (548, 695, 842)
BOX_ROW_SPRITE_Y_1080 = (504, 651, 798)

QUICK_TEAM_PET_POINTS_1080 = ((738, 294), (1054, 248), (1365, 295))
QUICK_TEAM_LEVEL_POINTS_1080 = ((745, 345), (1058, 302), (1380, 347))
QUICK_TEAM_CHAR_POINTS_1080 = ((650, 249), (959, 203), (1273, 249))

# 1920×1080 关卡准备页 (`STAGE_PREP`) 原地编队槽位与左侧 5 列奇波抽屉几何坐标
STAGE_PREP_CHAR_POINTS_1080 = ((1210, 525), (1392, 525), (1574, 525))
STAGE_PREP_CHAR_LEVEL_POINTS_1080 = ((1193, 588), (1374, 588), (1557, 588))
STAGE_PREP_PET_POINTS_1080 = ((1276, 535), (1458, 535), (1640, 535))
STAGE_PREP_PET_LEVEL_POINTS_1080 = ((1280, 589), (1462, 589), (1644, 589))

STAGE_BOX_COL_X_1080 = (142, 287, 434, 577, 722)
STAGE_TOP_PILL_Y_1080 = (353, 498, 644, 789)
STAGE_TOP_SPRITE_Y_1080 = (309, 454, 600, 745)
STAGE_BOT_PILL_Y_1080 = (698, 843)
STAGE_BOT_SPRITE_Y_1080 = (654, 799)

SPRITE_SIZE_1080 = 90


@dataclass(frozen=True)
class GridLayout1080:
    name: str
    col_x: tuple[int, ...]
    row_pill_y: tuple[int, ...]
    row_sprite_y: tuple[int, ...]
    sprite_dx: int = -6
    pill_half_left: int = 44
    pill_half_right: int = 57
    check_status_badge: bool = True
    check_stage_team_badge: bool = False


TEAM_QUICK_GRID = GridLayout1080(
    name="team_quick_3x10",
    col_x=BOX_COL_X_1080,
    row_pill_y=BOX_ROW_PILL_Y_1080,
    row_sprite_y=BOX_ROW_SPRITE_Y_1080,
    sprite_dx=-6,
    pill_half_left=44,
    pill_half_right=57,
    check_status_badge=True,
    check_stage_team_badge=False,
)

STAGE_PREP_TOP_GRID = GridLayout1080(
    name="stage_prep_top_4x5",
    col_x=STAGE_BOX_COL_X_1080,
    row_pill_y=STAGE_TOP_PILL_Y_1080,
    row_sprite_y=STAGE_TOP_SPRITE_Y_1080,
    sprite_dx=0,
    pill_half_left=52,
    pill_half_right=55,
    check_status_badge=False,
    check_stage_team_badge=True,
)

STAGE_PREP_BOT_GRID = GridLayout1080(
    name="stage_prep_bot_2x5",
    col_x=STAGE_BOX_COL_X_1080,
    row_pill_y=STAGE_BOT_PILL_Y_1080,
    row_sprite_y=STAGE_BOT_SPRITE_Y_1080,
    sprite_dx=0,
    pill_half_left=52,
    pill_half_right=55,
    check_status_badge=False,
    check_stage_team_badge=True,
)


@dataclass(frozen=True)
class SlotState:
    row: int
    col: int
    occupied: bool
    has_status_badge: bool
    equipped_glow: bool
    click_point: Point
    pill_box: Box
    sprite_x_1080: int = 0
    sprite_y_1080: int = 0
    pill_y_1080: int = 0


@dataclass(frozen=True)
class LocatedKiboSlot:
    no: str
    row: int
    col: int
    score: float
    method: str
    click_point: Point
    equipped_glow: bool = False


@dataclass(frozen=True)
class TightSpriteTemplate:
    bgr: np.ndarray
    mask: np.ndarray
    dx1: int
    dy1: int
    dx2: int
    dy2: int
    zero_mean_f32: Optional[np.ndarray] = None


@dataclass(frozen=True)
class StructuralSpriteTemplate:
    grad_u8: np.ndarray
    eval_mask: np.ndarray
    dx1: int
    dy1: int
    dx2: int
    dy2: int


class CoarseToFineKiboMatcher:
    """面向快捷编队 (3×10) 与关卡准备页原地抽屉 (4×5 + 2×5) 的高速奇波识别引擎。"""

    def __init__(
        self,
        catalog: KiboCatalog,
        matcher: VisionMatcher,
        sprite_dir: Path,
        auto_sprite_dir: Path,
    ) -> None:
        self.catalog = catalog
        self.matcher = matcher
        self.sprite_dir = sprite_dir
        self.auto_sprite_dir = auto_sprite_dir
        self.auto_sprite_dir.mkdir(parents=True, exist_ok=True)
        self._sprite_cache_1080: dict[str, list[TightSpriteTemplate]] = {}
        self._coarse_sprite_45: dict[str, TightSpriteTemplate] = {}
        self._struct_cache_1080: dict[str, list[StructuralSpriteTemplate]] = {}
        self._coarse_struct_45: dict[str, TightSpriteTemplate] = {}

    @staticmethod
    def _grad_mag_u8(gray: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.clip(cv2.magnitude(gx, gy) * 0.65, 0, 255).astype(np.uint8)

    @staticmethod
    def _tight_crop_rgba(bgr: np.ndarray, mask: np.ndarray) -> Optional[TightSpriteTemplate]:
        ys, xs = np.nonzero(mask > 0)
        if ys.size < 45:
            return None
        h, w = mask.shape[:2]
        cy, cx = h // 2, w // 2
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        if (y2 - y1) < 14 or (x2 - x1) < 14:
            return None
        return TightSpriteTemplate(
            bgr=bgr[y1:y2, x1:x2].copy(),
            mask=mask[y1:y2, x1:x2].copy(),
            dx1=x1 - cx,
            dy1=y1 - cy,
            dx2=x2 - cx,
            dy2=y2 - cy,
        )

    def get_sprite_templates(self, meta: KiboMeta) -> list[TightSpriteTemplate]:
        if meta.no in self._sprite_cache_1080:
            return self._sprite_cache_1080[meta.no]

        variants: list[TightSpriteTemplate] = []
        bwiki_path = self.sprite_dir / f"{meta.id}.png"
        if bwiki_path.is_file():
            sheet = read_image_unicode(bwiki_path, cv2.IMREAD_UNCHANGED)
            if sheet is not None and sheet.ndim == 3 and sheet.shape[2] == 4:
                h, w = sheet.shape[:2]
                n_frames = max(1, w // max(1, h))
                for fi in range(min(3, n_frames)):
                    crop = sheet[:, fi * h : (fi + 1) * h]
                    scaled = cv2.resize(crop, (SPRITE_SIZE_1080, SPRITE_SIZE_1080), interpolation=cv2.INTER_NEAREST)
                    mask = ((scaled[:, :, 3] > 128).astype(np.uint8)) * 255
                    tight = self._tight_crop_rgba(scaled[:, :, :3], mask)
                    if tight is not None:
                        variants.append(tight)

        if not variants:
            auto_path = self.auto_sprite_dir / f"NO_{meta.no}.png"
            if auto_path.is_file():
                auto_im = read_image_unicode(auto_path, cv2.IMREAD_UNCHANGED)
                if auto_im is not None and auto_im.ndim == 3 and auto_im.shape[2] == 4:
                    ah, aw = auto_im.shape[:2]
                    if aw > 100 or ah > 96:
                        nw = max(36, int(round(aw * 0.75)))
                        nh = max(36, int(round(ah * 0.75)))
                        auto_im = cv2.resize(auto_im, (nw, nh), interpolation=cv2.INTER_NEAREST)
                    mask = ((auto_im[:, :, 3] > 128).astype(np.uint8)) * 255
                    tight = self._tight_crop_rgba(auto_im[:, :, :3], mask)
                    if tight is not None:
                        variants.append(tight)

        self._sprite_cache_1080[meta.no] = variants
        if variants:
            t0 = variants[0]
            h_half = max(8, t0.bgr.shape[0] // 2)
            w_half = max(8, t0.bgr.shape[1] // 2)
            b_half = cv2.resize(t0.bgr, (w_half, h_half), interpolation=cv2.INTER_AREA)
            m_half = ((cv2.resize(t0.mask, (w_half, h_half), interpolation=cv2.INTER_NEAREST) > 128).astype(np.uint8)) * 255
            fg_bool = m_half > 0
            if int(fg_bool.sum()) >= 12:
                zf = b_half.astype(np.float32)
                for ch_i in range(3):
                    plane = zf[:, :, ch_i]
                    fg_mean = float(plane[fg_bool].mean())
                    plane[fg_bool] -= fg_mean
                    plane[~fg_bool] = 0.0
                norm = float(np.linalg.norm(zf))
                if norm > 1e-3:
                    zf /= norm
                self._coarse_sprite_45[meta.no] = TightSpriteTemplate(
                    bgr=b_half,
                    mask=m_half,
                    dx1=t0.dx1 // 2,
                    dy1=t0.dy1 // 2,
                    dx2=t0.dx1 // 2 + w_half,
                    dy2=t0.dy1 // 2 + h_half,
                    zero_mean_f32=zf,
                )
        return variants

    def cache_sprite_from_dex_card(self, patch_1080: np.ndarray, no_str: str, card_width_1080: int = 132) -> None:
        if patch_1080 is None or patch_1080.shape[0] < 95 or patch_1080.shape[1] < 105:
            return
        key = no_str.upper()
        meta = self.catalog.by_no.get(key)
        if meta is not None and (self.sprite_dir / f"{meta.id}.png").is_file():
            return
        out_p = self.auto_sprite_dir / f"NO_{key}.png"
        if out_p.is_file():
            return
        tw = max(36, int(round(patch_1080.shape[1] * SPRITE_SIZE_1080 / max(75, card_width_1080))))
        th = max(36, int(round(patch_1080.shape[0] * SPRITE_SIZE_1080 / max(75, card_width_1080))))
        scaled = cv2.resize(patch_1080, (tw, th), interpolation=cv2.INTER_NEAREST)

        ped_tpl = self.matcher.templates.get("dex_card_empty_pedestal")
        ped_bg = ped_tpl.bgr if ped_tpl is not None else None
        if ped_bg is not None and scaled.shape[:2] == ped_bg.shape[:2]:
            bgr16 = scaled.astype(np.int16)
            min_diff_max = np.full(scaled.shape[:2], 999, dtype=np.int16)
            min_diff_l1 = np.full(scaled.shape[:2], 999, dtype=np.int16)
            for dy in (-1, 0, 1):
                for dx in (-2, -1, 0, 1, 2):
                    mat = np.float32([[1, 0, dx], [0, 1, dy]])
                    sbg = cv2.warpAffine(ped_bg, mat, (scaled.shape[1], scaled.shape[0]), borderMode=cv2.BORDER_REPLICATE).astype(np.int16)
                    d = np.abs(bgr16 - sbg)
                    min_diff_max = np.minimum(min_diff_max, np.max(d, axis=2))
                    min_diff_l1 = np.minimum(min_diff_l1, np.sum(d, axis=2))
            b_ch, g_ch, r_ch = bgr16[:, :, 0], bgr16[:, :, 1], bgr16[:, :, 2]
            ys_grid = np.arange(scaled.shape[0])[:, None]
            is_shadow = (
                (ys_grid >= 54)
                & (r_ch > g_ch + 8)
                & (g_ch > b_ch + 8)
                & ((r_ch - b_ch) >= 34)
                & ((r_ch - b_ch) <= 72)
                & (r_ch >= 135)
                & (r_ch <= 212)
                & (min_diff_max < 56)
            )
            fg = (((min_diff_max >= 26) | (min_diff_l1 >= 56)) & (~is_shadow)).astype(np.uint8) * 255
            fg[:, :13] = 0
            fg[:, -14:] = 0
            fg[:2, :] = 0
            fg[-8:, :] = 0
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
            cands = [
                (int(stats[lbl, cv2.CC_STAT_AREA]), lbl)
                for lbl in range(1, num_labels)
                if stats[lbl, cv2.CC_STAT_AREA] >= 24 and int(min_diff_max[labels == lbl].max()) >= 58
            ]
            fg_mask = np.zeros_like(fg)
            if cands:
                cands.sort(reverse=True)
                main_m = (labels == cands[0][1]).astype(np.uint8) * 255
                fg_mask = main_m.copy()
                near = cv2.dilate(main_m, np.ones((7, 7), np.uint8)) > 0
                for _a, lbl in cands[1:]:
                    comp = labels == lbl
                    if np.any(comp & near) and int(min_diff_max[comp].max()) >= 85:
                        fg_mask[comp] = 255
            closed = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = fg_mask.copy()
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
            fg_mask = cv2.bitwise_or(fg_mask, cv2.erode(filled, np.ones((3, 3), np.uint8)))
        else:
            hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
            fg_mask = (((hsv[:, :, 2] < 182) | (hsv[:, :, 1] >= 45)).astype(np.uint8)) * 255

        write_image_unicode(out_p, np.dstack([scaled, fg_mask]))
        self._sprite_cache_1080.pop(key, None)
        self._coarse_sprite_45.pop(key, None)
        self._struct_cache_1080.pop(key, None)
        self._coarse_struct_45.pop(key, None)

    def get_structural_templates(self, meta: KiboMeta) -> list[StructuralSpriteTemplate]:
        """
        构建对色相旋转与明暗反转均不变的「边缘梯度 + 上侧无边缘光环」结构模板：
        - 奇波轮廓与内部五官/羽翼折线在 Sobel 梯度幅值图上保持恒定高响应；
        - 上方与左右 5px 透明光环带要求背景平滑无多余边缘（阻止大体型奇波局部纹理误匹配小体型奇波）；
        - 下方 `dy >= +8` 仅保留奇波脚部轮廓内侧，彻底隔离奇波小屋石台底座边缘与名牌胶囊。
        """
        if meta.no in self._struct_cache_1080:
            return self._struct_cache_1080[meta.no]

        base_tpls = self.get_sprite_templates(meta)
        st_list: list[StructuralSpriteTemplate] = []
        pad_p = 6
        for tpl in base_tpls[:2]:
            th, tw = tpl.bgr.shape[:2]
            canv = np.full((th + 2 * pad_p, tw + 2 * pad_p, 3), 212, dtype=np.uint8)
            m_pad = np.zeros((th + 2 * pad_p, tw + 2 * pad_p), dtype=np.uint8)
            fg = tpl.mask > 0
            canv[pad_p : pad_p + th, pad_p : pad_p + tw][fg] = tpl.bgr[fg]
            m_pad[pad_p : pad_p + th, pad_p : pad_p + tw] = tpl.mask

            g_edge = self._grad_mag_u8(cv2.cvtColor(canv, cv2.COLOR_BGR2GRAY))
            halo = cv2.dilate(m_pad, np.ones((11, 11), np.uint8))
            tight_m = cv2.dilate(m_pad, np.ones((3, 3), np.uint8))
            ped_cut_row = max(0, min(halo.shape[0], -tpl.dy1 + pad_p + 8))
            eval_mask = halo.copy()
            eval_mask[ped_cut_row:, :] = tight_m[ped_cut_row:, :]

            max_keep_h = min(g_edge.shape[0], max(18, -tpl.dy1 + pad_p + 30))
            g_edge = g_edge[:max_keep_h, :]
            eval_mask = eval_mask[:max_keep_h, :]
            if int((eval_mask > 0).sum()) < 36:
                continue
            st_list.append(
                StructuralSpriteTemplate(
                    grad_u8=g_edge,
                    eval_mask=eval_mask,
                    dx1=tpl.dx1 - pad_p,
                    dy1=tpl.dy1 - pad_p,
                    dx2=tpl.dx2 + pad_p,
                    dy2=tpl.dy1 - pad_p + max_keep_h,
                )
            )

        self._struct_cache_1080[meta.no] = st_list
        if st_list:
            st0 = st_list[0]
            h_half = max(8, st0.grad_u8.shape[0] // 2)
            w_half = max(8, st0.grad_u8.shape[1] // 2)
            g_half = cv2.resize(st0.grad_u8, (w_half, h_half), interpolation=cv2.INTER_AREA)
            m_half = ((cv2.resize(st0.eval_mask, (w_half, h_half), interpolation=cv2.INTER_NEAREST) > 128).astype(np.uint8)) * 255
            fg_bool = m_half > 0
            if int(fg_bool.sum()) >= 16:
                zf = g_half.astype(np.float32)
                zf[fg_bool] -= float(zf[fg_bool].mean())
                zf[~fg_bool] = 0.0
                norm = float(np.linalg.norm(zf))
                if norm > 1e-3:
                    zf /= norm
                    self._coarse_struct_45[meta.no] = TightSpriteTemplate(
                        bgr=cv2.cvtColor(g_half, cv2.COLOR_GRAY2BGR),
                        mask=m_half,
                        dx1=st0.dx1 // 2,
                        dy1=st0.dy1 // 2,
                        dx2=st0.dx1 // 2 + w_half,
                        dy2=st0.dy1 // 2 + h_half,
                        zero_mean_f32=zf,
                    )
        return st_list

    # -------------------- 第一级：0.3ms 网格全槽位快速状态普查 --------------------

    @staticmethod
    def _cyan_glow_ratio(patch_bgr: np.ndarray) -> float:
        if patch_bgr.size == 0:
            return 0.0
        h, s, v = cv2.split(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV))
        return float(((h >= 80) & (h <= 110) & (s >= 18) & (v >= 180)).mean())

    @classmethod
    def _has_status_badge_1080(cls, canvas: np.ndarray, x: int, y: int) -> bool:
        badge = canvas[max(0, y - 21) : max(1, y - 7), max(0, x - 54) : min(1920, x + 40)]
        if badge.size == 0:
            return False
        b, g, r = cv2.split(badge.astype(np.int16))
        pale = (b >= 195) & (g >= 182) & (r >= 158) & (b - r >= 6)
        if float(pale.mean()) < 0.36 or float(pale.mean(axis=1).max()) < 0.65:
            return False
        icon = canvas[max(0, y - 23) : max(1, y - 5), max(0, x - 44) : max(1, x - 19)]
        if icon.size == 0:
            return False
        ib, ig, ir = cv2.split(icon.astype(np.int16))
        blue_px = int(np.count_nonzero((ib - ir >= 25) & (ig - ir >= 10) & (ir <= 170) & (ig >= 70)))
        return blue_px >= 28

    @staticmethod
    def _has_stage_team_badge_1080(canvas: np.ndarray, px: int, sy: int) -> bool:
        """检测 STAGE_PREP 左侧奇波抽屉左上角灰底圆形 `(1)` 当前队伍已入队角标（实测命中 ~0.33 vs 未入队 <= 0.015）。"""
        patch = canvas[max(0, sy - 48) : max(1, sy - 20), max(0, px - 56) : max(1, px - 26)]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gray_circle = float(((hsv[:, :, 1] <= 28) & (hsv[:, :, 2] >= 100) & (hsv[:, :, 2] <= 178)).mean())
        return gray_circle >= 0.16

    @classmethod
    def _has_stage_focused_glow_1080(cls, canvas: np.ndarray, px: int, py: int) -> bool:
        """检测 STAGE_PREP 抽屉名牌下方菱形青白高亮角（实测当前选中槽位 ~0.26..0.30，其余槽位 <= 0.003）。"""
        patch = canvas[max(0, py + 12) : min(1080, py + 28), max(0, px - 22) : min(1920, px + 22)]
        return cls._cyan_glow_ratio(patch) >= 0.12

    @classmethod
    def inspect_grid_slots(cls, frame: FramePacket, *, layout: GridLayout1080 = TEAM_QUICK_GRID) -> list[SlotState]:
        """0.3ms 内完成指定布局所有槽位的空满、状态横条与已装备状态检测。"""
        canvas = frame.canvas_1080
        gray = frame.luma_1080
        out: list[SlotState] = []

        for row, (py, sy) in enumerate(zip(layout.row_pill_y, layout.row_sprite_y)):
            for col, px in enumerate(layout.col_x):
                sx = px + layout.sprite_dx
                has_badge = cls._has_status_badge_1080(canvas, px, py) if layout.check_status_badge else False
                has_stage_badge = cls._has_stage_team_badge_1080(canvas, px, sy) if layout.check_stage_team_badge else False
                caption = gray[max(0, py - 6) : min(1080, py + 7), max(0, px - 32) : min(1920, px + 24)]
                dark_ratio = float((caption < 106).mean()) if caption.size else 0.0
                sp_patch = gray[max(0, sy - 19) : min(1080, sy + 21), max(0, sx - 25) : min(1920, sx + 25)]
                edge_ratio = float((np.abs(cv2.Laplacian(sp_patch, cv2.CV_16S)) > 34).mean()) if sp_patch.size else 0.0
                occupied = has_badge or has_stage_badge or dark_ratio >= 0.28 or (dark_ratio >= 0.14 and edge_ratio >= 0.075)

                equipped = False
                if occupied:
                    if has_stage_badge:
                        equipped = True
                    else:
                        bot_glow = cls._cyan_glow_ratio(canvas[max(0, sy + 50) : min(1080, sy + 68), max(0, px - 19) : min(1920, px + 19)])
                        if bot_glow > 0.12:
                            left_g = cls._cyan_glow_ratio(canvas[max(0, sy + 16) : min(1080, sy + 58), max(0, px - 54) : max(1, px - 37)])
                            right_g = cls._cyan_glow_ratio(canvas[max(0, sy + 16) : min(1080, sy + 58), min(1919, px + 36) : min(1920, px + 53)])
                            top_l = cls._cyan_glow_ratio(canvas[max(0, sy - 19) : min(1080, sy + 18), max(0, px - 58) : max(1, px - 47)])
                            top_r = cls._cyan_glow_ratio(canvas[max(0, sy - 19) : min(1080, sy + 18), min(1919, px + 47) : min(1920, px + 58)])
                            equipped = (left_g > 0.24 and right_g > 0.24) or (top_l > 0.42 and top_r > 0.42)

                pill_box = (
                    Box.from_1080p(px - layout.pill_half_left, py - 7, px + layout.pill_half_right, py + 13, name=f"pill_{row}_{col}")
                    if has_badge
                    else Box.from_1080p(px - layout.pill_half_left, py - 14, px + layout.pill_half_right, py + 14, name=f"pill_{row}_{col}")
                )
                out.append(
                    SlotState(
                        row=row,
                        col=col,
                        occupied=occupied,
                        has_status_badge=has_badge,
                        equipped_glow=equipped,
                        click_point=Point.from_1080p(sx, sy, name=f"slot_{row}_{col}"),
                        pill_box=pill_box,
                        sprite_x_1080=sx,
                        sprite_y_1080=sy,
                        pill_y_1080=py,
                    )
                )
        return out

    @classmethod
    def count_ghosted_or_badged_slots_1080(cls, frame: FramePacket) -> int:
        """
        统计快捷编队 3×10 网格中被游戏半透明置灰（其他队伍/骑乘/家园占用）的槽位数：
        当全仓扫描遇到置灰槽位时，仓库扫描器不将未读出真名的已拥有奇波误标为「小屋暂缺」，
        确保它们在 STAGE_PREP 原地换宠时依然能被正常装载刷满。
        """
        gray = frame.luma_1080
        canvas = frame.canvas_1080
        ghosted = 0
        for row, (py, sy) in enumerate(zip(BOX_ROW_PILL_Y_1080, BOX_ROW_SPRITE_Y_1080)):
            for col, px in enumerate(BOX_COL_X_1080):
                if cls._has_status_badge_1080(canvas, px, py):
                    ghosted += 1
                    continue
                caption = gray[py - 6 : py + 7, px - 32 : px + 24]
                dark_ratio = float((caption < 106).mean()) if caption.size else 0.0
                if dark_ratio >= 0.28:
                    continue
                # 半透明置灰奇波：无深黑名牌，但精灵区域仍有显著边缘纹理
                sp_patch = gray[sy - 20 : sy + 22, px - 31 : px + 20]
                edge_ratio = float((np.abs(cv2.Laplacian(sp_patch, cv2.CV_16S)) > 22).mean()) if sp_patch.size else 0.0
                if edge_ratio >= 0.045:
                    ghosted += 1
        return ghosted

    @staticmethod
    def is_grid_settled(frame: FramePacket) -> bool:
        """检查快捷编队 30 个槽位的底座边缘是否全部就位（翻页淡入未完成时返回 False）。"""
        gray = frame.luma_1080[525:870, 262:1672]
        edges = np.abs(cv2.Laplacian(gray, cv2.CV_16S))
        for py in BOX_ROW_PILL_Y_1080:
            for px in BOX_COL_X_1080:
                ry = py - 525
                rx = px - 262
                patch = edges[max(0, ry - 8) : ry + 28, max(0, rx - 30) : rx + 38]
                if patch.size == 0 or float((patch > 18).mean()) < 0.022:
                    return False
        return True

    # -------------------- 第二级：像素小人 RGBA 掩膜打分 --------------------

    @staticmethod
    def _slot_coords_1080(slot: SlotState) -> tuple[int, int, int]:
        sx = slot.sprite_x_1080 or (BOX_COL_X_1080[slot.col] - 6)
        sy = slot.sprite_y_1080 or BOX_ROW_SPRITE_Y_1080[slot.row]
        py = slot.pill_y_1080 or BOX_ROW_PILL_Y_1080[slot.row]
        return sx, sy, py

    def score_sprite_on_slot(
        self,
        frame: FramePacket,
        meta: KiboMeta,
        slot: SlotState,
        *,
        grayscale: bool = False,
        primary_only: bool = False,
    ) -> float:
        templates = self.get_sprite_templates(meta)
        if not templates:
            return 0.0
        if primary_only:
            templates = templates[:1]

        canvas = frame.luma_1080 if grayscale else frame.canvas_1080
        sx, sy, py = self._slot_coords_1080(slot)
        badge_clip_y = (py - 25) if slot.has_status_badge else 1080
        pad = 15

        best = 0.0
        for tpl in templates:
            pairs = [(tpl.bgr, tpl.mask, tpl.dx1, tpl.dx2)]
            if grayscale:
                pairs.append((cv2.flip(tpl.bgr, 1), cv2.flip(tpl.mask, 1), -tpl.dx2, -tpl.dx1))
            for raw_bgr, raw_mask, dx1, dx2 in pairs:
                x1 = max(0, sx + dx1 - pad)
                x2 = min(1920, sx + dx2 + pad)
                y1 = max(0, sy + tpl.dy1 - pad)
                y2 = min(1080, badge_clip_y, sy + tpl.dy2 + pad)
                cell = canvas[y1:y2, x1:x2]
                tpl_cmp = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY) if grayscale else raw_bgr
                if cell.shape[1] < tpl_cmp.shape[1]:
                    continue
                if cell.shape[0] >= tpl_cmp.shape[0]:
                    res = cv2.matchTemplate(cell, tpl_cmp, cv2.TM_CCOEFF_NORMED, mask=raw_mask)
                    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                    _, mv, _, _ = cv2.minMaxLoc(res)
                    if mv > best:
                        best = float(mv)
                elif slot.has_status_badge and cell.shape[0] >= 22:
                    keep_h = min(tpl_cmp.shape[0], cell.shape[0] - 4)
                    if keep_h >= 18:
                        sub_mask = raw_mask[:keep_h, :]
                        if int((sub_mask > 0).sum()) >= 36:
                            res = cv2.matchTemplate(cell, tpl_cmp[:keep_h, ...], cv2.TM_CCOEFF_NORMED, mask=sub_mask)
                            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                            _, mv, _, _ = cv2.minMaxLoc(res)
                            if mv > best:
                                best = float(mv)
        return best

    def rank_top_candidates_fast(self, frame: FramePacket, slot: SlotState, top_k: int = 6) -> list[KiboMeta]:
        """半分辨率偏移紧致锚定粗筛：约 20ms 内排完 215 只奇波，返回 Top-K 精算候选。"""
        sx, sy, py = self._slot_coords_1080(slot)
        x1, y1 = max(0, sx - 60), max(0, sy - 60)
        x2, y2 = min(1920, sx + 60), min(1080, sy + 56)
        if slot.has_status_badge:
            clip_y2 = min(1080, py - 25)
            if clip_y2 > y1 + 36:
                y2 = clip_y2
        cell = frame.canvas_1080[y1:y2, x1:x2]
        ch, cw = cell.shape[:2]
        cell_half = cv2.resize(cell, (max(20, cw // 2), max(20, ch // 2)), interpolation=cv2.INTER_AREA).astype(np.float32)
        cell_half -= float(cell_half.mean())
        half_cx = (sx - x1) // 2
        half_cy = (sy - y1) // 2
        pad_h = 8

        scored: list[tuple[float, KiboMeta]] = []
        for km in self.catalog.all_kibos:
            if km.no not in self._sprite_cache_1080:
                self.get_sprite_templates(km)
            c45 = self._coarse_sprite_45.get(km.no)
            if c45 is None or c45.zero_mean_f32 is None:
                continue
            rx1 = max(0, half_cx + c45.dx1 - pad_h)
            rx2 = min(cell_half.shape[1], half_cx + c45.dx2 + pad_h)
            ry1 = max(0, half_cy + c45.dy1 - pad_h)
            ry2 = min(cell_half.shape[0], half_cy + c45.dy2 + pad_h)
            sub_cell = cell_half[ry1:ry2, rx1:rx2]
            th = min(c45.zero_mean_f32.shape[0], sub_cell.shape[0] - 2)
            if th < 8 or sub_cell.shape[1] < c45.zero_mean_f32.shape[1]:
                continue
            res = cv2.matchTemplate(sub_cell, c45.zero_mean_f32[:th, :, :], cv2.TM_CCORR_NORMED)
            _, mv, _, _ = cv2.minMaxLoc(res)
            scored.append((float(mv), km))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [km for _, km in scored[:top_k]]

    def score_structure_on_slot(
        self,
        frame: FramePacket,
        meta: KiboMeta,
        slot: SlotState,
        *,
        slot_edge_cache: Optional[tuple[np.ndarray, int, int]] = None,
    ) -> float:
        """在单个槽位上计算色彩/明暗无关的边缘轮廓光环匹配分（专用于异色改名识别与同名顶替反查）。"""
        st_list = self.get_structural_templates(meta)
        if not st_list:
            return 0.0

        sx, sy, py = self._slot_coords_1080(slot)
        badge_clip_y = (py - 25) if slot.has_status_badge else 1080
        pad = 9
        best = 0.0

        if slot_edge_cache is not None:
            edge_canvas, ox, oy = slot_edge_cache
        else:
            ox = max(0, sx - 64)
            oy = max(0, sy - 64)
            ex2 = min(1920, sx + 64)
            ey2 = min(1080, badge_clip_y, sy + 52)
            edge_canvas = self._grad_mag_u8(frame.luma_1080[oy:ey2, ox:ex2])

        eh, ew = edge_canvas.shape[:2]
        for st in st_list:
            x1 = max(0, sx + st.dx1 - pad - ox)
            x2 = min(ew, sx + st.dx2 + pad - ox)
            y1 = max(0, sy + st.dy1 - pad - oy)
            y2 = min(eh, badge_clip_y - oy, sy + st.dy2 + pad - oy)
            sub_e = edge_canvas[y1:y2, x1:x2]
            if sub_e.shape[1] < st.grad_u8.shape[1]:
                continue
            if sub_e.shape[0] >= st.grad_u8.shape[0]:
                res = cv2.matchTemplate(sub_e, st.grad_u8, cv2.TM_CCOEFF_NORMED, mask=st.eval_mask)
                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                _, mv, _, _ = cv2.minMaxLoc(res)
                if mv > best:
                    best = float(mv)
            elif slot.has_status_badge and sub_e.shape[0] >= 20:
                keep_h = min(st.grad_u8.shape[0], sub_e.shape[0] - 3)
                if keep_h >= 16 and int((st.eval_mask[:keep_h, :] > 0).sum()) >= 36:
                    res = cv2.matchTemplate(sub_e, st.grad_u8[:keep_h, :], cv2.TM_CCOEFF_NORMED, mask=st.eval_mask[:keep_h, :])
                    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                    _, mv, _, _ = cv2.minMaxLoc(res)
                    if mv > best:
                        best = float(mv)
        return best

    def make_slot_edge_cache(self, frame: FramePacket, slot: SlotState) -> tuple[np.ndarray, int, int]:
        sx, sy, py = self._slot_coords_1080(slot)
        badge_clip_y = (py - 25) if slot.has_status_badge else 1080
        ox = max(0, sx - 64)
        oy = max(0, sy - 64)
        ex2 = min(1920, sx + 64)
        ey2 = min(1080, badge_clip_y, sy + 52)
        return self._grad_mag_u8(frame.luma_1080[oy:ey2, ox:ex2]), ox, oy

    def rank_top_structural_candidates_fast(self, frame: FramePacket, slot: SlotState, top_k: int = 10) -> list[KiboMeta]:
        """半分辨率梯度结构极速粗筛（约 8ms 排完 215 只奇波），对异色/反色立绘同样稳定召回真物种。"""
        edge_patch, ox, oy = self.make_slot_edge_cache(frame, slot)
        sx, sy, _ = self._slot_coords_1080(slot)
        eh, ew = edge_patch.shape[:2]
        edge_half = cv2.resize(edge_patch, (max(16, ew // 2), max(16, eh // 2)), interpolation=cv2.INTER_AREA).astype(np.float32)
        edge_half -= float(edge_half.mean())
        half_cx = (sx - ox) // 2
        half_cy = (sy - oy) // 2
        pad_h = 7

        scored: list[tuple[float, KiboMeta]] = []
        for km in self.catalog.all_kibos:
            if km.no not in self._struct_cache_1080:
                self.get_structural_templates(km)
            c45 = self._coarse_struct_45.get(km.no)
            if c45 is None or c45.zero_mean_f32 is None:
                continue
            rx1 = max(0, half_cx + c45.dx1 - pad_h)
            rx2 = min(edge_half.shape[1], half_cx + c45.dx2 + pad_h)
            ry1 = max(0, half_cy + c45.dy1 - pad_h)
            ry2 = min(edge_half.shape[0], half_cy + c45.dy2 + pad_h)
            sub_cell = edge_half[ry1:ry2, rx1:rx2]
            th = min(c45.zero_mean_f32.shape[0], sub_cell.shape[0] - 2)
            if th < 8 or sub_cell.shape[1] < c45.zero_mean_f32.shape[1]:
                continue
            res = cv2.matchTemplate(sub_cell, c45.zero_mean_f32[:th, :], cv2.TM_CCORR_NORMED)
            _, mv, _, _ = cv2.minMaxLoc(res)
            scored.append((float(mv), km))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [km for _, km in scored[:top_k]]

    def _verify_ocr_claimed_meta(
        self,
        frame: FramePacket,
        claimed_meta: KiboMeta,
        slot: SlotState,
        *,
        raw_label: str = "",
    ) -> bool:
        """
        防恶搞同名顶替校验（例如把「菜鸡/苗鸡」改名叫「阿玛尔蒂亚」，或把「蒜绒」改名叫「蒜鸟」）：
        1. 若目标物种暂无本地像素模板，放行文字结果；
        2. 先单帧极速探测彩色立绘 (`>= 0.58`)，约 1.5ms 内放行 95%+ 常规原色奇波；
        3. 若原名牌自带系统「星彩」前缀，跳过色彩比对、仅验证结构轮廓合理性（避免同轮廓亚种互相误拒）；
        4. 否则反查彩色与边缘结构：彻底拦截跨物种及近似色进化型同名顶替。
        """
        if not self.get_sprite_templates(claimed_meta):
            return True
        fast_bgr = self.score_sprite_on_slot(frame, claimed_meta, slot, primary_only=True)
        if fast_bgr >= 0.58:
            return True
        claimed_bgr = max(fast_bgr, self.score_sprite_on_slot(frame, claimed_meta, slot))
        if claimed_bgr >= 0.60:
            return True

        is_explicit_shiny = "星彩" in (raw_label or "")
        bgr_reject_thr = 0.68 if slot.equipped_glow else 0.64
        bgr_reject_diff = 0.28 if slot.equipped_glow else 0.22
        if not is_explicit_shiny:
            for km in self.rank_top_candidates_fast(frame, slot, top_k=5):
                if km.no == claimed_meta.no or km.name == claimed_meta.name:
                    continue
                other_bgr = self.score_sprite_on_slot(frame, km, slot)
                if other_bgr >= bgr_reject_thr and (other_bgr - claimed_bgr) >= bgr_reject_diff:
                    return False

        edge_cache = self.make_slot_edge_cache(frame, slot)
        claimed_struct = self.score_structure_on_slot(frame, claimed_meta, slot, slot_edge_cache=edge_cache)
        if slot.equipped_glow:
            # 已在编队中的奇波（如深渊准备页 ① 压暗剪影 + 青色选中光效）会被游戏蒙上一层暗褐色，色彩分与内部纹理分均大幅衰减；
            # 仅当另一物种在结构轮廓上高分且大幅反超当前名称物种时才判为冒名顶替。
            for km in self.rank_top_structural_candidates_fast(frame, slot, top_k=5):
                if km.no == claimed_meta.no or km.name == claimed_meta.name:
                    continue
                other_st = self.score_structure_on_slot(frame, km, slot, slot_edge_cache=edge_cache)
                if other_st >= 0.68 and (other_st - claimed_struct) >= 0.24:
                    return False
            return True

        if is_explicit_shiny:
            return bool(claimed_struct >= (0.30 if slot.has_status_badge else 0.34))
        if slot.has_status_badge:
            return bool(claimed_bgr >= 0.34 or claimed_struct >= 0.38)
        if claimed_bgr < 0.36 and claimed_struct < 0.46:
            return False

        for km in self.rank_top_structural_candidates_fast(frame, slot, top_k=5):
            if km.no == claimed_meta.no or km.name == claimed_meta.name:
                continue
            other_st = self.score_structure_on_slot(frame, km, slot, slot_edge_cache=edge_cache)
            if other_st >= 0.66 and (other_st - claimed_struct) >= 0.20:
                return False
        return True

    # -------------------- 第三级：由粗到精定位待装备目标奇波 --------------------

    def locate_targets_on_page(
        self,
        frame: FramePacket,
        target_nos: set[str],
        *,
        layout: GridLayout1080 = TEAM_QUICK_GRID,
        skip_equipped: bool = True,
        skip_status_badged: bool = False,
    ) -> list[LocatedKiboSlot]:
        if not target_nos:
            return []

        slots = [
            s
            for s in self.inspect_grid_slots(frame, layout=layout)
            if s.occupied and not (skip_equipped and s.equipped_glow) and not (skip_status_badged and s.has_status_badge)
        ]
        if not slots:
            return []

        targets_with_tpl: list[KiboMeta] = []
        for no in target_nos:
            meta = self.catalog.by_no.get(no)
            if meta is not None and self.get_sprite_templates(meta):
                targets_with_tpl.append(meta)

        ocr_cache: dict[tuple[int, int], tuple[str, str, float]] = {}

        def _read_slot_name(s: SlotState) -> tuple[str, str, float]:
            key = (s.row, s.col)
            if key not in ocr_cache:
                _, norm, conf = self.matcher.ocr_line(frame, s.pill_box)
                cleaned = self.catalog.clean_kibo_label(norm)
                if s.has_status_badge and (conf < 0.72 or cleaned not in self.catalog.by_name):
                    px, py = layout.col_x[s.col], layout.row_pill_y[s.row]
                    _, norm2, conf2 = self.matcher.ocr_line(
                        frame,
                        Box.from_1080p(px - layout.pill_half_left, py - 14, px + layout.pill_half_right, py + 14),
                    )
                    cleaned2 = self.catalog.clean_kibo_label(norm2)
                    if conf2 >= 0.72 and cleaned2 in self.catalog.by_name:
                        norm, cleaned, conf = norm2, cleaned2, conf2
                ocr_cache[key] = (norm, cleaned, conf)
            return ocr_cache[key]

        found: dict[tuple[int, int], LocatedKiboSlot] = {}

        candidate_pairs: dict[tuple[int, int], list[tuple[float, KiboMeta]]] = {}
        for meta in targets_with_tpl:
            for s in slots:
                sc = self.score_sprite_on_slot(frame, meta, s)
                if sc >= 0.46:
                    candidate_pairs.setdefault((s.row, s.col), []).append((sc, meta))

        slot_map = {(s.row, s.col): s for s in slots}
        for key, hits in candidate_pairs.items():
            s = slot_map[key]
            hits.sort(key=lambda item: item[0], reverse=True)
            best_sc, best_meta = hits[0]
            raw_norm, cleaned, conf = _read_slot_name(s)

            if conf >= 0.72 and cleaned == best_meta.name:
                homonyms = self.catalog.by_name.get(cleaned, [])
                if len(homonyms) == 1:
                    if best_sc >= 0.60 or self._verify_ocr_claimed_meta(frame, best_meta, s, raw_label=raw_norm):
                        found[key] = LocatedKiboSlot(best_meta.no, s.row, s.col, best_sc, f"Sprite+OCR({cleaned})", s.click_point, s.equipped_glow)
                        continue
                else:
                    homo_scores = sorted(((self.score_sprite_on_slot(frame, hm, s), hm.no) for hm in homonyms), reverse=True)
                    if len(homo_scores) >= 2 and homo_scores[0][0] >= 0.52 and homo_scores[0][1] in target_nos and (homo_scores[0][0] - homo_scores[1][0]) >= 0.10:
                        found[key] = LocatedKiboSlot(homo_scores[0][1], s.row, s.col, homo_scores[0][0], f"HomonymSprite({cleaned})", s.click_point, s.equipped_glow)
                        continue

            text_agrees = bool(
                cleaned
                and (
                    (len(cleaned) >= 2 and SequenceMatcher(None, cleaned, best_meta.name).ratio() >= 0.65)
                    or (len(cleaned) == 1 and conf >= 0.75 and cleaned in best_meta.name)
                )
            )
            if best_sc >= (0.52 if text_agrees else 0.56):
                top_candidates = {km.no: km for km in self.rank_top_candidates_fast(frame, s, top_k=6)}
                top_candidates[best_meta.no] = best_meta
                all_scores = sorted(
                    ((self.score_sprite_on_slot(frame, km, s), km.no) for km in top_candidates.values()),
                    reverse=True,
                )
                if len(all_scores) >= 2:
                    top_sc, top_no = all_scores[0]
                    margin = top_sc - all_scores[1][0]
                    if top_no in target_nos and (
                        (text_agrees and top_sc >= 0.52 and margin >= 0.08)
                        or (top_sc >= 0.56 and margin >= 0.12)
                    ):
                        found[key] = LocatedKiboSlot(top_no, s.row, s.col, top_sc, f"VerifiedSprite({top_sc:.2f})", s.click_point, s.equipped_glow)

        remaining_nos = target_nos - {loc.no for loc in found.values()}
        if remaining_nos:
            for s in slots:
                key = (s.row, s.col)
                if key in found:
                    continue
                raw_norm, cleaned, conf = _read_slot_name(s)
                has_valid_label = conf >= 0.72 and bool(cleaned) and not re.match(r"^(?:LV|Lv|lv)\d+$", cleaned)

                if has_valid_label:
                    cands = self.catalog.by_name.get(cleaned, [])
                    if len(cands) == 1 and cands[0].no in remaining_nos:
                        if self._verify_ocr_claimed_meta(frame, cands[0], s, raw_label=raw_norm):
                            found[key] = LocatedKiboSlot(cands[0].no, s.row, s.col, conf, f"OCR({cleaned})", s.click_point, s.equipped_glow)
                            remaining_nos.discard(cands[0].no)
                            continue
                    elif not cands:
                        matched_meta, sim, f_margin = self.catalog.match_name_with_margin(cleaned)
                        if matched_meta is not None and matched_meta.no in remaining_nos and (
                            sim >= 0.86 or (sim >= 0.80 and f_margin >= 0.14)
                        ):
                            same_name = self.catalog.by_name.get(matched_meta.name, [])
                            if len(same_name) == 1 and self._verify_ocr_claimed_meta(frame, matched_meta, s, raw_label=raw_norm):
                                found[key] = LocatedKiboSlot(matched_meta.no, s.row, s.col, sim, f"FuzzyOCR({cleaned}->{matched_meta.name})", s.click_point, s.equipped_glow)
                                remaining_nos.discard(matched_meta.no)
                                continue

                if not remaining_nos:
                    break

                # 异色（星彩）+ 自定义改名 / 已入队压暗剪影 + 改名兜底：仅当全图鉴无任何原色高分匹配时启动边缘结构光环匹配
                top_bgr_probe = self.rank_top_candidates_fast(frame, s, top_k=3)
                max_catalog_bgr = max((self.score_sprite_on_slot(frame, km, s) for km in top_bgr_probe), default=0.0)
                if max_catalog_bgr >= (0.68 if s.equipped_glow else 0.58):
                    continue

                edge_cache = self.make_slot_edge_cache(frame, s)
                st_cands = {km.no: km for km in self.rank_top_structural_candidates_fast(frame, s, top_k=10)}
                for r_no in remaining_nos:
                    rm = self.catalog.by_no.get(r_no)
                    if rm is not None and self.get_structural_templates(rm):
                        st_cands[rm.no] = rm
                st_scores = sorted(
                    ((self.score_structure_on_slot(frame, km, s, slot_edge_cache=edge_cache), km.no) for km in st_cands.values()),
                    reverse=True,
                )
                if len(st_scores) >= 2:
                    top_st_sc, top_st_no = st_scores[0]
                    st_margin = top_st_sc - st_scores[1][0]
                    if s.equipped_glow:
                        min_st_req = 0.38
                        min_margin_req = 0.08 if top_st_sc < 0.52 else 0.06
                    else:
                        min_st_req = 0.52 if s.has_status_badge else 0.58
                        min_margin_req = 0.06
                    if top_st_no in remaining_nos and top_st_sc >= min_st_req and st_margin >= min_margin_req:
                        found[key] = LocatedKiboSlot(top_st_no, s.row, s.col, top_st_sc, f"ShinyStruct({top_st_sc:.2f})", s.click_point, s.equipped_glow)
                        remaining_nos.discard(top_st_no)

        return [found[k] for k in sorted(found)]

    # -------------------- 全仓盘点：仅对非空槽位识别 --------------------

    def scan_page_inventory(self, frame: FramePacket, *, layout: GridLayout1080 = TEAM_QUICK_GRID) -> tuple[set[str], set[str], int]:
        occupied_slots = [s for s in self.inspect_grid_slots(frame, layout=layout) if s.occupied]
        confirmed: set[str] = set()
        ambiguous: set[str] = set()
        unreadable = 0

        for s in occupied_slots:
            _, norm, conf = self.matcher.ocr_line(frame, s.pill_box)
            cleaned = self.catalog.clean_kibo_label(norm)
            cands = self.catalog.by_name.get(cleaned, []) if conf >= 0.70 else []
            impersonation_rejected = False

            if len(cands) == 1:
                if self._verify_ocr_claimed_meta(frame, cands[0], s, raw_label=norm):
                    confirmed.add(cands[0].no)
                    continue
                impersonation_rejected = True
            elif len(cands) > 1:
                homo_scores = sorted(((self.score_sprite_on_slot(frame, hm, s), hm.no) for hm in cands), reverse=True)
                if len(homo_scores) >= 2 and homo_scores[0][0] >= 0.56 and (homo_scores[0][0] - homo_scores[1][0]) >= 0.10:
                    confirmed.add(homo_scores[0][1])
                    continue
                edge_c = self.make_slot_edge_cache(frame, s)
                homo_st = sorted(((self.score_structure_on_slot(frame, hm, s, slot_edge_cache=edge_c), hm.no) for hm in cands), reverse=True)
                if homo_scores[0][0] >= 0.42 or homo_st[0][0] >= 0.48:
                    if len(homo_st) >= 2 and homo_st[0][0] >= 0.58 and (homo_st[0][0] - homo_st[1][0]) >= 0.08:
                        confirmed.add(homo_st[0][1])
                    else:
                        ambiguous.update(hm.no for hm in cands)
                    continue
                impersonation_rejected = True

            fuzzy_meta, fuzzy_sim, fuzzy_margin = (
                (None, 0.0, 0.0)
                if impersonation_rejected or not cleaned
                else self.catalog.match_name_with_margin(cleaned)
            )
            if (
                fuzzy_meta is not None
                and len(self.catalog.by_name.get(fuzzy_meta.name, ())) == 1
                and (fuzzy_sim >= 0.86 or (fuzzy_sim >= 0.80 and fuzzy_margin >= 0.14))
            ):
                if self._verify_ocr_claimed_meta(frame, fuzzy_meta, s, raw_label=norm):
                    confirmed.add(fuzzy_meta.no)
                    continue
                fuzzy_meta = None

            top_cands = {km.no: km for km in self.rank_top_candidates_fast(frame, s, top_k=8)}
            if fuzzy_meta is not None:
                top_cands[fuzzy_meta.no] = fuzzy_meta
            all_scores = sorted(
                ((self.score_sprite_on_slot(frame, km, s), km.no, km.name) for km in top_cands.values()),
                reverse=True,
            )
            if len(all_scores) >= 2:
                top_sc, top_no, top_name = all_scores[0]
                margin = top_sc - all_scores[1][0]
                agrees = fuzzy_meta is not None and fuzzy_sim >= 0.68 and fuzzy_meta.name == top_name
                if (agrees and top_sc >= 0.52 and margin >= 0.08) or (top_sc >= 0.56 and margin >= 0.12):
                    confirmed.add(top_no)
                    continue
                if top_sc >= 0.58:
                    ambiguous.update(no for sc, no, _ in all_scores[:4] if sc >= max(0.48, top_sc - 0.14))
                    continue

            # 异色（星彩）+ 自定义改名兜底：通过色彩/明暗无关的边缘结构光环模板定位真物种
            edge_cache = self.make_slot_edge_cache(frame, s)
            st_cands = {km.no: km for km in self.rank_top_structural_candidates_fast(frame, s, top_k=10)}
            st_scores = sorted(
                ((self.score_structure_on_slot(frame, km, s, slot_edge_cache=edge_cache), km.no) for km in st_cands.values()),
                reverse=True,
            )
            if len(st_scores) >= 2:
                top_st_sc, top_st_no = st_scores[0]
                st_margin = top_st_sc - st_scores[1][0]
                if top_st_sc >= 0.60 and st_margin >= 0.09:
                    confirmed.add(top_st_no)
                    continue
                if top_st_sc >= 0.56:
                    ambiguous.update(no for sc, no in st_scores[:4] if sc >= max(0.50, top_st_sc - 0.10))
                    continue

            unreadable += 1

        return confirmed, ambiguous, unreadable
