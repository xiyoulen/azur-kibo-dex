"""
《蓝色星原：旅谣》1920×1080 零 OCR 页面有向图 (PageGraph)、全局异步弹窗拦截器与页码/开关判别器。

所有坐标统一以 1920×1080 窗口模式 1:1 实机像素标定核验。
"""
from __future__ import annotations

import re
from typing import Optional

import cv2
import numpy as np

from engine.box import Box, FramePacket, Point
from engine.matcher import TemplateAnchor, VisionMatcher
from engine.navigator import Page, PageNavigator, PopupHandler, Switch

# ==================== 1920×1080 标准 UI 锚点定义 ====================

ANCHOR_DUNGEON_DEFEAT = TemplateAnchor("dungeon_defeat", Box.from_1080p(700, 240, 1230, 365), threshold=0.80)
ANCHOR_PAUSE_TITLE = TemplateAnchor("pause_title", Box.from_1080p(412, 435, 788, 615), threshold=0.78)
ANCHOR_DUNGEON_EXIT_HUD = TemplateAnchor("dungeon_exit_hud", Box.from_1080p(8, 8, 96, 112), threshold=0.80)
ANCHOR_DUNGEON_TIMER = TemplateAnchor("dungeon_timer_left", Box.from_1080p(832, 135, 983, 203), threshold=0.74)
ANCHOR_DUNGEON_RESULTS_TITLE = TemplateAnchor("dungeon_results_title", Box.from_1080p(1148, 322, 1609, 424), threshold=0.77)
ANCHOR_DUNGEON_RESULTS_RETURN = TemplateAnchor("dungeon_results_return", Box.from_1080p(1155, 911, 1365, 975), threshold=0.80)
ANCHOR_BUFF_CLOSE_TIP = TemplateAnchor("buff_close_tip", Box.from_1080p(820, 995, 1100, 1068), threshold=0.72)

ANCHOR_DEX_HEADER = TemplateAnchor("dex_header", Box.from_1080p(18, 10, 245, 92), threshold=0.77)
ANCHOR_DEX_ECOLOGY = TemplateAnchor("dex_ecology_header", Box.from_1080p(1301, 368, 1440, 446), threshold=0.81)
ANCHOR_DEX_DETAIL_TABS = TemplateAnchor("dex_detail_top_tabs", Box.from_1080p(660, 15, 1260, 90), threshold=0.72)

ANCHOR_ESC_COMMISSION = TemplateAnchor(
    "esc_menu_commission_btn",
    Box.from_1080p(560, 680, 1890, 1068),
    threshold=0.71,
    click_box=Box.around_1080p(1696, 859, 60, 18, name="btn_esc_commission"),
)
ANCHOR_ESC_DEX = TemplateAnchor(
    "esc_menu_dex_btn",
    Box.from_1080p(560, 680, 1890, 1068),
    threshold=0.72,
    click_box=Box.around_1080p(1332, 1002, 52, 22, name="btn_esc_dex"),
)
ANCHOR_ESC_TEAM = TemplateAnchor(
    "esc_menu_team_btn",
    Box.from_1080p(1295, 10, 1395, 102),
    threshold=0.75,
    click_box=Box.around_1080p(1345, 52, 22, 22, name="btn_esc_team"),
)
ANCHOR_ESC_TOP = TemplateAnchor("esc_menu_top_icons", Box.from_1080p(420, 49, 600, 120), threshold=0.76)

ANCHOR_OVERWORLD_L_BADGE = TemplateAnchor("overworld_team_L_badge", Box.from_1080p(1702, 135, 1905, 218), threshold=0.70, mode="luma")
ANCHOR_COMMISSION_HEADER = TemplateAnchor("commission_header", Box.from_1080p(16, 10, 170, 90), threshold=0.75, mode="luma")

ANCHOR_TEAM_QUICK_HEADER = TemplateAnchor("team_quick_header", Box.from_1080p(75, 16, 220, 78), threshold=0.78, mode="luma")
ANCHOR_TEAM_HEADER = TemplateAnchor("team_header", Box.from_1080p(15, 11, 165, 90), threshold=0.76, mode="luma")
ANCHOR_TEAM_QUICK_BTN = TemplateAnchor(
    "team_quick_btn",
    Box.from_1080p(1320, 949, 1890, 1054),
    threshold=0.77,
    click_box=Box.around_1080p(1736, 1004, 72, 22, name="btn_team_quick"),
)
ANCHOR_TEAM_LIST_ICON = TemplateAnchor("team_list_icon", Box.from_1080p(1729, 9, 1815, 83), threshold=0.78)
ANCHOR_PRESET_DRAWER = TemplateAnchor("preset_drawer_title", Box.from_1080p(45, 112, 210, 195), threshold=0.75)

# 通用弹窗左上角四芒星图标 (502..552, 410..460)，匹配「提示」「编队调整」等所有标准确认框
ANCHOR_DIALOG_TIP = TemplateAnchor("dialog_tip_header", Box.from_1080p(480, 390, 620, 485), threshold=0.78)
ANCHOR_STAGE_PREP_START = TemplateAnchor("stage_prep_start_btn", Box.from_1080p(1365, 866, 1688, 953), threshold=0.68)
ANCHOR_RIDU_HEADER = TemplateAnchor("ridu_header", Box.from_1080p(12, 6, 215, 94), threshold=0.76)
ANCHOR_RIDU_HUB_BOTTOM = TemplateAnchor("ridu_hub_bottom_title", Box.from_1080p(800, 860, 1120, 968), threshold=0.76)
ANCHOR_STAGE_CARDS_REWARD = TemplateAnchor("stage_cards_reward_btn", Box.from_1080p(1220, 945, 1550, 1030), threshold=0.80)

# 塑流圜影 I ~ VII 关卡元数据与 1:1 视觉模板（含右侧深色背景防前缀粘连，彻底杜绝 I/II/III/IV/V/VI/VII 混淆；排除 x>1835 右边缘半截裁切卡片）
SULIU_STAGE_ROMANS: dict[int, str] = {
    1: "I",
    2: "II",
    3: "III",
    4: "IV",
    5: "V",
    6: "VI",
    7: "VII",
}
SULIU_STAGE_ENEMY_LEVELS: dict[int, int] = {
    1: 40,
    2: 45,
    3: 50,
    4: 55,
    5: 60,
    6: 65,
    7: 70,
}

ANCHOR_SULIU_CARD1_LABEL = TemplateAnchor("suliu_card1_label", Box.from_1080p(180, 670, 1740, 940), threshold=0.96)
ANCHOR_SULIU_CARD1_NUMERAL = TemplateAnchor("suliu_card1_numeral", Box.from_1080p(180, 210, 1740, 470), threshold=0.88)
ANCHOR_SULIU_CARD_NUMERALS: dict[int, TemplateAnchor] = {
    lvl: TemplateAnchor(
        f"suliu_card_{lvl}_numeral",
        Box.from_1080p(90, 200, 1835, 485, name=f"suliu_card_{lvl}_search"),
        threshold=0.88,
    )
    for lvl in range(1, 8)
}

# 常用 1080p 标准点击位置
BTN_TOP_RIGHT_CLOSE = Box.around_1080p(1868, 44, 14, 14, name="btn_top_right_close")
BTN_QUICK_TEAM_CONFIRM = Box.around_1080p(1686, 1012, 85, 22, name="btn_quick_team_confirm")
BTN_QUICK_TEAM_PREV = Point.from_1080p(125, 670, name="btn_kibo_box_prev")
BTN_QUICK_TEAM_NEXT = Point.from_1080p(1781, 670, name="btn_kibo_box_next")
BTN_QUICK_NAMES_TOGGLE = Point.from_1080p(558, 1012, name="btn_quick_names_toggle")

BTN_STAGE_PREP_PRESET = Box.around_1080p(1179, 905, 52, 16, name="btn_stage_prep_preset")
BTN_STAGE_PREP_CHALLENGE = Box.around_1080p(1516, 905, 92, 18, name="btn_stage_prep_challenge")
BTN_STAGE_BOX_PREV = Point.from_1080p(332, 213, name="btn_stage_box_prev")
BTN_STAGE_BOX_NEXT = Point.from_1080p(554, 213, name="btn_stage_box_next")
BTN_STAGE_NAMES_TOGGLE = Point.from_1080p(752, 186, name="btn_stage_names_toggle")

BTN_DIALOG_CONFIRM = Box.around_1080p(1258, 662, 64, 15, name="btn_dialog_confirm")
BTN_DIALOG_CANCEL = Box.around_1080p(950, 662, 64, 15, name="btn_dialog_cancel")
BTN_PAUSE_RETRY = Box.around_1080p(1008, 735, 65, 16, name="btn_pause_retry")
BTN_PAUSE_TEAM_ADJUST = Box.around_1080p(720, 735, 58, 16, name="btn_pause_team_adjust")
BTN_PAUSE_EXIT = Box.around_1080p(547, 735, 18, 18, name="btn_pause_exit")


# ==================== 零 OCR 高速局部特征与过场加载检测器 ====================


def is_loading_transition_1080(frame: FramePacket) -> bool:
    """
    0.15ms 零 OCR 识别四类游戏过场/地图加载画面（防止导航器在加载期间误按 Esc 回退）：
    1. 纯黑淡入淡出过场 (`mean <= 14, std <= 12`)
    2. 深灰波纹 `AZUR PROMILIA` 星徽加载页 (`std <= 16, sat <= 6, edges <= 0.014`)
    3. 纯白浅蓝圆环 `STARLIGHT` 场景加载页 (`mean >= 235, std <= 26, sat <= 24`)
    4. 大世界彩绘插画 + 底部深藏青提示栏加载页 (`y=816..870` 左右深蓝纯色带 `mean ~ 23, std <= 13`)
    """
    c = frame.canvas_1080
    l_bar = c[816:870:2, 440:820:4]
    r_bar = c[816:870:2, 1120:1860:4]
    if (
        8.0 <= float(l_bar.mean()) <= 38.0
        and float(l_bar.std()) <= 13.0
        and 8.0 <= float(r_bar.mean()) <= 38.0
        and float(r_bar.std()) <= 13.0
        and float(c[100:750:8, 200:1720:8].mean()) >= 45.0
    ):
        return True

    sample = c[:880:4, ::4]
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    if mean_v <= 14.0 and std_v <= 12.0:
        return True
    if std_v > 27.0:
        return False
    sat_v = float(cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    if mean_v >= 235.0 and std_v <= 26.0 and sat_v <= 24.0:
        return True
    if 28.0 <= mean_v <= 90.0 and std_v <= 16.5 and sat_v <= 6.5:
        edges = float((np.abs(cv2.Laplacian(gray, cv2.CV_16S)) > 25).mean())
        return edges <= 0.014
    return False


def is_dungeon_results_fast(frame: FramePacket, matcher: VisionMatcher) -> bool:
    """双重防伪结算页判定：左上角退出按钮存在时绝不判定为结算页。"""
    if matcher.match_anchor(frame, ANCHOR_DUNGEON_EXIT_HUD).score > 0.72:
        return False
    title_hit = matcher.match_anchor(frame, ANCHOR_DUNGEON_RESULTS_TITLE)
    if title_hit.matched:
        return True
    ret_score = matcher.match_anchor(frame, ANCHOR_DUNGEON_RESULTS_RETURN).score
    if title_hit.score > 0.58 and ret_score > 0.83:
        return True
    if ret_score >= 0.88 and title_hit.score >= 0.40:
        return True
    return False


def is_dungeon_combat_active_fast(frame: FramePacket, matcher: VisionMatcher) -> bool:
    if matcher.match_anchor(frame, ANCHOR_DUNGEON_TIMER).matched:
        return True
    patch = frame.canvas_1080[154:184, 908:1020]
    v_mean = float(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    return v_mean <= 82.0


def is_level_up_modal_fast(frame: FramePacket, _matcher: VisionMatcher) -> bool:
    """零 OCR 检测调查等级提升全屏弹窗 (`LEVEL UP!!` 深灰横条 + 中央纯白大面板)。"""
    c = frame.canvas_1080
    top_bar = c[198:248, 600:1320]
    white_body = c[270:780, 120:240]
    bot_dim = c[920:1010, 760:1160]
    top_gray = (top_bar.max(axis=2) - top_bar.min(axis=2) <= 18).mean() > 0.85 and (38 <= top_bar.mean() <= 82)
    if not top_gray:
        return False
    body_white = (white_body.min(axis=2) >= 242).mean() > 0.90
    bot_dark = bot_dim.mean() <= 95.0
    return bool(body_white and bot_dark)


def is_kibo_skill_q_ready(frame: FramePacket) -> tuple[bool, float]:
    """检测右下角 Q 奇波技能槽高亮就绪态（1080p 基准：实测就绪 ~0.18..0.23，冷却中 ~0.12）。"""
    roi_q = frame.canvas_1080[949:1035, 1598:1688]
    hsv_q = cv2.cvtColor(roi_q, cv2.COLOR_BGR2HSV)
    bright_ratio = float((hsv_q[:, :, 2] > 235).mean())
    return bright_ratio >= 0.145, bright_ratio


OVERWORLD_ACTION_HINT_BOX = Box.from_1080p(1650, 615, 1912, 855, name="overworld_action_hints")
FLYING_MOUNT_HUD_BOX = Box.from_1080p(1650, 615, 1912, 760, name="flying_mount_hud")
FLIGHT_BLOCK_TOAST_BOX = Box.from_1080p(720, 95, 1200, 190, name="top_flight_toast")


def is_flying_mount_hud(frame: FramePacket, matcher: VisionMatcher) -> bool:
    """检测大世界右侧飞行坐骑操作栏（同时出现「降低高度」与「退出骑乘」等飞行专属提示）。"""
    if not hasattr(matcher, "ocr_box"):
        return False
    roi_luma = frame.luma_1080[615:760, 1650:1912]
    if roi_luma.size == 0 or float(roi_luma.std()) < 3.0 or float((roi_luma >= 195).mean()) < 0.002:
        return False
    dets = matcher.ocr_box(frame, FLYING_MOUNT_HUD_BOX)
    txt = "".join(d.normalized_text.replace(" ", "") for d in dets if d.score >= 0.58)
    if "降低高度" in txt:
        return True
    return "退出骑乘" in txt and any(k in txt for k in ("降低", "高度", "上升"))


def is_team_blocked_by_flight(frame: FramePacket, matcher: VisionMatcher) -> bool:
    """检测屏幕上方「飞行中无法打开编队 / 飞行状态下无法改变编队」等禁入浮动提示。"""
    if hasattr(matcher, "ocr_box"):
        dets = matcher.ocr_box(frame, FLIGHT_BLOCK_TOAST_BOX)
        txt = "".join(d.normalized_text.replace(" ", "") for d in dets if d.score >= 0.55)
    elif hasattr(matcher, "ocr_line"):
        _, raw_t, conf = matcher.ocr_line(frame, Box.from_1080p(800, 115, 1120, 165))
        txt = raw_t.replace(" ", "") if conf >= 0.55 else ""
    else:
        return False
    return bool(
        any(w in txt for w in ("飞行", "空中", "骑乘"))
        and any(b in txt for b in ("无法", "不能", "不可"))
    )


def is_overworld_hud_fallback(frame: FramePacket, matcher: VisionMatcher) -> bool:
    """
    大世界 HUD 兜底识别：当右上角「L 编队」徽章因飞行骑乘状态、玩家自定义编队键或强发光背景未命中模板时，
    通过右侧大世界专属快捷操作提示栏（骑乘 / 星结奇波 / 动作表情 / 唤回奇波 / 退出骑乘 / 降低高度）识别大世界。
    """
    if not hasattr(matcher, "ocr_box") or is_loading_transition_1080(frame):
        return False
    roi_luma = frame.luma_1080[615:855, 1650:1912]
    if roi_luma.size == 0 or float(roi_luma.std()) < 3.0 or float((roi_luma >= 195).mean()) < 0.002:
        return False
    dets = matcher.ocr_box(frame, OVERWORLD_ACTION_HINT_BOX)
    hud_text = "".join(d.normalized_text.replace(" ", "") for d in dets if d.score >= 0.62)
    if not hud_text:
        return False
    hits = sum(
        1
        for kw in ("骑乘", "星结奇波", "动作表情", "唤回奇波", "退出骑乘", "降低高度")
        if kw in hud_text
    )
    return hits >= 2 or "降低高度" in hud_text


def detect_page_chevron_1080(patch: np.ndarray, *, left: bool) -> bool:
    """1080p 下检测奇波小屋左右翻页白色尖括号 `<` / `>`（抗雪地亮白背景误判）。"""
    if not isinstance(patch, np.ndarray) or patch.size == 0:
        return False
    m = patch.min(axis=2)
    med = float(np.median(m))
    if float(m.max()) < 225.0 or (float(m.max()) - med) < 24.0:
        return False
    arrow = (m >= 228) & (m >= med + 20.0)
    frac = float(arrow.mean())
    if not (0.04 <= frac <= 0.45):
        return False
    h, w = arrow.shape
    mid_y1, mid_y2 = h // 3, (2 * h) // 3
    mid_x = w // 2
    if left:
        return bool(arrow[:mid_y1, mid_x:].any() and arrow[mid_y1:mid_y2, :mid_x].any() and arrow[mid_y2:, mid_x:].any())
    return bool(arrow[:mid_y1, :mid_x].any() and arrow[mid_y1:mid_y2, mid_x:].any() and arrow[mid_y2:, :mid_x].any())


def has_prev_kibo_box_1080(frame: FramePacket) -> bool:
    return detect_page_chevron_1080(frame.canvas_1080[656:683, 116:134], left=True)


def has_next_kibo_box_1080(frame: FramePacket) -> bool:
    return detect_page_chevron_1080(frame.canvas_1080[656:683, 1772:1790], left=False)


def read_kibo_box_number(frame: FramePacket, matcher: VisionMatcher) -> Optional[int]:
    """1:1 1080p 读取快捷编队奇波小屋页码（含 `奇->高`、`屋->区` 容错、自定义后缀与第 1 页尖括号物理校验）。"""
    _, clean_name, conf = matcher.ocr_line(frame, Box.from_1080p(866, 407, 1054, 436, name="kibo_box_title"))
    clean_name = re.sub(r"\s+", "", clean_name)
    m = re.search(r"(?:[奇高]波[\u4e00-\u9fa5]{1,3}|小[\u4e00-\u9fa5]|小屋)0*([1-9]\d?)号", clean_name)
    if not m:
        m = re.search(r"[奇高]波小[\u4e00-\u9fa5]0*([1-9]\d?)(?=\D|$)", clean_name)
    if not m:
        m = re.search(r"0*([1-9]\d?)号$", clean_name)
    if m and conf >= 0.60:
        return int(m.group(1))

    raw_num, _, num_conf = matcher.ocr_line(frame, Box.from_1080p(947, 392, 974, 409, name="kibo_box_num"))
    stripped = raw_num.strip()
    if (num_conf >= 0.70 and re.fullmatch(r"0*[1-9]\d?", stripped)) or (
        num_conf >= 0.50 and re.fullmatch(r"0[1-9]", stripped)
    ):
        num = int(stripped)
        if num in (11, 21):
            left_patch = frame.canvas_1080[656:683, 116:134]
            if (
                left_patch.size > 0
                and float(np.median(left_patch.min(axis=2))) < 200.0
                and not has_prev_kibo_box_1080(frame)
                and has_next_kibo_box_1080(frame)
            ):
                return 1
        return num
    return None


def read_stage_prep_box_number(frame: FramePacket, matcher: VisionMatcher) -> Optional[int]:
    """1:1 1080p 读取关卡准备页 (`STAGE_PREP`) 左侧原地奇波抽屉的小屋页码（实测置信度 > 0.99）。"""
    _, clean_name, conf = matcher.ocr_line(frame, Box.from_1080p(360, 195, 526, 236, name="stage_prep_box_title"))
    clean_name = re.sub(r"\s+", "", clean_name)
    m = re.search(r"(?:[奇高]波[\u4e00-\u9fa5]{1,3}|小[\u4e00-\u9fa5]|小屋)0*([1-9]\d?)号?", clean_name)
    if not m:
        m = re.search(r"0*([1-9]\d?)号$", clean_name)
    if m and conf >= 0.58:
        return int(m.group(1))
    return None


def detect_suliu_prep_stage_level_1080(frame: FramePacket, matcher: VisionMatcher) -> Optional[int]:
    """
    0.4ms 零 OCR 识别关卡准备页 (`STAGE_PREP`) 标题『塑流圜影 I ~ VII』对应关卡难度 (1..7)：
    提取标题高亮白字笔画 (`luma 155..250 -> 0..255`) 消除背景动态尘埃粒子干扰，先校验左侧『塑流圜』前缀，
    再在右侧『影 + 罗马数字』区间做 1:1 相关性精算（实测正确关卡 > 0.98，次高关卡 <= 0.81，间隔 >= 0.19）。
    """
    templates = getattr(matcher, "templates", None)
    if not isinstance(templates, dict) or "suliu_prep_prefix" not in templates:
        return None
    if not all(f"suliu_prep_title_{i}" in templates for i in range(1, 8)):
        return None

    luma = frame.luma_1080
    pref_roi = (np.clip((luma[268:326, 304:446].astype(np.float32) - 155.0) / 95.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    pref_tpl = templates["suliu_prep_prefix"].gray
    if pref_roi.shape[0] < pref_tpl.shape[0] or pref_roi.shape[1] < pref_tpl.shape[1]:
        return None
    if float(cv2.matchTemplate(pref_roi, pref_tpl, cv2.TM_CCOEFF_NORMED).max()) < 0.84:
        return None

    suf_roi = (np.clip((luma[272:322, 416:524].astype(np.float32) - 155.0) / 95.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    scored: list[tuple[float, int]] = []
    for lvl in range(1, 8):
        tpl = templates[f"suliu_prep_title_{lvl}"].gray
        sc = float(cv2.matchTemplate(suf_roi, tpl, cv2.TM_CCOEFF_NORMED).max())
        scored.append((sc, lvl))
    scored.sort(reverse=True)
    best_sc, best_lvl = scored[0]
    second_sc = scored[1][0]
    if best_sc >= 0.88 and (best_sc - second_sc) >= 0.08:
        return best_lvl
    return None


def is_stage_prep_drawer_open(frame: FramePacket) -> bool:
    """零 OCR 判定关卡准备页左侧原地角色/奇波抽屉是否已展开（左上角磨砂亮白底覆盖深色背景）。"""
    patch = frame.luma_1080[85:155, 110:360]
    return bool(patch.size and float(patch.mean()) >= 170.0)


def read_quick_names_toggle_state(frame: FramePacket) -> str:
    """1080p 下读取快捷编队左下角「显示名字」开关滑块状态 ('on' | 'off' | 'unknown')。"""
    c = frame.canvas_1080
    x, y = 532, 1012
    left = c[y - 5 : y + 5, x + 4 : x + 17]
    track = c[y - 5 : y + 5, x + 22 : x + 31]
    right = c[y - 8 : y + 9, x + 34 : x + 52]
    hsv_r = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
    gold = float((cv2.inRange(hsv_r, (12, 90, 190), (38, 255, 255)) > 0).mean())
    if gold >= 0.30 and float((track.min(axis=2) >= 205).mean()) >= 0.52:
        return "on"
    gray_track = (track.min(axis=2) >= 82) & (track.max(axis=2) <= 188)
    if gold <= 0.06 and float(gray_track.mean()) >= 0.75 and float((left.min(axis=2) >= 205).mean()) >= 0.52:
        return "off"
    return "unknown"


def read_stage_prep_names_toggle_state(frame: FramePacket) -> str:
    """1080p 下读取关卡准备页左侧抽屉「显示名字」开关状态 `[722..783, 170..203]` ('on' | 'off' | 'unknown')。"""
    if not is_stage_prep_drawer_open(frame):
        return "unknown"
    c = frame.canvas_1080
    right_knob = c[173:200, 756:783]
    track = c[180:193, 738:754]
    hsv_r = cv2.cvtColor(right_knob, cv2.COLOR_BGR2HSV)
    gold = float((cv2.inRange(hsv_r, (12, 90, 190), (38, 255, 255)) > 0).mean())
    if gold >= 0.25 and float((track.min(axis=2) >= 210).mean()) >= 0.45:
        return "on"
    rk_neutral_gray = (
        (right_knob.min(axis=2) >= 110)
        & (right_knob.max(axis=2) <= 208)
        & ((right_knob.max(axis=2).astype(np.int16) - right_knob.min(axis=2).astype(np.int16)) <= 18)
    )
    if gold <= 0.05 and float(rk_neutral_gray.mean()) >= 0.45:
        return "off"
    return "unknown"


def read_commission_tab_state(frame: FramePacket) -> str:
    """零 OCR 读取委托页底部页签状态 ('regional' 地区委托 | 'star_assembly' 星协集会 | 'unknown')。"""
    g = frame.luma_1080
    reg_pill = g[1024:1056, 695:860]
    star_pill = g[1024:1056, 1018:1182]
    reg_dark = float((reg_pill < 95).mean())
    star_dark = float((star_pill < 95).mean())
    if star_dark >= 0.45 and reg_dark <= 0.20:
        return "star_assembly"
    if reg_dark >= 0.45 and star_dark <= 0.20:
        return "regional"
    return "unknown"


def build_quick_names_switch() -> Switch:
    sw = Switch("quick_team_show_names", is_selector=False)
    sw.add_state("on", lambda f, _: read_quick_names_toggle_state(f) == "on", BTN_QUICK_NAMES_TOGGLE)
    sw.add_state("off", lambda f, _: read_quick_names_toggle_state(f) == "off", BTN_QUICK_NAMES_TOGGLE)
    return sw


def build_stage_prep_names_switch() -> Switch:
    sw = Switch("stage_prep_show_names", is_selector=False)
    sw.add_state("on", lambda f, _: read_stage_prep_names_toggle_state(f) == "on", BTN_STAGE_NAMES_TOGGLE)
    sw.add_state("off", lambda f, _: read_stage_prep_names_toggle_state(f) == "off", BTN_STAGE_NAMES_TOGGLE)
    return sw


def build_commission_tab_switch() -> Switch:
    sw = Switch("commission_bottom_tab", is_selector=True)
    sw.add_state("regional", lambda f, _: read_commission_tab_state(f) == "regional", Point.from_1080p(778, 1040))
    sw.add_state("star_assembly", lambda f, _: read_commission_tab_state(f) == "star_assembly", Point.from_1080p(1100, 1040))
    return sw


# ==================== 构建完整游戏 PageNavigator 有向图 ====================


def build_azur_navigator(*, hotkeys: Optional[dict] = None) -> PageNavigator:
    hk = hotkeys or {}
    hk_team = str(hk.get("open_team", "l"))
    hk_esc = str(hk.get("pause_or_back", "esc"))

    nav = PageNavigator()
    nav.loading_detector = is_loading_transition_1080

    # 1. 最高优先级：副本内结算 / 失败 / 暂停
    p_defeat = nav.register_page(Page("DUNGEON_DEFEAT", lambda f, m: m.match_anchor(f, ANCHOR_DUNGEON_DEFEAT).matched))
    p_pause = nav.register_page(Page("DUNGEON_PAUSE", lambda f, m: m.match_anchor(f, ANCHOR_PAUSE_TITLE).matched))
    p_results = nav.register_page(
        Page("DUNGEON_RESULTS", is_dungeon_results_fast, confirm_frames=2, confirm_sec=0.22)
    )

    # 2. 图鉴详情页 & 图鉴网格页
    def _is_dex_detail(f: FramePacket, m: VisionMatcher) -> bool:
        sc_dex = m.match_anchor(f, ANCHOR_DEX_HEADER).score
        if sc_dex > 0.77:
            tab_diff = float(f.canvas_1080[36:63, 735:930].mean()) - float(f.canvas_1080[36:63, 990:1185].mean())
            if tab_diff > 52.0:
                return True
        sc_eco = m.match_anchor(f, ANCHOR_DEX_ECOLOGY).score
        if sc_dex > 0.50 and sc_eco > 0.81:
            return True
        return sc_dex > 0.77 and m.match_anchor(f, ANCHOR_DEX_DETAIL_TABS).matched

    p_dex_detail = nav.register_page(Page("DEX_DETAIL", _is_dex_detail))
    p_dex_grid = nav.register_page(
        Page("DEX_GRID", lambda f, m: m.match_anchor(f, ANCHOR_DEX_HEADER).matched and not _is_dex_detail(f, m))
    )

    # 3. 编队体系（快捷编队 / 预设抽屉 / 编队总览）
    p_team_quick = nav.register_page(Page("TEAM_QUICK", lambda f, m: m.match_anchor(f, ANCHOR_TEAM_QUICK_HEADER).matched))
    p_team_preset = nav.register_page(
        Page(
            "TEAM_PRESET_LIST",
            lambda f, m: m.match_anchor(f, ANCHOR_PRESET_DRAWER).matched and m.match_anchor(f, ANCHOR_TEAM_LIST_ICON).matched,
        )
    )
    p_team_overview = nav.register_page(Page("TEAM_OVERVIEW", lambda f, m: m.match_anchor(f, ANCHOR_TEAM_HEADER).matched))

    # 4. 副本战斗与准备态（排除日渡尘影选关界面左上角图标的相似圆环）
    def _has_dungeon_hud(f: FramePacket, m: VisionMatcher) -> bool:
        return m.match_anchor(f, ANCHOR_DUNGEON_EXIT_HUD).matched and not m.match_anchor(f, ANCHOR_RIDU_HEADER).matched

    p_dg_combat = nav.register_page(
        Page(
            "DUNGEON_COMBAT",
            lambda f, m: _has_dungeon_hud(f, m) and is_dungeon_combat_active_fast(f, m),
        )
    )
    p_dg_pre = nav.register_page(
        Page(
            "DUNGEON_PRE_COMBAT",
            lambda f, m: _has_dungeon_hud(f, m) and not is_dungeon_combat_active_fast(f, m),
        )
    )

    # 5. 委托与日渡尘影选关体系（全部使用 1080p 原生特征，严格区分主页/选卡/准备页，杜绝过场动画误触发）
    p_stage_preset = nav.register_page(
        Page(
            "STAGE_PRESET_LIST",
            lambda f, m: m.match_anchor(f, ANCHOR_PRESET_DRAWER).matched and not m.match_anchor(f, ANCHOR_TEAM_LIST_ICON).matched,
        )
    )
    p_stage_prep = nav.register_page(Page("STAGE_PREP", lambda f, m: m.match_anchor(f, ANCHOR_STAGE_PREP_START).matched))
    p_ridu_hub = nav.register_page(
        Page(
            "RIDU_HUB",
            lambda f, m: m.match_anchor(f, ANCHOR_RIDU_HEADER).matched and m.match_anchor(f, ANCHOR_RIDU_HUB_BOTTOM).matched,
        )
    )
    p_stage_cards = nav.register_page(
        Page(
            "STAGE_CARDS",
            lambda f, m: m.match_anchor(f, ANCHOR_RIDU_HEADER).matched and m.match_anchor(f, ANCHOR_STAGE_CARDS_REWARD).matched,
        )
    )
    p_commission = nav.register_page(Page("COMMISSION_PAGE", lambda f, m: m.match_anchor(f, ANCHOR_COMMISSION_HEADER).matched))

    # 6. Esc 主菜单与大世界（先做极小区域顶栏特征短路，避免常规帧扫描大面积主菜单区域）
    p_esc = nav.register_page(
        Page(
            "ESC_MENU",
            lambda f, m: (
                m.match_anchor(f, ANCHOR_ESC_TOP).matched
                or m.match_anchor(f, ANCHOR_ESC_TEAM).matched
                or m.match_anchor(f, ANCHOR_ESC_COMMISSION).matched
                or m.match_anchor(f, ANCHOR_ESC_DEX).matched
            ),
        )
    )
    p_overworld = nav.register_page(
        Page(
            "OVERWORLD",
            lambda f, m: m.match_anchor(f, ANCHOR_OVERWORLD_L_BADGE).matched or is_overworld_hud_fallback(f, m),
        )
    )

    # ==================== 注册全局异步弹窗拦截器 ====================

    nav.register_popup(
        PopupHandler(
            "buff_banner",
            lambda f, m: m.match_anchor(f, ANCHOR_BUFF_CLOSE_TIP).matched,
            lambda ctx, f: ctx.click(Box.around_1080p(960, 720, 180, 70, name="dismiss_buff_banner"), frame=f),
            interval=0.9,
            enabled_by_default=True,
        )
    )
    nav.register_popup(
        PopupHandler(
            "level_up_modal",
            is_level_up_modal_fast,
            lambda ctx, f: ctx.click(Box.around_1080p(960, 965, 90, 20, name="dismiss_level_up"), frame=f),
            interval=1.0,
            enabled_by_default=True,
        )
    )
    # 明确授权场景（开战「当前编队未满，是否开始挑战？」或退出挑战「是否放弃当前挑战」）点击确认
    nav.register_popup(
        PopupHandler(
            "dialog_confirm_start",
            lambda f, m: m.match_anchor(f, ANCHOR_DIALOG_TIP).matched,
            lambda ctx, f: ctx.click(BTN_DIALOG_CONFIRM, frame=f, jitter=False),
            interval=1.0,
            enabled_by_default=False,
        )
    )

    # 默认安全兜底弹窗处理：仅当文案为退出/放弃提示时点确认，遇到未知提示（如清空编队）一律点「取消」！
    def _handle_unexpected_dialog(ctx, f: FramePacket) -> None:
        _, body, _ = ctx.matcher.ocr_line(f, Box.from_1080p(640, 500, 1280, 570))
        if any(k in body for k in ("放弃", "退出", "未保存")):
            ctx.click(BTN_DIALOG_CONFIRM, frame=f, jitter=False)
        else:
            ctx.click(BTN_DIALOG_CANCEL, frame=f, jitter=False)

    nav.register_popup(
        PopupHandler(
            "dialog_cancel_leave",
            lambda f, m: m.match_anchor(f, ANCHOR_DIALOG_TIP).matched,
            _handle_unexpected_dialog,
            interval=1.1,
            enabled_by_default=True,
        )
    )

    # ==================== 注册页面有向跳转边 (供 BFS goto 自动规划路径) ====================

    p_overworld.link_key(p_esc, hk_esc, interval=1.4)
    p_overworld.link_key(p_team_overview, hk_team, interval=1.4)

    def _click_esc_menu_entry(
        ctx,
        frame: FramePacket,
        *,
        anchor: TemplateAnchor,
        ocr_keywords: tuple[str, ...],
        label: str,
    ) -> None:
        hit = ctx.matcher.match_anchor(frame, anchor)
        if hit.matched:
            ctx.click(hit.box, name=label, frame=frame, interval=0.0)
            return
        if hasattr(ctx.matcher, "ocr_box"):
            for det in ctx.matcher.ocr_box(frame, anchor.search_box):
                norm = det.normalized_text.replace(" ", "")
                if det.score >= 0.55 and any(kw in norm for kw in ocr_keywords):
                    ctx.click(det.box, name=f"{label}_ocr", frame=frame, interval=0.0)
                    return
        ctx.click(anchor.target_box(hit), name=label, frame=frame, interval=0.0)

    p_esc.link_key(p_overworld, hk_esc, interval=1.3)
    p_esc.link(
        p_commission,
        lambda ctx, f: _click_esc_menu_entry(
            ctx,
            f,
            anchor=ANCHOR_ESC_COMMISSION,
            ocr_keywords=("委托",),
            label="nav:ESC_MENU->COMMISSION_PAGE",
        ),
        interval=2.0,
        description="nav:ESC_MENU->COMMISSION_PAGE",
    )
    p_esc.link(
        p_dex_grid,
        lambda ctx, f: _click_esc_menu_entry(
            ctx,
            f,
            anchor=ANCHOR_ESC_DEX,
            ocr_keywords=("星临图志", "图志"),
            label="nav:ESC_MENU->DEX_GRID",
        ),
        interval=1.8,
        description="nav:ESC_MENU->DEX_GRID",
    )
    p_esc.link_click(p_team_overview, ANCHOR_ESC_TEAM, interval=1.5)

    p_dex_detail.link_key(p_dex_grid, hk_esc, interval=1.2)
    p_dex_grid.link_key(p_esc, hk_esc, interval=1.2)

    p_team_overview.link_key(p_overworld, hk_esc, interval=1.4)
    p_team_overview.link_click(p_team_quick, ANCHOR_TEAM_QUICK_BTN, interval=1.3)
    p_team_overview.link_click(p_team_preset, ANCHOR_TEAM_LIST_ICON, interval=1.3, jitter=False)

    p_team_preset.link_click(p_team_overview, BTN_TOP_RIGHT_CLOSE, interval=1.1, jitter=False)
    # 从快捷编队无损退出（点右上角 X，绝不篡改未确认的队伍！）
    p_team_quick.link_click(p_team_overview, BTN_TOP_RIGHT_CLOSE, interval=1.2, jitter=False)

    p_commission.link_key(p_overworld, hk_esc, interval=1.8)
    p_ridu_hub.link_click(p_commission, BTN_TOP_RIGHT_CLOSE, interval=1.5, jitter=False)
    p_stage_cards.link_click(p_ridu_hub, BTN_TOP_RIGHT_CLOSE, interval=1.3, jitter=False)
    p_stage_prep.link_click(p_stage_cards, BTN_TOP_RIGHT_CLOSE, interval=1.1, jitter=False)
    p_stage_prep.link_click(p_stage_preset, BTN_STAGE_PREP_PRESET, interval=1.2)
    p_stage_preset.link_click(p_stage_prep, BTN_TOP_RIGHT_CLOSE, interval=1.1, jitter=False)

    p_dg_combat.link_key(p_pause, hk_esc, interval=1.2)
    p_dg_pre.link_key(p_pause, hk_esc, interval=1.2)
    p_pause.link_click(p_stage_cards, BTN_PAUSE_EXIT, interval=2.2, jitter=False)
    p_results.link_click(p_stage_cards, ANCHOR_DUNGEON_RESULTS_RETURN, interval=2.2, jitter=False)
    p_defeat.link_click(p_stage_cards, Box.around_1080p(755, 800, 50, 16, name="btn_defeat_exit"), interval=2.2, jitter=False)

    nav.unknown_fallback = lambda ctx, _f: ctx.press_key(hk_esc, name="fallback_esc", interval=1.8)
    return nav


def return_to_world_or_homeland(ctx, *, timeout_sec: float = 75.0) -> FramePacket:
    """
    安全退出所有功能菜单回到玩家自由漫游画面（同时兼容普通大世界 `OVERWORLD` 与家园场景 / 自定义编队键场景）。

    在家园场景中，主界面右侧无 3 角色战斗编队栏（`ANCHOR_OVERWORLD_L_BADGE` 不显示），
    传统 `goto("OVERWORLD")` 会在关闭 `ESC_MENU` 后误以为处于未知弹窗并再次按 `Esc` 导致反复开关主菜单。
    本函数沿页面图退至一级根菜单（`ESC_MENU` / `TEAM_OVERVIEW` / `COMMISSION_PAGE`），执行一次关闭后
    只要离开菜单且不再处于加载或已知二级菜单，即视为已安全返回大世界或家园。
    """
    from engine.timer import GameStuckError, Timer

    hk_esc = str(ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))
    timer = Timer(timeout_sec, count=10).start()
    unknown_stable = 0

    while True:
        ctx.check_stop()
        frame = ctx.grab()

        if ctx.navigator.handle_popups(ctx, frame):
            unknown_stable = 0
            ctx.sleep(0.18)
            continue

        if is_loading_transition_1080(frame):
            unknown_stable = 0
            ctx.sleep(0.20)
            continue

        cur_name = ctx.navigator.detect_page_name(frame, ctx.matcher)
        if cur_name == "OVERWORLD":
            return frame

        if cur_name in ("ESC_MENU", "TEAM_OVERVIEW", "COMMISSION_PAGE"):
            unknown_stable = 0
            if cur_name == "ESC_MENU":
                ctx.click(BTN_TOP_RIGHT_CLOSE, name="close_esc_menu_x", frame=frame, jitter=False, post_delay=0.75)
            else:
                ctx.press_key(hk_esc, name=f"close_{cur_name.lower()}_esc", post_delay=0.75)

            # 等待关闭动画结束；若已进入 OVERWORLD 或无菜单的家园主界面 (UNKNOWN)，即刻完成返回！
            settle = Timer(3.5, count=4).start()
            while not settle.reached():
                chk = ctx.grab()
                if is_loading_transition_1080(chk):
                    ctx.sleep(0.20)
                    continue
                after_name = ctx.navigator.detect_page_name(chk, ctx.matcher)
                if after_name in ("OVERWORLD", "UNKNOWN"):
                    return chk
                if after_name != cur_name:
                    break
                ctx.sleep(0.16)
            continue

        if cur_name != "UNKNOWN":
            unknown_stable = 0
            path = ctx.navigator.shortest_path(cur_name, "OVERWORLD")
            if path:
                _, edge = path[0]
                edge_key = f"edge:{cur_name}->{edge.target}"
                if ctx.breaker.can_act(edge_key, edge.interval):
                    ctx.breaker.record("nav", edge_key, interval=edge.interval, detail=edge.description)
                    edge.action(ctx, frame)
            else:
                ctx.press_key(hk_esc, name="return_world_step_esc", interval=1.4, post_delay=0.55)
        else:
            # 若刚从设置页退出但仍在「设置」标题画面，按一次 Esc 退回主菜单；否则连续 3 帧稳定无菜单即已在家园主场景
            _, top_txt, sc = ctx.matcher.ocr_line(frame, Box.from_1080p(40, 24, 165, 72))
            if sc >= 0.65 and "设置" in top_txt:
                unknown_stable = 0
                ctx.press_key(hk_esc, name="leave_settings_to_esc", post_delay=0.70)
                continue
            unknown_stable += 1
            if unknown_stable >= 3:
                return frame

        if timer.reached():
            raise GameStuckError(f"退出菜单返回主场景超时（最后识别界面={cur_name}）。")
        ctx.sleep(0.15)
