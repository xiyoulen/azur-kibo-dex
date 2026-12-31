"""
星临图志助手原生 Windows 桌面界面（基于 PySide6 / Qt6）。

优势：
1. 100% 纯原生 Windows 桌面窗口 —— 无需浏览器套壳、无本地端口监听依赖、无 `.NET` 运行时依赖；
2. 遵循屏幕自适应标准 16:9 策略：2K/4K/带鱼屏自动切 `1920×1080 窗口`，`1080p` 屏自动切 `1920×1080 全屏`（防标题栏挤压变形）；
3. 图鉴页面完整展示全部奇波透明头像，支持在线热更新奇波词表，单击可直接打开奇波进度管理与高清野外栖息地刷新点地图。
"""
from __future__ import annotations

import sys
import threading
import time
import webbrowser
import zipfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

_SRC_ROOT = Path(__file__).resolve().parent.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from app.paths import RESOURCE_DIR, USER_DIR
from app.runtime import AssistantRuntime, DEFAULT_CONFIG

ROOT_DIR = RESOURCE_DIR
from app.updater import (
    APP_VERSION,
    RELEASES_PAGE_URL,
    UpdateInfo,
    can_auto_update,
    check_for_update,
    download_and_stage_update,
    get_install_dir,
    launch_windows_updater,
)
from engine.capture import DEFAULT_WINDOW_TITLES, WindowCapture, is_process_admin
from engine.input import HOTKEY_SYNONYMS, VK_MAP, normalize_hotkey_name
from engine.matcher import read_image_unicode, write_image_unicode
from game.catalog import KiboMeta, draw_habitat_map, load_basemap, load_habitats
from game.pages import SULIU_STAGE_ENEMY_LEVELS, SULIU_STAGE_ROMANS, is_kibo_skill_q_ready
from game.store import ProgressStore
from tasks.ensure_1080p import check_window_matches_plan
from tasks.launch_game import detect_game_exe_path, resolve_game_exe_path

PAGE_DISPLAY_NAMES: dict[str, str] = {
    "OVERWORLD": "大世界",
    "ESC_MENU": "主菜单 (Esc)",
    "DEX_GRID": "星临图志 (列表)",
    "DEX_DETAIL": "星临图志 (详情)",
    "TEAM_OVERVIEW": "编队总览",
    "TEAM_QUICK": "快捷编队",
    "TEAM_PRESET_LIST": "预设编队列表",
    "COMMISSION_PAGE": "委托页",
    "RIDU_HUB": "日渡尘影主页",
    "STAGE_CARDS": "塑流圜影选关页",
    "STAGE_PREP": "关卡准备页",
    "STAGE_PRESET_LIST": "关卡预设队伍列表",
    "DUNGEON_PRE_COMBAT": "副本内 (战前)",
    "DUNGEON_COMBAT": "副本内 (战斗中)",
    "DUNGEON_PAUSE": "副本暂停菜单",
    "DUNGEON_RESULTS": "副本结算页",
    "DUNGEON_DEFEAT": "挑战失败页",
    "LOADING": "过场加载中",
    "UNKNOWN": "未识别界面",
}

HOTKEY_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("open_team", "编队界面", "l"),
    ("kibo_skill", "奇波技能", "q"),
    ("move_forward", "前进移动", "w"),
    ("sprint", "冲刺", "shift"),
    ("dismount", "召唤坐骑", "t"),
    ("char_1", "角色 1", "1"),
    ("char_2", "角色 2", "2"),
    ("char_3", "角色 3", "3"),
)

HOTKEY_ALIASES: dict[str, str] = dict(HOTKEY_SYNONYMS)


def format_hotkey_display(key: str) -> str:
    k = normalize_hotkey_name(key)
    if len(k) == 1 or (k.startswith("f") and k[1:].isdigit()):
        return k.upper()
    if k == "lshift":
        return "LShift"
    if k == "esc":
        return "Esc"
    if k in ("mouse2", "mouse3", "mouse4", "mouse5"):
        return f"Mouse{k[-1]}"
    return k.capitalize()


class HotkeyLineEdit(QLineEdit):
    """支持直接按鼠标侧键（Mouse4 / Mouse5）或中键（Mouse3）快捷录入的按键输入框。"""

    def mousePressEvent(self, event) -> None:
        btn = event.button()
        mapped: Optional[str] = None
        if btn == Qt.MouseButton.BackButton:
            mapped = "Mouse4"
        elif btn == Qt.MouseButton.ForwardButton:
            mapped = "Mouse5"
        elif btn == Qt.MouseButton.MiddleButton:
            mapped = "Mouse3"
        if mapped is not None:
            self.setFocus()
            self.setText(mapped)
            self.editingFinished.emit()
            event.accept()
            return
        super().mousePressEvent(event)


def _ensure_ui_icons() -> dict[str, str]:
    icon_dir = USER_DIR / "cache" / "ui_icons"
    icon_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "up_light": icon_dir / "arrow_up_light.png",
        "down_light": icon_dir / "arrow_down_light.png",
        "up_dark": icon_dir / "arrow_up_dark.png",
        "down_dark": icon_dir / "arrow_down_dark.png",
        "check_white": icon_dir / "check_white.png",
    }

    def _draw_chevron(is_up: bool, bgr: tuple[int, int, int], target: Path) -> None:
        if target.is_file():
            return
        canvas = np.zeros((48, 48, 4), dtype=np.uint8)
        pts = np.array([[10, 31], [24, 17], [38, 31]] if is_up else [[10, 17], [24, 31], [38, 17]], dtype=np.int32)
        mask = np.zeros((48, 48), dtype=np.uint8)
        cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=6, lineType=cv2.LINE_AA)
        canvas[:, :, 0], canvas[:, :, 1], canvas[:, :, 2], canvas[:, :, 3] = bgr[0], bgr[1], bgr[2], mask
        write_image_unicode(target, cv2.resize(canvas, (12, 12), interpolation=cv2.INTER_AREA))

    _draw_chevron(True, (59, 41, 30), paths["up_light"])       # #1e293b 深灰蓝
    _draw_chevron(False, (59, 41, 30), paths["down_light"])
    _draw_chevron(True, (248, 236, 226), paths["up_dark"])     # #e2ecf8 亮冰白
    _draw_chevron(False, (248, 236, 226), paths["down_dark"])

    if not paths["check_white"].is_file():
        chk = np.zeros((48, 48, 4), dtype=np.uint8)
        pts = np.array([[10, 25], [20, 35], [38, 14]], dtype=np.int32)
        mask = np.zeros((48, 48), dtype=np.uint8)
        cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=6, lineType=cv2.LINE_AA)
        chk[:, :, 0], chk[:, :, 1], chk[:, :, 2], chk[:, :, 3] = 255, 255, 255, mask
        write_image_unicode(paths["check_white"], cv2.resize(chk, (12, 12), interpolation=cv2.INTER_AREA))

    return {k: p.as_posix() for k, p in paths.items()}


_UI_ICONS = _ensure_ui_icons()

FLUENT_LIGHT_QSS = """
QMainWindow, QDialog, QMessageBox {
    background-color: #f4f7fb;
    color: #1e293b;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget {
    color: #1e293b;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
}
QMessageBox QLabel {
    color: #1e293b;
}
QToolTip {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    padding: 4px 8px;
}
QFrame#SideNav {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}
QFrame#Card {
    background-color: #ffffff;
    border: 1px solid #dfe6f0;
    border-radius: 10px;
}
QScrollArea#DetailScroll {
    background-color: #ffffff;
    border: 1px solid #dfe6f0;
    border-radius: 10px;
}
QWidget#DetailScrollBody {
    background-color: #ffffff;
}
QScrollArea#SettingsScroll, QWidget#SettingsScrollBody {
    background-color: #f4f7fb;
    border: none;
}
QFrame#SlotBox {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
}
QFrame#SlotBox[occupied="true"] {
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 8px;
}
QLabel#SlotAvatar {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    color: #64748b;
    font-weight: bold;
}
QLabel#AvatarBox {
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
}
QLabel#CardTitle {
    color: #1d6fe8;
    font-size: 13px;
    font-weight: bold;
}
QLabel#PhaseTitle {
    color: #0f172a;
    font-size: 17px;
    font-weight: bold;
}
QLabel#Muted {
    color: #64748b;
    font-size: 12px;
}
QLabel#WarnHint {
    color: #c2410c;
    font-size: 12px;
}
QLabel#PillOk {
    background-color: #ecfdf5;
    color: #059669;
    border: 1px solid #a7f3d0;
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: bold;
}
QLabel#PillWarn {
    background-color: #fffbeb;
    color: #d97706;
    border: 1px solid #fde68a;
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: bold;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 7px 14px;
    color: #1e293b;
    font-weight: 600;
}
QPushButton:hover:!disabled {
    border-color: #3b82f6;
    background-color: #eff6ff;
    color: #1d4ed8;
}
QPushButton:disabled {
    color: #94a3b8;
    background-color: #f1f5f9;
    border-color: #e2e8f0;
}
QPushButton#FilterBtn[active="true"] {
    background-color: #2563eb;
    border: 1px solid #1d4ed8;
    color: #ffffff;
}
QPushButton#NavBtn {
    text-align: left;
    padding: 10px 16px;
    border-radius: 8px;
    border: none;
    background-color: transparent;
    font-size: 13.5px;
    color: #475569;
}
QPushButton#NavBtn:hover {
    background-color: #f1f5f9;
    color: #0f172a;
}
QPushButton#NavBtn[active="true"] {
    background-color: #e8f1fe;
    color: #1d6fe8;
    font-weight: bold;
}
QPushButton#PrimaryBtn {
    background-color: #2563eb;
    border: 1px solid #1d4ed8;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover:!disabled {
    background-color: #1d4ed8;
    color: #ffffff;
}
QPushButton#DangerBtn {
    background-color: #fef2f2;
    border: 1px solid #fecaca;
    color: #dc2626;
}
QPushButton#DangerBtn:hover:!disabled {
    background-color: #fee2e2;
    border-color: #f87171;
    color: #b91c1c;
}
QPushButton#PrimaryBtn:disabled, QPushButton#DangerBtn:disabled {
    color: #94a3b8;
    background-color: #f1f5f9;
    border-color: #e2e8f0;
}
QLineEdit {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
    color: #1e293b;
}
QComboBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 30px 5px 10px;
    min-height: 20px;
    color: #1e293b;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 26px;
    border-left: 1px solid #e2e8f0;
    background-color: #f8fafc;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}
QComboBox::drop-down:hover {
    background-color: #eff6ff;
}
QComboBox::down-arrow {
    image: url("__DOWN_LIGHT__");
    width: 11px;
    height: 11px;
}
QSpinBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px 28px 4px 10px;
    min-width: 96px;
    min-height: 22px;
    color: #1e293b;
}
QSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid #cbd5e1;
    border-bottom: 1px solid #e2e8f0;
    border-top-right-radius: 6px;
    background-color: #f1f5f9;
}
QSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 24px;
    border-left: 1px solid #cbd5e1;
    border-bottom-right-radius: 6px;
    background-color: #f1f5f9;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #dbeafe;
}
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed {
    background-color: #bfdbfe;
}
QSpinBox::up-arrow {
    image: url("__UP_LIGHT__");
    width: 10px;
    height: 10px;
}
QSpinBox::down-arrow {
    image: url("__DOWN_LIGHT__");
    width: 10px;
    height: 10px;
}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover,
QComboBox:focus, QSpinBox:focus, QLineEdit:focus {
    border-color: #3b82f6;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    selection-background-color: #e8f1fe;
    selection-color: #1d4ed8;
    color: #1e293b;
}
QCheckBox {
    color: #1e293b;
    spacing: 8px;
    font-weight: 500;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    background-color: #ffffff;
    border: 1px solid #94a3b8;
}
QCheckBox::indicator:hover {
    border-color: #2563eb;
}
QCheckBox::indicator:checked {
    background-color: #2563eb;
    border: 1px solid #1d4ed8;
    image: url("__CHECK_WHITE__");
}
QProgressBar {
    background-color: #e2e8f0;
    border: none;
    border-radius: 5px;
    height: 10px;
    text-align: center;
    color: #334155;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 5px;
}
QPlainTextEdit {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    color: #334155;
    font-family: Consolas, "Microsoft YaHei Mono", monospace;
    font-size: 12px;
}
QTableWidget {
    background-color: #ffffff;
    border: 1px solid #dfe6f0;
    border-radius: 8px;
    gridline-color: #eef2f7;
    selection-background-color: #e8f1fe;
    selection-color: #0f172a;
}
QTableWidget::item {
    padding: 4px 8px;
}
QHeaderView::section, QTableCornerButton::section {
    background-color: #f8fafc;
    color: #475569;
    padding: 7px 8px;
    border: none;
    border-bottom: 1px solid #e2e8f0;
    font-weight: bold;
}
QScrollBar:vertical {
    background: #f1f5f9;
    width: 10px;
    margin: 2px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #cbd5e1;
    min-height: 28px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #94a3b8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: #f1f5f9;
    height: 10px;
    margin: 2px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background: #cbd5e1;
    min-width: 28px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #94a3b8;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
""".replace("__UP_LIGHT__", _UI_ICONS["up_light"]).replace("__DOWN_LIGHT__", _UI_ICONS["down_light"]).replace("__CHECK_WHITE__", _UI_ICONS["check_white"])

FLUENT_DARK_QSS = """
QMainWindow, QDialog, QMessageBox {
    background-color: #0d1424;
    color: #ecf3ff;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget {
    color: #ecf3ff;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
}
QMessageBox QLabel {
    color: #ecf3ff;
}
QToolTip {
    background-color: #162440;
    color: #f1f5f9;
    border: 1px solid #38588f;
    padding: 4px 8px;
}
QFrame#SideNav {
    background-color: #090f1c;
    border-right: 1px solid #1e2e4d;
}
QFrame#Card {
    background-color: #131e35;
    border: 1px solid #243961;
    border-radius: 10px;
}
QScrollArea#DetailScroll {
    background-color: #131e35;
    border: 1px solid #243961;
    border-radius: 10px;
}
QWidget#DetailScrollBody {
    background-color: #131e35;
}
QScrollArea#SettingsScroll, QWidget#SettingsScrollBody {
    background-color: #0d1424;
    border: none;
}
QFrame#SlotBox {
    background-color: #0d1628;
    border: 1px solid #22365c;
    border-radius: 8px;
}
QFrame#SlotBox[occupied="true"] {
    background-color: #162847;
    border: 1px solid #38619e;
    border-radius: 8px;
}
QLabel#SlotAvatar {
    background-color: #13203a;
    border: 1px solid #2d4775;
    border-radius: 8px;
    color: #9bb1d6;
    font-weight: bold;
}
QLabel#AvatarBox {
    background-color: #16243f;
    border: 1px solid #2e4978;
    border-radius: 12px;
}
QLabel#CardTitle {
    color: #4ad6ee;
    font-size: 13px;
    font-weight: bold;
}
QLabel#PhaseTitle {
    color: #ffffff;
    font-size: 17px;
    font-weight: bold;
}
QLabel#Muted {
    color: #9bb1d6;
    font-size: 12px;
}
QLabel#WarnHint {
    color: #fbbf24;
    font-size: 12px;
}
QLabel#PillOk {
    background-color: rgba(56, 217, 150, 0.16);
    color: #38d996;
    border: 1px solid rgba(56, 217, 150, 0.45);
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: bold;
}
QLabel#PillWarn {
    background-color: rgba(251, 191, 36, 0.16);
    color: #fbbf24;
    border: 1px solid rgba(251, 191, 36, 0.45);
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: bold;
}
QPushButton {
    background-color: #1a2947;
    border: 1px solid #314b7d;
    border-radius: 8px;
    padding: 7px 14px;
    color: #eef4ff;
    font-weight: 600;
}
QPushButton:hover:!disabled {
    border-color: #4ad6ee;
    background-color: #233861;
    color: #ffffff;
}
QPushButton:disabled {
    color: #5e7396;
    background-color: #121c30;
    border-color: #1c2b47;
}
QPushButton#FilterBtn[active="true"] {
    background-color: #2563eb;
    border: 1px solid #4ad6ee;
    color: #ffffff;
}
QPushButton#NavBtn {
    text-align: left;
    padding: 10px 16px;
    border-radius: 8px;
    border: none;
    background-color: transparent;
    font-size: 13.5px;
    color: #a6bce0;
}
QPushButton#NavBtn:hover {
    background-color: #15223b;
    color: #ffffff;
}
QPushButton#NavBtn[active="true"] {
    background-color: rgba(74, 214, 238, 0.18);
    color: #4ad6ee;
    font-weight: bold;
}
QPushButton#PrimaryBtn {
    background-color: #2684eb;
    border: 1px solid #47a0ff;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover:!disabled {
    background-color: #3593fa;
    color: #ffffff;
}
QPushButton#DangerBtn {
    background-color: rgba(255, 107, 129, 0.18);
    border: 1px solid rgba(255, 107, 129, 0.55);
    color: #ff94a3;
}
QPushButton#DangerBtn:hover:!disabled {
    background-color: rgba(255, 107, 129, 0.30);
    color: #ffb3be;
}
QPushButton#PrimaryBtn:disabled, QPushButton#DangerBtn:disabled {
    color: #5e7396;
    background-color: #121c30;
    border-color: #1c2b47;
}
QLineEdit {
    background-color: #0b1324;
    border: 1px solid #304b7a;
    border-radius: 6px;
    padding: 5px 8px;
    color: #eef4ff;
}
QComboBox {
    background-color: #0b1324;
    border: 1px solid #304b7a;
    border-radius: 6px;
    padding: 5px 30px 5px 10px;
    min-height: 20px;
    color: #eef4ff;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 26px;
    border-left: 1px solid #2a426e;
    background-color: #172644;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}
QComboBox::drop-down:hover {
    background-color: #233a66;
}
QComboBox::down-arrow {
    image: url("__DOWN_DARK__");
    width: 11px;
    height: 11px;
}
QSpinBox {
    background-color: #0b1324;
    border: 1px solid #304b7a;
    border-radius: 6px;
    padding: 4px 28px 4px 10px;
    min-width: 96px;
    min-height: 22px;
    color: #eef4ff;
}
QSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid #304b7a;
    border-bottom: 1px solid #24395e;
    border-top-right-radius: 6px;
    background-color: #172644;
}
QSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 24px;
    border-left: 1px solid #304b7a;
    border-bottom-right-radius: 6px;
    background-color: #172644;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #253d6b;
}
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed {
    background-color: #31508a;
}
QSpinBox::up-arrow {
    image: url("__UP_DARK__");
    width: 10px;
    height: 10px;
}
QSpinBox::down-arrow {
    image: url("__DOWN_DARK__");
    width: 10px;
    height: 10px;
}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover,
QComboBox:focus, QSpinBox:focus, QLineEdit:focus {
    border-color: #4ad6ee;
}
QComboBox QAbstractItemView {
    background-color: #131f38;
    border: 1px solid #36548a;
    selection-background-color: #213a66;
    selection-color: #4ad6ee;
    color: #eef4ff;
}
QCheckBox {
    color: #ecf3ff;
    spacing: 8px;
    font-weight: 500;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    background-color: #0b1324;
    border: 1px solid #4d6ca1;
}
QCheckBox::indicator:hover {
    border-color: #4ad6ee;
}
QCheckBox::indicator:checked {
    background-color: #2563eb;
    border: 1px solid #4ad6ee;
    image: url("__CHECK_WHITE__");
}
QProgressBar {
    background-color: #0a101d;
    border: 1px solid #243961;
    border-radius: 5px;
    height: 10px;
    text-align: center;
    color: #dce8ff;
}
QProgressBar::chunk {
    background-color: #37c7e8;
    border-radius: 4px;
}
QPlainTextEdit {
    background-color: #080d18;
    border: 1px solid #203254;
    border-radius: 8px;
    color: #c6d7f2;
    font-family: Consolas, "Microsoft YaHei Mono", monospace;
    font-size: 12px;
}
QTableWidget {
    background-color: #0f182b;
    border: 1px solid #243961;
    border-radius: 8px;
    gridline-color: #1c2c4a;
    selection-background-color: rgba(74, 214, 238, 0.24);
    selection-color: #ffffff;
}
QTableWidget::item {
    padding: 4px 8px;
}
QHeaderView::section, QTableCornerButton::section {
    background-color: #162440;
    color: #b4c8ea;
    padding: 7px 8px;
    border: none;
    border-bottom: 1px solid #28406b;
    font-weight: bold;
}
QScrollBar:vertical {
    background: #0b1220;
    width: 10px;
    margin: 2px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #2b4370;
    min-height: 28px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #4ad6ee;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: #0b1220;
    height: 10px;
    margin: 2px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background: #2b4370;
    min-width: 28px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #4ad6ee;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
""".replace("__UP_DARK__", _UI_ICONS["up_dark"]).replace("__DOWN_DARK__", _UI_ICONS["down_dark"]).replace("__CHECK_WHITE__", _UI_ICONS["check_white"])


def get_theme_qss(theme: str) -> str:
    return FLUENT_DARK_QSS if str(theme).lower() == "dark" else FLUENT_LIGHT_QSS


def bgr_to_qpixmap(img: np.ndarray, max_width: int = 860) -> QPixmap:
    if img.ndim == 3 and img.shape[2] == 4:
        h, w = img.shape[:2]
        if w > max_width:
            nh = max(1, int(round(h * max_width / w)))
            img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        rgba = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        return QPixmap.fromImage(qimg)

    h, w = img.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * max_width / w)))
        img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def load_kibo_avatar_rgba(
    meta: KiboMeta,
    user_dir: Path,
    size: int = 40,
    resource_dir: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """线程安全地解码并缩放奇波透明头像为连续 RGBA 数组（优先解包像素小人 -> 图鉴自截缓存 -> 在线/内置官方缩略图）。"""
    res_root = resource_dir or ROOT_DIR
    sheet_path = res_root / "assets" / "pixel_sprites" / f"{meta.id}.png"
    raw: Optional[np.ndarray] = None
    if sheet_path.is_file():
        sheet = read_image_unicode(sheet_path, cv2.IMREAD_UNCHANGED)
        if sheet is not None and sheet.shape[0] > 0:
            side = min(sheet.shape[0], sheet.shape[1])
            raw = sheet[:, :side]
    if raw is None:
        for fallback_path in (
            user_dir / "auto_dex" / f"NO_{meta.no}.png",
            user_dir / "wiki_thumbs" / f"{meta.id}.png",
            res_root / "assets" / "wiki_thumbs" / f"{meta.id}.png",
        ):
            if fallback_path.is_file():
                raw = read_image_unicode(fallback_path, cv2.IMREAD_UNCHANGED)
                if raw is not None and raw.size > 0:
                    break
    if raw is None or raw.size == 0:
        return None

    h, w = raw.shape[:2]
    scale = min(size / max(1, w), size / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(raw, (nw, nh), interpolation=interp)
    if resized.ndim == 3 and resized.shape[2] == 4:
        return np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGRA2RGBA))
    if resized.ndim == 3:
        return np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGBA))
    return None


def rgba_to_qpixmap(rgba: np.ndarray) -> QPixmap:
    h, w = rgba.shape[:2]
    qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimg)


def load_kibo_avatar_pixmap(
    meta: KiboMeta,
    user_dir: Path,
    size: int = 40,
    resource_dir: Optional[Path] = None,
) -> Optional[QPixmap]:
    """加载奇波透明头像 QPixmap。"""
    rgba = load_kibo_avatar_rgba(meta, user_dir, size=size, resource_dir=resource_dir)
    return rgba_to_qpixmap(rgba) if rgba is not None else None


def resolve_pet_habitats(
    hab_data: dict,
    meta: KiboMeta,
    resource_dir: Optional[Path] = None,
) -> list[tuple[str, str, Path, list]]:
    """解析单只奇波对应的全部有效野外栖息地区域：返回 `[(region_id, region_name, map_path, points), ...]`。"""
    pets_map = hab_data.get("pets") or {}
    pet_regions = pets_map.get(str(meta.id)) or pets_map.get(meta.no) or {}
    if not isinstance(pet_regions, dict) or not pet_regions:
        return []

    maps_dir = (resource_dir or ROOT_DIR) / "assets" / "habitat_maps"
    regions_info = hab_data.get("regions") or {}
    results: list[tuple[str, str, Path, list]] = []
    for reg_id, pts in pet_regions.items():
        if not isinstance(pts, list) or not pts:
            continue
        reg_meta = regions_info.get(reg_id) or {}
        reg_name = str(reg_meta.get("name") or reg_id)
        candidates = [
            maps_dir / f"{reg_id}.webp",
            maps_dir / f"{reg_id}.png",
        ]
        if reg_meta.get("file"):
            candidates.insert(0, maps_dir / str(reg_meta["file"]))
        map_file = next((p for p in candidates if p.is_file()), None)
        if map_file is not None:
            results.append((str(reg_id), reg_name, map_file, pts))
    return results


QUICK_GUIDE_ITEMS: tuple[tuple[str, str, str], ...] = (
    (
        "①",
        "使用前准备",
        "游戏内需已解锁委托「日渡尘影 · 塑流圜影 I」（高练度奇波可在「运行参数」调高关卡难度防止秒怪）；若改过默认按键，先到「设置与工具 → 游戏快捷键」同步。",
    ),
    (
        "②",
        "全自动开刷",
        "角色停在大世界或家园（未开游戏也会自动拉起），在「运行控制」页直接点击「开始刷技能」即可（首次运行会自动先扫图鉴与小屋，再自动换宠刷满）。",
    ),
    (
        "③",
        "更新奇波记录",
        "后续若新捕捉、进化了奇波或整理过小屋顺序，先点击「扫描图鉴」和「扫描奇波小屋」刷新进度，再点击「开始刷技能」。",
    ),
    (
        "④",
        "半自动指定刷",
        "想手动指定刷某几只奇波时，先在游戏编队里装好奇波，在下方「半自动刷指定小队」选好对应小队后点击「开始刷一轮」。",
    ),
    (
        "⑤",
        "运行与急停",
        "运行期间请勿移动鼠标或按键盘；如需随时停止，直接按键盘 F10（或点击界面上的「停止 (F10)」）。",
    ),
)


class QuickGuideDialog(QDialog):
    """新手快速使用教程弹窗（首次启动弹出一次，关闭或确认后不再自动弹出，支持从侧边栏随时查看）。"""

    def __init__(self, runtime: AssistantRuntime, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.setWindowTitle("使用须知 · 快速上手教程")
        self.setModal(True)
        self.setMinimumWidth(540)

        is_dark = str(runtime.config.get("ui_theme", "light")).lower() == "dark"
        num_col = "#4ad6ee" if is_dark else "#2563eb"
        title_col = "#ffffff" if is_dark else "#0f172a"
        txt_col = "#dbe7ff" if is_dark else "#334155"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(10)

        title = QLabel("快速使用教程")
        title.setObjectName("PhaseTitle")
        lay.addWidget(title)

        for badge_txt, step_title, body_txt in QUICK_GUIDE_ITEMS:
            item_card = QFrame()
            item_card.setObjectName("SlotBox")
            item_card.setProperty("occupied", True)
            row = QHBoxLayout(item_card)
            row.setContentsMargins(12, 9, 12, 9)
            row.setSpacing(10)

            num_lbl = QLabel(f"<span style='color:{num_col}; font-size:15px; font-weight:bold;'>{badge_txt}</span>")
            num_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
            num_lbl.setFixedWidth(22)

            msg_lbl = QLabel(
                f"<span style='color:{title_col}; font-size:13px; font-weight:700;'>{step_title}：</span>"
                f"<span style='color:{txt_col}; font-size:13px;'>{body_txt}</span>"
            )
            msg_lbl.setWordWrap(True)

            row.addWidget(num_lbl)
            row.addWidget(msg_lbl, 1)
            lay.addWidget(item_card)

        foot = QHBoxLayout()
        hint_lbl = QLabel("后续可随时点击左侧栏「使用须知」重新查看")
        hint_lbl.setObjectName("Muted")
        foot.addWidget(hint_lbl)
        foot.addStretch(1)
        self.btn_confirm = QPushButton("我知道了")
        self.btn_confirm.setObjectName("PrimaryBtn")
        self.btn_confirm.setMinimumWidth(98)
        self.btn_confirm.setDefault(True)
        self.btn_confirm.clicked.connect(self.accept)
        foot.addWidget(self.btn_confirm)
        lay.addLayout(foot)

        self.finished.connect(self._mark_dismissed)

    def _mark_dismissed(self, _result: int = 0) -> None:
        if not self.runtime.config.get("guide_dismissed", False):
            self.runtime.update_config({"guide_dismissed": True})


class PreviewDialog(QDialog):
    """游戏窗口抓屏与界面识别诊断对话框。"""

    def __init__(self, runtime: AssistantRuntime, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.setWindowTitle("画面诊断")
        self.resize(920, 620)

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.info_lbl = QLabel("正在抓取游戏画面...")
        self.info_lbl.setObjectName("Muted")
        btn_refresh = QPushButton("刷新抓屏")
        btn_refresh.clicked.connect(self.refresh_capture)
        top.addWidget(self.info_lbl, 1)
        top.addWidget(btn_refresh)
        lay.addLayout(top)

        self.img_lbl = QLabel()
        self.img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_lbl.setMinimumHeight(490)
        lay.addWidget(self.img_lbl, 1)

        self.refresh_capture()

    def refresh_capture(self) -> None:
        try:
            geom = self.runtime.capture.find_window(include_minimized=True)
            if geom is not None and geom.is_minimized:
                self.info_lbl.setText("游戏窗口当前处于最小化状态，请先恢复游戏窗口后再点击「刷新抓屏」。")
                self.img_lbl.setText("游戏窗口已最小化（启动任务时会自动唤醒）")
                return
            pkt = self.runtime.capture.grab()
            page = self.runtime.navigator.detect_page_name(pkt, self.runtime.matcher)
            page_cn = PAGE_DISPLAY_NAMES.get(page, page)
            q_ready, q_ratio = is_kibo_skill_q_ready(pkt)
            if geom is not None:
                ok_plan, mode_desc, plan = check_window_matches_plan(geom.hwnd, geom.width, geom.height)
                mode_hint = f"{mode_desc} {'✔' if ok_plan else f'（启动任务自动调为 {plan.label}）'}"
            else:
                mode_hint = "未检测到游戏窗口"
            self.info_lbl.setText(
                f"当前界面：{page_cn}   |   抓屏耗时：{self.runtime.capture.last_capture_ms:.1f} ms   |   "
                f"分辨率状态：{mode_hint}   |   "
                f"奇波技能：{'可释放' if q_ready else '冷却/未就绪'} ({q_ratio:.3f})"
            )
            self.img_lbl.setPixmap(bgr_to_qpixmap(pkt.masked_copy_1080(), max_width=880))
        except Exception as exc:
            self.info_lbl.setText(f"画面诊断失败：{exc}")
            self.img_lbl.setText(str(exc))


class KiboDetailDialog(QDialog):
    """单只奇波头像、状态编辑与野外公开栖息地分布图查看器。"""

    def __init__(self, runtime: AssistantRuntime, no: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.no = no.upper()
        meta = runtime.catalog.by_no[self.no]
        rec = runtime.store.records.get(self.no, {})

        self.setWindowTitle(f"NO.{meta.no} {meta.name} — 进度管理与栖息地分布")
        self.resize(820, 680)
        lay = QVBoxLayout(self)

        is_dark = str(runtime.config.get("ui_theme", "light")).lower() == "dark"
        title_col = "#f8fafc" if is_dark else "#0f172a"
        sub_col = "#9bb1d6" if is_dark else "#64748b"

        header_row = QHBoxLayout()
        header_row.setSpacing(14)
        avatar_lbl = QLabel()
        avatar_lbl.setObjectName("AvatarBox")
        avatar_lbl.setFixedSize(72, 72)
        avatar_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pix = load_kibo_avatar_pixmap(meta, runtime.user_dir, size=64, resource_dir=runtime.root_dir)
        if pix is not None:
            avatar_lbl.setPixmap(pix)
        else:
            avatar_lbl.setText(f"NO.{meta.no}")
        header_row.addWidget(avatar_lbl)

        rw = rec.get("reward_progress") or {}
        pages = rec.get("box_pages") or []
        summary = QLabel(
            f"<span style='font-size:16px; font-weight:bold; color:{title_col};'>NO.{meta.no} {meta.name}</span>"
            f"  <span style='color:{sub_col};'>（{meta.element} · {meta.role} · {meta.stage} · {meta.race}）</span><br/>"
            f"当前技能记录：<b>{rec.get('current_casts', 0)}</b> 次   |   "
            f"奇波小屋位置：<b>{'第 ' + ', '.join(map(str, pages)) + ' 屋' if pages else '未定位'}</b><br/>"
            f"图鉴奖励进度：等级 <b>{rw.get('level', '-')}</b> · 六维 <b>{rw.get('potential', '-')}</b> · 星结 <b>{rw.get('bond', '-')}</b>"
        )
        summary.setWordWrap(True)
        header_row.addWidget(summary, 1)
        lay.addLayout(header_row)

        btn_bar = QHBoxLayout()
        for label, st in (
            ("标为待刷 (0次)", "pending"),
            ("标为已完成", "completed"),
            ("标为小屋暂缺", "missing"),
            ("标为未获取", "unowned"),
        ):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, s=st: self._apply_state(s))
            btn_bar.addWidget(b)
        lay.addLayout(btn_bar)

        scroll = QScrollArea()
        scroll.setObjectName("DetailScroll")
        scroll.setWidgetResizable(True)
        container = QWidget()
        container.setObjectName("DetailScrollBody")
        c_lay = QVBoxLayout(container)
        c_lay.setContentsMargins(14, 12, 14, 12)
        c_lay.setSpacing(12)

        hab_data = load_habitats(runtime.root_dir / "data" / "kibo_habitats.json")
        hab_entries = resolve_pet_habitats(hab_data, meta)
        if not hab_entries:
            lbl = QLabel("该奇波暂无固定野外刷新点（通常通过进化、孵化或特殊玩法获取）。")
            lbl.setObjectName("Muted")
            c_lay.addWidget(lbl)
        else:
            legend = QLabel("图例说明：实心金色圆点 = 固定刷新点  ·  空心金色圆环 = 随机刷新点")
            legend.setObjectName("Muted")
            c_lay.addWidget(legend)
            for _reg_id, reg_name, map_file, pts in hab_entries:
                fixed_cnt = sum(1 for pt in pts if len(pt) >= 3 and not pt[2])
                rand_cnt = len(pts) - fixed_cnt
                title = QLabel(
                    f"📍 {reg_name}（共 {len(pts)} 处点位：固定 {fixed_cnt} · 随机 {rand_cnt}）"
                )
                title.setObjectName("CardTitle")
                c_lay.addWidget(title)
                basemap = load_basemap(map_file)
                if basemap is not None:
                    rendered = draw_habitat_map(basemap, pts, preview=False)
                    img_lbl = QLabel()
                    img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    img_lbl.setPixmap(bgr_to_qpixmap(rendered, max_width=750))
                    c_lay.addWidget(img_lbl)
        c_lay.addStretch(1)
        scroll.setWidget(container)
        lay.addWidget(scroll, 1)

    def _apply_state(self, state_val: str) -> None:
        meta = self.runtime.catalog.by_no[self.no]
        tgt = int(self.runtime.config.get("target_skill_casts", 50))
        if state_val == "unowned":
            self.runtime.store.upsert_record(self.no, meta.name, owned=False, flush=True)
        elif state_val == "completed":
            self.runtime.store.upsert_record(
                self.no,
                meta.name,
                owned=True,
                is_completed=True,
                current_casts=tgt,
                displayed_target=tgt,
                missing_in_box=False,
                flush=True,
            )
        elif state_val == "missing":
            cur = int((self.runtime.store.records.get(self.no) or {}).get("current_casts", 0))
            self.runtime.store.upsert_record(
                self.no,
                meta.name,
                owned=True,
                is_completed=False,
                current_casts=cur,
                displayed_target=tgt,
                missing_in_box=True,
                flush=True,
            )
        else:
            self.runtime.store.upsert_record(
                self.no,
                meta.name,
                owned=True,
                is_completed=False,
                current_casts=0,
                displayed_target=tgt,
                missing_in_box=False,
                flush=True,
            )
        self.accept()


class AzurMainWindow(QMainWindow):
    """星临图志助手原生桌面主窗口。"""

    def __init__(self, runtime: AssistantRuntime) -> None:
        super().__init__()
        self.runtime = runtime
        self.setWindowTitle("星临图志助手")
        icon_path = runtime.root_dir / "assets" / "app_icon.ico"
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(1220, 770)
        self.setMinimumSize(980, 640)
        self._center_on_primary_screen()

        self._cur_dex_filter = "all"
        self._last_dex_fingerprint = ""
        self._is_admin_cached = is_process_admin()
        self._win_pill_state: tuple[str, str] = ("正在检测游戏窗口...", "PillWarn")
        self._closed_event = threading.Event()
        self._avatar_rgba_cache: dict[str, Optional[np.ndarray]] = {}
        self._avatar_icon_cache: dict[str, QIcon] = {}
        self._slot_pixmap_cache: dict[str, QPixmap] = {}
        self._hab_summary_cache: Optional[dict[str, str]] = None
        self._last_batch_render_key: Any = None
        self._guide_auto_shown = False
        self._active_guide_dialog: Optional[QuickGuideDialog] = None
        self._update_state: dict[str, Any] = {
            "checking": False,
            "downloading": False,
            "syncing_catalog": False,
            "catalog_dirty": False,
            "status_text": f"当前版本：v{APP_VERSION}  ·  奇波词表：{len(runtime.catalog.all_kibos)} 种",
            "info": None,
            "ready_staged_dir": None,
            "popup_error": "",
        }

        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QHBoxLayout(central)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        # 左侧导航栏
        nav = QFrame()
        nav.setObjectName("SideNav")
        nav.setFixedWidth(190)
        nav_lay = QVBoxLayout(nav)
        nav_lay.setContentsMargins(12, 18, 12, 16)
        nav_lay.setSpacing(6)

        brand_title = QLabel("星临图志助手")
        brand_title.setFont(QFont("Microsoft YaHei UI", 14, QFont.Weight.Bold))
        nav_lay.addWidget(brand_title)
        nav_lay.addSpacing(14)

        self.nav_btns: list[QPushButton] = []
        for idx, text in enumerate(("⚡ 运行与总览", "📖 星临图志图鉴", "🔧 设置与工具")):
            b = QPushButton(text)
            b.setObjectName("NavBtn")
            b.setProperty("active", idx == 0)
            b.clicked.connect(lambda _=False, i=idx: self._switch_page(i))
            nav_lay.addWidget(b)
            self.nav_btns.append(b)

        nav_lay.addStretch(1)
        self.btn_guide = QPushButton("使用须知")
        self.btn_guide.clicked.connect(self._open_quick_guide)
        nav_lay.addWidget(self.btn_guide)
        btn_export = QPushButton("导出日志")
        btn_export.clicked.connect(self._export_logs)
        nav_lay.addWidget(btn_export)
        root_lay.addWidget(nav)

        # 右侧多页工作区
        right_wrap = QWidget()
        right_lay = QVBoxLayout(right_wrap)
        right_lay.setContentsMargins(18, 14, 18, 16)
        right_lay.setSpacing(12)

        # 顶部状态指示条
        top_bar = QHBoxLayout()
        self.pill_admin = QLabel()
        self.pill_window = QLabel()
        self.pill_stats = QLabel()
        self.pill_stats.setObjectName("Muted")
        top_bar.addWidget(self.pill_admin)
        top_bar.addWidget(self.pill_window)
        top_bar.addStretch(1)
        top_bar.addWidget(self.pill_stats)
        right_lay.addLayout(top_bar)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_home_page())
        self.stack.addWidget(self._build_dex_page())
        self.stack.addWidget(self._build_settings_page())
        right_lay.addWidget(self.stack, 1)
        root_lay.addWidget(right_wrap, 1)

        self._load_config_to_widgets()
        self._refresh_ui()

        # 后台守护线程异步预热全部奇波头像与轮询游戏窗口状态，彻底解放 Qt 主界面线程（0 磁盘阻塞、0 跨进程阻塞）
        threading.Thread(target=self._preload_avatars_bg, name="ui-avatar-preload", daemon=True).start()
        threading.Thread(target=self._window_probe_loop, name="ui-win-probe", daemon=True).start()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_ui)
        self._timer.start(800)

    def _preload_avatars_bg(self) -> None:
        user_dir = self.runtime.user_dir
        res_dir = self.runtime.root_dir
        for km in list(self.runtime.catalog.all_kibos):
            if self._closed_event.is_set():
                return
            if km.no not in self._avatar_rgba_cache:
                self._avatar_rgba_cache[km.no] = load_kibo_avatar_rgba(km, user_dir, size=40, resource_dir=res_dir)

    def _window_probe_loop(self) -> None:
        probe_cap = WindowCapture(self.runtime.config.get("window_titles", DEFAULT_WINDOW_TITLES))
        while not self._closed_event.is_set():
            try:
                geom = probe_cap.find_window(include_minimized=True)
                if geom is None:
                    if bool(self.runtime.config.get("auto_launch_game", True)):
                        exe_ok = resolve_game_exe_path(self.runtime.config.get("game_exe_path")) is not None
                        self._win_pill_state = (
                            "游戏未运行（启动任务自动拉起）" if exe_ok else "游戏未启动（请配置客户端路径）",
                            "PillWarn",
                        )
                    else:
                        self._win_pill_state = ("游戏未启动", "PillWarn")
                elif geom.is_minimized:
                    self._win_pill_state = ("游戏已最小化（启动任务自动唤醒）", "PillWarn")
                else:
                    ok_plan, cur_desc, plan = check_window_matches_plan(geom.hwnd, geom.width, geom.height)
                    if ok_plan:
                        self._win_pill_state = (f"游戏窗口: {cur_desc} ✔", "PillOk")
                    else:
                        self._win_pill_state = (f"游戏窗口: {cur_desc}（启动自动调为 {plan.label}）", "PillWarn")
            except Exception:
                pass
            self._closed_event.wait(1.8)

    def _center_on_primary_screen(self) -> None:
        scr = QApplication.primaryScreen()
        if scr is None:
            return
        avail = scr.availableGeometry()
        fg = self.frameGeometry()
        fg.moveCenter(avail.center())
        top_left = fg.topLeft()
        self.move(max(avail.left(), top_left.x()), max(avail.top(), top_left.y()))

    def _make_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(9)
        lbl = QLabel(title)
        lbl.setObjectName("CardTitle")
        lay.addWidget(lbl)
        return card, lay

    def _get_kibo_icon(self, meta: KiboMeta) -> QIcon:
        cached = self._avatar_icon_cache.get(meta.no)
        if cached is not None:
            return cached
        if meta.no in self._avatar_rgba_cache:
            rgba = self._avatar_rgba_cache[meta.no]
        else:
            rgba = load_kibo_avatar_rgba(meta, self.runtime.user_dir, size=40, resource_dir=self.runtime.root_dir)
            self._avatar_rgba_cache[meta.no] = rgba
        icon = QIcon(rgba_to_qpixmap(rgba)) if rgba is not None else QIcon()
        self._avatar_icon_cache[meta.no] = icon
        return icon

    def _get_slot_pixmap(self, meta: KiboMeta) -> Optional[QPixmap]:
        cached = self._slot_pixmap_cache.get(meta.no)
        if cached is not None:
            return cached
        if meta.no in self._avatar_rgba_cache:
            rgba = self._avatar_rgba_cache[meta.no]
        else:
            rgba = load_kibo_avatar_rgba(meta, self.runtime.user_dir, size=40, resource_dir=self.runtime.root_dir)
            self._avatar_rgba_cache[meta.no] = rgba
        if rgba is None:
            return None
        pix = rgba_to_qpixmap(rgba).scaled(
            32, 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self._slot_pixmap_cache[meta.no] = pix
        return pix

    def _build_home_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # 1. 自动刷奇波技能主卡片
        c_main, l_main = self._make_card("自动刷奇波技能")
        self.lbl_phase = QLabel("待机就绪")
        self.lbl_phase.setObjectName("PhaseTitle")
        self.lbl_detail = QLabel("正在加载本地进度...")
        self.lbl_detail.setObjectName("Muted")
        self.lbl_detail.setWordWrap(True)
        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setTextVisible(False)
        l_main.addWidget(self.lbl_phase)
        l_main.addWidget(self.lbl_detail)
        l_main.addWidget(self.prog_bar)

        # 当前出战 3 槽奇波实时状态条
        slots_row = QHBoxLayout()
        slots_row.setSpacing(10)
        self.batch_slots: list[tuple[QFrame, QLabel, QLabel]] = []
        for slot_idx in range(1, 4):
            s_box = QFrame()
            s_box.setObjectName("SlotBox")
            s_box.setProperty("occupied", False)
            s_lay = QHBoxLayout(s_box)
            s_lay.setContentsMargins(10, 7, 10, 7)
            s_lay.setSpacing(10)

            av_lbl = QLabel(str(slot_idx))
            av_lbl.setObjectName("SlotAvatar")
            av_lbl.setFixedSize(36, 36)
            av_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

            txt_lbl = QLabel()
            txt_lbl.setTextFormat(Qt.TextFormat.RichText)

            s_lay.addWidget(av_lbl)
            s_lay.addWidget(txt_lbl, 1)
            slots_row.addWidget(s_box, 1)
            self.batch_slots.append((s_box, av_lbl, txt_lbl))
        l_main.addLayout(slots_row)

        row_btns = QHBoxLayout()
        self.btn_start_farm = QPushButton("开始刷技能")
        self.btn_start_farm.setObjectName("PrimaryBtn")
        self.btn_start_farm.clicked.connect(self._start_farm_skills)

        self.btn_stop = QPushButton("停止 (F10)")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.clicked.connect(self.runtime.stop_task)

        self.btn_scan_boxes = QPushButton("扫描奇波小屋")
        self.btn_scan_boxes.clicked.connect(self._start_scan_boxes)

        self.btn_scan_dex = QPushButton("扫描图鉴")
        self.btn_scan_dex.clicked.connect(lambda: self._start_task("scan_dex"))

        for b in (self.btn_start_farm, self.btn_stop, self.btn_scan_boxes, self.btn_scan_dex):
            row_btns.addWidget(b)
        l_main.addLayout(row_btns)
        lay.addWidget(c_main)

        # 2. 半自动刷指定小队 + 运行参数并排
        mid_row = QHBoxLayout()
        c_semi, l_semi = self._make_card("半自动刷指定小队")
        semi_tip = QLabel("针对无法自动装配的奇波：先在指定小队手动装好奇波，点击即可按目标次数刷完一轮。")
        semi_tip.setObjectName("Muted")
        semi_tip.setWordWrap(True)
        l_semi.addWidget(semi_tip)
        l_semi.addStretch(1)

        h_semi = QHBoxLayout()
        h_semi.addWidget(QLabel("预设小队："))
        self.cmb_preset = QComboBox()
        for i, cn in enumerate("一二三四五六七八九十", start=1):
            self.cmb_preset.addItem(f"第{cn}小队", i)
        self.cmb_preset.currentIndexChanged.connect(self._save_config_from_widgets)
        self.btn_semi = QPushButton("开始刷一轮")
        self.btn_semi.clicked.connect(lambda: self._start_task("semi_auto"))
        h_semi.addWidget(self.cmb_preset, 1)
        h_semi.addWidget(self.btn_semi)
        l_semi.addLayout(h_semi)
        mid_row.addWidget(c_semi, 1)

        c_quick, l_quick = self._make_card("运行参数")
        grid = QGridLayout()
        grid.addWidget(QLabel("关卡难度："), 0, 0)
        self.cmb_stage_level = QComboBox()
        self.cmb_stage_level.setToolTip("奇波练度较高时可选更高难度，防止技能直接秒杀全部小怪触发结算")
        for lvl in range(1, 8):
            roman = SULIU_STAGE_ROMANS[lvl]
            enemy_lv = SULIU_STAGE_ENEMY_LEVELS[lvl]
            suffix = f"Lv.{enemy_lv} · 默认" if lvl == 1 else f"Lv.{enemy_lv}"
            self.cmb_stage_level.addItem(f"塑流圜影 {roman}（{suffix}）", lvl)
        self.cmb_stage_level.currentIndexChanged.connect(self._save_config_from_widgets)
        grid.addWidget(self.cmb_stage_level, 0, 1)

        grid.addWidget(QLabel("目标次数："), 1, 0)
        self.cmb_target = QComboBox()
        self.cmb_target.addItem("50 次（满档奖励）", 50)
        self.cmb_target.addItem("25 次", 25)
        self.cmb_target.currentIndexChanged.connect(self._save_config_from_widgets)
        grid.addWidget(self.cmb_target, 1, 1)

        grid.addWidget(QLabel("组数上限："), 2, 0)
        self.spn_max_batches = QSpinBox()
        self.spn_max_batches.setRange(0, 99)
        self.spn_max_batches.setSuffix(" 组")
        self.spn_max_batches.setSpecialValueText("不限 (刷完全部)")
        self.spn_max_batches.setValue(0)
        grid.addWidget(self.spn_max_batches, 2, 1)
        l_quick.addLayout(grid)
        mid_row.addWidget(c_quick, 1)
        lay.addLayout(mid_row)

        # 3. 实时运行日志
        c_log, l_log = self._make_card("实时运行日志")
        self.txt_logs = QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        l_log.addWidget(self.txt_logs, 1)
        lay.addWidget(c_log, 1)
        return page

    def _build_dex_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        bar = QHBoxLayout()
        self.filter_btns: dict[str, QPushButton] = {}
        for key, label in (
            ("all", "全部"),
            ("pending", "待刷取"),
            ("completed", "已完成"),
            ("missing", "小屋暂缺"),
            ("unowned", "未获取"),
        ):
            b = QPushButton(label)
            b.setObjectName("FilterBtn")
            b.setProperty("active", key == self._cur_dex_filter)
            b.clicked.connect(lambda _=False, k=key: self._set_dex_filter(k))
            bar.addWidget(b)
            self.filter_btns[key] = b

        bar.addStretch(1)
        self.edt_search = QLineEdit()
        self.edt_search.setPlaceholderText("搜索编号 / 奇波名 / 属性 / 栖息地...")
        self.edt_search.setFixedWidth(260)
        self.edt_search.textChanged.connect(lambda: self._populate_dex_table(force=True))
        bar.addWidget(self.edt_search)
        lay.addLayout(bar)

        self.tbl_dex = QTableWidget(0, 8)
        self.tbl_dex.setIconSize(QSize(40, 40))
        self.tbl_dex.setHorizontalHeaderLabels(
            ["编号", "奇波名称", "属性/定位", "当前状态", "技能次数", "小屋位置", "野生栖息地", "图鉴奖励 (等/六/星)"]
        )
        hdr = self.tbl_dex.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.tbl_dex.setColumnWidth(0, 78)
        self.tbl_dex.setColumnWidth(2, 108)
        self.tbl_dex.setColumnWidth(3, 98)
        self.tbl_dex.setColumnWidth(4, 92)
        self.tbl_dex.setColumnWidth(5, 118)
        self.tbl_dex.setColumnWidth(7, 158)
        self.tbl_dex.verticalHeader().setVisible(False)
        self.tbl_dex.verticalHeader().setDefaultSectionSize(48)
        self.tbl_dex.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_dex.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_dex.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        self.tbl_dex.cellClicked.connect(self._on_dex_row_activated)
        lay.addWidget(self.tbl_dex, 1)

        tip = QLabel("提示：单击任意奇波行即可查看其野外栖息地刷新点地图，或手动修改其完成/暂缺状态。")
        tip.setObjectName("Muted")
        lay.addWidget(tip)
        return page

    def _build_settings_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setObjectName("SettingsScroll")
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("SettingsScrollBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(12)

        # 1. 游戏启动设置
        c_launch, l_launch = self._make_card("游戏启动设置")
        self.chk_auto_launch = QCheckBox("启动任务时若未检测到游戏窗口，自动拉起游戏并进入大世界")
        self.chk_auto_launch.stateChanged.connect(self._save_config_from_widgets)
        l_launch.addWidget(self.chk_auto_launch)

        h_path = QHBoxLayout()
        h_path.addWidget(QLabel("客户端路径："))
        self.edt_game_path = QLineEdit()
        self.edt_game_path.setPlaceholderText("留空将在启动任务时自动检测官方启动器 launcher.exe 路径")
        self.edt_game_path.editingFinished.connect(self._on_game_path_edited)
        self.btn_detect_game = QPushButton("自动检测")
        self.btn_detect_game.clicked.connect(self._on_detect_game_path_clicked)
        self.btn_browse_game = QPushButton("浏览...")
        self.btn_browse_game.clicked.connect(self._on_browse_game_path_clicked)
        h_path.addWidget(self.edt_game_path, 1)
        h_path.addWidget(self.btn_detect_game)
        h_path.addWidget(self.btn_browse_game)
        l_launch.addLayout(h_path)

        self.lbl_game_path_hint = QLabel()
        self.lbl_game_path_hint.setObjectName("Muted")
        self.lbl_game_path_hint.setWordWrap(True)
        l_launch.addWidget(self.lbl_game_path_hint)
        lay.addWidget(c_launch)

        # 2. 界面与提醒
        c_ov, l_ov = self._make_card("界面与提醒")
        h_theme = QHBoxLayout()
        h_theme.addWidget(QLabel("界面风格："))
        self.cmb_theme = QComboBox()
        self.cmb_theme.addItem("亮色", "light")
        self.cmb_theme.addItem("暗色", "dark")
        self.cmb_theme.setFixedWidth(140)
        self.cmb_theme.currentIndexChanged.connect(self._on_theme_changed)
        h_theme.addWidget(self.cmb_theme)
        h_theme.addStretch(1)
        l_ov.addLayout(h_theme)

        h_sound = QHBoxLayout()
        self.chk_sound = QCheckBox("任务完成后播放提示音")
        self.chk_sound.stateChanged.connect(self._save_config_from_widgets)
        btn_test_sound = QPushButton("试听音效")
        btn_test_sound.clicked.connect(self.runtime.play_completion_sound)
        h_sound.addWidget(self.chk_sound)
        h_sound.addSpacing(8)
        h_sound.addWidget(btn_test_sound)
        h_sound.addStretch(1)
        l_ov.addLayout(h_sound)

        self.chk_overlay = QCheckBox("显示游戏左上角进度悬浮窗")
        self.chk_overlay.stateChanged.connect(self._save_config_from_widgets)
        ov_warn = QLabel("提示：默认关闭。悬浮窗为置顶透明分层窗口，开启后可能存在被反作弊系统检测的风险。")
        ov_warn.setObjectName("WarnHint")
        ov_warn.setWordWrap(True)
        l_ov.addWidget(self.chk_overlay)
        l_ov.addWidget(ov_warn)
        lay.addWidget(c_ov)

        # 2. 游戏快捷键
        c_hk, l_hk = self._make_card("游戏快捷键")
        hk_grid = QGridLayout()
        hk_grid.setHorizontalSpacing(14)
        hk_grid.setVerticalSpacing(8)
        self.hotkey_edits: dict[str, QLineEdit] = {}
        for idx, (hk_key, hk_label, _default_val) in enumerate(HOTKEY_FIELDS):
            row = idx // 4
            col_base = (idx % 4) * 2
            lbl = QLabel(f"{hk_label}：")
            edt = HotkeyLineEdit()
            edt.setFixedWidth(82)
            edt.setAlignment(Qt.AlignmentFlag.AlignCenter)
            edt.setToolTip("可输入按键名（如 Q、F1、Mouse4、Mouse5），或点击此框后直接按下鼠标侧键录入")
            edt.editingFinished.connect(lambda k=hk_key: self._on_hotkey_edited(k))
            self.hotkey_edits[hk_key] = edt
            hk_grid.addWidget(lbl, row, col_base)
            hk_grid.addWidget(edt, row, col_base + 1)
        hk_grid.setColumnStretch(8, 1)
        l_hk.addLayout(hk_grid)

        h_hk_foot = QHBoxLayout()
        hk_tip = QLabel(
            "如在游戏内改过按键，请在此同步（支持字母、数字、F1~F12、Shift/Ctrl/Alt/Space/Tab 及鼠标侧键 Mouse4/Mouse5；点击输入框后可直接按侧键录入）。"
        )
        hk_tip.setObjectName("Muted")
        hk_tip.setWordWrap(True)
        self.btn_reset_hotkeys = QPushButton("恢复默认键位")
        self.btn_reset_hotkeys.clicked.connect(self._reset_hotkeys)
        h_hk_foot.addWidget(hk_tip, 1)
        h_hk_foot.addWidget(self.btn_reset_hotkeys)
        l_hk.addLayout(h_hk_foot)
        lay.addWidget(c_hk)

        # 3. 小屋扫描范围与数据维护
        c_box, l_box = self._make_card("小屋扫描范围与数据维护")
        h_range = QHBoxLayout()
        h_range.addWidget(QLabel("小屋起始页："))
        self.spn_box_start = QSpinBox()
        self.spn_box_start.setRange(1, 60)
        self.spn_box_start.setValue(1)
        self.spn_box_start.valueChanged.connect(self._on_box_start_changed)
        h_range.addWidget(self.spn_box_start)
        h_range.addSpacing(16)
        h_range.addWidget(QLabel("小屋结束页 (0=扫至末页)："))
        self.spn_box_end = QSpinBox()
        self.spn_box_end.setRange(0, 60)
        self.spn_box_end.setSpecialValueText("末页 (全部)")
        self.spn_box_end.valueChanged.connect(self._on_box_end_changed)
        h_range.addWidget(self.spn_box_end)
        h_range.addStretch(1)
        l_box.addLayout(h_range)

        h_maint = QHBoxLayout()
        self.btn_reset_miss = QPushButton("重置「小屋暂缺」")
        self.btn_reset_miss.clicked.connect(self._reset_missing)
        self.btn_full_dex = QPushButton("全量重扫图鉴")
        self.btn_full_dex.clicked.connect(lambda: self._start_task("scan_dex", full=True))
        self.btn_diag_preview = QPushButton("画面诊断")
        self.btn_diag_preview.clicked.connect(self._open_preview)
        self.btn_clear_cache = QPushButton("清空图鉴缓存")
        self.btn_clear_cache.setObjectName("DangerBtn")
        self.btn_clear_cache.clicked.connect(self._clear_dex_cache)
        for b in (self.btn_reset_miss, self.btn_full_dex, self.btn_diag_preview, self.btn_clear_cache):
            h_maint.addWidget(b)
        h_maint.addStretch(1)
        l_box.addLayout(h_maint)
        lay.addWidget(c_box)

        # 4. 版本与更新
        c_upd, l_upd = self._make_card("版本与更新")
        h_upd = QHBoxLayout()
        self.lbl_update_status = QLabel(
            f"当前版本：v{APP_VERSION}  ·  奇波词表：{len(self.runtime.catalog.all_kibos)} 种"
        )
        self.lbl_update_status.setObjectName("Muted")
        self.lbl_update_status.setWordWrap(True)
        self.btn_sync_catalog = QPushButton("同步奇波词表")
        self.btn_sync_catalog.clicked.connect(self._on_sync_catalog_clicked)
        self.btn_check_update = QPushButton("检查更新")
        self.btn_check_update.clicked.connect(self._on_check_update_clicked)
        self.btn_apply_update = QPushButton("立即更新并重启")
        self.btn_apply_update.setObjectName("PrimaryBtn")
        self.btn_apply_update.setVisible(False)
        self.btn_apply_update.clicked.connect(self._on_apply_update_clicked)
        self.btn_open_releases = QPushButton("打开发布页")
        self.btn_open_releases.clicked.connect(self._open_release_page)
        h_upd.addWidget(self.lbl_update_status, 1)
        h_upd.addWidget(self.btn_sync_catalog)
        h_upd.addWidget(self.btn_check_update)
        h_upd.addWidget(self.btn_apply_update)
        h_upd.addWidget(self.btn_open_releases)
        l_upd.addLayout(h_upd)
        lay.addWidget(c_upd)

        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    # -------------------- 事件与状态同步 --------------------

    def _switch_page(self, index: int) -> None:
        if self.stack.currentIndex() == index:
            return
        self.stack.setCurrentIndex(index)
        for idx, b in enumerate(self.nav_btns):
            want_active = idx == index
            if bool(b.property("active")) != want_active:
                b.setProperty("active", want_active)
                b.style().unpolish(b)
                b.style().polish(b)
        if index == 1:
            self._populate_dex_table(force=False)

    def _load_config_to_widgets(self) -> None:
        cfg = self.runtime.config
        self._updating_widgets = True
        try:
            stage_lvl = max(1, min(7, int(cfg.get("suliu_stage_level") or 1)))
            self.cmb_stage_level.setCurrentIndex(stage_lvl - 1)
            tgt = int(cfg.get("target_skill_casts", 50))
            self.cmb_target.setCurrentIndex(0 if tgt == 50 else 1)
            preset = max(1, min(10, int(cfg.get("team_preset_number", 10))))
            self.cmb_preset.setCurrentIndex(preset - 1)
            bs = max(1, int(cfg.get("kibo_box_start") or 1))
            be = max(0, int(cfg.get("kibo_box_end") or 0))
            if be > 0 and bs > be:
                be = bs
            self.spn_box_start.setValue(bs)
            self.spn_box_end.setValue(be)
            theme = str(cfg.get("ui_theme", "light")).lower()
            self.cmb_theme.setCurrentIndex(1 if theme == "dark" else 0)
            self.chk_auto_launch.setChecked(bool(cfg.get("auto_launch_game", True)))
            self.edt_game_path.setText(str(cfg.get("game_exe_path") or ""))
            self.chk_sound.setChecked(bool(cfg.get("play_sound_on_complete", True)))
            self.chk_overlay.setChecked(bool(cfg.get("show_progress_overlay", False)))
            saved_hk = cfg.get("hotkeys") or {}
            for hk_key, _lbl, default_val in HOTKEY_FIELDS:
                val = str(saved_hk.get(hk_key, default_val))
                self.hotkey_edits[hk_key].setText(format_hotkey_display(val))
        finally:
            self._updating_widgets = False
        self._refresh_game_path_hint()
        self._apply_theme(str(cfg.get("ui_theme", "light")))

    def _apply_hotkey_value(self, key: str, raw_text: str) -> tuple[bool, str]:
        norm = normalize_hotkey_name(raw_text)
        saved = str(self.runtime.config.get("hotkeys", {}).get(key, DEFAULT_CONFIG["hotkeys"].get(key, "")))
        edt = self.hotkey_edits.get(key)
        if not norm or norm not in VK_MAP:
            if edt is not None:
                edt.setText(format_hotkey_display(saved))
            return (
                False,
                f"不支持的按键名称：「{raw_text.strip()}」。\n请输入单个字母/数字、F1~F12、Shift / Ctrl / Alt / Space / Tab，或鼠标侧键 Mouse4 / Mouse5（也可直接按侧键录入）。",
            )
        if norm != saved.lower():
            self.runtime.update_config({"hotkeys": {key: norm}})
        if edt is not None:
            edt.setText(format_hotkey_display(norm))
        return True, norm

    def _on_hotkey_edited(self, key: str) -> None:
        if getattr(self, "_updating_widgets", False):
            return
        edt = self.hotkey_edits.get(key)
        if edt is None:
            return
        ok, msg = self._apply_hotkey_value(key, edt.text())
        if not ok:
            QMessageBox.warning(self, "无效按键", msg)

    def _reset_hotkeys(self) -> None:
        defaults = {hk_key: default_val for hk_key, _lbl, default_val in HOTKEY_FIELDS}
        self.runtime.update_config({"hotkeys": defaults})
        self._updating_widgets = True
        try:
            for hk_key, val in defaults.items():
                self.hotkey_edits[hk_key].setText(format_hotkey_display(val))
        finally:
            self._updating_widgets = False

    def _on_theme_changed(self) -> None:
        if getattr(self, "_updating_widgets", False):
            return
        theme = str(self.cmb_theme.currentData() or "light")
        self._save_config_from_widgets()
        self._apply_theme(theme)

    def _apply_theme(self, theme: str) -> None:
        qss = get_theme_qss(theme)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(qss)
        else:
            self.setStyleSheet(qss)
        self._last_dex_fingerprint = ""
        self._last_batch_render_key = None
        if self.stack.currentIndex() == 1:
            self._populate_dex_table(force=True)
        self._refresh_ui()

    def _on_box_start_changed(self, val: int) -> None:
        if getattr(self, "_updating_widgets", False):
            return
        be = self.spn_box_end.value()
        if 0 < be < val:
            self._updating_widgets = True
            try:
                self.spn_box_end.setValue(val)
            finally:
                self._updating_widgets = False
        self._save_config_from_widgets()

    def _on_box_end_changed(self, val: int) -> None:
        if getattr(self, "_updating_widgets", False):
            return
        bs = self.spn_box_start.value()
        if 0 < val < bs:
            self._updating_widgets = True
            try:
                self.spn_box_start.setValue(val)
            finally:
                self._updating_widgets = False
        self._save_config_from_widgets()

    def _refresh_game_path_hint(self) -> None:
        raw = self.edt_game_path.text().strip()
        if not raw:
            self._set_pill(self.lbl_game_path_hint, "当前未手动指定路径，启动任务时将自动检测游戏安装位置。", "Muted")
            return
        resolved = resolve_game_exe_path(raw)
        if resolved is not None and resolved.is_file():
            self._set_pill(self.lbl_game_path_hint, f"客户端路径已就绪：{resolved}", "Muted")
        else:
            self._set_pill(
                self.lbl_game_path_hint,
                "指定的客户端路径不存在，请点击「自动检测」或「浏览...」选择 AzurPromilia.exe。",
                "WarnHint",
            )

    def _on_game_path_edited(self) -> None:
        if getattr(self, "_updating_widgets", False):
            return
        raw = self.edt_game_path.text().strip().strip('"')
        self.runtime.update_config({"game_exe_path": raw})
        saved = str(self.runtime.config.get("game_exe_path") or "")
        if self.edt_game_path.text() != saved:
            self._updating_widgets = True
            try:
                self.edt_game_path.setText(saved)
            finally:
                self._updating_widgets = False
        self._refresh_game_path_hint()

    def _on_detect_game_path_clicked(self) -> None:
        detected = detect_game_exe_path()
        if detected is None:
            QMessageBox.warning(
                self,
                "未检测到客户端",
                "未能自动定位《蓝色星原：旅谣》客户端，请点击「浏览...」手动选择游戏目录下的 AzurPromilia.exe。",
            )
            self._refresh_game_path_hint()
            return
        self.runtime.update_config({"game_exe_path": str(detected)})
        self._updating_widgets = True
        try:
            self.edt_game_path.setText(str(detected))
        finally:
            self._updating_widgets = False
        self._refresh_game_path_hint()

    def _on_browse_game_path_clicked(self) -> None:
        cur = self.edt_game_path.text().strip()
        start_dir = str(Path(cur).parent) if cur and Path(cur).parent.is_dir() else str(Path.home() / "Desktop")
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择《蓝色星原：旅谣》官方启动器或客户端 (launcher.exe / AzurPromilia.exe)",
            start_dir,
            "游戏启动器或客户端 (launcher.exe AzurPromilia.exe *.exe *.lnk)",
        )
        if not chosen:
            return
        resolved = resolve_game_exe_path(chosen)
        final_str = str(resolved) if resolved is not None else chosen
        self.runtime.update_config({"game_exe_path": final_str})
        self._updating_widgets = True
        try:
            self.edt_game_path.setText(str(self.runtime.config.get("game_exe_path") or final_str))
        finally:
            self._updating_widgets = False
        self._refresh_game_path_hint()

    def _save_config_from_widgets(self) -> None:
        if getattr(self, "_updating_widgets", False):
            return
        bs = self.spn_box_start.value()
        be = self.spn_box_end.value()
        if be > 0 and bs > be:
            be = bs
        self.runtime.update_config(
            {
                "suliu_stage_level": int(self.cmb_stage_level.currentData() or 1),
                "target_skill_casts": int(self.cmb_target.currentData()),
                "team_preset_number": int(self.cmb_preset.currentData()),
                "ui_theme": str(self.cmb_theme.currentData() or "light"),
                "auto_launch_game": self.chk_auto_launch.isChecked(),
                "play_sound_on_complete": self.chk_sound.isChecked(),
                "show_progress_overlay": self.chk_overlay.isChecked(),
                "kibo_box_start": bs if bs > 1 else None,
                "kibo_box_end": be if be > 0 else None,
            }
        )

    def _start_task(self, kind: str, **kwargs) -> None:
        ok, msg = self.runtime.start_task(kind, **kwargs)
        if not ok:
            QMessageBox.warning(self, "提示", msg)
        self._refresh_ui()

    def _start_farm_skills(self) -> None:
        self._start_task("farm_skills", max_batches=int(self.spn_max_batches.value()))

    def _start_scan_boxes(self) -> None:
        bs = self.spn_box_start.value()
        be = self.spn_box_end.value()
        if be > 0 and bs > be:
            QMessageBox.warning(self, "提示", "小屋起始页不能大于结束页。")
            return
        self._start_task("scan_boxes", start_box=bs, end_box=be if be > 0 else None)

    def _reset_missing(self) -> None:
        target = int(self.runtime.config.get("target_skill_casts", 50))
        auto_higher = bool(self.runtime.config.get("auto_use_displayed_tier_if_higher", False))
        cnt = self.runtime.store.reset_missing_flags(target, auto_higher_tier=auto_higher)
        QMessageBox.information(self, "完成", f"已清除 {cnt} 只未刷满奇波的小屋暂缺标记。")
        self._populate_dex_table(force=True)

    def _clear_dex_cache(self) -> None:
        if self.runtime.running:
            QMessageBox.warning(self, "提示", "任务运行中无法清空缓存，请先停止当前任务。")
            return
        ans = QMessageBox.question(
            self,
            "确认清空图鉴缓存",
            "确定要清空本地保存的全部图鉴进度与奇波小屋位置记录吗？\n清空后下次运行将重新扫描图鉴与奇波小屋。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        cnt = self.runtime.store.clear_all()
        self.runtime.live_state["detail"] = "图鉴缓存已清空，点击「开始刷技能」将自动重新扫描。"
        self._last_dex_fingerprint = ""
        self._populate_dex_table(force=True)
        self._refresh_ui()
        QMessageBox.information(self, "已清空", f"已清空本地图鉴与小屋缓存（共清除 {cnt} 条记录）。")

    def _on_sync_catalog_clicked(self) -> None:
        if self.runtime.running:
            QMessageBox.warning(self, "提示", "任务运行中无法同步词表，请先停止当前任务。")
            return
        if self._update_state["syncing_catalog"] or self._update_state["checking"] or self._update_state["downloading"]:
            return
        self._update_state["syncing_catalog"] = True
        self._update_state["status_text"] = "正在同步奇波词表..."
        self._refresh_ui()

        def _sync_worker() -> None:
            try:
                res = self.runtime.sync_online_catalog()
                total = int(res.get("total") or len(self.runtime.catalog.all_kibos))
                added = res.get("added") or []
                if added:
                    self._update_state["status_text"] = f"词表同步成功：共 {total} 种奇波（新增 {', '.join(added)}）！"
                else:
                    self._update_state["status_text"] = f"奇波词表已是最新（共 {total} 种）  ·  当前版本 v{APP_VERSION}"
                self._update_state["catalog_dirty"] = True
            except Exception as exc:
                self._update_state["status_text"] = f"词表同步失败：{exc}"
            finally:
                self._update_state["syncing_catalog"] = False

        threading.Thread(target=_sync_worker, name="ui-sync-catalog", daemon=True).start()

    def _open_release_page(self) -> None:
        info: Optional[UpdateInfo] = self._update_state.get("info")
        url = info.release_url if (info is not None and info.release_url) else RELEASES_PAGE_URL
        webbrowser.open(url)

    def _on_check_update_clicked(self) -> None:
        if self._update_state["checking"] or self._update_state["downloading"]:
            return
        self._update_state["checking"] = True
        self._update_state["status_text"] = "正在检查更新..."
        self._refresh_ui()

        def _worker() -> None:
            try:
                info = check_for_update()
                self._update_state["info"] = info
                if info.has_update:
                    suffix = "可点击右侧一键更新并重启。" if (can_auto_update() and info.asset_url) else "请点击「打开发布页」下载新版。"
                    self._update_state["status_text"] = f"{info.message}{suffix}"
                else:
                    self._update_state["status_text"] = info.message
            except Exception as exc:
                self._update_state["status_text"] = str(exc)
            finally:
                self._update_state["checking"] = False

        threading.Thread(target=_worker, name="ui-check-update", daemon=True).start()

    def _on_apply_update_clicked(self) -> None:
        if self.runtime.running:
            QMessageBox.warning(self, "提示", "任务运行中无法执行更新，请先停止当前任务。")
            return
        info: Optional[UpdateInfo] = self._update_state.get("info")
        if info is None or not info.has_update:
            return
        ans = QMessageBox.question(
            self,
            "确认更新",
            f"即将下载并更新到 v{info.latest_version}（本地图鉴进度与配置将完整保留）。\n下载完成后程序将自动重启，是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._update_state["downloading"] = True
        self._update_state["status_text"] = f"正在下载 v{info.latest_version} 更新包..."
        self._refresh_ui()

        def _dl_worker() -> None:
            def _on_prog(done_bytes: int, total_bytes: int) -> None:
                if total_bytes > 0:
                    pct = min(100, int(round(done_bytes * 100 / total_bytes)))
                    self._update_state["status_text"] = f"正在下载更新包... {pct}% ({done_bytes // 1024} / {total_bytes // 1024} KB)"
                else:
                    self._update_state["status_text"] = f"正在下载更新包... ({done_bytes // 1024} KB)"

            try:
                staged_dir = download_and_stage_update(info, progress_cb=_on_prog)
                self._update_state["status_text"] = "更新包校验通过，正在重启应用..."
                self._update_state["ready_staged_dir"] = staged_dir
            except Exception as exc:
                self._update_state["status_text"] = f"更新失败：{exc}"
                self._update_state["popup_error"] = str(exc)
            finally:
                self._update_state["downloading"] = False

        threading.Thread(target=_dl_worker, name="ui-apply-update", daemon=True).start()

    def _open_preview(self) -> None:
        PreviewDialog(self.runtime, self).exec()

    def _open_quick_guide(self) -> QuickGuideDialog:
        if self._active_guide_dialog is not None and self._active_guide_dialog.isVisible():
            self._active_guide_dialog.raise_()
            self._active_guide_dialog.activateWindow()
            return self._active_guide_dialog
        dlg = QuickGuideDialog(self.runtime, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dlg.destroyed.connect(lambda *_: setattr(self, "_active_guide_dialog", None))
        self._active_guide_dialog = dlg
        dlg.open()
        return dlg

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._guide_auto_shown:
            self._guide_auto_shown = True
            if not bool(self.runtime.config.get("guide_dismissed", False)):
                QTimer.singleShot(0, self._open_quick_guide)

    def _export_logs(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出日志",
            str(Path.home() / "Desktop" / f"星临图志助手-日志-{stamp}.zip"),
            "ZIP 压缩包 (*.zip)",
        )
        if not out_path:
            return
        log_dir = self.runtime.user_dir / "logs"
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in ("runtime.log", "stdout.log", "stderr.log"):
                f = log_dir / name
                if f.is_file():
                    zf.write(f, name)
            err_root = log_dir / "errors"
            if err_root.is_dir():
                for bundle in sorted(err_root.glob("error_*"))[-6:]:
                    for item in bundle.iterdir():
                        if item.is_file():
                            zf.write(item, f"errors/{bundle.name}/{item.name}")
        QMessageBox.information(self, "导出成功", f"日志已保存至：\n{out_path}")

    def _set_dex_filter(self, key: str) -> None:
        self._cur_dex_filter = key
        for k, b in self.filter_btns.items():
            b.setProperty("active", k == key)
            b.style().unpolish(b)
            b.style().polish(b)
        self._populate_dex_table(force=True)

    def _on_dex_row_activated(self, row: int, _col: int) -> None:
        item = self.tbl_dex.item(row, 0)
        if item is None:
            return
        no = item.data(Qt.ItemDataRole.UserRole)
        if no and KiboDetailDialog(self.runtime, str(no), self).exec():
            self._populate_dex_table(force=True)

    @staticmethod
    def _set_pill(lbl: QLabel, text: str, obj_name: str) -> None:
        if lbl.text() != text:
            lbl.setText(text)
        if lbl.objectName() != obj_name:
            lbl.setObjectName(obj_name)
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

    def _update_batch_slots(self, current_batch: list[dict], *, is_dark: bool, running: bool) -> None:
        norm_items = [
            (
                str(b.get("no") or ""),
                str(b.get("name") or ""),
                int(b.get("current") or 0),
                int(b.get("goal") or 50),
            )
            for b in current_batch[:3]
            if isinstance(b, dict)
        ]
        render_key = (is_dark, running, tuple(norm_items))
        if render_key == self._last_batch_render_key:
            return
        self._last_batch_render_key = render_key

        title_col = "#f8fafc" if is_dark else "#0f172a"
        muted_col = "#9bb1d6" if is_dark else "#64748b"
        prog_col = "#4ad6ee" if is_dark else "#2563eb"
        done_col = "#38d996" if is_dark else "#059669"

        for idx, (box, av_lbl, txt_lbl) in enumerate(self.batch_slots):
            slot_num = idx + 1
            if idx < len(norm_items):
                no, name, cur, goal = norm_items[idx]
                meta = self.runtime.catalog.by_no.get(no.upper())
                if bool(box.property("occupied")) is not True:
                    box.setProperty("occupied", True)
                    box.style().unpolish(box)
                    box.style().polish(box)
                pix = self._get_slot_pixmap(meta) if meta is not None else None
                if pix is not None:
                    av_lbl.setText("")
                    av_lbl.setPixmap(pix)
                else:
                    av_lbl.setPixmap(QPixmap())
                    av_lbl.setText(str(slot_num))

                head = f"NO.{meta.no} {meta.name}" if meta is not None else (name or f"{slot_num}号位奇波")
                if goal > 0 and cur >= goal:
                    sub = f"<span style='color:{done_col}; font-weight:600;'>已刷满 ✔ ({cur} / {goal})</span>"
                else:
                    sub = (
                        f"<span style='color:{muted_col};'>进度：</span>"
                        f"<span style='color:{prog_col}; font-weight:600;'>{cur} / {goal} 次</span>"
                    )
                txt_lbl.setText(f"<span style='color:{title_col}; font-weight:bold;'>{head}</span><br/>{sub}")
            else:
                if bool(box.property("occupied")) is not False:
                    box.setProperty("occupied", False)
                    box.style().unpolish(box)
                    box.style().polish(box)
                av_lbl.setPixmap(QPixmap())
                av_lbl.setText(str(slot_num))
                has_partial_team = running and len(norm_items) > 0
                idle_state = "本轮轮空" if has_partial_team else "待命"
                idle_sub = "无需补位" if has_partial_team else "等待出战奇波"
                txt_lbl.setText(
                    f"<span style='color:{muted_col}; font-weight:600;'>{slot_num}号位 · {idle_state}</span><br/>"
                    f"<span style='color:{muted_col}; font-size:11px;'>{idle_sub}</span>"
                )

    def _refresh_ui(self) -> None:
        adm = self._is_admin_cached
        self._set_pill(
            self.pill_admin,
            "管理员权限已就绪 ✔" if adm else "普通权限（建议管理员启动）",
            "PillOk" if adm else "PillWarn",
        )
        win_txt, win_obj = self._win_pill_state
        self._set_pill(self.pill_window, win_txt, win_obj)

        target = int(self.runtime.config.get("target_skill_casts", 50))
        auto_higher = bool(self.runtime.config.get("auto_use_displayed_tier_if_higher", False))
        owned = done = pending = missing = 0
        for km in self.runtime.catalog.all_kibos:
            rec = self.runtime.store.records.get(km.no, {})
            if rec.get("owned"):
                owned += 1
                if ProgressStore.is_record_completed(rec, target, auto_higher_tier=auto_higher):
                    done += 1
                elif rec.get("missing_in_box"):
                    missing += 1
                else:
                    pending += 1
        stats_txt = f"已获取 {owned}/{len(self.runtime.catalog.all_kibos)}  ·  已刷满 {done}  ·  待刷 {pending}  ·  小屋暂缺 {missing}"
        if self.pill_stats.text() != stats_txt:
            self.pill_stats.setText(stats_txt)

        live = self.runtime.live_state
        phase_txt = str(live.get("phase") or "待机就绪")
        if self.lbl_phase.text() != phase_txt:
            self.lbl_phase.setText(phase_txt)
        detail_txt = str(live.get("detail") or "")
        if self.lbl_detail.text() != detail_txt:
            self.lbl_detail.setText(detail_txt)
        tot = int(live.get("total_runs") or 0)
        idx = int(live.get("run_idx") or 0)
        prog_val = min(100, int(round(idx * 100 / tot))) if tot > 0 else 0
        if self.prog_bar.value() != prog_val:
            self.prog_bar.setValue(prog_val)

        is_dark = str(self.runtime.config.get("ui_theme", "light")).lower() == "dark"
        busy = self.runtime.running
        self._update_batch_slots(live.get("current_batch") or [], is_dark=is_dark, running=busy)

        for b in (
            self.btn_start_farm,
            self.btn_scan_boxes,
            self.btn_scan_dex,
            self.btn_semi,
            self.btn_full_dex,
            self.btn_clear_cache,
            self.btn_detect_game,
            self.btn_browse_game,
            self.cmb_stage_level,
        ):
            if b.isEnabled() == busy:
                b.setEnabled(not busy)
        if self.edt_game_path.isEnabled() == busy:
            self.edt_game_path.setEnabled(not busy)
        saved_game_path = str(self.runtime.config.get("game_exe_path") or "")
        if not self.edt_game_path.hasFocus() and self.edt_game_path.text() != saved_game_path:
            self._updating_widgets = True
            try:
                self.edt_game_path.setText(saved_game_path)
            finally:
                self._updating_widgets = False
            self._refresh_game_path_hint()
        if self.btn_stop.isEnabled() != busy:
            self.btn_stop.setEnabled(busy)

        # 版本与更新卡片状态同步（全部在 Qt 主线程执行）
        if self._update_state.get("catalog_dirty"):
            self._update_state["catalog_dirty"] = False
            self._avatar_rgba_cache.clear()
            self._avatar_icon_cache.clear()
            self._slot_pixmap_cache.clear()
            self._hab_summary_cache = None
            self._last_dex_fingerprint = ""
            threading.Thread(target=self._preload_avatars_bg, name="ui-avatar-reload", daemon=True).start()
            if self.stack.currentIndex() == 1:
                self._populate_dex_table(force=True)

        upd_txt = str(
            self._update_state.get("status_text")
            or f"当前版本：v{APP_VERSION}  ·  奇波词表：{len(self.runtime.catalog.all_kibos)} 种"
        )
        if self.lbl_update_status.text() != upd_txt:
            self.lbl_update_status.setText(upd_txt)
        upd_busy = bool(
            self._update_state.get("checking")
            or self._update_state.get("downloading")
            or self._update_state.get("syncing_catalog")
        )
        if self.btn_check_update.isEnabled() == upd_busy:
            self.btn_check_update.setEnabled(not upd_busy)
        if self.btn_sync_catalog.isEnabled() == (upd_busy or busy):
            self.btn_sync_catalog.setEnabled(not (upd_busy or busy))
        upd_info: Optional[UpdateInfo] = self._update_state.get("info")
        want_apply_vis = bool(upd_info is not None and upd_info.has_update and can_auto_update() and upd_info.asset_url)
        if self.btn_apply_update.isVisible() != want_apply_vis:
            self.btn_apply_update.setVisible(want_apply_vis)
        if self.btn_apply_update.isEnabled() == (upd_busy or busy):
            self.btn_apply_update.setEnabled(not (upd_busy or busy))

        popup_err = str(self._update_state.get("popup_error") or "")
        if popup_err:
            self._update_state["popup_error"] = ""
            QMessageBox.warning(self, "更新失败", popup_err)

        staged_ready = self._update_state.get("ready_staged_dir")
        if staged_ready is not None:
            self._update_state["ready_staged_dir"] = None
            launch_windows_updater(install_dir=get_install_dir(), staged_app_dir=Path(staged_ready))
            self.close()
            QApplication.quit()
            return

        log_text = "\n".join(list(self.runtime.log_buffer.lines)[-90:])
        if self.txt_logs.toPlainText() != log_text:
            self.txt_logs.setPlainText(log_text)
            sb = self.txt_logs.verticalScrollBar()
            sb.setValue(sb.maximum())

        if self.stack.currentIndex() == 1:
            self._populate_dex_table(force=False)

    def _get_habitat_summary_map(self) -> dict[str, str]:
        if self._hab_summary_cache is None:
            hab_data = load_habitats(self.runtime.root_dir / "data" / "kibo_habitats.json")
            self._hab_summary_cache = {
                km.no: " / ".join(name for _, name, _, _ in resolve_pet_habitats(hab_data, km, resource_dir=self.runtime.root_dir))
                for km in self.runtime.catalog.all_kibos
            }
        return self._hab_summary_cache

    def _populate_dex_table(self, *, force: bool = False) -> None:
        target = int(self.runtime.config.get("target_skill_casts", 50))
        auto_higher = bool(self.runtime.config.get("auto_use_displayed_tier_if_higher", False))
        is_dark = str(self.runtime.config.get("ui_theme", "light")).lower() == "dark"
        q = self.edt_search.text().strip().lower()
        recs = self.runtime.store.records
        rec_digest = sum(
            int(r.get("current_casts", 0))
            + (1000 if r.get("is_completed") else 0)
            + (500 if r.get("missing_in_box") else 0)
            + (2000 if r.get("owned") else 0)
            + len(r.get("box_pages") or ()) * 17
            for r in recs.values()
        )
        fp = (
            f"{is_dark}|{self._cur_dex_filter}|{q}|{target}|{len(self.runtime.catalog.all_kibos)}"
            f"|{len(recs)}|{rec_digest}|{self.runtime.store.last_scan_at}|{self.runtime.store.last_warehouse_scan_at}"
        )
        if not force and fp == self._last_dex_fingerprint:
            return
        self._last_dex_fingerprint = fp

        hab_map = self._get_habitat_summary_map()

        rows_data = []
        for km in self.runtime.catalog.all_kibos:
            rec = recs.get(km.no, {})
            owned = bool(rec.get("owned", False))
            completed = owned and ProgressStore.is_record_completed(rec, target, auto_higher_tier=auto_higher)
            missing = bool(rec.get("missing_in_box", False)) and not completed
            hab_names = hab_map.get(km.no, "")
            if self._cur_dex_filter == "pending" and not (owned and not completed and not missing):
                continue
            if self._cur_dex_filter == "completed" and not completed:
                continue
            if self._cur_dex_filter == "missing" and not (owned and missing and not completed):
                continue
            if self._cur_dex_filter == "unowned" and owned:
                continue
            if q and not (
                q in km.no.lower()
                or q in km.name.lower()
                or q in km.element.lower()
                or q in hab_names.lower()
            ):
                continue
            rows_data.append((km, rec, owned, completed, missing, hab_names))

        c_unowned = "#8fa5c9" if is_dark else "#64748b"
        c_done = "#38d996" if is_dark else "#059669"
        c_missing = "#fbbf24" if is_dark else "#d97706"
        c_pending = "#4ad6ee" if is_dark else "#2563eb"
        c_hab = "#5ce1e6" if is_dark else "#0284c7"
        c_hab_none = "#6f85ab" if is_dark else "#94a3b8"

        self.tbl_dex.setUpdatesEnabled(False)
        try:
            self.tbl_dex.setRowCount(len(rows_data))
            for r_idx, (km, rec, owned, completed, missing, hab_names) in enumerate(rows_data):
                it_no = QTableWidgetItem(f"NO.{km.no}")
                it_no.setData(Qt.ItemDataRole.UserRole, km.no)
                it_name = QTableWidgetItem(self._get_kibo_icon(km), km.name)
                it_role = QTableWidgetItem(f"{km.element} · {km.role}")

                if not owned:
                    st_txt, color = "未获取", c_unowned
                elif completed:
                    st_txt, color = "已刷满 ✔", c_done
                elif missing:
                    st_txt, color = "小屋暂缺", c_missing
                else:
                    st_txt, color = "待刷取", c_pending
                it_st = QTableWidgetItem(st_txt)
                it_st.setForeground(QColor(color))

                casts_txt = f"{rec.get('current_casts', 0)} / {target}" if owned else "-"
                pages = rec.get("box_pages") or []
                pages_txt = f"第 {','.join(map(str, pages))} 屋" if pages else "-"
                it_hab = QTableWidgetItem(f"📍 {hab_names}" if hab_names else "-")
                it_hab.setForeground(QColor(c_hab if hab_names else c_hab_none))
                rw = rec.get("reward_progress") or {}
                rw_txt = f"{rw.get('level', '-')} | {rw.get('potential', '-')} | {rw.get('bond', '-')}" if rw else "-"

                for c_idx, item in enumerate(
                    (
                        it_no,
                        it_name,
                        it_role,
                        it_st,
                        QTableWidgetItem(casts_txt),
                        QTableWidgetItem(pages_txt),
                        it_hab,
                        QTableWidgetItem(rw_txt),
                    )
                ):
                    self.tbl_dex.setItem(r_idx, c_idx, item)
        finally:
            self.tbl_dex.setUpdatesEnabled(True)

    def closeEvent(self, event) -> None:
        self._closed_event.set()
        self.runtime.stop_task()
        super().closeEvent(event)
