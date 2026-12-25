"""
游戏客户端路径多源自动检测、进程拉起与自动点击标题画面进入大世界任务 (`LaunchGameTask`)。

核心能力：
1. **五源瀑布流客户端路径自动检测 (`detect_game_exe_path`)**：
   - 官方注册表 `HKCU\\Software\\AzurPromilia\\*` (`Path` + `Exe`)；
   - Unity 引擎日志 `%USERPROFILE%\\AppData\\LocalLow\\manjuu\\AzurPromilia\\Player.log`；
   - Windows `MuiCache` 与 `AppCompatFlags` 运行历史缓存；
   - Windows 卸载注册表 (`HKLM` / `WOW6432Node` / `HKCU` `Uninstall`)；
   - 桌面/开始菜单快捷方式及各盘符常见安装目录 (`<Drive>:\\AzurPromilia\\AzurPromilia_Game\\AzurPromilia.exe`)。
2. **智能路径归一 (`resolve_game_exe_path`)**：
   - 无论用户选的是 `AzurPromilia.exe`、`launcher.exe`、游戏根目录还是桌面 `.lnk` 快捷方式，均优先自动解析为真实存在的 `AzurPromilia.exe` 直连客户端（若仅存在启动器则兼容拉起启动器并自动点击「开始游戏」）。
3. **全流程自动进入大世界 (`LaunchGameTask`)**：
   - 自动拉起客户端并等待 `UnityWndClass` 窗口就绪；
   - 识别过场加载、标题画面 (`pagePlatformLogin`「点击进入」/ 闪烁提示期底部版号与适龄提示) 并点击进入；
   - 自动消解进服后的月卡领取、游戏公告等登录弹窗，直至稳定抵达大世界（或家园场景）；
   - 安全边界：若检测到账号登录失效（需输手机号/密码/验证码）或服务器停服维护/强制更新，立即中止并给出清晰中文指引，绝不在登录框上盲目乱点。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Callable, Optional
import winreg

import win32con

from engine.box import Box, FramePacket, Point
from engine.capture import ClientGeometry, WNDENUMPROC, WindowCapture
from engine.runner import NodeOutcome, NodeTask, TaskContext, operation_node
from engine.timer import GameStuckError, Timer
from engine.ui_log import ui_log
from game.pages import BTN_TOP_RIGHT_CLOSE, is_loading_transition_1080, return_to_world_or_homeland

logger = logging.getLogger("azur.launch_game")

GAME_EXE_NAME = "AzurPromilia.exe"
LAUNCHER_EXE_NAME = "launcher.exe"

# 标题画面明确「开始旅程 / 点击进入」引导词
TITLE_ENTER_KEYWORDS: tuple[str, ...] = (
    "开始旅程",
    "开启旅程",
    "点击进入",
    "进入游戏",
    "点击空白",
    "点击任意",
    "点击屏幕",
    "开始游戏",
    "CLICKTO",
    "TOUCHTO",
)

# 标题画面常驻底部版号/忠告/右上功能特征词（应对「点击进入」文字呼吸淡出帧）
TITLE_FOOTER_KEYWORDS: tuple[str, ...] = (
    "适龄提示",
    "抵制不良游戏",
    "拒绝盗版游戏",
    "自我保护",
    "谨防受骗",
    "著作权人",
    "审批文号",
    "出版物号",
    "健康游戏忠告",
    "网络游戏",
    "CADPA",
)

# 账号未登录/登录态过期拦截词（遇到时立即友好提示用户手动登录，绝不乱点）
LOGIN_REQUIRED_KEYWORDS: tuple[str, ...] = (
    "请输入手机号",
    "输入手机号",
    "请输入账号",
    "请输入密码",
    "获取验证码",
    "短信登录",
    "密码登录",
    "扫码登录",
    "实名认证",
)

# 停服维护/客户端强更拦截词
MAINTENANCE_KEYWORDS: tuple[str, ...] = (
    "服务器维护",
    "停服维护",
    "维护中",
    "前往下载最新",
    "客户端需要更新",
    "版本过低",
)


def _extract_exe_from_lnk_bytes(lnk_path: Path) -> Optional[Path]:
    """无需 COM 依赖，直接从 Windows `.lnk` 二进制结构中提取内嵌本地 `.exe` 路径。"""
    try:
        raw = lnk_path.read_bytes()
    except Exception:
        return None

    candidates: list[str] = []
    # 1. UTF-16LE 路径扫描
    try:
        u16 = raw.decode("utf-16le", errors="ignore")
        candidates.extend(re.findall(r"[A-Za-z]:\\[^\x00-\x1f\"<>|*?]{3,220}?\.exe", u16, flags=re.IGNORECASE))
    except Exception:
        pass
    # 2. GBK / ANSI 路径扫描
    try:
        ansi = raw.decode("gbk", errors="ignore")
        candidates.extend(re.findall(r"[A-Za-z]:\\[^\x00-\x1f\"<>|*?]{3,220}?\.exe", ansi, flags=re.IGNORECASE))
    except Exception:
        pass

    for c in reversed(candidates):
        p = Path(c)
        if p.is_file():
            return p
    return None


def _read_azur_registry_game_exe() -> Optional[Path]:
    """读取蛮啾官方启动器写入的 `HKCU\\Software\\AzurPromilia\\<channel>` 真实游戏本体路径。"""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\AzurPromilia") as root_key:
            sub_count = winreg.QueryInfoKey(root_key)[0]
            for idx in range(sub_count):
                sub_name = winreg.EnumKey(root_key, idx)
                try:
                    with winreg.OpenKey(root_key, sub_name) as sub_key:
                        vals: dict[str, str] = {}
                        for v_idx in range(winreg.QueryInfoKey(sub_key)[1]):
                            vn, vv, _ = winreg.EnumValue(sub_key, v_idx)
                            if isinstance(vv, str):
                                vals[vn] = vv
                        game_dir = vals.get("Path", "").strip()
                        exe_name = vals.get("Exe", GAME_EXE_NAME).strip() or GAME_EXE_NAME
                        if game_dir:
                            candidate = Path(game_dir) / exe_name
                            if candidate.is_file():
                                return candidate.resolve()
                except Exception:
                    continue
    except Exception:
        pass
    return None


def _version_tuple_from_dir(path: Path) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", path.parent.name)]
    return tuple(nums) if nums else (0,)


def _find_companion_launcher(path: Path) -> Optional[Path]:
    """
    在给定路径（`AzurPromilia.exe`、`AzurPromilia_Game`、安装根目录或 `<ver>\\launcher.exe`）附近定位官方启动器 `launcher.exe`。
    《蓝色星原：旅谣》客户端直接启动会因缺少启动器会话 (`LaunchOptionStart`) 在 4 秒后自动退出，因此存在官方启动器时必须优先通过 `launcher.exe` 启动。
    """
    if path.is_file() and path.name.lower() == LAUNCHER_EXE_NAME.lower():
        return path.resolve()

    roots: list[Path] = []
    cur = path if path.is_dir() else path.parent
    for _ in range(3):
        if cur and cur not in roots:
            roots.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent

    candidates: list[Path] = []
    for base in roots:
        if not base.is_dir():
            continue
        direct = base / LAUNCHER_EXE_NAME
        if direct.is_file():
            candidates.append(direct.resolve())
        try:
            for sub_launcher in base.glob(f"*/{LAUNCHER_EXE_NAME}"):
                if sub_launcher.is_file():
                    candidates.append(sub_launcher.resolve())
        except Exception:
            pass

    if not candidates:
        return None
    candidates.sort(key=_version_tuple_from_dir, reverse=True)
    return candidates[0]


def resolve_game_exe_path(raw_path: str | Path | None) -> Optional[Path]:
    """
    将用户配置或外部探测到的路径归一化为有效启动入口路径：
    - 若安装目录内存在官方启动器 `<version>\\launcher.exe`，优先归一为 `launcher.exe`（满足游戏 SDK 启动会话校验）；
    - 若不存在启动器（如独立测试包），回退到 `AzurPromilia.exe`。
    """
    if not raw_path:
        return None
    cleaned = str(raw_path).strip().strip('"').strip("'")
    if not cleaned:
        return None
    # 剥离可能附带的命令行参数（如 `"D:\AzurPromilia\1.0.2.2\launcher.exe" source=2`）
    m_exe = re.match(r"^([A-Za-z]:[\\/].*?\.(?:exe|lnk))\b", cleaned, flags=re.IGNORECASE)
    p = Path(m_exe.group(1) if m_exe else cleaned)

    if p.suffix.lower() == ".lnk" and p.is_file():
        target = _extract_exe_from_lnk_bytes(p)
        if target is not None:
            p = target

    if p.is_file():
        companion_launcher = _find_companion_launcher(p)
        if companion_launcher is not None:
            return companion_launcher
        if p.name.lower() == GAME_EXE_NAME.lower():
            return p.resolve()
        for base in (p.parent, p.parent.parent):
            direct = base / GAME_EXE_NAME
            if direct.is_file():
                return direct.resolve()
            nested = base / "AzurPromilia_Game" / GAME_EXE_NAME
            if nested.is_file():
                return nested.resolve()
        if p.suffix.lower() == ".exe" and "uninstall" not in p.name.lower():
            return p.resolve()
        return None

    if p.is_dir():
        companion_launcher = _find_companion_launcher(p)
        if companion_launcher is not None:
            return companion_launcher
        for rel in (
            Path(GAME_EXE_NAME),
            Path("AzurPromilia_Game") / GAME_EXE_NAME,
        ):
            cand = p / rel
            if cand.is_file():
                return cand.resolve()

    return None


def _detect_from_unity_player_log(home_dir: Optional[Path] = None) -> Optional[Path]:
    base = (home_dir or Path.home()) / "AppData" / "LocalLow" / "manjuu" / "AzurPromilia"
    for log_name in ("Player.log", "Player-prev.log"):
        f = base / log_name
        if not f.is_file():
            continue
        try:
            with f.open("r", encoding="utf-8", errors="ignore") as fh:
                head = fh.read(8192)
            m = re.search(r"([A-Za-z]:[\\/][^\r\n]*?)[\\/]AzurPromilia_Data\b", head, flags=re.IGNORECASE)
            if m:
                cand = Path(m.group(1)) / GAME_EXE_NAME
                if cand.is_file():
                    return cand.resolve()
        except Exception:
            continue
    return None


def _detect_from_shell_caches() -> Optional[Path]:
    cache_keys = (
        r"SOFTWARE\Classes\Local Settings\Software\Microsoft\Windows\Shell\MuiCache",
        r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\AppCompatFlags\Compatibility Assistant\Store",
    )
    launcher_fallback: Optional[Path] = None
    for sub in cache_keys:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub) as k:
                count = winreg.QueryInfoKey(k)[1]
                for idx in range(count):
                    vn, _, _ = winreg.EnumValue(k, idx)
                    vn_low = str(vn).lower()
                    if "azurpromilia.exe" in vn_low:
                        m = re.match(r"^([A-Za-z]:\\.*?AzurPromilia\.exe)", str(vn), flags=re.IGNORECASE)
                        if m:
                            resolved = resolve_game_exe_path(m.group(1))
                            if resolved is not None and resolved.name.lower() == GAME_EXE_NAME.lower():
                                return resolved
                    elif "azurpromilia" in vn_low and "launcher.exe" in vn_low and launcher_fallback is None:
                        m = re.match(r"^([A-Za-z]:\\.*?launcher\.exe)", str(vn), flags=re.IGNORECASE)
                        if m:
                            launcher_fallback = resolve_game_exe_path(m.group(1))
        except Exception:
            continue
    return launcher_fallback


def _detect_from_uninstall_registry() -> Optional[Path]:
    roots = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, sub in roots:
        try:
            with winreg.OpenKey(hive, sub) as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    sk_name = winreg.EnumKey(k, i)
                    try:
                        with winreg.OpenKey(k, sk_name) as sk:
                            vals: dict[str, str] = {}
                            for j in range(winreg.QueryInfoKey(sk)[1]):
                                vn, vv, _ = winreg.EnumValue(sk, j)
                                if isinstance(vv, str):
                                    vals[vn] = vv
                            blob = f"{sk_name} {vals.get('DisplayName', '')} {vals.get('InstallLocation', '')}".lower()
                            if not any(kw in blob for kw in ("azurpromilia", "蓝色星原")):
                                continue
                            for key_field in ("InstallLocation", "DisplayIcon"):
                                resolved = resolve_game_exe_path(vals.get(key_field, ""))
                                if resolved is not None:
                                    return resolved
                    except Exception:
                        continue
        except Exception:
            continue
    return None


def _detect_from_shortcuts_and_drives() -> Optional[Path]:
    shortcut_roots = [
        Path.home() / "Desktop",
        Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "Desktop",
        Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / r"Microsoft\Windows\Start Menu\Programs",
    ]
    for d in shortcut_roots:
        if not d.is_dir():
            continue
        try:
            for lnk in d.rglob("*.lnk"):
                if any(k in lnk.name.lower() for k in ("蓝色星原", "星原", "azurpromilia", "azur promilia")):
                    resolved = resolve_game_exe_path(lnk)
                    if resolved is not None:
                        return resolved
        except Exception:
            continue

    try:
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
    except Exception:
        bitmask = 0
    for idx in range(26):
        if not (bitmask & (1 << idx)):
            continue
        drive = f"{chr(ord('A') + idx)}:\\"
        for rel in (
            r"AzurPromilia\AzurPromilia_Game\AzurPromilia.exe",
            r"Games\AzurPromilia\AzurPromilia_Game\AzurPromilia.exe",
            r"Program Files\AzurPromilia\AzurPromilia_Game\AzurPromilia.exe",
            r"Program Files (x86)\AzurPromilia\AzurPromilia_Game\AzurPromilia.exe",
        ):
            cand = Path(drive) / rel
            if cand.is_file():
                return cand.resolve()
    return None


def detect_game_exe_path() -> Optional[Path]:
    """按优先级自动探测本机《蓝色星原：旅谣》启动入口路径（存在官方 `launcher.exe` 时自动归一为启动器）。"""
    for detector in (
        _read_azur_registry_game_exe,
        _detect_from_unity_player_log,
        _detect_from_shell_caches,
        _detect_from_uninstall_registry,
        _detect_from_shortcuts_and_drives,
    ):
        found = detector()
        if found is not None and found.is_file():
            resolved = resolve_game_exe_path(found)
            return resolved if (resolved is not None and resolved.is_file()) else found
    return None


def start_game_executable(exe_path: Path) -> None:
    """在客户端所在目录下拉起启动器或游戏进程（优先走系统 ShellExecuteW，兼容 UAC 提权清单与托盘单实例唤醒）。"""
    if not exe_path.is_file():
        raise FileNotFoundError(f"游戏客户端文件不存在：{exe_path}")
    args = "source=2" if exe_path.name.lower() == LAUNCHER_EXE_NAME.lower() else None
    ret = ctypes.windll.shell32.ShellExecuteW(
        None,
        "open",
        str(exe_path),
        args,
        str(exe_path.parent),
        win32con.SW_SHOWNORMAL,
    )
    if int(ret) == 5:
        # 非管理员态拉起带 requireAdministrator 清单的 launcher.exe 时自动请求 runas 提权
        ret = ctypes.windll.shell32.ShellExecuteW(
            None,
            "runas",
            str(exe_path),
            args,
            str(exe_path.parent),
            win32con.SW_SHOWNORMAL,
        )
    if int(ret) <= 32:
        cmd = [str(exe_path)] + (["source=2"] if args else [])
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(cmd, cwd=str(exe_path.parent), creationflags=creationflags, close_fds=True)


def find_launcher_window() -> Optional[ClientGeometry]:
    """检测官方 Electron 启动器窗口（支持按窗口标题或 `launcher.exe` 进程归属识别，并自动恢复最小化启动器窗口）。"""
    import psutil

    user32 = ctypes.windll.user32
    found: list[ClientGeometry] = []
    title_keywords = ("蓝色星原", "azurpromilia", "azur promilia")
    launcher_pids: set[int] = set()
    try:
        for proc in psutil.process_iter(["pid", "name"]):
            pname = (proc.info.get("name") or "").lower()
            if pname in ("launcher.exe", "fdlauncher.exe"):
                launcher_pids.add(int(proc.info["pid"]))
    except Exception:
        pass

    def _cb(hwnd: int, _: int) -> bool:
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            cls_name = WindowCapture._get_window_class_name(hwnd)
            if cls_name == "UnityWndClass" or not cls_name.startswith("Chrome_WidgetWin"):
                return True
            pid = ctypes.wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            title = WindowCapture._safe_get_window_title(hwnd).strip()
            t_low = title.lower()
            is_launcher_proc = int(pid.value) in launcher_pids
            has_azur_title = any(k in t_low for k in title_keywords) and not any(
                b in t_low for b in ("edge", "chrome", "bilibili", "github", "wiki")
            )
            if not (is_launcher_proc or has_azur_title):
                return True
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, win32con.SW_RESTORE)
            geom = WindowCapture.get_geometry(hwnd, title or "蓝色星原启动器")
            if geom is not None and geom.width >= 600 and geom.height >= 400:
                found.append(geom)
        except Exception:
            pass
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return found[0] if found else None


def classify_startup_ocr_texts(texts: list[str]) -> str:
    """
    根据当前画面 OCR 文本集合分类启动阶段：
    返回 `'login_required'` | `'maintenance'` | `'daily_popup_blank'` | `'announcement_popup'` | `'title_prompt'` | `'title_footer'` | `'unknown'`。
    """
    joined = " ".join(texts).replace(" ", "")
    joined_upper = joined.upper()
    if not joined:
        return "unknown"

    if any(kw in joined for kw in LOGIN_REQUIRED_KEYWORDS):
        return "login_required"
    if any(kw in joined for kw in MAINTENANCE_KEYWORDS):
        return "maintenance"
    if any(kw in joined for kw in ("游戏公告", "活动公告", "系统公告")):
        return "announcement_popup"
    if any(kw in joined for kw in ("点击空白处关闭", "点击空白处继续", "获得物品", "今日已领取")):
        return "daily_popup_blank"
    if any(kw in joined_upper for kw in TITLE_ENTER_KEYWORDS):
        return "title_prompt"
    if any(kw in joined_upper for kw in TITLE_FOOTER_KEYWORDS):
        return "title_footer"
    return "unknown"


def is_on_title_screen(frame: FramePacket, matcher) -> bool:
    """快速检测已打开的游戏窗口是否正停留在登录标题画面（左上角 AppVer/ResVer 或底部「开始旅程」/版号区）。"""
    for probe_box in (
        Box(0.01, 0.01, 0.36, 0.11, name="title_appver_probe"),
        Box(0.30, 0.74, 0.70, 0.90, name="title_enter_probe"),
        Box(0.01, 0.85, 0.82, 0.99, name="title_footer_probe"),
    ):
        dets = matcher.ocr_box(frame, probe_box)
        joined = "".join(d.normalized_text for d in dets if d.score >= 0.52).replace(" ", "").upper()
        if not joined:
            continue
        if "APPVER" in joined or "RESVER" in joined:
            return True
        if any(kw in joined for kw in TITLE_ENTER_KEYWORDS):
            return True
        if any(kw in joined for kw in TITLE_FOOTER_KEYWORDS):
            return True
    return False


class LaunchGameTask(NodeTask):
    """未开游戏时自动拉起《蓝色星原：旅谣》并点击标题画面直至进入大世界。"""

    task_name = "launch_game"

    def __init__(
        self,
        ctx: TaskContext,
        *,
        on_path_detected: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.on_path_detected = on_path_detected
        super().__init__(ctx)

    def _resolve_target_exe(self) -> Path:
        configured = str(self.ctx.config.get("game_exe_path") or "").strip()
        exe = resolve_game_exe_path(configured) if configured else None
        if exe is None:
            exe = detect_game_exe_path()
            if exe is not None and self.on_path_detected is not None:
                try:
                    self.on_path_detected(str(exe))
                except Exception:
                    pass
        if exe is None or not exe.is_file():
            raise RuntimeError(
                "未能自动检测到《蓝色星原：旅谣》客户端路径，请在「设置与工具 → 游戏启动设置」中手动选择 AzurPromilia.exe。"
            )
        return exe

    def _try_advance_launcher_window(self, geom: ClientGeometry) -> None:
        from engine.input import MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

        try:
            ctypes.windll.user32.BringWindowToTop(geom.hwnd)
            ctypes.windll.user32.SetForegroundWindow(geom.hwnd)
        except Exception:
            pass
        self.ctx.sleep(0.25)
        refreshed = WindowCapture.get_geometry(geom.hwnd, geom.title) or geom
        raw = WindowCapture._grab_print_window(refreshed)
        if raw is None:
            raw, _ = self.ctx.capture._grab_desktop(refreshed)
        if raw is None or raw.size == 0:
            return
        pkt = FramePacket(native=raw, client_left=refreshed.left, client_top=refreshed.top)
        dets = self.ctx.matcher.ocr_box(pkt, Box(0.35, 0.50, 0.99, 0.98, name="launcher_action_area"))
        texts = [d.normalized_text.replace(" ", "") for d in dets if d.score >= 0.56]
        if any(any(w in t for w in ("正在启动", "启动中", "校验中", "检查中", "游戏运行中")) for t in texts):
            return
        for d in dets:
            if d.score < 0.56:
                continue
            clean = d.normalized_text.replace(" ", "")
            if any(k in clean for k in ("更新游戏", "下载游戏", "继续下载", "游戏修复", "版本更新")):
                raise GameStuckError(f"检测到启动器按钮为「{clean}」，请先完成客户端更新后再启动助手任务。")
            if any(k in clean for k in ("开始游戏", "启动游戏", "进入游戏")):
                cx, cy = d.box.sample_click_pixels(pkt.native_width, pkt.native_height, jitter=False)
                sx, sy = refreshed.left + cx, refreshed.top + cy
                if not getattr(self.ctx.input, "dry_run", False):
                    self.ctx.input._fast_human_glide(sx, sy)
                    self.ctx.sleep(0.03)
                    self.ctx.input._send_mouse_flags(MOUSEEVENTF_LEFTDOWN, sx, sy)
                    self.ctx.sleep(0.05)
                    self.ctx.input._send_mouse_flags(MOUSEEVENTF_LEFTUP, sx, sy)
                logger.info("已在官方启动器窗口点击「%s」(%d, %d)。", clean, sx, sy)
                ui_log("已在官方启动器点击「开始游戏」，等待校验并启动游戏窗口...")
                return

    @operation_node("ensure_process_started", timeout_sec=110.0, max_retries=1, is_start=True)
    def ensure_process_started(self) -> NodeOutcome:
        geom = self.ctx.capture.find_window(include_minimized=True)
        if geom is not None:
            if geom.is_minimized:
                self.ctx.capture.ensure_foreground(settle_sec=0.45)
            return NodeOutcome.next("wait_and_enter_overworld")

        exe_path = self._resolve_target_exe()
        logger.info("未检测到游戏窗口，正在自动拉起客户端: %s", exe_path)
        ui_log(f"未检测到运行中的游戏，正在启动客户端：{exe_path.name}...")
        self.ctx.emit_status("启动游戏", f"正在拉起 {exe_path.name}，等待游戏窗口出现...")
        start_game_executable(exe_path)

        wait_timer = Timer(95.0, count=20).start()
        launcher_click_cd = Timer(4.0, count=2)
        while not wait_timer.reached():
            self.ctx.check_stop()
            geom = self.ctx.capture.find_window(include_minimized=True)
            if geom is not None:
                if geom.is_minimized:
                    self.ctx.capture.ensure_foreground(settle_sec=0.50)
                logger.info("检测到游戏主窗口已创建: %s (%dx%d)", geom.title, geom.width, geom.height)
                ui_log("游戏窗口已启动，正在等待加载标题画面并进入大世界...")
                return NodeOutcome.next("wait_and_enter_overworld")

            # 兼容用户选择了 launcher.exe 或客户端唤醒了官方启动器的情况
            if launcher_click_cd.reached():
                l_geom = find_launcher_window()
                if l_geom is not None:
                    self._try_advance_launcher_window(l_geom)
                    launcher_click_cd.reset()

            self.ctx.sleep(1.0)

        return NodeOutcome.fail("拉起客户端后等待《蓝色星原：旅谣》游戏窗口超时（95秒），请检查游戏是否需要更新。")

    @operation_node("wait_and_enter_overworld", timeout_sec=210.0, max_retries=1)
    def wait_and_enter_overworld(self) -> NodeOutcome:
        hk_esc = str(self.ctx.config.get("hotkeys", {}).get("pause_or_back", "esc"))
        timer = Timer(195.0, count=25).start()
        ocr_cd = Timer(1.3, count=1)
        enter_click_cd = Timer(2.5, count=1)
        overworld_streak = 0
        homeland_ping_streak = 0
        missing_window_streak = 0
        clicked_title_enter = False
        logged_title_click = False

        while not timer.reached():
            self.ctx.check_stop()
            geom = self.ctx.capture.find_window(include_minimized=True)
            if geom is None:
                missing_window_streak += 1
                if missing_window_streak >= 12:
                    return NodeOutcome.fail(
                        "游戏窗口在启动后意外退出（《蓝色星原：旅谣》必须经由官方启动器 launcher.exe 启动），请在设置页确认路径指向官方启动器或游戏根目录。"
                    )
                self.ctx.sleep(1.0)
                continue
            missing_window_streak = 0
            if geom.is_minimized:
                self.ctx.capture.ensure_foreground(settle_sec=0.45)

            frame = self.ctx.grab()

            # 1. 处理标准全局弹窗（升级弹窗、增益横幅等）
            if self.ctx.navigator.handle_popups(self.ctx, frame):
                overworld_streak = 0
                self.ctx.sleep(0.35)
                continue

            # 2. 检查是否已进入大世界或游戏内菜单
            page = self.ctx.navigator.detect_page_name(frame, self.ctx.matcher)
            if page == "OVERWORLD":
                overworld_streak += 1
                if overworld_streak >= 2:
                    logger.info("已稳定识别到大世界主界面 (OVERWORLD)。")
                    ui_log("已成功进入游戏大世界！")
                    self.ctx.emit_status("已进入大世界", "游戏加载完成，准备开始执行任务...")
                    return NodeOutcome.done("已进入大世界")
                self.ctx.sleep(0.55)
                continue
            overworld_streak = 0

            if page != "UNKNOWN":
                # 已在游戏内某一级菜单（如主菜单/编队/图鉴），安全退回主场景即可
                return_to_world_or_homeland(self.ctx, timeout_sec=25.0)
                ui_log("已成功进入游戏场景！")
                return NodeOutcome.done("已返回游戏主场景")

            # 3. 过场黑屏/白屏/插画加载中：耐心等待，绝不误点
            if is_loading_transition_1080(frame):
                homeland_ping_streak = 0
                self.ctx.emit_status(
                    "加载游戏中",
                    "正在进入大世界场景，等待地图加载完成..." if clicked_title_enter else "正在加载游戏启动画面...",
                )
                self.ctx.sleep(0.85)
                continue

            if not ocr_cd.reached():
                self.ctx.sleep(0.30)
                continue
            ocr_cd.reset()

            # 4. 按需原生分辨率 OCR 判别标题画面、账号登录框、维护提示与每日登录弹窗
            dets = self.ctx.matcher.ocr_box(frame, Box(0.02, 0.12, 0.98, 0.99, name="startup_full_scan"))
            valid_dets = [d for d in dets if d.score >= 0.55]
            texts = [d.normalized_text for d in valid_dets]
            stage = classify_startup_ocr_texts(texts)

            if stage == "login_required":
                raise RuntimeError("检测到游戏处于账号登录界面，请先手动登录一次账号（后续启动将自动免密进入）。")
            if stage == "maintenance":
                raise RuntimeError("检测到游戏正在停服维护或需要更新客户端，请完成后再试。")

            if stage == "announcement_popup":
                logger.info("检测到游戏内公告弹窗，自动关闭...")
                self.ctx.click(
                    BTN_TOP_RIGHT_CLOSE,
                    name="close_login_announcement",
                    frame=frame,
                    interval=1.5,
                    jitter=False,
                    post_delay=0.65,
                )
                continue

            if stage == "daily_popup_blank":
                logger.info("检测到每日登录奖励/月卡提示，点击底部空白处继续...")
                self.ctx.click(
                    Point(0.50, 0.90, name="dismiss_daily_login_popup"),
                    name="dismiss_daily_login_popup",
                    frame=frame,
                    interval=1.5,
                    post_delay=0.65,
                )
                continue

            if stage in ("title_prompt", "title_footer"):
                homeland_ping_streak = 0
                self.ctx.emit_status("进入游戏", "已到达标题画面，正在点击进入大世界...")
                if enter_click_cd.reached():
                    click_target: Box | Point = Point(0.50, 0.82, name="title_screen_enter")
                    if stage == "title_prompt":
                        for d in valid_dets:
                            clean_u = d.normalized_text.replace(" ", "").upper()
                            if any(kw in clean_u for kw in TITLE_ENTER_KEYWORDS) and 0.15 <= d.box.center.x <= 0.85:
                                click_target = d.box
                                break
                    self.ctx.click(click_target, name="click_title_enter_game", frame=frame, post_delay=0.80)
                    enter_click_cd.reset()
                    clicked_title_enter = True
                    if not logged_title_click:
                        logged_title_click = True
                        ui_log("已到达游戏标题画面，正在点击进入大世界...")
                continue

            # 5. 兼容玩家上次下线位置位于「家园」（无大世界右侧 3 角色 L 编队标，但左下角已出现实时网络延迟 `XXms`）
            if clicked_title_enter:
                _, ping_txt, ping_sc = self.ctx.matcher.ocr_line(frame, Box(0.005, 0.955, 0.11, 0.998, name="world_ping_ms"))
                if ping_sc >= 0.55 and re.search(r"\d+\s*m[s5]", ping_txt.lower()):
                    homeland_ping_streak += 1
                    if homeland_ping_streak >= 2:
                        logger.info("检测到标题点击后已建立实时延迟 (%s)，玩家已进入家园/大世界主场景。", ping_txt)
                        ui_log("已成功进入游戏场景！")
                        return NodeOutcome.done("已进入游戏主场景")
                    continue
                homeland_ping_streak = 0
                # 若存在未识别的全屏活动弹窗阻挡 HUD，尝试低频按一次 Esc 关闭弹窗
                self.ctx.press_key(hk_esc, name="startup_dismiss_unknown_modal", interval=5.5, post_delay=0.65)

        return NodeOutcome.fail("等待游戏进入大世界超时，请检查游戏画面是否停留在登录或更新弹窗。")
