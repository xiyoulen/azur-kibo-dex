"""
前后台日志分层模块：
- 主界面「实时运行日志」仅展示通过 `ui_log()` 输出的清爽中文进度（`[HH:MM:SS] 中文说明`，无 `[INFO]`、无英文状态名、无 Python Traceback 堆栈）；
- 完整技术日志、页面跳转边、匹配得分及异常堆栈统一写入后台 `user_data/logs/runtime.log`。
"""
from __future__ import annotations

from collections import deque
import logging
import re
import time

UI_LOGGER_NAME = "azur.ui"
ui_logger = logging.getLogger(UI_LOGGER_NAME)

# 已知内部英文页面/弹窗代号 -> 中文界面名映射（用于兜底净化异常提示中的英文节点名）
_INTERNAL_TOKEN_TO_CN: dict[str, str] = {
    "OVERWORLD": "大世界",
    "ESC_MENU": "主菜单",
    "DEX_GRID": "星临图志列表",
    "DEX_DETAIL": "星临图志详情页",
    "TEAM_OVERVIEW": "编队总览页",
    "TEAM_QUICK": "快捷编队页",
    "TEAM_PRESET_LIST": "预设编队列表",
    "COMMISSION_PAGE": "委托页",
    "RIDU_HUB": "日渡尘影主页",
    "STAGE_CARDS": "塑流圜影选关页",
    "STAGE_PREP": "关卡准备页",
    "STAGE_PRESET_LIST": "关卡预设小队列表",
    "DUNGEON_PRE_COMBAT": "副本起点",
    "DUNGEON_COMBAT": "副本战斗画面",
    "DUNGEON_PAUSE": "副本暂停菜单",
    "DUNGEON_RESULTS": "副本结算页",
    "DUNGEON_DEFEAT": "挑战失败页",
    "LOADING": "加载画面",
    "UNKNOWN": "未识别画面",
    "buff_banner": "增益横幅",
    "dialog_confirm_start": "确认弹窗",
    "level_up_modal": "升级提示框",
}

_TOKEN_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in _INTERNAL_TOKEN_TO_CN) + r")\b")


def sanitize_user_text(text: str) -> str:
    """剥离面向用户的消息中可能残留的内部节点前缀、英文状态枚举与多行堆栈。"""
    if not text:
        return ""
    first_line = str(text).strip().splitlines()[0].strip()
    # 剥离 NodeTask 包装的 `节点「english_node_name」失败: ` 前缀
    first_line = re.sub(r"^节点「[A-Za-z0-9_]+」(?:失败|执行超时)\s*[:：]?\s*", "", first_line)
    first_line = re.sub(r"^任务\s+[A-Za-z0-9_]+\s+", "当前任务", first_line)
    first_line = _TOKEN_RE.sub(lambda m: _INTERNAL_TOKEN_TO_CN.get(m.group(1), m.group(1)), first_line)
    return first_line.strip()


def format_clean_user_error(exc: BaseException) -> str:
    """将异常对象转换为单行简洁中文提示（绝不携带 Python Traceback 堆栈或英文内部节点名）。"""
    msg = sanitize_user_text(str(exc))
    if not msg:
        return "执行过程中出现异常，详情可点击左下角「导出日志」排查。"
    return msg


class UserLogBuffer(logging.Handler):
    """仅订阅 `azur.ui` 的前端清爽中文日志环形缓冲区（格式固定为 `[HH:MM:SS] 中文进度`）。"""

    def __init__(self, maxlen: int = 300) -> None:
        super().__init__(level=logging.INFO)
        self.lines: deque[str] = deque(maxlen=maxlen)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            clean = sanitize_user_text(record.getMessage())
            if not clean:
                return
            ts = time.strftime("%H:%M:%S", time.localtime(record.created))
            self.lines.append(f"[{ts}] {clean}")
        except Exception:
            pass


def ui_log(message: str) -> None:
    """向主界面实时日志框输出一条清爽中文人话进度（同时自动透传记录至后台 `runtime.log`）。"""
    clean = sanitize_user_text(message)
    if clean:
        ui_logger.info("%s", clean)
