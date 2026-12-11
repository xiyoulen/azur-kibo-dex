"""星临图志助手的命令行入口，支持扫描、刷取和画面识别自检。"""
from __future__ import annotations

import argparse
import ctypes
import logging
import sys
import time
from pathlib import Path

from core.bot import AzurKiboBot
from core.input_ctrl import EmergencyStopException
from core.user_data import USER_DIR, load_user_config, prepare_user_data

ROOT_DIR = Path(__file__).resolve().parent


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def main() -> None:
    setup_logging()
    logger = logging.getLogger("main")

    parser = argparse.ArgumentParser(description="星临图志助手")
    parser.add_argument("--config", type=str, default=str(USER_DIR / "config.json"), help="配置文件路径")
    parser.add_argument("--target-casts", type=int, default=0, help="覆盖每只奇波的技能释放目标次数")
    parser.add_argument("--max-batches", type=int, default=0, help="限制刷取组数，每组最多 3 只奇波。0 表示不限")
    parser.add_argument("--scan-dex", action="store_true", help="仅扫描图鉴并保存记录")
    parser.add_argument("--retry-missing", action="store_true", help="清空小屋暂缺与家园占用标记，重新尝试查找")
    parser.add_argument("--reset-progress", action="store_true", help="清除本地图鉴缓存和扫描时间")
    parser.add_argument("--dry-run", action="store_true", help="仅测试窗口抓屏与界面状态识别，不发送任何键鼠输入")
    args = parser.parse_args()

    prepare_user_data()
    cfg_path = Path(args.config)
    config = load_user_config(cfg_path)
    if args.target_casts > 0:
        config["target_skill_casts"] = args.target_casts

    if not is_admin() and not args.dry_run:
        logger.warning(
            "助手以普通权限运行。若游戏以管理员权限运行，请用管理员终端启动助手。"
        )

    bot = AzurKiboBot(ROOT_DIR, config, dry_run=args.dry_run, user_dir=USER_DIR)

    if args.reset_progress:
        bot.dex_store.records.clear()
        bot.dex_store.dex_scan_completed = False
        bot.dex_store.last_scan_at = ""
        bot.dex_store.last_warehouse_scan_at = ""
        bot.dex_store.save()
        logger.info("已清除图鉴缓存和扫描时间。")
    elif args.retry_missing:
        for rec in bot.dex_store.records.values():
            rec["missing_in_box"] = False
            rec["pasture_only"] = False
        bot.dex_store.save()
        logger.info("已重置小屋暂缺和家园占用标记。")

    rect = bot.capture.find_game_window()
    if rect is None:
        logger.error("未检测到《蓝色星原：旅谣》游戏窗口，请先打开游戏并确保未最小化。")
        sys.exit(1)

    logger.info(
        "已定位游戏窗口。标题=%s 客户区=%dx%d 缩放=%.3fx%.3f",
        rect.title,
        rect.client_width,
        rect.client_height,
        rect.scale_x,
        rect.scale_y,
    )

    if args.dry_run:
        frame = bot.grab_frame()
        st = bot.vision.detect_screen_state(frame)
        logger.info("画面识别自检完成。界面=%s", st.value)
        return

    stop_keys = " / ".join(dict.fromkeys(key for key, _ in bot.ctrl.stop_vk_pairs))
    logger.info("任务启动倒计时。启动延时=3 秒 停止快捷键=%s", stop_keys)
    for seconds in range(3, 0, -1):
        logger.info("等待启动。剩余=%d 秒", seconds)
        time.sleep(1.0)

    try:
        if args.scan_dex:
            bot.scan_full_dex_catalog(skip_known_completed=True)
        else:
            bot.run(max_batches=args.max_batches)
    except EmergencyStopException as stop_exc:
        logger.warning("%s", stop_exc)
    except KeyboardInterrupt:
        bot.ctrl.release_all_keys()
        logger.warning("收到 Ctrl+C 中断，已释放所有按键并退出。")


if __name__ == "__main__":
    main()
