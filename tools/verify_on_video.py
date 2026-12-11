"""读取参考录屏，在指定时间点校验画面识别结果。"""
from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from core.vision import ScreenState, VisionEngine  # noqa: E402


def get_frame_at(cap: cv2.VideoCapture, fps: float, sec: float):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"无法读取视频时间点 t={sec}s")
    return frame


def main() -> None:
    video_arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if video_arg:
        video_path = Path(video_arg)
    else:
        mp4s = list(ROOT_DIR.glob("*.mp4"))
        if not mp4s:
            raise FileNotFoundError("未找到演示 mp4 视频文件。")
        video_path = mp4s[0]

    print(f"输入视频={video_path}")
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    with TemporaryDirectory(prefix="azur-verify-") as temp_dir:
        vision = VisionEngine(ROOT_DIR, auto_sprite_dir=Path(temp_dir))
        _run_checks(cap, fps, vision)


def _run_checks(cap: cv2.VideoCapture, fps: float, vision: VisionEngine) -> None:

    passed = 0
    total = 0

    def check(cond: bool, desc: str) -> None:
        nonlocal passed, total
        total += 1
        status = "PASS" if cond else "FAIL"
        if cond:
            passed += 1
        print(f"  [{status}] {desc}")

    print("\n界面状态")
    state_cases = [
        (0.5, ScreenState.OVERWORLD),
        (2.5, ScreenState.ESC_MENU),
        (6.0, ScreenState.DEX_GRID),
        (10.0, ScreenState.DEX_DETAIL),
        (17.0, ScreenState.DEX_DETAIL),
        (34.0, ScreenState.TEAM_OVERVIEW),
        (37.0, ScreenState.TEAM_SLOT_VIEW),
        (40.0, ScreenState.KIBO_BOX_GRID),
        (70.0, ScreenState.TEAM_EXIT_DIALOG),
        (79.0, ScreenState.COMMISSION_PAGE),
        (85.0, ScreenState.STAGE_CARDS),
        (87.0, ScreenState.RIDU_HUB),
        (95.5, ScreenState.STAGE_PREP),
        (100.0, ScreenState.STAGE_PRESET_LIST),
        (109.0, ScreenState.DUNGEON_BUFF_BANNER),
        (110.5, ScreenState.DUNGEON_PRE_COMBAT),
        (113.2, ScreenState.DUNGEON_COMBAT),
        (124.5, ScreenState.DUNGEON_PAUSE),
    ]
    for sec, expected in state_cases:
        fr = get_frame_at(cap, fps, sec)
        got = vision.detect_screen_state(fr)
        check(got == expected, f"t={sec:5.1f}s -> 期望={expected.value}, 实测={got.value}")

    print("\n图鉴解锁状态与生态记录")
    fr_dex = get_frame_at(cap, fps, 6.0)
    cards = vision.scan_dex_grid_page(fr_dex)
    unlocked_nos = {c.no for c in cards if c.unlocked}
    locked_nos = {c.no for c in cards if not c.unlocked}
    check(len(cards) == 21, f"图鉴第一页识别卡片数 = {len(cards)} (期望 21)")
    check(
        {"3", "6", "9", "11A", "13A"}.issubset(locked_nos),
        f"未解锁卡片={sorted(locked_nos)}",
    )
    check(
        {"1", "2", "4", "5", "7", "8", "10", "12"}.issubset(unlocked_nos),
        f"已解锁卡片数={len(unlocked_nos)}",
    )

    p_done = vision.parse_dex_detail_progress(get_frame_at(cap, fps, 10.0))
    check(
        p_done is not None and p_done.no == "1" and p_done.name == "小芽狐" and p_done.is_completed,
        f"NO.1 小芽狐满格识别: {p_done}",
    )
    p_unfin = vision.parse_dex_detail_progress(get_frame_at(cap, fps, 17.0))
    check(
        p_unfin is not None and p_unfin.no == "4" and p_unfin.name == "焰哞哞" and not p_unfin.is_completed and p_unfin.current_casts == 0,
        f"NO.4 焰哞哞未满识别及词表纠错: {p_unfin}",
    )

    print("\n小屋卡片定位与属性面板识别")
    fr_box = get_frame_at(cap, fps, 40.0)
    for no_str, valid_slots in [
        ("1", {(0, 0), (0, 1)}),
        ("4", {(0, 3)}),
        ("7", {(0, 5), (0, 6)}),
    ]:
        meta = vision.kibos_by_no[no_str]
        cands = vision.find_kibo_in_box_page(fr_box, meta)
        top_slot = (cands[0][0], cands[0][1]) if cands else (-1, -1)
        check(
            top_slot in valid_slots,
            f"奇波小屋像素定位 NO.{no_str} {meta.name} -> 命中槽位 {top_slot}, 方法={cands[0][5] if cands else 'None'}",
        )

    for sec, exp_name in [(45.5, "小芽狐"), (60.0, "焰哞哞"), (65.0, "河狸仔")]:
        pop_meta = vision.read_kibo_popup_card_name(get_frame_at(cap, fps, sec))
        check(
            pop_meta is not None and pop_meta.name == exp_name,
            f"t={sec:4.1f}s 属性浮窗终审识别 -> 期望={exp_name}, 实测={pop_meta.name if pop_meta else None}",
        )

    print("\n副本技能就绪与冷却")
    q_cases = [
        (113.8, True, "1号角色进战 Q 满能就绪"),
        (114.6, False, "1号角色按 Q 后进入冷却"),
        (115.4, True, "切 2 号角色 Q 满能就绪"),
        (117.0, False, "2号角色按 Q 后进入冷却"),
        (118.6, True, "切 3 号角色 Q 满能就绪"),
        (120.2, False, "3号角色按 Q 后进入冷却"),
    ]
    for sec, exp_ready, label in q_cases:
        ready, ratio = vision.is_kibo_skill_q_ready(get_frame_at(cap, fps, sec))
        check(ready == exp_ready, f"t={sec:5.1f}s {label}: ready={ready} (bright_ratio={ratio:.3f})")

    cap.release()
    print(f"\n检查完成。通过={passed}/{total}")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
