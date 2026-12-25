"""
同步《蓝色星原：旅谣》公测奇波数据库（promilia.wiki）与可选像素精灵图（BWIKI）。
用法:
  python tools/sync_wiki_data.py                     # 从 promilia.wiki 拉取/更新 data/kibo_db.json
  python tools/sync_wiki_data.py --local-html PATH   # 从本地缓存 HTML 解析
  python tools/sync_wiki_data.py --download-sprites  # 低频拉取 BWIKI 原始解包 8 帧像素精灵图
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.matcher import write_image_unicode
from game.catalog import PROMILIA_PET_URL, _fetch_url_bytes, extract_pets_from_promilia_html

DATA_DIR = ROOT_DIR / "data"
SPRITE_DIR = ROOT_DIR / "assets" / "pixel_sprites"
THUMBS_DIR = ROOT_DIR / "assets" / "wiki_thumbs"


def download_bwiki_sprites_and_thumbs(pets: list[dict], delay_sec: float = 1.2) -> None:
    SPRITE_DIR.mkdir(parents=True, exist_ok=True)
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    for pet in pets:
        pid = str(pet["id"])
        out_file = SPRITE_DIR / f"{pid}.png"
        if not (out_file.exists() and out_file.stat().st_size > 500):
            api_url = "https://wiki.biligame.com/ap/api.php?" + urllib.parse.urlencode(
                {
                    "action": "query",
                    "titles": f"File:Tex_icon_pet_{pid}_sprite.png",
                    "prop": "imageinfo",
                    "iiprop": "url",
                    "format": "json",
                }
            )
            try:
                raw = _fetch_url_bytes(api_url, timeout=15.0).decode("utf-8", "ignore")
                if raw.startswith("{"):
                    pages = json.loads(raw).get("query", {}).get("pages", {})
                    img_url = None
                    for pv in pages.values():
                        if "missing" not in pv and pv.get("imageinfo"):
                            img_url = pv["imageinfo"][0].get("url")
                    if img_url:
                        img_bytes = _fetch_url_bytes(img_url, timeout=15.0)
                        if img_bytes.startswith(b"\x89PNG"):
                            out_file.write_bytes(img_bytes)
                            print(f"像素图已保存: NO.{pet['no']} {pet['name']} -> {pid}.png")
                    time.sleep(delay_sec)
            except Exception as exc:
                print(f"BWIKI 查询跳过 ({pid}): {exc}")

        if not out_file.exists():
            thumb_file = THUMBS_DIR / f"{pid}.png"
            thumb_url = str(pet.get("wiki_thumb") or "").strip()
            if thumb_url and not thumb_file.is_file():
                try:
                    raw_t = _fetch_url_bytes(thumb_url, timeout=15.0)
                    im = cv2.imdecode(np.frombuffer(raw_t, np.uint8), cv2.IMREAD_UNCHANGED)
                    if im is not None:
                        h, w = im.shape[:2]
                        scale = min(96.0 / max(1, w), 96.0 / max(1, h))
                        if scale < 1.0:
                            im = cv2.resize(
                                im,
                                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                                interpolation=cv2.INTER_AREA,
                            )
                        write_image_unicode(thumb_file, im)
                        print(f"官方缩略头像已保存: NO.{pet['no']} {pet['name']} -> wiki_thumbs/{pid}.png")
                except Exception as exc:
                    print(f"缩略头像下载跳过 ({pid}): {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="同步奇波图鉴元数据与像素模板")
    parser.add_argument("--local-html", type=str, default="", help="可选：使用本地缓存的 promilia.wiki/pet HTML")
    parser.add_argument("--download-sprites", action="store_true", help="同步缺失的 BWIKI 像素精灵图与 wiki_thumbs 头像")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.local_html and os.path.exists(args.local_html):
        html = Path(args.local_html).read_text(encoding="utf-8", errors="ignore")
    else:
        print(f"同步奇波图鉴: 来源={PROMILIA_PET_URL}")
        html = _fetch_url_bytes(PROMILIA_PET_URL, timeout=20.0).decode("utf-8", "ignore")

    pets = extract_pets_from_promilia_html(html)
    if not pets:
        raise RuntimeError("未能解析到奇波数据，请检查网络连接或页面结构。")

    out_json = DATA_DIR / "kibo_db.json"
    out_json.write_text(
        json.dumps({"version": "1.0.0.30", "count": len(pets), "pets": pets}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"奇波图鉴已写入: 文件={out_json} 记录数={len(pets)}")

    if args.download_sprites:
        download_bwiki_sprites_and_thumbs(pets)


if __name__ == "__main__":
    main()
