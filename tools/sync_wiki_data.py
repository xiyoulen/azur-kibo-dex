"""
同步《蓝色星原：旅谣》公测奇波数据库（promilia.wiki）与可选像素精灵图（BWIKI）。
用法:
  python tools/sync_wiki_data.py                     # 从 promilia.wiki 拉取/更新 data/kibo_db.json (215只奇波)
  python tools/sync_wiki_data.py --local-html PATH   # 从本地缓存 HTML 解析
  python tools/sync_wiki_data.py --download-sprites  # 低频拉取 BWIKI 原始解包 8帧像素精灵图 (带速率保护)
"""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SPRITE_DIR = ROOT_DIR / "assets" / "pixel_sprites"


def curl_fetch(url: str, timeout: int = 20) -> bytes:
    proc = subprocess.run(
        [
            "curl.exe",
            "-s",
            "-L",
            "--max-time",
            str(timeout),
            "-A",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            url,
        ],
        capture_output=True,
    )
    return proc.stdout


def parse_no_sort_key(no_str: str) -> float:
    """将图鉴编号如 '1', '11A', '83B' 转为可排序浮点数 (1.0, 11.01, 83.02)。"""
    m = re.match(r"^(\d+)([A-Za-z]*)$", (no_str or "").strip())
    if not m:
        return 9999.0
    base = int(m.group(1))
    suffix = m.group(2).upper()
    offset = (ord(suffix[0]) - ord("A") + 1) * 0.01 if suffix else 0.0
    return round(base + offset, 4)


def extract_pets_from_html(html: str) -> list[dict]:
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)</script>', html, re.S)
    rsc = ""
    for c in chunks:
        try:
            rsc += json.loads('"' + c + '"')
        except Exception:
            continue

    # 根据括号层级定位 pet JSON 对象。
    pets = []
    seen_ids = set()
    for m in re.finditer(r'\{"id":"50\d+","module":', rsc):
        start = m.start()
        depth = 0
        in_str = False
        esc = False
        end = -1
        for idx in range(start, min(start + 4000, len(rsc))):
            ch = rsc[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = idx + 1
                        break
        if end == -1:
            continue
        raw_obj = rsc[start:end].replace('"$undefined"', "null")
        try:
            obj = json.loads(raw_obj)
        except Exception:
            continue
        pid = str(obj.get("id", ""))
        if not pid or pid in seen_ids or "facets" not in obj:
            continue
        seen_ids.add(pid)
        facets = obj.get("facets") or {}
        no_str = str(obj.get("iconographyNumber") or "").strip()
        pets.append(
            {
                "no": no_str,
                "sort_key": parse_no_sort_key(no_str),
                "id": pid,
                "name": str(obj.get("title") or "").strip(),
                "element": (facets.get("元素") or [obj.get("category") or ""])[0],
                "race": (facets.get("种族") or [""])[0],
                "stage": (facets.get("阶段") or [""])[0],
                "role": (facets.get("战斗定位") or [""])[0],
                "special": (facets.get("特殊") or ["否"])[0] == "是",
                "has_shiny": (facets.get("异色") or ["无"])[0] == "有",
                "wiki_thumb": "https://promilia.wiki" + (obj.get("image", {}).get("url") or ""),
            }
        )

    pets.sort(key=lambda x: (x["sort_key"], int(x["id"])))
    return pets


def download_bwiki_sprites(pets: list[dict], delay_sec: float = 2.0) -> None:
    SPRITE_DIR.mkdir(parents=True, exist_ok=True)
    for pet in pets:
        pid = pet["id"]
        out_file = SPRITE_DIR / f"{pid}.png"
        if out_file.exists() and out_file.stat().st_size > 500:
            continue
        api_url = "https://wiki.biligame.com/ap/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "titles": f"File:Tex_icon_pet_{pid}_sprite.png",
                "prop": "imageinfo",
                "iiprop": "url",
                "format": "json",
            }
        )
        raw = curl_fetch(api_url).decode("utf-8", "ignore")
        if not raw.startswith("{"):
            print(f"BWIKI 请求受限，停止本次下载。已缓存像素图={len(list(SPRITE_DIR.glob('*.png')))}")
            break
        pages = json.loads(raw).get("query", {}).get("pages", {})
        img_url = None
        for pv in pages.values():
            if "missing" not in pv and pv.get("imageinfo"):
                img_url = pv["imageinfo"][0].get("url")
        if img_url:
            img_bytes = curl_fetch(img_url)
            if img_bytes.startswith(b"\x89PNG"):
                out_file.write_bytes(img_bytes)
                print(f"像素图已保存。编号=NO.{pet['no']} 名称={pet['name']} 文件={pid}.png")
        time.sleep(delay_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="同步奇波图鉴元数据与像素模板")
    parser.add_argument("--local-html", type=str, default="", help="可选：使用本地缓存的 promilia.wiki/pet HTML")
    parser.add_argument("--download-sprites", action="store_true", help="低速从 BWIKI 拉取解包 8 帧像素精灵图")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.local_html and os.path.exists(args.local_html):
        html = Path(args.local_html).read_text(encoding="utf-8", errors="ignore")
    else:
        print("同步奇波图鉴。来源=https://promilia.wiki/pet")
        html = curl_fetch("https://promilia.wiki/pet").decode("utf-8", "ignore")

    pets = extract_pets_from_html(html)
    if not pets:
        raise RuntimeError("未能解析到奇波数据，请检查网络连接或页面结构。")

    out_json = DATA_DIR / "kibo_db.json"
    out_json.write_text(
        json.dumps({"version": "1.0.0.30", "count": len(pets), "pets": pets}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"奇波图鉴已写入。文件={out_json} 记录数={len(pets)}")

    if args.download_sprites:
        download_bwiki_sprites(pets)


if __name__ == "__main__":
    main()
