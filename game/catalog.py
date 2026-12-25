"""
奇波静态图鉴词表、在线词表热更新 (`promilia.wiki`)、OCR 模糊纠错解析与公开栖息地地图渲染。
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional
from urllib.request import Request, urlopen

import cv2
import numpy as np

from engine.matcher import OCR_CHAR_NORMALIZE, read_image_unicode, write_image_unicode

logger = logging.getLogger("azur.catalog")

PROMILIA_PET_URL = "https://promilia.wiki/pet"
MIN_VALID_WIKI_PETS = 200


@dataclass(frozen=True)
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
    wiki_thumb: str = ""


def fallback_sort_key(no_str: str) -> float:
    m = re.match(r"^(\d+)([A-Za-z]*)$", str(no_str).strip())
    if not m:
        return 9999.0
    base = int(m.group(1))
    suf = m.group(2).upper()
    return round(base + ((ord(suf[0]) - ord("A") + 1) * 0.01 if suf else 0.0), 4)


def _fetch_url_bytes(url: str, *, timeout: float = 18.0) -> bytes:
    """优先使用标准库拉取字节流；在 Windows OpenSSL 偶发 TLS EOF 时自动回退系统 `curl.exe` (Schannel)。"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AzurKiboDex/2.0"}
    try:
        req = Request(url, headers=headers)
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            if data:
                return data
    except Exception as urllib_exc:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                [
                    "curl.exe",
                    "-s",
                    "-L",
                    "--fail",
                    "--max-time",
                    str(max(5, int(round(timeout)))),
                    "-A",
                    headers["User-Agent"],
                    url,
                ],
                capture_output=True,
                creationflags=flags,
                timeout=timeout + 5.0,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
        except Exception:
            pass
        raise RuntimeError(f"网络请求失败: {url} ({urllib_exc})") from urllib_exc
    raise RuntimeError(f"服务器返回空响应: {url}")


def extract_pets_from_promilia_html(html: str) -> list[dict]:
    """从 `https://promilia.wiki/pet` 的 Next.js RSC 数据流中提取官方奇波词条（严禁凭 OCR 造词）。"""
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)</script>', html, re.S)
    rsc = ""
    for chunk in chunks:
        try:
            rsc += json.loads('"' + chunk + '"')
        except Exception:
            continue

    pets: list[dict] = []
    seen_ids: set[str] = set()
    for m in re.finditer(r'\{"id":"50\d+","module":', rsc):
        start = m.start()
        depth = 0
        in_str = False
        esc = False
        end = -1
        for idx in range(start, min(start + 12000, len(rsc))):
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
        raw_obj = re.sub(r'"\$(?:undefined|Infinity|-Infinity|NaN)"', "null", rsc[start:end])
        try:
            obj = json.loads(raw_obj)
        except Exception:
            continue
        pid = str(obj.get("id") or "").strip()
        if not pid or pid in seen_ids or "facets" not in obj:
            continue
        no_str = str(obj.get("iconographyNumber") or "").strip().upper()
        name = str(obj.get("title") or "").strip()
        if not no_str or not name:
            continue
        seen_ids.add(pid)
        facets = obj.get("facets") or {}
        img_rel = str((obj.get("image") or {}).get("url") or "").strip()
        thumb_url = ("https://promilia.wiki" + img_rel) if img_rel.startswith("/") else img_rel
        pets.append(
            {
                "no": no_str,
                "sort_key": fallback_sort_key(no_str),
                "id": pid,
                "name": name,
                "element": str((facets.get("元素") or [obj.get("category") or ""])[0]),
                "race": str((facets.get("种族") or [""])[0]),
                "stage": str((facets.get("阶段") or [""])[0]),
                "role": str((facets.get("战斗定位") or [""])[0]),
                "special": (facets.get("特殊") or ["否"])[0] == "是",
                "has_shiny": (facets.get("异色") or ["无"])[0] == "有",
                "wiki_thumb": thumb_url,
            }
        )

    pets.sort(key=lambda x: (float(x["sort_key"]), int(x["id"])))
    return pets


def sync_catalog_from_wiki(
    user_dir: Path,
    *,
    bundled_db_path: Optional[Path] = None,
    bundled_sprites_dir: Optional[Path] = None,
    bundled_thumbs_dir: Optional[Path] = None,
    url: str = PROMILIA_PET_URL,
    timeout: float = 18.0,
) -> dict:
    """
    从 `promilia.wiki` 在线拉取最新奇波图鉴词表并原子保存至 `user_data/data/kibo_db.json`，
    同时为本地尚无像素图标的新增奇波下载官方缩略头像至 `user_data/wiki_thumbs/{id}.png`。
    """
    existing_nos: set[str] = set()
    for candidate_db in (bundled_db_path, user_dir / "data" / "kibo_db.json"):
        if candidate_db is not None and candidate_db.is_file():
            try:
                raw_old = json.loads(candidate_db.read_text(encoding="utf-8"))
                for item in raw_old.get("pets", []):
                    if item.get("no"):
                        existing_nos.add(str(item["no"]).upper())
            except Exception:
                pass

    html = _fetch_url_bytes(url, timeout=timeout).decode("utf-8", errors="ignore")
    pets = extract_pets_from_promilia_html(html)
    if len(pets) < MIN_VALID_WIKI_PETS:
        raise RuntimeError(f"在线词表解析结果异常（仅 {len(pets)} 条），已取消覆盖本地词表。")

    user_db_path = user_dir / "data" / "kibo_db.json"
    user_db_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": "online", "count": len(pets), "pets": pets}
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=user_db_path.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp_path.replace(user_db_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    user_thumbs_dir = user_dir / "wiki_thumbs"
    thumbs_downloaded = 0
    for pet in pets:
        pid = str(pet.get("id") or "").strip()
        thumb_url = str(pet.get("wiki_thumb") or "").strip()
        if not pid or not thumb_url:
            continue
        has_bundled_sprite = bundled_sprites_dir is not None and (bundled_sprites_dir / f"{pid}.png").is_file()
        has_bundled_thumb = bundled_thumbs_dir is not None and (bundled_thumbs_dir / f"{pid}.png").is_file()
        user_thumb_file = user_thumbs_dir / f"{pid}.png"
        if has_bundled_sprite or has_bundled_thumb or user_thumb_file.is_file():
            continue
        try:
            img_bytes = _fetch_url_bytes(thumb_url, timeout=12.0)
            decoded = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is not None and decoded.size > 0:
                h, w = decoded.shape[:2]
                scale = min(96.0 / max(1, w), 96.0 / max(1, h))
                if scale < 1.0:
                    decoded = cv2.resize(
                        decoded,
                        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                if write_image_unicode(user_thumb_file, decoded):
                    thumbs_downloaded += 1
        except Exception as exc:
            logger.debug("下载新增奇波缩略头像跳过 (%s): %s", pid, exc)

    added = [f"NO.{p['no']} {p['name']}" for p in pets if str(p["no"]).upper() not in existing_nos]
    return {
        "total": len(pets),
        "added": added,
        "thumbs_downloaded": thumbs_downloaded,
        "user_db_path": str(user_db_path),
    }


class KiboCatalog:
    """加载并合并内置奇波图鉴词表 (`data/kibo_db.json`) 与用户在线热更新词表 (`user_data/data/kibo_db.json`)。"""

    def __init__(self, db_path: Path, user_db_path: Optional[Path] = None) -> None:
        merged_items: dict[str, dict] = {}
        raw = json.loads(db_path.read_text(encoding="utf-8"))
        for item in raw.get("pets", []):
            no_key = str(item.get("no", "")).strip().upper()
            if no_key:
                merged_items[no_key] = item

        if user_db_path is not None and user_db_path.is_file():
            try:
                user_raw = json.loads(user_db_path.read_text(encoding="utf-8"))
                user_pets = user_raw.get("pets", [])
                if isinstance(user_pets, list) and len(user_pets) >= MIN_VALID_WIKI_PETS:
                    for item in user_pets:
                        no_key = str(item.get("no", "")).strip().upper()
                        if no_key and item.get("id") and item.get("name"):
                            merged_items[no_key] = item
            except Exception as exc:
                logger.warning("读取本地在线热更新词表失败，回退内置词表: %s", exc)

        self.all_kibos: list[KiboMeta] = []
        self.by_no: dict[str, KiboMeta] = {}
        self.by_name: dict[str, list[KiboMeta]] = {}

        for no_key, item in merged_items.items():
            sort_val = float(item.get("sort_key") or fallback_sort_key(no_key))
            km = KiboMeta(
                no=no_key,
                sort_key=sort_val,
                id=str(item["id"]),
                name=str(item["name"]),
                element=str(item.get("element", "")),
                race=str(item.get("race", "")),
                stage=str(item.get("stage", "")),
                role=str(item.get("role", "")),
                special=bool(item.get("special", False)),
                wiki_thumb=str(item.get("wiki_thumb", "")),
            )
            self.all_kibos.append(km)
            self.by_no[km.no] = km
            self.by_name.setdefault(km.name, []).append(km)

        self.all_kibos.sort(key=lambda k: k.sort_key)
        self.max_sort_key = max((k.sort_key for k in self.all_kibos), default=0.0)

    def is_number_after_catalog(self, no_str: str) -> bool:
        if not no_str or no_str in self.by_no or not re.fullmatch(r"[1-9][0-9]*[A-Z]?", no_str):
            return False
        return fallback_sort_key(no_str) > self.max_sort_key

    def clean_kibo_label(self, raw_text: str) -> str:
        norm = re.sub(r"\s+", "", raw_text.translate(OCR_CHAR_NORMALIZE))
        norm = re.sub(r"^(?:NO|No|no|LV|Lv|lv)\.?\d+[A-Za-z]*", "", norm)
        if norm not in self.by_name:
            norm = re.sub(r"^(?:异色|闪光|星彩)", "", norm)
        return re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9·]", "", norm)

    def match_name(self, raw_text: str, *, preferred_element: str = "") -> tuple[Optional[KiboMeta], float]:
        """支持精确匹配及叠字/首尾字加权模糊匹配（如 `焰啤²` -> `焰哞哞`、`岗灵偶` -> `岚灵偶`、`啦啦丁` -> `啵啵丁`）。"""
        meta, score, _ = self.match_name_with_margin(raw_text, preferred_element=preferred_element)
        return meta, score

    def match_name_with_margin(
        self,
        raw_text: str,
        *,
        preferred_element: str = "",
    ) -> tuple[Optional[KiboMeta], float, float]:
        """返回 `(best_meta, best_score, margin_over_second_distinct_name)`。"""
        cleaned = self.clean_kibo_label(raw_text)
        if not cleaned or cleaned in ("家园中", "骑乘中", "编队中", "探险中"):
            return None, 0.0, 0.0
        if cleaned in self.by_name:
            cands = self.by_name[cleaned]
            if preferred_element:
                for c in cands:
                    if c.element == preferred_element:
                        return c, 1.0, 1.0
            return cands[0], 1.0, 1.0

        scored_by_name: dict[str, tuple[float, KiboMeta]] = {}
        for km in self.all_kibos:
            if len(km.name) >= 2 and km.name in cleaned:
                sim = 0.96
            elif len(cleaned) >= 2 and cleaned in km.name and (len(km.name) - len(cleaned)) == 1:
                sim = 0.88
            else:
                sim = SequenceMatcher(None, cleaned, km.name).ratio()
                if len(cleaned) == len(km.name):
                    if cleaned[0] == km.name[0]:
                        sim += 0.15
                        if len(cleaned) == 3 and cleaned[1] == cleaned[2] and km.name[1] == km.name[2]:
                            sim += 0.25
                    elif len(cleaned) >= 3 and cleaned[1:] == km.name[1:]:
                        sim += 0.16
                    elif len(cleaned) == 3 and cleaned[0] == cleaned[1] and km.name[0] == km.name[1] and cleaned[2] == km.name[2]:
                        sim += 0.48
            if preferred_element and km.element == preferred_element:
                sim += 0.06
            sim = min(1.0, sim)
            prev = scored_by_name.get(km.name)
            if prev is None or sim > prev[0]:
                scored_by_name[km.name] = (sim, km)

        if not scored_by_name:
            return None, 0.0, 0.0
        ranked = sorted(scored_by_name.values(), key=lambda item: item[0], reverse=True)
        best_score, best_meta = ranked[0]
        second_score = ranked[1][0] if len(ranked) >= 2 else 0.0
        margin = best_score - second_score
        if best_score >= 0.68:
            return best_meta, best_score, margin
        return None, best_score, margin

    def resolve_dex_title(self, raw_title: str) -> tuple[str, str]:
        """从详情页标题（如 `NO.12A苗鸡` / `NO.124苗鸡` / `NO.1594薄金鬼`）交叉校验编号与奇波名称。"""
        norm_t = raw_title.translate(OCR_CHAR_NORMALIZE).strip()
        m = re.search(r"N[O0o]\.?\s*([0-9IlOo]+[A-Za-z]?)\s*(.*)", norm_t)
        no_str = ""
        raw_name = norm_t
        if m:
            raw_no = m.group(1)
            raw_name = m.group(2).strip()
            if raw_no and raw_no[-1].isalpha() and len(raw_no) >= 2 and raw_no[-1].upper() in {"A", "B", "C"}:
                num_part = raw_no[:-1].translate(str.maketrans({"I": "1", "l": "1", "O": "0", "o": "0"}))
                no_str = (num_part + raw_no[-1].upper()).strip()
            else:
                no_str = raw_no.translate(str.maketrans({"I": "1", "l": "1", "O": "0", "o": "0"})).upper().strip()

        matched_by_name, name_sim = self.match_name(raw_name) if raw_name else (None, 0.0)
        if no_str and no_str not in self.by_no and no_str.endswith("4"):
            alt_a = no_str[:-1] + "A"
            alt_meta = self.by_no.get(alt_a)
            if alt_meta is not None and matched_by_name is not None and alt_meta.name == matched_by_name.name and name_sim >= 0.76:
                no_str = alt_a

        meta = self.by_no.get(no_str) if no_str else None
        if meta is not None:
            if (
                matched_by_name is not None
                and name_sim >= 0.92
                and matched_by_name.name != meta.name
                and no_str.endswith("4")
            ):
                alt_meta = self.by_no.get(no_str[:-1] + "A")
                if alt_meta is not None and alt_meta.name == matched_by_name.name:
                    return alt_meta.no, alt_meta.name
            return meta.no, meta.name

        if self.is_number_after_catalog(no_str):
            return no_str, raw_name
        if matched_by_name is not None and name_sim >= 0.76:
            return matched_by_name.no, matched_by_name.name
        return no_str, raw_name


@lru_cache(maxsize=1)
def load_habitats(path: Path) -> dict:
    if not path.is_file():
        return {"regions": {}, "pets": {}}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def load_basemap(path: Path) -> Optional[np.ndarray]:
    return read_image_unicode(path, cv2.IMREAD_COLOR)


def _crop_range(coordinates: np.ndarray, limit: int) -> tuple[int, int]:
    minimum, maximum = int(coordinates.min()), int(coordinates.max())
    size = min(limit, max(680, int(maximum - minimum) + 232))
    start = min(limit - size, max(0, int((maximum + minimum - size) / 2)))
    return start, start + size


def draw_habitat_map(basemap: np.ndarray, coordinates: list[list], *, preview: bool = False) -> np.ndarray:
    height, width = basemap.shape[:2]
    points = np.rint(np.array([pt[:2] for pt in coordinates]) * (width - 1, height - 1)).astype(int)
    left, right = _crop_range(points[:, 0], width)
    top, bottom = _crop_range(points[:, 1], height)
    cropped = basemap[top:bottom, left:right]
    points -= (left, top)

    if preview:
        scale = 320 / max(cropped.shape[:2])
        image = cv2.resize(cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        points = np.rint(points * scale).astype(int)
    else:
        image = cropped.copy()

    radius = 4 if preview else 10
    for (x, y), (_, _, is_random) in zip(points, coordinates):
        center = (int(x), int(y))
        cv2.circle(image, center, radius + 2, (31, 25, 19), -1, cv2.LINE_AA)
        thickness = (1 if preview else 3) if is_random else -1
        cv2.circle(image, center, radius, (89, 216, 255), thickness, cv2.LINE_AA)
    return image
