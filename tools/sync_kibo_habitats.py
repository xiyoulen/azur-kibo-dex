"""同步星原档案室公开地图的奇波点位和用于预览的共享底图。"""

import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import re
from urllib.parse import urljoin

import cv2
import numpy as np

from sync_wiki_data import DATA_DIR, ROOT_DIR, curl_fetch


MAP_ROOT = "https://promilia.wiki/interactive-map/"
MAP_SOURCE = "https://promilia.wiki/map"
MAP_DIR = ROOT_DIR / "assets" / "habitat_maps"
CAPTURE_CATEGORIES = {"capturable_kibo", "kibo_spawn", "boss"}
REGIONS = ("tc-100000", "tc-101000", "tc-200000")


def read_region_points(region_config: dict, pet_ids: set[str]) -> dict[str, set[tuple[float, float, bool]]]:
    payload = curl_fetch(urljoin(MAP_ROOT, region_config["officialData"]["url"]))
    match = re.fullmatch(rb'window\.TCMapData\.receive\("[^"]+","([A-Za-z0-9+/=]+)"\);\s*', payload)
    if not match:
        raise RuntimeError("未能读取公开地图的点位数据。")
    dataset = json.loads(gzip.decompress(base64.b64decode(match[1])))
    random_groups = {
        (point["id"].split(":path:", 1)[0], str(entry["petId"]))
        for point in dataset["points"] if ":path:" in point["id"] and point.get("map")
        for entry in point.get("capture", {}).get("entries", [])
    }
    points: dict[str, set[tuple[float, float, bool]]] = {}
    for point in dataset["points"]:
        if point["category"] not in CAPTURE_CATEGORIES or not point.get("map"):
            continue
        x = point["map"]["lng"] / region_config["width"]
        y = 1 - point["map"]["lat"] / region_config["height"]
        if not (0 <= x <= 1 and 0 <= y <= 1):
            continue
        for entry in point.get("capture", {}).get("entries", []):
            pet_id = str(entry["petId"])
            if pet_id in pet_ids and (point["id"], pet_id) not in random_groups:
                if entry.get("randomSourceField") == "conditionCompleteEnemyGroup":
                    continue
                is_random = point["category"] == "kibo_spawn"
                points.setdefault(pet_id, set()).add((round(x, 5), round(y, 5), is_random))
    if not points:
        raise RuntimeError(f"未能读取地图 {dataset['mapId']} 的奇波点位。")
    return points


def fetch_image(url: str) -> np.ndarray:
    data = curl_fetch(url)
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise RuntimeError(f"无法读取底图: {url}")
    return image


def read_region_map(region_config: dict) -> np.ndarray:
    if "bwiki" not in region_config:
        return fetch_image(urljoin(MAP_ROOT, region_config["image"]))

    provider = region_config["bwiki"]
    zoom = provider["defaultZoom"]
    tile_size = provider["tileSize"]
    scale = provider["crsScale"] * provider["worldScale"] * (2 ** zoom)
    columns = round(region_config["width"] * scale / tile_size)
    rows = round(region_config["height"] * scale / tile_size)
    # 与公开地图的坐标系一致，瓦片原点在整张地图的中心。
    urls = [
        provider["tileUrl"].format(z=zoom, x=x, y=y)
        for y in range(-(rows // 2), rows - rows // 2)
        for x in range(-(columns // 2), columns - columns // 2)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tiles = list(pool.map(fetch_image, urls))
    return np.vstack([np.hstack(tiles[start:start + columns]) for start in range(0, len(tiles), columns)])


def main() -> None:
    config = json.loads(curl_fetch(urljoin(MAP_ROOT, "map-config.json")))
    catalog = json.loads((DATA_DIR / "kibo_db.json").read_text(encoding="utf-8"))
    pet_ids = {str(pet["id"]) for pet in catalog["pets"]}
    manifest = {"version": config["sourcePackageVersion"], "source": MAP_SOURCE, "regions": {}, "pets": {}}
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    for region in REGIONS:
        region_config = config["maps"][region]
        points = read_region_points(region_config, pet_ids)
        path = MAP_DIR / f"{region}.webp"
        if not path.is_file():
            image = read_region_map(region_config)
            ok, encoded = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 92])
            if not ok:
                raise RuntimeError(f"无法保存底图: {path}")
            path.write_bytes(encoded.tobytes())
        manifest["regions"][region] = {
            "name": region_config["name"],
            "basemap": region_config.get("bwiki", {}).get("page") or MAP_SOURCE,
        }
        for pet_id, coordinates in points.items():
            manifest["pets"].setdefault(pet_id, {})[region] = sorted(coordinates)
    (DATA_DIR / "kibo_habitats.json").write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
    )
    print(f"栖息地数据同步完成。奇波种数={len(manifest['pets'])}")


if __name__ == "__main__":
    main()
