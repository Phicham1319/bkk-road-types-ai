"""Step 4 (แหล่งที่ 2/3): ดึงประเภทถนน + จำนวนเลน รอบกล้องแต่ละตัวจาก OpenStreetMap (Overpass API)

ทำไม: ใช้เป็น "ข้อมูลอ้างอิง" ตรวจว่ากลุ่มที่ AI (CLIP + K-Means) แบ่งได้ ตรงกับประเภทถนนจริงแค่ไหน
วิธี: ถามครั้งเดียวว่า "มีถนน (way ที่มีแท็ก highway) อะไรบ้างในรัศมี RADIUS_M เมตรรอบกล้องทุกตัว"
      เก็บคำตอบดิบเป็น JSON (cache) -> รันซ้ำไม่ต้องถามใหม่ (pipeline เร็ว + ไม่รบกวน server)
      แล้วคำนวณบนเครื่องว่าเส้นไหนใกล้กล้องไหน สรุปเป็น 1 แถวต่อกล้อง

ออก: data/raw/external/osm_ways.json                คำตอบดิบ
     data/raw/external/osm_roads.parquet             camera_id, osm_highway, osm_lanes, ...
รัน: .venv/bin/python src/fetch_osm.py   (ครั้งแรกรอ server ~10-60 วินาที)
"""
import json
import math
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
INFO_CSV = ROOT / "data" / "raw" / "cctv_info.csv"
CACHE_FILE = ROOT / "data" / "raw" / "external" / "osm_ways.json"
OUTPUT = ROOT / "data" / "raw" / "external" / "osm_roads.parquet"

# server ฟรีมีหลายตัว ถ้าตัวแรกยุ่ง (ตอบ 429/502/504) ให้ลองตัวถัดไป
URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
HEADERS = {"User-Agent": "bkk-road-types-course-project/0.1 (educational)"}
RADIUS_M = 40  # รัศมีรอบกล้อง: พิกัดกล้องมักคลาดจากเส้นถนนใน OSM ราว 10-30 เมตร

# ลำดับความใหญ่ของถนนตามมาตรฐาน OSM (เลขมาก = ถนนใหญ่) ใช้เลือก "ถนนหลัก" ของจุดนั้น
# *_link (ทางเชื่อม/ทางลาด) นับเป็นชั้นเดียวกับถนนแม่
HIGHWAY_RANK = {
    "service": 1, "living_street": 1, "residential": 2, "unclassified": 2,
    "tertiary": 3, "secondary": 4, "primary": 5, "trunk": 6, "motorway": 7,
}


def fetch_all(info: pd.DataFrame) -> dict:
    """ถาม Overpass ครั้งเดียวสำหรับทุกกล้อง: ถนนทุกเส้นในรัศมี RADIUS_M รอบกล้องใด ๆ พร้อมรูปร่างเส้น (geom)
    แล้วค่อยมาแยกเองบนเครื่องว่าเส้นไหนอยู่ใกล้กล้องไหน -> 1 คำขอแทน 100 คำขอ (เร็ว + ไม่รบกวน server)
    มี cache แล้วใช้ cache"""
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    arounds = "\n".join(f"  way(around:{RADIUS_M},{r.latitude},{r.longitude})[highway];" for r in info.itertuples())
    query = f"[out:json][timeout:120];\n(\n{arounds}\n);\nout tags geom;"
    for attempt in range(3):  # วนลองทุก server สูงสุด 3 รอบ รอนานขึ้นทุกรอบ
        for url in URLS:
            try:
                resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=180)
                if resp.status_code == 200 and resp.text.lstrip().startswith("{"):
                    CACHE_FILE.write_text(resp.text)
                    return resp.json()
                print(f"    {url.split('/')[2]} ตอบ {resp.status_code} ลอง server ถัดไป")
            except requests.RequestException as err:
                print(f"    {url.split('/')[2]} ผิดพลาด: {type(err).__name__}")
        time.sleep(15 * (attempt + 1))
    raise RuntimeError("Overpass ไม่ตอบทุก server: รอสักพักแล้วรันใหม่")


def distance_m(lat: float, lon: float, geometry: list[dict]) -> float:
    """ระยะ (เมตร) จากจุดกล้องถึงจุดที่ใกล้ที่สุดบนเส้นถนน
    ระยะสั้นแค่หลักสิบเมตร จึงประมาณโลกเป็นพื้นราบได้: 1 องศา lat ~ 111,320 ม., lon คูณ cos(lat)"""
    kx, ky = 111_320 * math.cos(math.radians(lat)), 111_320
    pts = [((g["lon"] - lon) * kx, (g["lat"] - lat) * ky) for g in geometry]  # กล้องอยู่ที่ (0, 0)
    best = math.inf
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):  # ระยะจากจุด (0,0) ถึงส่วนของเส้นตรงแต่ละท่อน
        dx, dy = x2 - x1, y2 - y1
        t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x1 + t * dx, y1 + t * dy))
    return best


def base_class(highway: str) -> str:
    """primary_link -> primary (ตัด _link ออก)"""
    return highway.removesuffix("_link")


def summarize(camera_id: int, lat: float, lon: float, elements: list[dict]) -> dict:
    """สรุปถนนรอบกล้อง 1 ตัวเป็น 1 แถว"""
    ways = [el["tags"] for el in elements
            if base_class(el["tags"]["highway"]) in HIGHWAY_RANK
            and distance_m(lat, lon, el.get("geometry", [])) <= RADIUS_M]
    if not ways:
        return {"camera_id": camera_id, "osm_highway": None, "osm_lanes": None,
                "osm_n_roads": 0, "osm_roundabout": False, "osm_elevated_nearby": False}

    # ---------------------------------------------------------------
    # TODO 1: หา "ประเภทถนนที่ใหญ่ที่สุด" ในบรรดา ways แล้วเก็บในตัวแปร top
    #   ways คือ list ของ dict เช่น [{"highway": "primary", "lanes": "4", ...}, {"highway": "residential"}]
    #   ต้องได้ top เป็นข้อความ เช่น "primary"
    #   คำใบ้: max(ลิสต์, key=ฟังก์ชันให้คะแนน) คืนตัวที่ได้คะแนนสูงสุด
    #          ลิสต์ = [base_class(w["highway"]) for w in ways]
    #          ฟังก์ชันให้คะแนน = HIGHWAY_RANK.get  (ส่งชื่อฟังก์ชันเฉย ๆ ไม่ต้องใส่วงเล็บ)
    # ---------------------------------------------------------------
    top = max([base_class(w["highway"]) for w in ways], key=HIGHWAY_RANK.get)

    # จำนวนเลนสูงสุดในบรรดาถนนประเภท top (บางเส้นไม่มีแท็ก lanes หรือเขียนแปลก ๆ เช่น "2;3" -> ข้าม)
    lanes = [int(w["lanes"]) for w in ways
             if base_class(w["highway"]) == top and w.get("lanes", "").isdigit()]
    names = {w.get("name") for w in ways if w.get("name")}
    return {
        "camera_id": camera_id,
        "osm_highway": top,
        "osm_lanes": max(lanes) if lanes else None,
        "osm_n_roads": len(names),  # ถนนต่างชื่อกันหลายเส้นในรัศมีเดียว = น่าจะเป็นทางแยก
        "osm_roundabout": any(w.get("junction") == "roundabout" for w in ways),
        # ทางยกระดับ/สะพานใกล้กล้อง: ใช้เทียบกับประเภท "ใต้ทางยกระดับ" ของ CLIP
        "osm_elevated_nearby": any(w.get("bridge") == "yes" or w.get("layer", "0") not in ("0", "-1", "") for w in ways),
    }


if __name__ == "__main__":
    info = pd.read_csv(INFO_CSV)
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    elements = fetch_all(info)["elements"]
    print(f"ได้ถนนจาก OSM ทั้งหมด {len(elements)} เส้น")
    roads = pd.DataFrame([summarize(c.camera_id, c.latitude, c.longitude, elements) for c in info.itertuples()])

    print("=== ตรวจผล ===")
    print(f"กล้อง: {len(roads)} (ควรเป็น 100), ไม่เจอถนนเลย: {roads['osm_highway'].isna().sum()}")
    print("ประเภทถนนหลัก:\n", roads["osm_highway"].value_counts().to_string())
    print(f"มีข้อมูลจำนวนเลน: {roads['osm_lanes'].notna().sum()} กล้อง")
    print(f"น่าจะเป็นทางแยก (ถนน >= 2 ชื่อ): {(roads['osm_n_roads'] >= 2).sum()} กล้อง")
    print(f"วงเวียน: {roads['osm_roundabout'].sum()}, มีทางยกระดับใกล้: {roads['osm_elevated_nearby'].sum()}")

    roads.to_parquet(OUTPUT, index=False)
    print(f"บันทึกแล้ว: {OUTPUT.relative_to(ROOT)}")
