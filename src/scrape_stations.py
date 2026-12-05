"""Step 4 (แหล่งที่ 3/3): scrape รายชื่อสถานีรถไฟฟ้า BTS/MRT จาก Wikipedia + ดึงพิกัด

ทำไม: ระยะจากกล้องถึงสถานีรถไฟฟ้าที่ใกล้ที่สุด ใช้อธิบายกลุ่มถนน
      (เช่น ถนนใต้รางรถไฟฟ้ามักอยู่ใกล้สถานี)
วิธี 2 ขั้น:
  1. web scraping: ดึงหน้า HTML "List of rapid transit stations in Bangkok"
     แล้วใช้ BeautifulSoup แกะตาราง -> รหัสสถานี, ชื่ออังกฤษ, ชื่อไทย, ชื่อบทความ
  2. API: หน้า list ไม่มีพิกัด จึงถาม Wikipedia API (prop=coordinates) ทีละ 50 บทความ

ออก: data/raw/external/stations.parquet -> code, name_en, name_th, article, lat, lon
รัน: .venv/bin/python src/scrape_stations.py
"""
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "raw" / "external" / "stations.parquet"

PAGE_URL = "https://en.wikipedia.org/wiki/List_of_rapid_transit_stations_in_Bangkok"
API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "bkk-road-types-course-project/0.1 (educational)"}


def scrape_station_table() -> pd.DataFrame:
    """ขั้นที่ 1: แกะตาราง wikitable ในหน้า list"""
    html = requests.get(PAGE_URL, headers=HEADERS, timeout=60).text
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_="wikitable")

    rows = []
    for tr in table.find_all("tr"):
        cells = tr.find_all("td")
        if len(cells) < 3:  # แถวหัวตาราง (ใช้ <th>) ไม่มี <td> -> ข้าม
            continue
        # โครงสร้างแต่ละแถว: [0] รหัสสถานี เช่น N5 | [1] ชื่ออังกฤษ (มีลิงก์ <a>) | [2] ชื่อไทย | ...
        link = cells[1].find("a")
        # ---------------------------------------------------------------
        # TODO 1: เพิ่ม dict 1 อันต่อสถานีลงใน rows โดยมี key:
        #           "code"    <- ข้อความใน cells[0]
        #           "name_en" <- ข้อความใน cells[1]
        #           "name_th" <- ข้อความใน cells[2]
        #           "article" <- ชื่อบทความจากลิงก์: link["title"]  (ถ้า link เป็น None ให้ใส่ None)
        #   คำใบ้: ข้อความใน cell ได้จาก cells[0].get_text(strip=True)
        #          (strip=True ตัดช่องว่าง/ขึ้นบรรทัดหัวท้ายออก)
        #          rows.append({...})
        #          ค่าที่อาจเป็น None: link["title"] if link else None
        # ---------------------------------------------------------------
        rows.append({
            "code": cells[0].get_text(strip=True),
            "name_en": cells[1].get_text(strip=True),
            "name_th": cells[2].get_text(strip=True),
            "article": link["title"] if link else None,
        })
    return pd.DataFrame(rows)


def fetch_coordinates(articles: list[str]) -> pd.DataFrame:
    """ขั้นที่ 2: ถามพิกัดจาก Wikipedia API ทีละ 50 บทความ (เพดานของ API)"""
    found = []
    for start in range(0, len(articles), 50):
        batch = articles[start:start + 50]
        params = {"action": "query", "prop": "coordinates", "titles": "|".join(batch),
                  "redirects": 1, "format": "json",
                  "colimit": "max"}  # ค่าเริ่มต้นของ API ให้พิกัดแค่ 10 อันต่อคำขอ -> ขอเต็มเพดาน
        for attempt in range(3):
            resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=60)
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("application/json"):
                break
            print(f"  API ตอบ {resp.status_code} (ถูกจำกัดความถี่?) รอ {15 * (attempt + 1)} วินาที")
            time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError("Wikipedia API ปฏิเสธซ้ำหลายครั้ง: รอสักพักแล้วรันใหม่")
        data = resp.json()["query"]
        time.sleep(1)  # มารยาท: เว้น 1 วินาทีระหว่างคำขอ

        # ชื่อที่ส่งไปอาจถูก "ปรับรูป" หรือ "redirect" ไปบทความอื่น -> ต้องโยงกลับให้ถูก
        back = {}
        for step in data.get("normalized", []) + data.get("redirects", []):
            back[step["to"]] = back.get(step["from"], step["from"])
        for page in data["pages"].values():
            if "coordinates" in page:
                c = page["coordinates"][0]
                found.append({"article": back.get(page["title"], page["title"]),
                              "lat": c["lat"], "lon": c["lon"]})
    return pd.DataFrame(found)


if __name__ == "__main__":
    stations = scrape_station_table()
    coords = fetch_coordinates(stations["article"].dropna().unique().tolist())
    stations = stations.merge(coords, on="article", how="left")

    print("=== ตรวจผล ===")
    print(f"สถานีในตาราง: {len(stations)} (หน้าเว็บบอกว่ามี ~190)")
    print(f"ได้พิกัด: {stations['lat'].notna().sum()}, ไม่ได้พิกัด: {stations['lat'].isna().sum()}")
    print(f"ช่วงพิกัด lat {stations['lat'].min():.3f}-{stations['lat'].max():.3f}, "
          f"lon {stations['lon'].min():.3f}-{stations['lon'].max():.3f} (กรุงเทพฯ ~13.5-14.1, 100.3-100.9)")
    print(stations.sample(5, random_state=0).to_string(index=False))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stations.to_parquet(OUTPUT, index=False)
    print(f"บันทึกแล้ว: {OUTPUT.relative_to(ROOT)}")
