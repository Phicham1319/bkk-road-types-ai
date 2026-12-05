"""Step 4 (แหล่งที่ 1/3): ดึงปริมาณฝนรายชั่วโมงจาก Open-Meteo (API ฟรี ไม่ต้องมี key)

ทำไม: อยากรู้ว่า "ฝนตก" ทำให้รูปแบบรถรายชั่วโมงของถนนแต่ละประเภทเปลี่ยนไหม
วิธี: ส่งพิกัดทั้ง 100 กล้องในคำขอเดียว (Open-Meteo รับหลายพิกัดคั่นด้วย ,)
      ได้ฝนรายชั่วโมงของแต่ละจุด ช่วง 25-31 ส.ค. 2026 (เวลาไทย)

ออก: data/raw/external/weather_hourly.parquet  -> camera_id, time, precipitation_mm
รัน: .venv/bin/python src/fetch_weather.py
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
INFO_CSV = ROOT / "data" / "raw" / "cctv_info.csv"
OUTPUT = ROOT / "data" / "raw" / "external" / "weather_hourly.parquet"

URL = "https://archive-api.open-meteo.com/v1/archive"  # archive = ข้อมูลย้อนหลัง
START, END = "2026-08-25", "2026-08-31"
HEADERS = {"User-Agent": "bkk-road-types-course-project/0.1 (educational)"}


def fetch(info: pd.DataFrame) -> list[dict]:
    """ส่งคำขอ 1 ครั้ง ได้ list ของผลลัพธ์ เรียงตามลำดับพิกัดที่ส่งไป"""
    params = {
        "latitude": ",".join(info["latitude"].astype(str)),
        "longitude": ",".join(info["longitude"].astype(str)),
        "start_date": START,
        "end_date": END,
        "hourly": "precipitation",   # หน่วย มม. ต่อชั่วโมง
        "timezone": "Asia/Bangkok",  # ให้เวลาตรงกับเวลาในชื่อไฟล์รูป
    }
    resp = requests.get(URL, params=params, headers=HEADERS, timeout=60)
    resp.raise_for_status()  # ถ้า API ตอบ error (เช่น 400/500) ให้หยุดทันที ไม่เงียบ
    data = resp.json()
    return data if isinstance(data, list) else [data]  # ส่งพิกัดเดียวจะได้ dict ไม่ใช่ list


def to_table(info: pd.DataFrame, results: list[dict]) -> pd.DataFrame:
    """แปลง JSON เป็นตาราง 1 แถวต่อ (กล้อง, ชั่วโมง)"""
    frames = []
    for camera_id, result in zip(info["camera_id"], results):
        hourly = result["hourly"]  # {"time": ["2026-08-25T00:00", ...], "precipitation": [0.0, ...]}
        # ---------------------------------------------------------------
        # TODO 1: สร้าง DataFrame จาก hourly ที่มี 2 คอลัมน์
        #           "time"             <- hourly["time"] (แปลงเป็นวันเวลาด้วย pd.to_datetime)
        #           "precipitation_mm" <- hourly["precipitation"]
        #   คำใบ้: pd.DataFrame({"ชื่อคอลัมน์": list, "ชื่อคอลัมน์": list})
        #          แล้วเก็บไว้ในตัวแปร frame
        # ---------------------------------------------------------------
        frame = pd.DataFrame({"time": pd.to_datetime(hourly["time"]), "precipitation_mm": hourly["precipitation"]})

        frame.insert(0, "camera_id", camera_id)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    info = pd.read_csv(INFO_CSV)
    results = fetch(info)
    weather = to_table(info, results)

    print("=== ตรวจผล ===")
    print(f"แถว: {len(weather):,} (ควรเป็น 100 กล้อง x 7 วัน x 24 ชม. = 16,800)")
    print(f"ช่วงเวลา: {weather['time'].min()} ถึง {weather['time'].max()}")
    print(f"ค่าว่าง: {weather['precipitation_mm'].isna().sum()}")
    print(f"ชั่วโมงที่ฝนตก (>0 มม.): {(weather['precipitation_mm'] > 0).mean():.1%}")
    print("ฝนรวมรายวัน (เฉลี่ยทุกกล้อง, มม.):")
    daily = weather.groupby([weather["time"].dt.date, "camera_id"])["precipitation_mm"].sum()
    print(daily.groupby(level=0).mean().round(1).to_string())

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(OUTPUT, index=False)
    print(f"บันทึกแล้ว: {OUTPUT.relative_to(ROOT)}")
