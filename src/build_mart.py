"""Step 5: สร้าง data mart = ตารางสรุปพร้อมใช้ สำหรับวิเคราะห์ (Step 6) และ dashboard (Step 7)

ใช้ DuckDB: เขียน SQL อ่านไฟล์ parquet ได้ตรง ๆ ไม่ต้องตั้ง database server

ตาราง 1: camera_dim.parquet   (1 แถวต่อกล้อง = "มิติ" ที่อธิบายกล้อง)
   ชื่อ/พิกัด (cctv_info) + ประเภทถนน OSM + ผล zero-shot CLIP + สถานีรถไฟฟ้าที่ใกล้ที่สุด
ตาราง 2: hourly_counts.parquet (1 แถวต่อ กล้อง x วัน x ชั่วโมง = "ข้อเท็จจริง" ที่วัดได้)
   จำนวนรถเฉลี่ยต่อรูป (เฉพาะรูป keep) + ฝน + วันหยุด + ป้ายข้อมูลน้อย

เข้า: data/interim/images_clean.parquet, data/interim/clip/clip_zeroshot.parquet,
      data/raw/cctv_info.csv, data/raw/external/{weather_hourly,osm_roads,stations}.parquet
ออก: data/processed/camera_dim.parquet, data/processed/hourly_counts.parquet (เล็ก ขึ้น git ได้)
รัน: .venv/bin/python src/build_mart.py
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, INTERIM, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "interim", ROOT / "data" / "processed"
EXT = RAW / "external"

RAIN_MM = 1.0      # ชั่วโมงที่ฝน >= 1 มม. นับว่า "ฝนตก" (ตัวเลือก: 0.1 -> 66% ของชั่วโมง, 0.5 -> 34%, 1.0 -> 20%)
MIN_IMAGES = 3     # ชั่วโมงที่มีรูปใช้ได้น้อยกว่านี้ (ปกติ 6) ติดป้าย low_coverage (เช่น เช้า 27 ส.ค. ที่ระบบดับ)


def nearest_station(cams: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """หาสถานีที่ใกล้กล้องแต่ละตัวที่สุด ด้วยสูตร haversine (ระยะบนผิวโลก)
    คำนวณทุกคู่ (100 กล้อง x 160 สถานี) พร้อมกันด้วย numpy broadcasting"""
    st = stations.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    lat1, lon1 = np.radians(cams[["latitude"]].to_numpy()), np.radians(cams[["longitude"]].to_numpy())  # (100, 1)
    lat2, lon2 = np.radians(st["lat"].to_numpy()), np.radians(st["lon"].to_numpy())                    # (160,)
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    dist_m = 2 * 6_371_000 * np.arcsin(np.sqrt(a))  # (100, 160): แถว = กล้อง, คอลัมน์ = สถานี
    idx = dist_m.argmin(axis=1)
    return pd.DataFrame({
        "camera_id": cams["camera_id"].to_numpy(),
        "nearest_station": st.loc[idx, "name_en"].to_numpy(),
        "station_distance_m": dist_m.min(axis=1).round(0),
    })


def build_camera_dim(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    cams = pd.read_csv(RAW / "cctv_info.csv")
    near = nearest_station(cams, pd.read_parquet(EXT / "stations.parquet"))
    con.register("near", near)  # ให้ SQL มองเห็น DataFrame นี้เหมือนเป็นตาราง
    return con.sql(f"""
        SELECT c.camera_id, c.location, c.location_en, c.latitude, c.longitude,
               o.osm_highway, o.osm_lanes, o.osm_n_roads, o.osm_roundabout, o.osm_elevated_nearby,
               z.zs_label, z.p_intersection, z.p_multilane, z.p_narrow, z.p_roundabout, z.p_underpass,
               n.nearest_station, n.station_distance_m
        FROM read_csv_auto('{RAW / "cctv_info.csv"}') c
        LEFT JOIN read_parquet('{EXT / "osm_roads.parquet"}') o USING (camera_id)
        LEFT JOIN read_parquet('{INTERIM / "clip" / "clip_zeroshot.parquet"}') z USING (camera_id)
        LEFT JOIN near n USING (camera_id)
        ORDER BY c.camera_id
    """).df()


def build_hourly(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.sql(f"""
        WITH counts AS (
            SELECT camera_id,
                   date_trunc('hour', timestamp)          AS hour_start,
                   COUNT(*)                               AS n_images,
                   AVG(n_vehicles)                        AS mean_vehicles
            FROM read_parquet('{INTERIM / "images_clean.parquet"}')
            -- ---------------------------------------------------------------
            -- TODO 1: เติม 2 บรรทัดตรงนี้
            --   (ก) WHERE ... : ใช้เฉพาะรูปที่ผ่าน cleaning (คอลัมน์ keep เป็น true/false อยู่แล้ว)
            --   (ข) GROUP BY ... : จัดกลุ่มตาม "ทุกคอลัมน์ที่ไม่ได้ใช้ฟังก์ชันรวม" ใน SELECT ข้างบน
            --   คำใบ้: WHERE keep  ก็พอ (ไม่ต้อง = true)
            --          GROUP BY camera_id, hour_start   (หรือ DuckDB มีทางลัด GROUP BY ALL)
            -- ---------------------------------------------------------------
            WHERE keep                          -- เฉพาะรูปที่ผ่าน cleaning
            GROUP BY camera_id, hour_start      -- 1 แถวต่อ กล้อง x ชั่วโมง
        )
        SELECT c.camera_id,
               CAST(c.hour_start AS DATE)                 AS date,
               hour(c.hour_start)                         AS hour,
               dayofweek(c.hour_start) IN (0, 6)          AS is_weekend,   -- 0 = อาทิตย์, 6 = เสาร์
               c.n_images,
               c.n_images < {MIN_IMAGES}                  AS low_coverage,
               c.mean_vehicles,
               w.precipitation_mm,
               w.precipitation_mm >= {RAIN_MM}            AS is_rain
        FROM counts c
        LEFT JOIN read_parquet('{EXT / "weather_hourly.parquet"}') w
               ON w.camera_id = c.camera_id AND w.time = c.hour_start
        ORDER BY c.camera_id, c.hour_start
    """).df()


if __name__ == "__main__":
    con = duckdb.connect()  # database ในหน่วยความจำ ไม่ต้องมีไฟล์
    camera_dim = build_camera_dim(con)
    hourly = build_hourly(con)

    print("=== ตรวจ camera_dim ===")
    print(f"กล้อง: {len(camera_dim)} (ควรเป็น 100) | ไม่มี OSM: {camera_dim['osm_highway'].isna().sum()} "
          f"| ไม่มี CLIP: {camera_dim['zs_label'].isna().sum()}")
    print(f"ระยะถึงสถานีใกล้สุด (ม.): {camera_dim['station_distance_m'].describe()[['min', '50%', 'max']].to_dict()}")
    print("\n=== ตรวจ hourly_counts ===")
    print(f"แถว: {len(hourly):,} (สูงสุด 100 กล้อง x 7 วัน x 15 ชม. = 10,500)")
    print(f"รูปรวม: {hourly['n_images'].sum():,} (ต้องเท่ากับ keep จาก Step 3 = 59,866)")
    print(f"ไม่มีข้อมูลฝน: {hourly['precipitation_mm'].isna().sum()} | ชั่วโมงฝนตก: {hourly['is_rain'].mean():.1%}")
    print(f"low_coverage: {hourly['low_coverage'].sum()} แถว | วันหยุด: {hourly['is_weekend'].mean():.1%} (ควร ~2/7 = 28.6%)")
    print("รถเฉลี่ยต่อรูป รายชั่วโมง (ทุกกล้อง):")
    print(hourly.groupby("hour")["mean_vehicles"].mean().round(1).to_string())

    PROCESSED.mkdir(parents=True, exist_ok=True)
    camera_dim.to_parquet(PROCESSED / "camera_dim.parquet", index=False)
    hourly.to_parquet(PROCESSED / "hourly_counts.parquet", index=False)
    print(f"\nบันทึกแล้ว: data/processed/camera_dim.parquet, data/processed/hourly_counts.parquet")
