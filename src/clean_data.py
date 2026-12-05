"""Step 3: Cleaning = ติดป้าย (flag) รูปที่ไม่ควรใช้ แล้วเลือกเฉพาะรูปที่ดี

หลักคิด: "ไม่ลบทิ้ง แต่ติดป้าย"
  - เก็บทุกแถวไว้ พร้อมคอลัมน์บอกเหตุผล (is_broken, is_frozen, ...)
  - คอลัมน์ keep = True คือรูปที่ใช้วิเคราะห์ต่อ
  - ข้อดี: ย้อนดูได้ว่าทิ้งอะไรไปเพราะอะไร -> เอาไปทำหน้า Data Quality ใน dashboard ได้

เข้า: data/interim/manifest.parquet (Step 1) + data/interim/yolo_counts.parquet (Step 2)
ออก: data/interim/images_clean.parquet      ทุกรูป + ป้าย + keep
     data/processed/data_quality.csv        สรุปจำนวนที่ถูกตัดแต่ละเหตุผล (ขึ้น git ได้ เล็ก)
     data/processed/data_quality_camera.csv สรุปรายกล้อง

รัน: .venv/bin/python src/clean_data.py
"""
from pathlib import Path

import pandas as pd

from explore_data import mark_frozen  # ใช้ฟังก์ชันที่คุณเขียนไว้ใน Step 1 ซ้ำ ไม่ต้องเขียนใหม่

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "interim" / "manifest.parquet"
YOLO = ROOT / "data" / "interim" / "yolo_counts.parquet"
OUT_IMAGES = ROOT / "data" / "interim" / "images_clean.parquet"
OUT_DQ = ROOT / "data" / "processed" / "data_quality.csv"
OUT_DQ_CAMERA = ROOT / "data" / "processed" / "data_quality_camera.csv"

# --- ค่าที่ต้องตัดสินใจ (เลือก/แก้ได้) ---
# Step 1 พบว่า รูปเสียมีขนาด 1,403-1,404 ไบต์ และรูปปกติที่เล็กที่สุดคือ 7,103 ไบต์
# ค่าใดก็ได้ระหว่าง 1,404 ถึง 7,102 ให้ผลเท่ากัน (504 รูป) จึงเลือก 2,000 ที่อยู่ในช่องว่างนั้นแบบมีระยะเผื่อ
BROKEN_MAX_BYTES = 2000
# ชั่วโมงที่ใช้วิเคราะห์: 21:00 มีแค่ ~50 รูป/วัน (ปกติ ~600) เพราะเก็บถึงแค่ต้นชั่วโมง -> ตัดทิ้ง
FIRST_HOUR, LAST_HOUR = 6, 20


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    """เพิ่มคอลัมน์ป้ายเหตุผล + keep"""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour

    # ---------------------------------------------------------------
    # TODO 1: สร้างคอลัมน์ is_broken = True เมื่อ file_size <= BROKEN_MAX_BYTES
    #   คำใบ้: เปรียบเทียบคอลัมน์กับตัวเลขได้ตรง ๆ จะได้ Series ของ True/False
    #          df["คอลัมน์ใหม่"] = df["file_size"] ...
    # ---------------------------------------------------------------
    df["is_broken"]= df["file_size"] <= BROKEN_MAX_BYTES
    # รูปค้าง: ขนาดเท่ารูปก่อนหน้าของกล้องเดียวกัน (ฟังก์ชันจาก Step 1)
    # รูปเสียก็มักขนาดเท่ากันซ้ำ ๆ จึงนับเป็น "เสีย" อย่างเดียว ไม่นับซ้ำว่า "ค้าง"
    df["is_frozen"] = mark_frozen(df) & ~df["is_broken"]
    df["is_out_of_hours"] = ~df["hour"].between(FIRST_HOUR, LAST_HOUR)

    # ---------------------------------------------------------------
    # TODO 2: สร้างคอลัมน์ keep = True เมื่อ "ไม่มีป้ายใดเลย" ใน 3 ป้ายข้างบน
    #   คำใบ้: ~ คือ "ไม่" (not), & คือ "และ" ใช้กับ Series ได้ทีละแถว
    #          keep = ไม่เสีย และ ไม่ค้าง และ ไม่อยู่นอกชั่วโมง
    # ---------------------------------------------------------------
    df["keep"] = ~df["is_broken"] &  ~df["is_frozen"] &  ~df["is_out_of_hours"]
    return df


def quality_report(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """สรุปจำนวนที่ถูกตัด: ภาพรวม 1 ตาราง + รายกล้อง 1 ตาราง"""
    total = len(df)
    flags = ["is_broken", "is_frozen", "is_out_of_hours"]
    summary = pd.DataFrame({
        "reason": flags + ["keep"],
        "images": [int(df[c].sum()) for c in flags] + [int(df["keep"].sum())],
    })
    summary["percent"] = (100 * summary["images"] / total).round(2)

    per_camera = df.groupby("camera_id")[flags + ["keep"]].sum()
    per_camera["total"] = df.groupby("camera_id").size()
    per_camera["keep_percent"] = (100 * per_camera["keep"] / per_camera["total"]).round(1)
    return summary, per_camera.sort_values("keep_percent").reset_index()


if __name__ == "__main__":
    manifest = pd.read_parquet(MANIFEST)
    yolo = pd.read_parquet(YOLO).drop(columns=["camera_id", "timestamp"])  # มีใน manifest แล้ว
    df = manifest.merge(yolo, on="relative_path", how="left", validate="one_to_one")
    df = add_flags(df)
    summary, per_camera = quality_report(df)

    print("=== สรุป Data Quality ===")
    print(summary.to_string(index=False))
    print(f"\nรูปที่ไม่มีผล YOLO (ควรเป็น 0): {df['n_vehicles'].isna().sum()}")
    print(f"รถเฉลี่ยต่อรูป: ทั้งหมด {df['n_vehicles'].mean():.2f} -> หลังคลีน {df.loc[df['keep'], 'n_vehicles'].mean():.2f}")
    print(f"รถเฉลี่ยในรูปเสีย (ควรใกล้ 0): {df.loc[df['is_broken'], 'n_vehicles'].mean():.2f}")
    print("\nกล้องที่เหลือรูปน้อยที่สุด 5 อันดับ:")
    print(per_camera.head().to_string(index=False))

    OUT_DQ.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_IMAGES, index=False)
    summary.to_csv(OUT_DQ, index=False)
    per_camera.to_csv(OUT_DQ_CAMERA, index=False)
    print(f"\nบันทึกแล้ว: {OUT_IMAGES.relative_to(ROOT)}, {OUT_DQ.relative_to(ROOT)}, {OUT_DQ_CAMERA.relative_to(ROOT)}")
