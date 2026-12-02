"""Step 1 (ไฟล์ 2): สำรวจคุณภาพข้อมูลจาก manifest

หาคำตอบ 4 ข้อ:
  1. รูปหายช่วงไหน (ตาราง วัน x ชั่วโมง)
  2. รูปเสีย (ไฟล์เล็กผิดปกติ) มีกี่รูป ที่ threshold ต่าง ๆ
  3. รูปค้าง (กล้องส่งภาพเดิมซ้ำ) มีกี่รูป กล้องไหนบ้าง
  4. ขนาดรูป (กว้าง x สูง) เหมือนกันทุกรูปไหม

ต้องรัน src/build_manifest.py ก่อน
รัน: .venv/bin/python src/explore_data.py
ผล: พิมพ์ตัวเลขบนจอ + รูปตัวอย่างใน data/interim/explore/ (ไม่ขึ้น git)
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "raw" / "cctv_images"
MANIFEST = ROOT / "data" / "interim" / "manifest.parquet"
OUT_DIR = ROOT / "data" / "interim" / "explore"

# ไฟล์ที่ใช้ดูขนาดรูปแบบสุ่ม (เปิดครบ 6 หมื่นรูปช้าเกินไปสำหรับการสำรวจ)
SAMPLE_SIZE = 1000
# threshold ที่จะลองเทียบ (หน่วยไบต์) คุณจะเลือก 1 ค่าไปใช้ใน Step 3
BROKEN_CANDIDATES = [1403, 2000, 5000, 10000]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def images_per_day_hour(df: pd.DataFrame) -> pd.DataFrame:
    """ตารางจำนวนรูป: แถว = วันที่, คอลัมน์ = ชั่วโมง (6..21)

    ตัวอย่างผลที่ต้องการ:
        hour         6    7   ...
        date
        2026-08-25  598  600  ...
    """
    df = df.assign(date=df["timestamp"].dt.date, hour=df["timestamp"].dt.hour)
    # ---------------------------------------------------------------
    # TODO 1: นับจำนวนรูปแยกตาม date (แถว) และ hour (คอลัมน์) แล้ว return
    #   คำใบ้: pd.crosstab(แถว, คอลัมน์) นับให้อัตโนมัติ
    #          ส่งคอลัมน์ของ df เข้าไป เช่น df["date"]
    # ---------------------------------------------------------------
    return pd.crosstab(df["date"],df["hour"])


def mark_frozen(df: pd.DataFrame) -> pd.Series:
    """True = รูปนี้น่าจะ "ค้าง" คือขนาดไฟล์เท่ากับรูปก่อนหน้าของกล้องเดียวกันเป๊ะ

    ทำไมใช้ขนาดไฟล์: รูป jpg ของฉากจริงที่มีรถวิ่ง ขนาดจะต่างกันทุกครั้ง
    ถ้าเท่ากันเป๊ะ แปลว่าเป็นภาพเดิม (ไฟล์ต่างกันแค่ไม่กี่ไบต์ที่ไม่กระทบขนาด)
    """
    # ต้องเรียงตามกล้องและเวลาก่อน คำว่า "รูปก่อนหน้า" ถึงจะมีความหมาย
    df = df.sort_values(["camera_id", "timestamp"])
    # ---------------------------------------------------------------
    # TODO 2: หาผลต่างของ file_size กับรูปก่อนหน้า "ภายในกล้องเดียวกัน"
    #         แล้วคืน True เมื่อผลต่างเท่ากับ 0
    #   คำใบ้: df.groupby("camera_id")["file_size"].diff() จะได้ผลต่างทีละแถว
    #          (รูปแรกของแต่ละกล้องได้ NaN เพราะไม่มีรูปก่อนหน้า)
    #          จากนั้นใช้ .eq(0) เพื่อเช็กว่าเท่ากับ 0 ไหม
    # ---------------------------------------------------------------
    return df.groupby("camera_id")["file_size"].diff().eq(0)


def save_contact_sheet(rows: pd.DataFrame, name: str, columns: int = 4) -> None:
    """ต่อรูปตัวอย่างเป็นภาพเดียว พร้อมป้าย กล้อง/เวลา/ขนาดไฟล์ (ไม่แก้รูปต้นฉบับ)"""
    tile_w, tile_h = 352, 288
    n_rows = (len(rows) + columns - 1) // columns
    sheet = Image.new("RGB", (tile_w * columns, (tile_h + 20) * n_rows), "black")
    draw = ImageDraw.Draw(sheet)

    for i, row in enumerate(rows.itertuples()):
        x, y = (i % columns) * tile_w, (i // columns) * (tile_h + 20)
        with Image.open(IMAGE_DIR / row.relative_path) as img:
            sheet.paste(img.convert("RGB").resize((tile_w, tile_h)), (x, y + 20))
        label = f"cam {row.camera_id} | {row.timestamp:%m-%d %H:%M} | {row.file_size} B"
        draw.text((x + 4, y + 4), label, fill="yellow")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT_DIR / f"{name}.png")
    print(f"  บันทึกรูปตัวอย่าง: {(OUT_DIR / f'{name}.png').relative_to(ROOT)}")


def main() -> None:
    df = pd.read_parquet(MANIFEST)
    print(f"อ่าน manifest: {len(df):,} รูป, {df['camera_id'].nunique()} กล้อง\n")

    # ---------- 1. รูปหายช่วงไหน ----------
    print("=== 1. จำนวนรูป: วัน x ชั่วโมง (เต็มที่ราว 600 = 100 กล้อง x 6 รูป/ชม.) ===")
    table = images_per_day_hour(df)
    print(table)
    # หา "ช่องที่น้อยผิดปกติ" เทียบกับค่ากลางของชั่วโมงเดียวกันในวันอื่น
    # ไม่ดูชั่วโมง 21 เพราะเก็บแค่ 21:00 จึงน้อยทุกวันโดยธรรมชาติ
    body = table.drop(columns=21, errors="ignore")
    low = body.lt(body.median() * 0.8).stack()
    print("\nช่องที่น้อยกว่า 80% ของค่ากลางชั่วโมงเดียวกัน:")
    print(low[low].index.tolist() or "ไม่มี")

    # ---------- 2. รูปเสีย ----------
    print("\n=== 2. รูปเสีย: ไฟล์เล็กผิดปกติ ===")
    print("ขนาดไฟล์ที่พบบ่อยที่สุด 5 อันดับ:")
    print(df["file_size"].value_counts().head(5).to_string())
    for limit in BROKEN_CANDIDATES:
        n = (df["file_size"] <= limit).sum()
        print(f"  ถ้าถือว่า <= {limit:>6,} ไบต์ = เสีย : {n:>4} รูป ({n / len(df):.2%})")
    smallest_normal = df.loc[df["file_size"] > 1404, "file_size"].min()
    print(f"ไฟล์ที่เล็กที่สุดที่ใหญ่กว่า 1,404 ไบต์: {smallest_normal:,} ไบต์")
    broken = df[df["file_size"] <= 1404]
    save_contact_sheet(broken.sample(8, random_state=0), "broken_examples")
    save_contact_sheet(
        df[df["file_size"].between(5000, 10000)].sample(8, random_state=0),
        "small_but_not_broken",
    )

    # ---------- 3. รูปค้าง ----------
    print("\n=== 3. รูปค้าง: ขนาดไฟล์เท่ารูปก่อนหน้าของกล้องเดียวกัน ===")
    normal = df[df["file_size"] > 1404].copy()  # ไม่นับรูปเสีย เพราะรูปเสียขนาดเท่ากันอยู่แล้ว
    normal["frozen"] = mark_frozen(normal)
    print(f"รูปค้าง: {normal['frozen'].sum()} รูป ({normal['frozen'].mean():.2%})")
    print("กล้องที่ค้างบ่อยสุด 5 อันดับ:")
    print(normal.groupby("camera_id")["frozen"].sum().nlargest(5).to_string())
    worst = normal.groupby("camera_id")["frozen"].sum().idxmax()
    examples = normal[(normal["camera_id"] == worst) & normal["frozen"]]
    save_contact_sheet(examples.iloc[:: max(1, len(examples) // 8)].head(8), "frozen_examples")

    # ---------- 4. ขนาดรูป ----------
    print(f"\n=== 4. ขนาดรูป (สุ่ม {SAMPLE_SIZE} รูปที่ไม่เสีย) ===")
    sizes = []
    for path in normal.sample(SAMPLE_SIZE, random_state=0)["relative_path"]:
        with Image.open(IMAGE_DIR / path) as img:  # อ่านแค่หัวไฟล์ ไม่ได้แก้รูป
            sizes.append(f"{img.width}x{img.height}")
    print(pd.Series(sizes).value_counts().to_string())


if __name__ == "__main__":
    main()
