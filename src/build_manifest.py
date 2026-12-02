"""Step 1: สร้าง manifest = "ทะเบียนรูป" 1 แถวต่อ 1 รูป

อ่านแค่ชื่อไฟล์กับขนาดไฟล์ ไม่เปิดและไม่แก้รูปต้นฉบับ
รัน: .venv/bin/python src/build_manifest.py
"""
import re
from pathlib import Path

import pandas as pd

# โฟลเดอร์หลักของโปรเจค (ไฟล์นี้อยู่ใน src/ จึงถอยขึ้นไป 1 ชั้น)
ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "raw" / "cctv_images"
INFO_CSV = ROOT / "data" / "raw" / "cctv_info.csv"
OUTPUT = ROOT / "data" / "interim" / "manifest.parquet"

# ตัวอย่างชื่อไฟล์: 18_แยกสะพานแดง-ด้านถนนทหาร_รถมุ่งหน้าไป..._20260830_125054.jpg
#   ^(\d+)_   = ขึ้นต้นด้วยเลขกล้อง แล้วตามด้วย _
#   .*        = ชื่อสถานที่ ยาวเท่าไรก็ได้ มี _ ข้างในก็ได้
#   \.jpg$    = ต้องจบด้วย .jpg
# ---------------------------------------------------------------
# TODO 1: แทนคำว่า DATE ด้วยกลุ่มเลข 8 หลัก และ TIME ด้วยกลุ่มเลข 6 หลัก (คง _ ไว้)
#   คำใบ้: \d = ตัวเลข 1 ตัว, \d{3} = ตัวเลข 3 ตัวติดกัน, ครอบ ( ) เพื่อดึงค่าออกมา
FILENAME_PATTERN = re.compile(r"^(\d+)_.*_(\d{8})_(\d{6})\.jpg$")
# ---------------------------------------------------------------


def is_camera_folder(folder: Path) -> bool:
    """คืน True ถ้าเป็นโฟลเดอร์กล้อง (ชื่อเป็นตัวเลขล้วน เช่น 1028)"""
    # TODO 2: ลบบรรทัด raise แล้วเขียน return 1 บรรทัด
    #   ต้องเป็นโฟลเดอร์ "และ" ชื่อเป็นตัวเลขล้วน
    #   คำใบ้: folder.is_dir() เช็กว่าเป็นโฟลเดอร์, folder.name คือชื่อ (เป็น str),
    #          str มีเมธอดเช็กว่าเป็นตัวเลขล้วน ลองค้นคำว่า "python str isdigit"
    return folder.is_dir() and folder.name.isdigit()


def build_manifest() -> tuple[pd.DataFrame, list[str]]:
    """เดินดูทุกโฟลเดอร์กล้อง คืน (ตารางรูป, รายชื่อไฟล์ที่แกะชื่อไม่ได้)"""
    rows, unmatched = [], []

    for folder in sorted(IMAGE_DIR.iterdir()):
        if not is_camera_folder(folder):
            print(f"ข้าม: {folder.name}")
            continue

        for path in sorted(folder.iterdir()):
            match = FILENAME_PATTERN.match(path.name)
            if match is None:
                # ไม่ทิ้งเงียบ ๆ: จดไว้เพื่อรายงาน Data Quality
                unmatched.append(str(path.relative_to(IMAGE_DIR)))
                continue

            camera_id, date_text, time_text = match.groups()
            rows.append({
                "camera_id": int(camera_id),
                "folder_id": int(folder.name),
                "timestamp_text": date_text + time_text,
                "file_size": path.stat().st_size,
                # เก็บ path แบบสัมพัทธ์ เพื่อให้ใช้บน Colab ได้ด้วย
                "relative_path": str(path.relative_to(IMAGE_DIR)),
            })

    if not rows:
        raise SystemExit("ไม่พบรูปที่แกะชื่อได้เลย: ตรวจ TODO 1 และ TODO 2")

    df = pd.DataFrame(rows)
    # errors="coerce": วันที่ที่เป็นไปไม่ได้จะกลายเป็น NaT แทนที่จะทำให้โปรแกรมหยุด
    df["timestamp"] = pd.to_datetime(
        df.pop("timestamp_text"), format="%Y%m%d%H%M%S", errors="coerce"
    )
    return df, unmatched


def report(df: pd.DataFrame, unmatched: list[str]) -> None:
    """พิมพ์ตัวเลขสำหรับเช็กว่า manifest ถูกต้อง"""
    info = pd.read_csv(INFO_CSV)
    actual = df.groupby("camera_id").size()
    expected = info.set_index("camera_id")["image_count"]
    count_diff = actual.sub(expected, fill_value=0)

    print("\n=== ตรวจ manifest ===")
    print(f"จำนวนรูป                    : {len(df):,}")
    print(f"จำนวนกล้อง                  : {df['camera_id'].nunique()}")
    print(f"ช่วงเวลา                    : {df['timestamp'].min()} ถึง {df['timestamp'].max()}")
    print(f"แกะชื่อไม่ได้                : {len(unmatched)}")
    print(f"วันเวลาผิด (NaT)             : {df['timestamp'].isna().sum()}")
    print(f"เลขกล้องไม่ตรงชื่อโฟลเดอร์     : {(df['camera_id'] != df['folder_id']).sum()}")
    print(f"กล้อง+เวลาซ้ำ                : {df.duplicated(['camera_id', 'timestamp']).sum()}")
    print(f"กล้องที่จำนวนไม่ตรง image_count : {(count_diff != 0).sum()}")


if __name__ == "__main__":
    manifest, unmatched_files = build_manifest()
    report(manifest, unmatched_files)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(OUTPUT, index=False)
    print(f"\nบันทึกแล้ว: {OUTPUT.relative_to(ROOT)}")
