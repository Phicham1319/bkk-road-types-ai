"""Step 2: ใช้ YOLO นับรถในทุกรูป (รันบน Google Colab GPU)

ผลลัพธ์ 1 แถวต่อ 1 รูป:
    relative_path, camera_id, timestamp, status,
    n_car, n_motorcycle, n_bus, n_truck, n_vehicles

ทำไมเขียนแบบ "ทยอยบันทึกเป็นก้อน (part)":
    Colab ตัดการเชื่อมต่อได้ตลอด ถ้าบันทึกตอนจบทีเดียวแล้วหลุดกลางทาง = เสียทั้งหมด
    เราจึงบันทึกทุก ๆ CHUNK_SIZE รูปเป็นไฟล์ part_00000.parquet, part_00001.parquet ...
    รันซ้ำเมื่อไหร่ ก้อนที่มีไฟล์แล้วจะถูกข้าม (resume ได้)

รันบน Colab (ดูขั้นตอนเต็มในแชท / README):
    python yolo_count.py \
        --image-dir /content/cctv_images \
        --manifest  /content/drive/MyDrive/dsde/manifest.parquet \
        --out-dir   /content/drive/MyDrive/dsde/yolo_parts
รวมผลเป็นไฟล์เดียว (หลังรันครบ):
    python yolo_count.py --merge --out-dir ... --merged-file .../yolo_counts.parquet
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

# เลข class ของชุดข้อมูล COCO ที่ YOLO ถูกสอนมา (0=person, 1=bicycle, 2=car, ...)
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

CHUNK_SIZE = 2000  # จำนวนรูปต่อ 1 ไฟล์ part (~30 ก้อนสำหรับ 6 หมื่นรูป)
BATCH_SIZE = 64    # จำนวนรูปที่ส่งเข้า GPU พร้อมกัน (GPU T4 รับไหว)


def load_image(path: Path):
    """เปิดรูป คืน (รูป, สถานะ) ถ้าเปิดไม่ได้คืน (None, 'unreadable')

    ไม่ให้รูปเสีย 1 รูปทำให้ทั้ง batch พัง: จับ error ไว้แล้วจดสถานะแทน
    """
    try:
        with Image.open(path) as img:
            return img.convert("RGB"), "ok"
    except Exception:
        return None, "unreadable"


def count_vehicles(result) -> dict:
    """รับผล YOLO ของ 1 รูป คืน dict จำนวนรถแต่ละประเภท

    result.boxes.cls = เลข class ของกรอบที่เจอ เช่น tensor([2., 2., 3., 0.])
                       (แปลว่าเจอ car 2 คัน, motorcycle 1 คัน, person 1 คน)
    """
    class_ids = result.boxes.cls.int().tolist()  # -> [2, 2, 3, 0]
    # ---------------------------------------------------------------
    # TODO 1: สร้าง dict ที่มี key เป็น "n_car", "n_motorcycle", "n_bus", "n_truck"
    #         และ value เป็นจำนวนครั้งที่เลข class นั้นอยู่ใน class_ids
    #   ตัวอย่าง: class_ids = [2, 2, 3, 0] -> {"n_car": 2, "n_motorcycle": 1, "n_bus": 0, "n_truck": 0}
    #   คำใบ้: วนลูป VEHICLE_CLASSES.items() จะได้ (เลข, ชื่อ) ทีละคู่
    #          list มีเมธอด .count(x) นับว่า x อยู่กี่ครั้ง
    #          ใช้ f"n_{ชื่อ}" สร้างชื่อ key
    # ---------------------------------------------------------------
    counts = {}
    for class_id, name in VEHICLE_CLASSES.items():
        # key = "n_" + ชื่อ, value = จำนวนครั้งที่เลข class นี้โผล่ใน class_ids
        counts[f"n_{name}"] = class_ids.count(class_id)
    return counts
    


def process_chunk(model, chunk: pd.DataFrame, image_dir: Path, conf: float) -> pd.DataFrame:
    """นับรถทุกรูปใน 1 ก้อน คืนตารางผลลัพธ์"""
    paths = [image_dir / p for p in chunk["relative_path"]]
    # เปิดรูปพร้อมกันหลายเธรด เพราะการอ่านไฟล์ช้ากว่าการคำนวณบน GPU
    with ThreadPoolExecutor(max_workers=8) as pool:
        loaded = list(pool.map(load_image, paths))

    empty = {f"n_{name}": 0 for name in VEHICLE_CLASSES.values()}
    counts = [None] * len(loaded)

    ok_idx = [i for i, (img, _) in enumerate(loaded) if img is not None]
    for start in range(0, len(ok_idx), BATCH_SIZE):
        batch_idx = ok_idx[start:start + BATCH_SIZE]
        images = [loaded[i][0] for i in batch_idx]
        # classes=... ให้ YOLO สนใจเฉพาะรถ, verbose=False ไม่ต้องพิมพ์ทุกรูป
        results = model.predict(
            images, conf=conf, classes=list(VEHICLE_CLASSES),
            verbose=False, batch=BATCH_SIZE,
        )
        for i, result in zip(batch_idx, results):
            counts[i] = count_vehicles(result)

    rows = []
    for (img, status), c in zip(loaded, counts):
        rows.append({"status": status, **(c if c is not None else empty)})
    out = pd.DataFrame(rows, index=chunk.index)

    # ---------------------------------------------------------------
    # TODO 2: เพิ่มคอลัมน์ n_vehicles = ผลรวมรถทุกประเภทในแถวนั้น
    #   คำใบ้: เลือก 4 คอลัมน์ n_car..n_truck แล้วใช้ .sum(axis=1)
    #          (axis=1 = รวมแนวนอนในแถวเดียวกัน, axis=0 = รวมแนวตั้งทั้งคอลัมน์)
    # ---------------------------------------------------------------
    # list(empty) = ["n_car", "n_motorcycle", "n_bus", "n_truck"]
    out["n_vehicles"] = out[list(empty)].sum(axis=1)

    keep = chunk[["relative_path", "camera_id", "timestamp"]]
    return pd.concat([keep, out], axis=1)


def run(args) -> None:
    from ultralytics import YOLO  # import ตรงนี้ เพื่อให้คำสั่ง --merge ใช้ได้โดยไม่ต้องลง ultralytics

    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(args.manifest).sort_values(["camera_id", "timestamp"])
    manifest = manifest.reset_index(drop=True)
    if args.limit:
        manifest = manifest.head(args.limit)  # ใช้ทดลองรันกับรูปไม่กี่ร้อยรูปก่อน

    model = YOLO(args.model)  # ครั้งแรกจะดาวน์โหลดน้ำหนักโมเดลให้อัตโนมัติ
    n_chunks = (len(manifest) + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"รูปทั้งหมด {len(manifest):,} รูป แบ่งเป็น {n_chunks} ก้อน, โมเดล {args.model}, conf={args.conf}")

    for k in range(n_chunks):
        part_file = out_dir / f"part_{k:05d}.parquet"
        if part_file.exists():
            print(f"ก้อน {k + 1}/{n_chunks}: มีแล้ว ข้าม")
            continue
        chunk = manifest.iloc[k * CHUNK_SIZE:(k + 1) * CHUNK_SIZE]
        result = process_chunk(model, chunk, image_dir, args.conf)
        # เขียนไฟล์ชั่วคราวก่อนแล้วค่อยเปลี่ยนชื่อ: ถ้าหลุดกลางการเขียน จะไม่เหลือไฟล์ครึ่ง ๆ
        tmp = part_file.with_suffix(".tmp")
        result.to_parquet(tmp, index=False)
        tmp.rename(part_file)
        print(f"ก้อน {k + 1}/{n_chunks}: เสร็จ (รถเฉลี่ย {result['n_vehicles'].mean():.1f} คัน/รูป)")


def merge(args) -> None:
    """รวม part ทั้งหมดเป็นไฟล์เดียว พร้อมพิมพ์ตัวเลขสำหรับเช็กผล"""
    parts = sorted(Path(args.out_dir).glob("part_*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    print(f"รวม {len(parts)} ก้อน = {len(df):,} รูป")
    print(f"รูปซ้ำ (relative_path ซ้ำ): {df['relative_path'].duplicated().sum()}")
    print("สถานะ:\n", df["status"].value_counts().to_string())
    print("สถิติจำนวนรถต่อรูป:\n", df["n_vehicles"].describe().round(2).to_string())
    df.to_parquet(args.merged_file, index=False)
    print(f"บันทึกแล้ว: {args.merged_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="นับรถในรูป CCTV ด้วย YOLO")
    parser.add_argument("--image-dir", help="โฟลเดอร์ที่มีโฟลเดอร์กล้องอยู่ข้างใน")
    parser.add_argument("--manifest", help="ไฟล์ manifest.parquet จาก Step 1")
    parser.add_argument("--out-dir", required=True, help="ที่เก็บไฟล์ part (ควรอยู่บน Drive)")
    parser.add_argument("--model", default="yolo11s.pt", help="ชื่อโมเดล เช่น yolo11n.pt / yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="ความมั่นใจขั้นต่ำของกรอบที่นับ")
    parser.add_argument("--limit", type=int, default=0, help="ทดลองรันแค่ N รูปแรก (0 = ทั้งหมด)")
    parser.add_argument("--merge", action="store_true", help="รวม part เป็นไฟล์เดียว")
    parser.add_argument("--merged-file", default="yolo_counts.parquet")
    args = parser.parse_args()

    if args.merge:
        merge(args)
    else:
        run(args)
