"""Pipeline หลักของโปรเจค: รันทุกขั้นตามลำดับด้วยคำสั่งเดียว

  ingest   : build_manifest   ทะเบียนรูปจากโฟลเดอร์ CCTV
  external : fetch_weather, fetch_osm, scrape_stations   ข้อมูลเสริม 3 แหล่ง (มี cache)
  clean    : clean_data       ติดป้ายรูปเสีย/ค้าง/นอกเวลา
  mart     : build_mart       ตารางสรุปสำหรับวิเคราะห์และ dashboard
  analyze  : analyze          จัดกลุ่ม + ตรวจกับ OSM + ตัวชี้วัดการจราจร (k ตาม silhouette)

YOLO (Step 2) และ CLIP (Step 2b) ใช้ GPU จึงรันบน Colab แยก -> pipeline แค่ "ตรวจว่ามีผลลัพธ์แล้ว"

รัน 1 รอบ:          .venv/bin/python run_pipeline.py
รันต่อเนื่องทุก 60 นาที: .venv/bin/python run_pipeline.py --every 60
   (เหมาะกับกรณีมีรูปใหม่เข้ามาเรื่อย ๆ: ทุกขั้นอ่านจากไฟล์ล่าสุดเสมอ ข้อมูลเสริมใช้ cache ไม่ถามซ้ำ)
บันทึกการรัน: logs/pipeline.log
"""
import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

STEPS = [
    ("ingest", "build_manifest.py"),
    ("external", "fetch_weather.py"),
    ("external", "fetch_osm.py"),
    ("external", "scrape_stations.py"),
    ("clean", "clean_data.py"),
    ("mart", "build_mart.py"),
    ("analyze", "analyze.py"),
]
# ผลจาก Colab ที่ต้องมีก่อนขั้น clean/mart
COLAB_OUTPUTS = [
    ROOT / "data" / "interim" / "yolo_counts.parquet",
    ROOT / "data" / "interim" / "clip" / "clip_zeroshot.parquet",
]

(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(ROOT / "logs" / "pipeline.log", encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger("pipeline")


def run_once() -> bool:
    """รันทุกขั้น 1 รอบ คืน True ถ้าสำเร็จทั้งหมด (ขั้นไหนพัง หยุดทันที ไม่รันขั้นถัดไปด้วยข้อมูลเก่า)"""
    missing = [p.relative_to(ROOT) for p in COLAB_OUTPUTS if not p.exists()]
    if missing:
        log.error("ยังไม่มีผลจาก Colab: %s -> รัน YOLO/CLIP บน Colab แล้วดาวน์โหลดมาก่อน", missing)
        return False

    started = time.time()
    for stage, script in STEPS:
        t0 = time.time()
        log.info("เริ่ม [%s] %s", stage, script)
        result = subprocess.run([sys.executable, str(SRC / script)], cwd=ROOT, capture_output=True, text=True)
        if result.returncode != 0:
            log.error("พัง [%s] %s\n%s", stage, script, result.stderr[-2000:])
            return False
        log.info("เสร็จ [%s] %s (%.1f วินาที)", stage, script, time.time() - t0)
    log.info("pipeline สำเร็จทั้งหมดใน %.1f วินาที", time.time() - started)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="รัน data pipeline ทั้งหมด")
    parser.add_argument("--every", type=int, default=0, help="รันซ้ำทุก N นาที (0 = รันรอบเดียว)")
    args = parser.parse_args()

    if args.every <= 0:
        sys.exit(0 if run_once() else 1)
    while True:  # โหมดต่อเนื่อง: กด Ctrl+C เพื่อหยุด
        run_once()
        log.info("รอ %d นาทีก่อนรอบถัดไป", args.every)
        time.sleep(args.every * 60)
