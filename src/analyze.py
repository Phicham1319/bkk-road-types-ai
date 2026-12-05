"""Step 6: จัดกลุ่มถนนด้วย AI + ตรวจกับ OSM + เทียบรูปแบบการจราจรระหว่างกลุ่ม

ส่วน A จัดกลุ่ม : K-Means บน CLIP embedding (1 เวกเตอร์ต่อกล้อง) ลอง k = 3..6 วัดด้วย silhouette
                 + PCA ย่อ 512 มิติเหลือ 2 มิติไว้พล็อต + ภาพตัวอย่างต่อกลุ่ม (ไว้ดูแล้วตั้งชื่อ)
ส่วน B ตรวจ    : crosstab กลุ่ม x ประเภทถนน OSM + purity
ส่วน C เทียบ   : รูปแบบรายชั่วโมงต่อกล้อง (หักค่าพื้นฐาน แล้วหารค่าเฉลี่ยของกล้องตัวเอง)
                 -> ชั่วโมงพีค, ความแรงของพีค, วันธรรมดา vs เสาร์-อาทิตย์, ฝนตก vs ไม่ตก

รอบแรก: .venv/bin/python src/analyze.py            (ดู silhouette + ภาพใน data/interim/clusters/)
รอบสอง: .venv/bin/python src/analyze.py --k 4      (หลังเลือก k และตั้งชื่อกลุ่มใน CLUSTER_NAMES)
ออก: data/processed/camera_clusters.parquet  1 แถวต่อกล้อง: กลุ่ม, PCA, ตัวชี้วัดการจราจร
     data/processed/cluster_profiles.parquet  กลุ่ม x ประเภทวัน x ชั่วโมง: ดัชนีรถ
     data/processed/silhouette.csv, osm_crosstab.csv, cluster_summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
CLIP_DIR = ROOT / "data" / "interim" / "clip"
IMAGE_DIR = ROOT / "data" / "raw" / "cctv_images"
SHEET_DIR = ROOT / "data" / "interim" / "clusters"

K_RANGE = range(3, 7)
SEED = 42                   # K-Means สุ่มจุดเริ่ม -> ตั้ง seed ให้รันซ้ำได้ผลเดิม
DAYLIGHT = range(6, 19)     # 06:00-18:59 ใช้วัดพีค (หลัง ~18:40 ฟ้ามืด YOLO นับได้น้อยลงเพราะมองไม่เห็น ไม่ใช่รถน้อย)
BASELINE_Q = 0.05           # ค่าพื้นฐานของกล้อง = เปอร์เซ็นไทล์ที่ 5 ของจำนวนรถรายชั่วโมง (แทน "ของที่อยู่กับที่" เช่น ตึกที่ YOLO นับเป็นรถ)

# ตั้งชื่อหลังดูภาพตัวอย่างแต่ละกลุ่ม (เลขกลุ่ม -> ชื่อ) ถ้าไม่ใส่จะใช้ชื่อ "กลุ่ม 0", "กลุ่ม 1", ...
#   ตั้งจากการดูภาพใน data/interim/clusters/ (k=3, seed=42) + ประเภทถนน OSM ส่วนใหญ่ของกลุ่ม
CLUSTER_NAMES: dict[int, str] = {
    0: "ทางแยกย่านตึกแถว",        # กล้องติดต่ำ ทางแยก ย่านเมืองเก่า, OSM ส่วนใหญ่ secondary
    1: "ทางด่วน/ถนนใหญ่มุมสูง",    # กล้องมุมสูง ทางด่วน สะพานข้ามแยก, มีทางยกระดับใกล้ 65%
    2: "ถนนสายหลักในเมือง",        # มองลงถนนสายหลัก รถหนาแน่น, OSM ส่วนใหญ่ primary
}


# ============================== ส่วน A: จัดกลุ่ม ==============================
def load_embeddings() -> tuple[pd.DataFrame, np.ndarray]:
    emb = pd.read_parquet(CLIP_DIR / "clip_camera_embeddings.parquet").sort_values("camera_id")
    return emb[["camera_id"]].reset_index(drop=True), emb.drop(columns="camera_id").to_numpy()


def silhouette_table(x: np.ndarray) -> pd.DataFrame:
    """silhouette ใกล้ 1 = กลุ่มแยกกันชัด, ใกล้ 0 = กลุ่มซ้อนกัน"""
    rows = []
    for k in K_RANGE:
        labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(x)
        rows.append({"k": k, "silhouette": round(silhouette_score(x, labels, metric="cosine"), 4),
                     "smallest_cluster": int(np.bincount(labels).min())})
    return pd.DataFrame(rows)


def contact_sheets(clusters: pd.DataFrame) -> None:
    """ภาพตัวอย่างต่อกลุ่ม: กล้องละ 1 รูป (รูปกลางวันที่ CLIP ใช้) สูงสุด 16 กล้อง ไว้ดูแล้วตั้งชื่อกลุ่ม"""
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    selected = pd.read_parquet(CLIP_DIR / "clip_selected_images.parquet")
    one_per_cam = selected.groupby("camera_id").nth(3)  # รูปที่ 4 จาก 8 (กลาง ๆ ช่วงเวลาที่เลือก)
    w, h, cols = 352, 288, 4
    for k, group in clusters.groupby("cluster"):
        cams = one_per_cam[one_per_cam["camera_id"].isin(group["camera_id"])].head(16)
        n_rows = (len(cams) + cols - 1) // cols
        sheet = Image.new("RGB", (w * cols, (h + 20) * n_rows), "black")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(cams.itertuples()):
            x, y = (i % cols) * w, (i // cols) * (h + 20)
            with Image.open(IMAGE_DIR / row.relative_path) as img:
                sheet.paste(img.convert("RGB").resize((w, h)), (x, y + 20))
            draw.text((x + 4, y + 4), f"cam {row.camera_id}", fill="white")
        sheet.save(SHEET_DIR / f"cluster_{k}.png")


# ============================== ส่วน C: รูปแบบรายชั่วโมง ==============================
def camera_profiles(hourly: pd.DataFrame) -> pd.DataFrame:
    """ดัชนีรถรายชั่วโมงของแต่ละกล้อง: 1.0 = เท่าค่าเฉลี่ยของกล้องตัวเอง, 1.5 = มากกว่าปกติ 50%"""
    h = hourly[~hourly["low_coverage"]].copy()
    baseline = h.groupby("camera_id")["mean_vehicles"].quantile(BASELINE_Q).rename("baseline")
    h = h.join(baseline, on="camera_id")
    # หักของที่อยู่กับที่ออก (ติดลบไม่ได้ -> clip ที่ 0)
    h["moving"] = (h["mean_vehicles"] - h["baseline"]).clip(lower=0)
    # ---------------------------------------------------------------
    # TODO 1: สร้างคอลัมน์ index = moving หารด้วย "ค่าเฉลี่ยของ moving ในกล้องเดียวกัน"
    #   ทำไม: กล้องมุมกว้างเห็นรถ 15 คัน กล้องมุมแคบเห็น 3 คัน ถ้าไม่หาร จะเทียบรูปแบบข้ามกล้องไม่ได้
    #   คำใบ้: h.groupby("camera_id")["moving"].transform("mean")
    #          transform คืนค่าเฉลี่ยของกลุ่ม "ซ้ำทุกแถว" ทำให้ขนาดเท่าเดิม หารกันตรง ๆ ได้
    #          (ต่างจาก .mean() ที่คืน 1 ค่าต่อกล้อง)
    # ---------------------------------------------------------------
    h["index"] = h["moving"] / h.groupby("camera_id")["moving"].transform("mean")
    return h


def traffic_metrics(h: pd.DataFrame) -> pd.DataFrame:
    """ตัวชี้วัดต่อกล้อง (คิดเฉพาะชั่วโมงกลางวัน ไม่ให้ความมืดตอนค่ำบิดผล)"""
    day = h[h["hour"].isin(DAYLIGHT)]
    weekday_curve = day[~day["is_weekend"]].groupby(["camera_id", "hour"])["index"].mean().unstack()
    m = pd.DataFrame({
        "peak_hour": weekday_curve.idxmax(axis=1),                                  # ชั่วโมงที่ดัชนีสูงสุด (วันธรรมดา)
        "peak_strength": weekday_curve.max(axis=1) / weekday_curve.mean(axis=1),    # พีคสูงกว่าค่าเฉลี่ยทั้งวันกี่เท่า
        "weekend_ratio": day[day["is_weekend"]].groupby("camera_id")["index"].mean()
                         / day[~day["is_weekend"]].groupby("camera_id")["index"].mean(),
    })
    # ฝน: เทียบชั่วโมงฝนตกกับชั่วโมงเดียวกัน (กล้องเดียวกัน ประเภทวันเดียวกัน) ที่ฝนไม่ตก -> ตัดผลของ "เวลา" ออก
    dry = day[~day["is_rain"]].groupby(["camera_id", "hour", "is_weekend"])["index"].mean().rename("dry_index")
    wet = day[day["is_rain"]].join(dry, on=["camera_id", "hour", "is_weekend"])
    m["rain_ratio"] = (wet.groupby("camera_id")["index"].mean() / wet.groupby("camera_id")["dry_index"].mean())
    return m.reset_index()


def cluster_profiles(h: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    h = h.merge(clusters[["camera_id", "cluster", "cluster_name"]], on="camera_id")
    h["day_type"] = np.where(h["is_weekend"], "เสาร์-อาทิตย์", "วันธรรมดา")
    return (h.groupby(["cluster", "cluster_name", "day_type", "hour"])["index"]
             .agg(index="mean", n_cameras="size").reset_index())


# ============================== main ==============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, help="จำนวนกลุ่ม (ไม่ใส่ = ใช้ k ที่ silhouette สูงสุด)")
    args = parser.parse_args()

    cams, x = load_embeddings()
    sil = silhouette_table(x)
    print("=== A. silhouette ต่อ k ===\n", sil.to_string(index=False))
    k = args.k or int(sil.loc[sil["silhouette"].idxmax(), "k"])
    print(f"ใช้ k = {k}")

    cams["cluster"] = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(x)
    cams["cluster_name"] = cams["cluster"].map(lambda c: CLUSTER_NAMES.get(c, f"กลุ่ม {c}"))
    pca = PCA(n_components=2, random_state=SEED).fit(x)
    cams[["pc1", "pc2"]] = pca.transform(x)
    print(f"PCA 2 มิติอธิบายความแปรปรวนได้ {pca.explained_variance_ratio_.sum():.0%} (ภาพ 2D เป็นแค่เงา ไม่ใช่ระยะจริงทั้งหมด)")
    contact_sheets(cams)
    print(f"ภาพตัวอย่างต่อกลุ่ม: {SHEET_DIR.relative_to(ROOT)}/cluster_*.png")

    # ---------- B: ตรวจกับ OSM ----------
    dim = pd.read_parquet(PROCESSED / "camera_dim.parquet")
    cams = cams.merge(dim, on="camera_id")
    cross = pd.crosstab(cams["cluster_name"], cams["osm_highway"], margins=True)
    purity = cross.drop("All").drop(columns="All").max(axis=1).sum() / len(cams)
    print("\n=== B. กลุ่ม x ประเภทถนน OSM ===\n", cross.to_string())
    print(f"purity = {purity:.2f}  (สัดส่วนกล้องที่อยู่ในประเภท OSM ที่เป็นเสียงข้างมากของกลุ่มตัวเอง)")
    print(f"เทียบ: ถ้าทายทุกกล้องเป็นประเภทที่พบบ่อยสุด จะได้ {dim['osm_highway'].value_counts(normalize=True).max():.2f}")
    print("\nกลุ่ม x zero-shot:\n", pd.crosstab(cams["cluster_name"], cams["zs_label"]).to_string())

    # ---------- C: เทียบการจราจร ----------
    hourly = pd.read_parquet(PROCESSED / "hourly_counts.parquet")
    h = camera_profiles(hourly)
    cams = cams.merge(traffic_metrics(h), on="camera_id", how="left")
    profiles = cluster_profiles(h, cams)

    summary = cams.groupby("cluster_name").agg(
        n_cameras=("camera_id", "size"),
        main_osm=("osm_highway", lambda s: s.mode().iat[0]),
        median_lanes=("osm_lanes", "median"),
        elevated_share=("osm_elevated_nearby", "mean"),
        station_m=("station_distance_m", "median"),
        peak_hour=("peak_hour", lambda s: s.mode().iat[0]),
        peak_strength=("peak_strength", "median"),
        weekend_ratio=("weekend_ratio", "median"),
        rain_ratio=("rain_ratio", "median"),
    ).round(2)
    print("\n=== C. สรุปต่อกลุ่ม ===\n", summary.to_string())

    PROCESSED.mkdir(parents=True, exist_ok=True)
    keep_cols = ["camera_id", "cluster", "cluster_name", "pc1", "pc2",
                 "peak_hour", "peak_strength", "weekend_ratio", "rain_ratio"]
    cams[keep_cols].to_parquet(PROCESSED / "camera_clusters.parquet", index=False)
    profiles.to_parquet(PROCESSED / "cluster_profiles.parquet", index=False)
    sil.to_csv(PROCESSED / "silhouette.csv", index=False)
    cross.to_csv(PROCESSED / "osm_crosstab.csv")
    summary.to_csv(PROCESSED / "cluster_summary.csv")
    print("\nบันทึกแล้วใน data/processed/")
