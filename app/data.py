"""โหลดข้อมูลสำหรับ dashboard: อ่านเฉพาะตารางเล็กใน data/processed/ (ผลจาก run_pipeline.py)"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
IMAGE_DIR = ROOT / "data" / "raw" / "cctv_images"
SELECTED = ROOT / "data" / "interim" / "clip" / "clip_selected_images.parquet"


@st.cache_data  # อ่านไฟล์ครั้งเดียว แล้วจำไว้ (ไม่อ่านใหม่ทุกครั้งที่กดปุ่มหรือเปลี่ยนหน้า)
def load() -> dict:
    dim = pd.read_parquet(PROCESSED / "camera_dim.parquet")
    clusters = pd.read_parquet(PROCESSED / "camera_clusters.parquet")
    return {
        "cams": dim.merge(clusters, on="camera_id"),
        "profiles": pd.read_parquet(PROCESSED / "cluster_profiles.parquet"),
        "summary": pd.read_csv(PROCESSED / "cluster_summary.csv"),
        "cross": pd.read_csv(PROCESSED / "osm_crosstab.csv", index_col=0),
        "sil": pd.read_csv(PROCESSED / "silhouette.csv"),
        "dq": pd.read_csv(PROCESSED / "data_quality.csv"),
        "dq_cam": pd.read_csv(PROCESSED / "data_quality_camera.csv"),
        "hourly": pd.read_parquet(PROCESSED / "hourly_counts.parquet"),
        "selected": pd.read_parquet(SELECTED) if SELECTED.exists() else None,
    }


data = load()
cams = data["cams"]
NAMES = sorted(cams["cluster_name"].unique())
# สีประจำกลุ่ม ใช้ชุดเดียวกันทุกกราฟ ผู้ชมจะจำสีได้ข้ามหน้า
COLORS = dict(zip(NAMES, ["#2563EB", "#F59E0B", "#10B981"]))  # น้ำเงิน / อำพัน / เขียว


def purity() -> float:
    """สัดส่วนกล้องที่อยู่ในประเภท OSM ที่พบมากสุดของกลุ่มตัวเอง"""
    cross = data["cross"].drop(index="All", columns="All")
    return cross.max(axis=1).sum() / cross.to_numpy().sum()
