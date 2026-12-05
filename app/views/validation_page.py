"""หน้า 3: AI vs OSM + คุณภาพข้อมูล (purity, silhouette, crosstab, ผล cleaning)"""
import pandas as pd
import plotly.express as px
import streamlit as st

from data import cams, data, purity
from ui import hero, style

hero("Validation · Data Quality", "AI เทียบ OpenStreetMap + คุณภาพข้อมูล",
     "กลุ่มที่ AI จัดตรงกับประเภทถนนจริงแค่ไหน และข้อมูลที่ใช้สะอาดแค่ไหน")

st.subheader("กลุ่มที่ AI จัด เทียบประเภทถนนจาก OpenStreetMap")
cross = data["cross"].drop(index="All", columns="All")
base = cams["osm_highway"].value_counts(normalize=True).max()
c1, c2 = st.columns(2)
c1.metric("Purity", f"{purity():.2f}", f"{purity() - base:+.2f} เทียบการเดาประเภทที่พบบ่อยสุด ({base:.2f})")
best = data["sil"].loc[data["sil"]["silhouette"].idxmax()]
c2.metric("Silhouette ของ k ที่เลือก", f"{best['silhouette']:.2f}", f"k = {int(best['k'])}", delta_color="off")
fig = px.imshow(cross, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                labels={"x": "ประเภทถนน OSM", "y": "กลุ่ม AI", "color": "กล้อง"}, height=350)
st.plotly_chart(style(fig), use_container_width=True)
st.caption("ข้อจำกัด: กลุ่มสะท้อนมุม/ความสูงของกล้องปนอยู่ด้วย เพราะ CLIP มองทั้งภาพ")

c1, c2 = st.columns(2)
with c1:
    st.subheader("เลือก k ด้วย silhouette")
    fig = px.bar(data["sil"], x="k", y="silhouette", text_auto=".2f", height=320)
    fig.update_traces(marker_color="#2563EB")
    st.plotly_chart(style(fig), use_container_width=True)
with c2:
    st.subheader("กลุ่ม AI เทียบ zero-shot ของ CLIP")
    zs = pd.crosstab(cams["cluster_name"], cams["zs_label"])
    st.plotly_chart(style(px.imshow(zs, text_auto=True, color_continuous_scale="Blues", aspect="auto", height=320)),
                    use_container_width=True)

st.divider()
st.subheader("คุณภาพข้อมูล (ผลจาก cleaning)")
labels = {"is_broken": "รูปเสีย (≤ 2,000 ไบต์)", "is_frozen": "รูปค้าง (ซ้ำรูปก่อนหน้า)",
          "is_out_of_hours": "นอกช่วง 06:00-20:59", "keep": "ใช้ได้"}
dq = data["dq"].assign(reason=lambda d: d["reason"].map(labels))
c1, c2 = st.columns([1, 2])
c1.dataframe(dq.rename(columns={"reason": "ประเภท", "images": "ภาพ", "percent": "%"}), hide_index=True)
worst = data["dq_cam"].head(10).assign(camera_id=lambda d: d["camera_id"].astype(str))
fig = px.bar(worst, x="camera_id", y="keep_percent", text_auto=".1f", height=300,
             labels={"camera_id": "กล้อง", "keep_percent": "% ภาพที่ใช้ได้"},
             title="10 กล้องที่เหลือภาพใช้ได้น้อยที่สุด")
fig.update_traces(marker_color="#F59E0B")
c2.plotly_chart(style(fig), use_container_width=True)

st.subheader("จำนวนภาพที่ใช้ได้ต่อวัน x ชั่วโมง")
grid = data["hourly"].pivot_table(index="date", columns="hour", values="n_images", aggfunc="sum")
st.plotly_chart(style(px.imshow(grid, color_continuous_scale="RdYlGn", aspect="auto", height=320,
                                labels={"x": "ชั่วโมง", "y": "วันที่", "color": "ภาพ"})), use_container_width=True)
st.caption("ช่องสีแดงเช้า 27 ส.ค. = ระบบกล้องดับพร้อมกัน (ติดป้าย low_coverage ไม่นำไปคิดรูปแบบรายชั่วโมง)")
