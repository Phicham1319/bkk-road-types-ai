"""หน้า 2: กลุ่มถนน + การจราจร (แกลเลอรีภาพต่อกลุ่ม, กราฟรายชั่วโมง, PCA)"""
import plotly.express as px
import streamlit as st

from data import COLORS, IMAGE_DIR, NAMES, cams, data
from ui import hero, style

hero("Data Science · Insights", "กลุ่มถนน + รูปแบบการจราจร",
     "ดูภาพตัวอย่างของแต่ละกลุ่ม แล้วเทียบว่ารถมากน้อยตามชั่วโมงต่างกันอย่างไร")
name = st.segmented_control("เลือกกลุ่ม", NAMES, default=NAMES[0]) or NAMES[0]
group = cams[cams["cluster_name"] == name]
row = data["summary"].set_index("cluster_name").loc[name]

c1, c2, c3, c4 = st.columns(4)
c1.metric("กล้องในกลุ่ม", int(row["n_cameras"]))
c2.metric("ชั่วโมงพีค (วันธรรมดา)", f"{int(row['peak_hour']):02d}:00")
c3.metric("เสาร์-อาทิตย์ เทียบวันธรรมดา", f"{row['weekend_ratio']:.2f}")
c4.metric("ฝนตก เทียบไม่ตก", f"{row['rain_ratio']:.2f}")

# --- แกลเลอรี ---
st.subheader(f"ภาพตัวอย่าง · {name}")
sel = data["selected"]
if sel is None or not IMAGE_DIR.exists():
    st.info("ไม่พบรูปต้นฉบับในเครื่อง (data/raw/cctv_images) จึงข้ามแกลเลอรี")
else:
    sample = sel[sel["camera_id"].isin(group["camera_id"])].groupby("camera_id").nth(3).head(8)
    cols = st.columns(4)
    for i, r in enumerate(sample.itertuples()):
        name_en = group.loc[group["camera_id"] == r.camera_id, "location_en"].iat[0]
        cols[i % 4].image(str(IMAGE_DIR / r.relative_path), caption=f"กล้อง {r.camera_id}: {name_en}")

# --- กราฟรายชั่วโมง ---
st.subheader("ดัชนีรถรายชั่วโมง (1.0 = ระดับปกติของกล้องนั้น)")
day_type = st.segmented_control("ประเภทวัน", ["วันธรรมดา", "เสาร์-อาทิตย์"], default="วันธรรมดา") or "วันธรรมดา"
prof = data["profiles"][data["profiles"]["day_type"] == day_type]
fig = px.line(prof, x="hour", y="index", color="cluster_name", color_discrete_map=COLORS, markers=True,
              labels={"hour": "ชั่วโมง", "index": "ดัชนีรถ", "cluster_name": "กลุ่ม"}, height=420)
for trace in fig.data:  # เน้นกลุ่มที่เลือก ที่เหลือจาง
    trace.update(line={"width": 4 if trace.name == name else 1.5}, opacity=1 if trace.name == name else 0.35)
fig.add_vrect(x0=18.5, x1=20.5, fillcolor="grey", opacity=0.15, line_width=0,
              annotation_text="ฟ้ามืด: YOLO นับได้น้อยลง", annotation_position="top left")
style(fig).update_layout(xaxis={"dtick": 1})
with st.container(border=True):
    st.plotly_chart(fig, use_container_width=True)

# --- PCA ---
st.subheader("ตำแหน่งของกล้องในพื้นที่ embedding (ย่อเหลือ 2 มิติด้วย PCA)")
fig = px.scatter(cams, x="pc1", y="pc2", color="cluster_name", color_discrete_map=COLORS,
                 hover_name="location_en", hover_data=["camera_id", "osm_highway"],
                 labels={"cluster_name": "กลุ่ม"}, height=450)
fig.update_traces(marker={"size": 11, "line": {"width": 1, "color": "white"}})
with st.container(border=True):
    st.plotly_chart(style(fig), use_container_width=True)
st.caption("จุดที่อยู่ใกล้กัน = ภาพหน้าตาคล้ายกันในสายตาของ CLIP (ภาพ 2 มิติเป็นเพียงเงาของ 512 มิติ)")
