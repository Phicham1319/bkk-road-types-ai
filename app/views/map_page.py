"""หน้า 1: แผนที่ประเภทถนน (จุดกล้องสีตามกลุ่มที่ AI จัด) + ตารางสรุปกลุ่ม"""
import plotly.express as px
import streamlit as st

from data import COLORS, NAMES, cams, data, purity
from ui import hero, style

hero("CCTV 100 กล้อง · 25-31 ส.ค. 2026", "แผนที่ประเภทถนนจากภาพ CCTV",
     "AI (CLIP + K-Means) ดูภาพกลางวันกล้องละ 8 ภาพ แล้วจัดจุดกล้องเป็นกลุ่มตามหน้าตาของถนน")

c1, c2, c3, c4 = st.columns(4)
keep = data["dq"].set_index("reason").loc["keep"]
c1.metric("กล้อง", f"{len(cams)}")
c2.metric("ภาพที่ใช้ได้", f"{int(keep['images']):,}", f"{keep['percent']}% ของทั้งหมด", delta_color="off")
c3.metric("จำนวนกลุ่ม (k)", f"{cams['cluster'].nunique()}")
c4.metric("Purity เทียบ OSM", f"{purity():.2f}")

chosen = st.multiselect("แสดงกลุ่ม", NAMES, default=NAMES)
shown = cams[cams["cluster_name"].isin(chosen)]
fig = px.scatter_map(
    shown, lat="latitude", lon="longitude", color="cluster_name", color_discrete_map=COLORS,
    hover_name="location_en",
    hover_data={"camera_id": True, "osm_highway": True, "osm_lanes": True, "zs_label": True,
                "nearest_station": True, "station_distance_m": True,
                "latitude": False, "longitude": False, "cluster_name": False},
    center={"lat": cams["latitude"].mean(), "lon": cams["longitude"].mean()},  # ตั้งกลางกรุงเทพฯ เอง
    zoom=11, height=600, labels={"cluster_name": "กลุ่ม"}, map_style="open-street-map",
)
fig.update_traces(marker={"size": 13, "opacity": 0.9})
style(fig).update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0},
                         legend={"y": 0.99, "x": 0.01, "orientation": "v", "bgcolor": "rgba(255,255,255,.85)"})
with st.container(border=True):
    st.plotly_chart(fig, use_container_width=True)

st.subheader("สรุปแต่ละกลุ่ม")
with st.container(border=True):
    st.dataframe(data["summary"].rename(columns={
        "cluster_name": "กลุ่ม", "n_cameras": "กล้อง", "main_osm": "OSM หลัก", "median_lanes": "เลน (มัธยฐาน)",
        "elevated_share": "สัดส่วนมีทางยกระดับใกล้", "station_m": "ระยะถึงสถานี (ม.)", "peak_hour": "ชั่วโมงพีค",
        "peak_strength": "ความแรงพีค", "weekend_ratio": "เสาร์-อาทิตย์/ธรรมดา", "rain_ratio": "ฝน/ไม่ฝน"}),
        hide_index=True, use_container_width=True)
