"""Step 7: Dashboard (Streamlit) 3 หน้า  -- ไฟล์นี้เป็นแค่ "ประตูทางเข้า"

โครงไฟล์:
  app.py                   ตั้งค่าหน้าเว็บ + ใส่ CSS + เมนูนำทาง
  style.css                หน้าตา (ฟอนต์ การ์ด แถบหัวเรื่อง แถบเมนู)
  ui.py                    hero() แถบหัวเรื่อง, style() แต่งกราฟ
  data.py                  load() อ่านตารางจาก data/processed/, สีประจำกลุ่ม, purity()
  views/map_page.py        หน้า 1 แผนที่ประเภทถนน
  views/clusters_page.py   หน้า 2 กลุ่มถนน + การจราจร
  views/validation_page.py หน้า 3 AI vs OSM + คุณภาพข้อมูล

รัน: .venv/bin/streamlit run app/app.py
"""
import streamlit as st

from ui import inject_css

st.set_page_config(page_title="AI จัดประเภทถนน กทม.", page_icon="🚦", layout="wide")
inject_css()

pg = st.navigation([
    st.Page("views/map_page.py", title="แผนที่ประเภทถนน", icon="🗺️", default=True),
    st.Page("views/clusters_page.py", title="กลุ่มถนน + การจราจร", icon="🚗"),
    st.Page("views/validation_page.py", title="AI vs OSM + คุณภาพข้อมูล", icon="✅"),
])
pg.run()
