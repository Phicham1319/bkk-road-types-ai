"""ส่วนหน้าตาที่ทุกหน้าใช้ร่วมกัน: CSS, แถบหัวเรื่อง, สไตล์กราฟ"""
from pathlib import Path

import streamlit as st

FONT = "IBM Plex Sans Thai"
CSS_FILE = Path(__file__).with_name("style.css")


def inject_css() -> None:
    """อ่าน style.css แล้วใส่ลงหน้าเว็บ (เรียกครั้งเดียวใน app.py ก่อนรันหน้า)"""
    st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def hero(tag: str, title: str, subtitle: str) -> None:
    """แถบหัวเรื่องไล่สีน้ำเงินด้านบนของแต่ละหน้า"""
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def style(fig, height: int | None = None):
    """ทำให้กราฟ plotly ทุกอันหน้าตาเดียวกัน: พื้นโปร่ง ฟอนต์ไทย เส้นกริดจาง"""
    fig.update_layout(template="plotly_white", font={"family": FONT, "color": "#0F172A"},
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin={"l": 10, "r": 10, "t": 40, "b": 10}, title_font={"size": 15},
                      legend={"orientation": "h", "y": 1.08, "title": None},
                      **({"height": height} if height else {}))
    fig.update_xaxes(gridcolor="#EEF2F7")
    fig.update_yaxes(gridcolor="#EEF2F7")
    return fig
