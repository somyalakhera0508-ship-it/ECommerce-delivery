import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

NAVY = "#1B2A41"
ORANGE = "#F26B38"
TEAL = "#1A9E8F"
RED = "#D64545"
BLUE = "#3B6FB6"
GREY = "#8A94A6"
SEQ = [BLUE, ORANGE, TEAL, "#8E6CC0", "#E2A93B", RED, "#5BA3C7", GREY]

pio.templates["olist"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=NAVY),
        colorway=SEQ,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#E6E9EF", zerolinecolor="#E6E9EF"),
        yaxis=dict(gridcolor="#E6E9EF", zerolinecolor="#E6E9EF"),
        margin=dict(l=10, r=10, t=50, b=10),
        title=dict(font=dict(size=16)),
        hoverlabel=dict(font_size=12),
    )
)
pio.templates.default = "plotly_white+olist"

CSS = f"""
<style>
.block-container {{padding-top: 3.2rem; padding-bottom: 2rem;}}
[data-testid="stSidebar"] {{background: {NAVY};}}
[data-testid="stSidebar"] * {{color: #F4F6FA !important;}}
[data-testid="stSidebar"] .stRadio label p {{font-size: 15px;}}
.page-title {{font-size: 30px; font-weight: 700; color: {NAVY}; margin-bottom: 0;}}
.page-sub {{color: {GREY}; margin-top: 2px; margin-bottom: 18px;}}
.kpi {{background: #FFFFFF; border: 1px solid #E6E9EF; border-left: 5px solid var(--accent);
       border-radius: 12px; padding: 14px 16px; box-shadow: 0 2px 6px rgba(27,42,65,0.06); height: 100%;}}
.kpi .label {{font-size: 12.5px; color: {GREY}; text-transform: uppercase; letter-spacing: .4px;}}
.kpi .value {{font-size: 26px; font-weight: 700; color: {NAVY}; line-height: 1.25;}}
.kpi .note {{font-size: 12.5px; color: {GREY};}}
.result {{border-radius: 14px; padding: 20px 22px; color: white;}}
.result .big {{font-size: 40px; font-weight: 800; line-height: 1.1;}}
.result .small {{font-size: 14px; opacity: .92;}}
</style>
"""


def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title, subtitle=""):
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(col, label, value, note="", accent=BLUE):
    col.markdown(f'<div class="kpi" style="--accent:{accent}"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)


def kpi_row(items):
    """items = list of (label, value, note, accent)"""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        kpi(col, *item)
    st.write("")


def result_card(col, title, big, small, color):
    col.markdown(f'<div class="result" style="background:{color}"><div class="small">{title}</div>'
                 f'<div class="big">{big}</div><div class="small">{small}</div></div>', unsafe_allow_html=True)


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}%"


def show(fig, height=None):
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None)
