import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Olist Delivery & Review Intelligence", page_icon="📦", layout="wide")

import data_loader as dl  # noqa: E402
import ui  # noqa: E402
from views import overview, regression, classification, states, categories, sellers, years, predict  # noqa: E402

PAGES = {
    "🏠  Overview": overview,
    "📈  Regression analytics": regression,
    "🎯  Classification analytics": classification,
    "🗺️  State-wise analysis": states,
    "🛋️  Category-wise analysis": categories,
    "🏪  Seller analysis": sellers,
    "📅  Year-wise analysis": years,
    "🔮  Live prediction": predict,
}

ui.setup_page()

with st.sidebar:
    st.markdown("## 📦 Olist Analytics")
    st.caption("Delivery time & bad-review prediction · MITS SIP 2026 · Project 4")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()

missing = dl.missing_files()
if missing:
    ui.header("Files missing")
    st.error("The dashboard needs these files, which were not found:")
    for m in missing:
        st.code(m)
    st.markdown("Put **olist_models.joblib** in the `models/` folder and **orders_full.csv**, "
                "**test_delivery_predictions.csv**, **test_review_predictions.csv** in the `data/` folder "
                "(see README.md), then refresh this page.")
    st.stop()

try:
    bundle = dl.load_bundle()
except Exception as e:  # wrong library version, corrupted file, …
    ui.header("Could not load the model bundle")
    st.error(f"{type(e).__name__}: {e}")
    st.markdown("The models were saved with **scikit-learn 1.6.1** and **LightGBM 4.x**. "
                "Install the exact versions with `pip install -r requirements.txt` and restart.")
    st.stop()

with st.sidebar:
    m = bundle["days_model"][-1], bundle["review_model"][-1]
    st.markdown("**Loaded models**")
    st.caption(f"Delivery days: {type(m[0]).__name__}\n\nBad review: {type(m[1]).__name__}\n\n"
               f"Inputs: {len(bundle['inputs'])} features · cut-off {float(bundle['cut_off']):.2f}")

PAGES[page].render()
