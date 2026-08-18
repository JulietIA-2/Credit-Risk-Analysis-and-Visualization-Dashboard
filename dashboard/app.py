import streamlit as st
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from src.theme import render_sidebar_brand, inject_css, INDIGO, TEAL, CORAL
from src.model import models_are_ready
from src.data import data_is_ready

st.set_page_config(page_title="CreditRisk Dashboard", page_icon="📊", layout="wide")
inject_css()
render_sidebar_brand()

st.title("CreditRisk Dashboard")
st.caption("Tuned XGBoost — Home Credit Default Risk")

st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    if models_are_ready():
        st.success("Model files found — `models/xgboost_selected_features.json` + `selected_features.json`")
    else:
        st.error(
            "Model files not found. Place `xgboost_selected_features.json` and "
            "`selected_features.json` (from `015b_xgboost_dashboard_prep.ipynb`) in the `models/` folder."
        )
with col2:
    if data_is_ready():
        st.success("Test data found — `data/dashboard_test_data.csv`")
    else:
        st.error("Test data not found. Place `dashboard_test_data.csv` (from `scripts/trim_dashboard_data.py`) in the `data/` folder.")

st.markdown("---")
st.markdown("""
Use the sidebar to navigate:

- **Portfolio Overview** — portfolio-level risk snapshot
- **Applicant Explorer** — look up an existing applicant and see their SHAP explanation
- **Model Performance** — ROC/PR curves, confusion matrix, model comparison
- **Feature Drivers** — global feature importance and the VIF+RFECV selection story
- **Threshold Simulator** — adjust decision thresholds, see the impact live
- **Load New Data** — score a new applicant (quick form) or a batch (CSV upload)
- **Explainability** — SHAP explanation for whatever was just scored on Load New Data
""")
