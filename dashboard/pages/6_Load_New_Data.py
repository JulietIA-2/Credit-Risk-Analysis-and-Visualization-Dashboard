import streamlit as st
import sys, os
import pandas as pd
import numpy as np
import joblib
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.theme import render_sidebar_brand, inject_css, INDIGO, TEAL, AMBER, CORAL
from src.model import load_model, load_selected_features, predict_proba, models_are_ready
from src.remote import ensure_file

st.set_page_config(page_title="Load New Data", layout="wide")
inject_css()
render_sidebar_brand()

st.title("Load New Data")
st.caption("Score a new applicant, or upload a batch of already-processed applications.")

QUICK_MODEL_PATH = "models/quick_score/quick_score_model.pkl"
QUICK_FEATURES_PATH = "models/quick_score/quick_score_features.json"


@st.cache_resource
def load_quick_score_model():
    if not ensure_file(QUICK_MODEL_PATH, "quick_score_model"):
        return None
    return joblib.load(QUICK_MODEL_PATH)


@st.cache_resource
def load_quick_score_features():
    if not ensure_file(QUICK_FEATURES_PATH, "quick_score_features"):
        return None
    with open(QUICK_FEATURES_PATH) as f:
        return json.load(f)


tab1, tab2 = st.tabs(["Quick Score (single applicant)", "Batch Upload (CSV)"])

# ============================================================
# TAB 1 — Quick Score: a small, separate model on directly-
# derivable fields only. NOT the main 167-feature model — see
# the note below for why.
# ============================================================
with tab1:
    st.info(
        "This uses a **separate, lighter model** trained on fields a stakeholder can type in "
        "directly (income, loan amount, age, employment, external bureau scores). It does **not** "
        "have access to full bureau/previous-application history the way the main model does, so "
        "treat this as an illustrative estimate, not the production-accuracy score — see 'About this "
        "model' below.",
        icon="ℹ️",
    )

    quick_model = load_quick_score_model()
    quick_features = load_quick_score_features()

    if quick_model is None:
        st.warning(
            "Quick-score model not found. Run `scripts/train_quick_score_model.py` in Colab "
            "and copy the output into `models/quick_score/`."
        )
    else:
        with st.form("quick_score_form"):
            col1, col2 = st.columns(2)
            with col1:
                income = st.number_input("Annual Income", min_value=10000, max_value=10_000_000, value=180000, step=10000)
                credit = st.number_input("Loan Amount Requested", min_value=10000, max_value=5_000_000, value=500000, step=10000)
                annuity = st.number_input("Annual Repayment (Annuity)", min_value=1000, max_value=200000, value=25000, step=1000)
                children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
            with col2:
                age = st.slider("Age (years)", min_value=18, max_value=75, value=35)
                employed_years = st.slider("Years Employed", min_value=0, max_value=45, value=5)
                ext1 = st.slider("External Bureau Score 1", 0.0, 1.0, 0.5, 0.01)
                ext2 = st.slider("External Bureau Score 2", 0.0, 1.0, 0.5, 0.01)
                ext3 = st.slider("External Bureau Score 3", 0.0, 1.0, 0.5, 0.01)

            submitted = st.form_submit_button("Score This Applicant", type="primary", use_container_width=True)

        if submitted:
            row = pd.DataFrame([{
                "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
                "AGE_YEARS": age, "YEARS_EMPLOYED": employed_years,
                "CNT_CHILDREN": children,
                "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
                "DEBT_TO_INCOME": credit / (income + 1), "ANNUITY_TO_INCOME": annuity / (income + 1),
            }])[quick_features].astype("float64")

            prob = quick_model.predict_proba(row)[0][1]
            st.session_state["last_quick_score"] = {"input": row, "probability": prob}

            st.markdown("---")
            c1, c2 = st.columns(2)
            c1.metric("Estimated Default Probability", f"{prob*100:.1f}%")
            band = "High" if prob >= 0.30 else ("Medium" if prob >= 0.15 else "Low")
            band_color = {"Low": TEAL, "Medium": AMBER, "High": CORAL}[band]
            c2.markdown(
                f"<div style='background:{band_color}22;border:1px solid {band_color};"
                f"border-radius:10px;padding:14px;text-align:center;'>"
                f"<span style='color:{band_color};font-weight:700;font-size:18px;'>{band} Risk</span></div>",
                unsafe_allow_html=True,
            )
            st.caption("Full SHAP explanation for this score is on the Explainability page.")

    with st.expander("About this model"):
        st.markdown(f"""
        **Why a separate model?** The main dashboard model uses 167 features selected from 523
        engineered ones — most of those require joining bureau history, previous applications, and
        instalment records, which a simple form can't provide. This quick-score model instead uses
        only fields directly available at application time: {', '.join(quick_features) if quick_features else 'income, loan amount, annuity, age, employment, external bureau scores, and two simple ratios'}.

        **Trade-off**: meaningfully lower accuracy than the main model, in exchange for being usable
        without any external data lookups.
        """)

# ============================================================
# TAB 2 — Batch upload: uses the REAL 167-feature model,
# unchanged. Requires the uploaded CSV to already contain those
# columns (e.g. an export from a system that has bureau data).
# ============================================================
with tab2:
    st.info(
        "This uses the **real production model** (167 features) — no accuracy trade-off. "
        "The uploaded file needs to already contain all required columns, e.g. an export from "
        "a system with bureau/previous-application data already joined in.",
        icon="ℹ️",
    )

    if not models_are_ready():
        st.warning("Main model files not found — see the Home page.")
    else:
        booster = load_model()
        features = load_selected_features()

        st.download_button(
            "Download required column list",
            data=json.dumps(features, indent=2) if features else "[]",
            file_name="required_columns.json",
        )

        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing = [f for f in features if f not in batch_df.columns]
            if missing:
                st.error(f"Uploaded file is missing {len(missing)} required column(s): {missing[:10]}"
                          + (" ..." if len(missing) > 10 else ""))
            else:
                proba = predict_proba(booster, batch_df, features)
                batch_df = batch_df.copy()
                batch_df["predicted_default_probability"] = proba
                st.success(f"Scored {len(batch_df):,} applicants.")
                id_col = "SK_ID_CURR" if "SK_ID_CURR" in batch_df.columns else None
                show_cols = ([id_col] if id_col else []) + ["predicted_default_probability"]
                st.dataframe(batch_df[show_cols].sort_values("predicted_default_probability", ascending=False),
                             use_container_width=True, hide_index=True)
                st.download_button(
                    "Download scored results",
                    data=batch_df.to_csv(index=False),
                    file_name="scored_applicants.csv",
                )
