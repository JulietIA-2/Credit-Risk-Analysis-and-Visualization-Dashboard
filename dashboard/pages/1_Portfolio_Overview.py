import streamlit as st
import sys, os
import pandas as pd
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.theme import render_sidebar_brand, inject_css, PLOTLY_TEMPLATE, INDIGO, TEAL, AMBER, CORAL
from src.model import load_model, load_selected_features, predict_proba, models_are_ready
from src.data import load_test_data, data_is_ready

st.set_page_config(page_title="Portfolio Overview", layout="wide")
inject_css()
render_sidebar_brand()

st.title("Portfolio Risk Overview")
st.caption("Snapshot of applicant volume, default risk, and model health.")

if not (models_are_ready() and data_is_ready()):
    st.warning("Model and/or data files aren't in place yet — see the Home page for what's missing.")
    st.stop()

df = load_test_data()
booster = load_model()
features = load_selected_features()

missing = [f for f in features if f not in df.columns]
if missing:
    st.error(f"Test data is missing {len(missing)} column(s) the model expects, e.g. {missing[:5]}")
    st.stop()

from sklearn.metrics import roc_auc_score
from src.model import find_f1_optimal_threshold

proba = predict_proba(booster, df, features)
df = df.copy()
df["risk_score"] = proba
roc_auc = roc_auc_score(df["TARGET"], proba)
THRESHOLD = find_f1_optimal_threshold(df["TARGET"].values, proba)

# ---- KPI row ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Applicants", f"{len(df):,}")
c2.metric("Observed Default Rate", f"{df['TARGET'].mean()*100:.2f}%")
c3.metric("Flagged High-Risk", f"{(df['risk_score'] >= THRESHOLD).mean()*100:.1f}%")
c4.metric("Model ROC-AUC (this set)", f"{roc_auc:.3f}")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("Default Rate by Education Level")
        if "NAME_EDUCATION_TYPE" in df.columns:
            seg = df.groupby("NAME_EDUCATION_TYPE")["TARGET"].mean().sort_values(ascending=False) * 100
            fig = go.Figure(go.Bar(x=seg.index.astype(str), y=seg.values,
                                    marker_color=INDIGO))
            fig.update_layout(**PLOTLY_TEMPLATE["layout"], yaxis_title="Default rate (%)", height=340)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("NAME_EDUCATION_TYPE not found in this dataset.")

with col2:
    with st.container(border=True):
        st.subheader("Predicted Risk Score Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=df.loc[df["TARGET"] == 0, "risk_score"], name="No Default",
                                    marker_color=INDIGO, opacity=0.75, nbinsx=40))
        fig.add_trace(go.Histogram(x=df.loc[df["TARGET"] == 1, "risk_score"], name="Default",
                                    marker_color=CORAL, opacity=0.75, nbinsx=40))
        fig.add_vline(x=THRESHOLD, line_dash="dash", line_color=AMBER,
                      annotation_text=f"threshold = {THRESHOLD:.3f}")
        fig.update_layout(**PLOTLY_TEMPLATE["layout"], barmode="overlay", height=340)
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
with st.container(border=True):
    st.subheader("Applicant Watchlist")
    st.caption("Highest predicted risk, pending review")
    watch = df.sort_values("risk_score", ascending=False).head(10)
    display_cols = [c for c in ["SK_ID_CURR", "risk_score", "TARGET"] if c in watch.columns]
    st.dataframe(watch[display_cols], use_container_width=True, hide_index=True)
