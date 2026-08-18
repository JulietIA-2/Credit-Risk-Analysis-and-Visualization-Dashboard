import streamlit as st
import sys, os
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.theme import render_sidebar_brand, inject_css, PLOTLY_TEMPLATE, INDIGO, TEAL, AMBER, CORAL
from src.model import load_model, load_selected_features, predict_proba, models_are_ready
from src.data import load_test_data, data_is_ready

st.set_page_config(page_title="Threshold Simulator", layout="wide")
inject_css()
render_sidebar_brand()

st.title("Threshold Simulator")
st.caption("Adjust decision thresholds and instantly see the impact on approval rates.")

if not (models_are_ready() and data_is_ready()):
    st.warning("Model and/or data files aren't in place yet — see the Home page.")
    st.stop()

from src.model import find_f1_optimal_threshold

df = load_test_data()
booster = load_model()
features = load_selected_features()
proba = predict_proba(booster, df, features)

BASELINE_THRESHOLD = find_f1_optimal_threshold(df["TARGET"].values, proba)

col1, col2 = st.columns([1, 2])
with col1:
    with st.container(border=True):
        st.subheader("Decision Thresholds")
        st.caption(f"Current single-threshold policy (F1-optimal): {BASELINE_THRESHOLD:.3f}")
        default_approve = max(0.0, round(BASELINE_THRESHOLD - 0.15, 2))
        default_reject = min(1.0, round(BASELINE_THRESHOLD + 0.15, 2))
        approve_below = st.slider("Auto-Approve Below", 0.0, 1.0, default_approve, 0.01)
        reject_above = st.slider("Auto-Reject Above", 0.0, 1.0, default_reject, 0.01)
        if approve_below >= reject_above:
            st.error("Auto-Approve threshold must be below Auto-Reject threshold.")
            st.stop()

def band_counts(p, lo, hi):
    approved = (p < lo).sum()
    review = ((p >= lo) & (p <= hi)).sum()
    rejected = (p > hi).sum()
    return approved, review, rejected

base_approved, base_review, base_rejected = band_counts(proba, BASELINE_THRESHOLD, BASELINE_THRESHOLD)
sim_approved, sim_review, sim_rejected = band_counts(proba, approve_below, reject_above)
n = len(df)

with col2:
    with st.container(border=True):
        c1, c2 = st.columns(2)
        c1.metric("Current Approval Rate", f"{base_approved/n*100:.1f}%")
        c2.metric("Simulated Approval Rate", f"{sim_approved/n*100:.1f}%", f"{(sim_approved-base_approved)/n*100:+.1f}pp")

        c3, c4, c5 = st.columns(3)
        c3.metric("Auto-Approved", f"{sim_approved/n*100:.1f}%")
        c4.metric("Manual Review", f"{sim_review/n*100:.1f}%")
        c5.metric("Auto-Rejected", f"{sim_rejected/n*100:.1f}%")

st.markdown("---")
with st.container(border=True):
    st.subheader("Current vs Simulated Policy")
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Current Policy", x=["Approved", "Review", "Rejected"],
                          y=[base_approved, base_review, base_rejected], marker_color=INDIGO))
    fig.add_trace(go.Bar(name="Simulated Policy", x=["Approved", "Review", "Rejected"],
                          y=[sim_approved, sim_review, sim_rejected], marker_color=TEAL))
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], barmode="group", height=380, yaxis_title="Number of applicants")
    st.plotly_chart(fig, use_container_width=True)
