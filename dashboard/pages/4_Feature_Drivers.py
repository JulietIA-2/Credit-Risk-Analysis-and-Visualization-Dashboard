import streamlit as st
import sys, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.theme import render_sidebar_brand, inject_css, PLOTLY_TEMPLATE, AMBER, INDIGO
from src.model import load_model, load_selected_features, get_shap_explainer, models_are_ready
from src.data import load_test_data, data_is_ready

st.set_page_config(page_title="Feature Drivers", layout="wide")
inject_css()
render_sidebar_brand()

st.title("Feature Drivers")
st.caption("What the model actually relies on.")

if not (models_are_ready() and data_is_ready()):
    st.warning("Model and/or data files aren't in place yet — see the Home page.")
    st.stop()

booster = load_model()
features = load_selected_features()
df = load_test_data()

with st.container(border=True):
    st.subheader(f"Top Features by Gain ({len(features)} features used)")
    gain = booster.get_score(importance_type="gain")
    gain_df = pd.Series(gain).sort_values(ascending=False).head(20)
    fig = go.Figure(go.Bar(x=gain_df.values[::-1], y=gain_df.index[::-1], orientation="h", marker_color=AMBER))
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=500, xaxis_title="Total gain")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
with st.container(border=True):
    st.subheader("SHAP Summary")
    sample_n = st.slider("Sample size for SHAP (larger = slower)", 200, min(5000, len(df)), min(1000, len(df)), 100)
    sample = df.sample(n=sample_n, random_state=42)

    explainer = get_shap_explainer(booster)
    shap_values = explainer.shap_values(sample[features], check_additivity=False)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:15]
    top_features = [features[i] for i in top_idx]

    # Beeswarm: every point is one applicant's SHAP value for that feature,
    # colored by their raw feature value (red=high, blue=low, matching SHAP's
    # own convention) with a small vertical jitter so dense clusters don't
    # collapse into a single line.
    rng = np.random.default_rng(42)
    fig2 = go.Figure()
    for row_i, feat_idx in enumerate(top_idx):
        feat_name = features[feat_idx]
        x = shap_values[:, feat_idx]
        raw_vals = sample[feat_name].to_numpy(dtype=float)
        finite = np.isfinite(raw_vals)
        norm = np.full_like(raw_vals, 0.5)
        if finite.any() and raw_vals[finite].max() > raw_vals[finite].min():
            lo, hi = np.nanpercentile(raw_vals[finite], [2, 98])
            norm[finite] = np.clip((raw_vals[finite] - lo) / (hi - lo + 1e-9), 0, 1)
        y_jitter = row_i + rng.uniform(-0.35, 0.35, size=len(x))

        fig2.add_trace(go.Scattergl(
            x=x, y=y_jitter, mode="markers",
            marker=dict(size=4, color=norm, colorscale=[[0, "#4FC3F7"], [1, "#FF5C6C"]],
                        showscale=(row_i == 0),
                        colorbar=dict(title="Feature<br>value", tickvals=[0, 1], ticktext=["Low", "High"]) if row_i == 0 else None),
            showlegend=False, hoverinfo="skip",
        ))

    layout_kwargs = dict(PLOTLY_TEMPLATE["layout"])
    layout_kwargs["yaxis"] = {
        **layout_kwargs.get("yaxis", {}),
        "tickmode": "array", "tickvals": list(range(len(top_features))),
        "ticktext": top_features, "autorange": "reversed",
    }
    fig2.update_layout(height=520, xaxis_title="SHAP value (impact on prediction)", **layout_kwargs)
    fig2.add_vline(x=0, line_color="#3A3F5C", line_width=1)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(f"Computed on a random sample of {sample_n:,} test-set rows for speed. "
               f"Color = that applicant's feature value; position = direction and magnitude of impact on predicted risk.")
