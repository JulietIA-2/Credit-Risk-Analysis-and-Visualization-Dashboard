import streamlit as st
import sys, os
import pandas as pd
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.theme import render_sidebar_brand, inject_css, PLOTLY_TEMPLATE, INDIGO, TEAL, CORAL
from src.model import load_model, load_selected_features, predict_proba, get_shap_explainer, models_are_ready
from src.data import load_test_data, data_is_ready

st.set_page_config(page_title="Applicant Explorer", layout="wide")
inject_css()
render_sidebar_brand()

st.title("Applicant Explorer")
st.caption("Look up an individual applicant and see exactly why the model scored them this way.")

if not (models_are_ready() and data_is_ready()):
    st.warning("Model and/or data files aren't in place yet — see the Home page.")
    st.stop()

df = load_test_data()
booster = load_model()
features = load_selected_features()

if "SK_ID_CURR" not in df.columns:
    st.error("SK_ID_CURR column not found in the test data.")
    st.stop()

selected_id = st.selectbox("Search by SK_ID_CURR", options=df["SK_ID_CURR"].sort_values().tolist())
applicant = df[df["SK_ID_CURR"] == selected_id]

prob = predict_proba(booster, applicant, features)[0]

col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Predicted Default Probability", f"{prob*100:.1f}%")
    st.metric("Actual Outcome", "Default" if applicant["TARGET"].iloc[0] == 1 else "No Default")

with col2:
    with st.container(border=True):
        st.subheader("Why this score? (SHAP)")
        explainer = get_shap_explainer(booster)
        shap_values = explainer.shap_values(applicant[features], check_additivity=False)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        row_shap = shap_values[0]

        order = np.argsort(np.abs(row_shap))[::-1][:12]
        names = [features[i] for i in order]
        vals = [row_shap[i] for i in order]
        colors = [CORAL if v > 0 else TEAL for v in vals]

        fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colors))
        fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=380, xaxis_title="SHAP value (impact on prediction)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)
