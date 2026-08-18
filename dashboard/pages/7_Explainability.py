import streamlit as st
import sys, os
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.theme import render_sidebar_brand, inject_css, PLOTLY_TEMPLATE, INDIGO, TEAL, CORAL

st.set_page_config(page_title="Explainability", layout="wide")
inject_css()
render_sidebar_brand()

st.title("Explainability")
st.caption("Why the model scored the applicant this way — for whatever was last scored on Load New Data.")

if "last_quick_score" not in st.session_state:
    st.info("Score an applicant on the **Load New Data** page first — this page explains that result.")
    st.stop()

from src.remote import ensure_file
import joblib, json

quick_model_path = "models/quick_score/quick_score_model.pkl"
quick_features_path = "models/quick_score/quick_score_features.json"
if not (ensure_file(quick_model_path, "quick_score_model") and ensure_file(quick_features_path, "quick_score_features")):
    st.warning("Quick-score model files aren't available.")
    st.stop()

quick_model = joblib.load(quick_model_path)
with open(quick_features_path) as f:
    quick_features = json.load(f)

row = st.session_state["last_quick_score"]["input"]
prob = st.session_state["last_quick_score"]["probability"]

st.metric("Predicted Default Probability", f"{prob*100:.1f}%")
st.markdown("---")

# The quick-score model is a Pipeline(impute -> scale -> LogisticRegression).
# For a linear model, contribution = coefficient x scaled feature value —
# this is exact, not an approximation, and needs no SHAP library at all.
imputer = quick_model.named_steps["impute"]
scaler = quick_model.named_steps["scale"]
logreg = quick_model.named_steps["logreg"]

row_imputed = imputer.transform(row)
row_scaled = scaler.transform(row_imputed)[0]
contributions = row_scaled * logreg.coef_[0]

order = np.argsort(np.abs(contributions))[::-1]
names = [quick_features[i] for i in order]
vals = [contributions[i] for i in order]
raw_vals = [row.iloc[0, i] for i in order]

st.subheader("Feature Contributions")
st.caption("Positive = pushes risk up, negative = pushes risk down (exact, from the linear model's coefficients)")

colors = [CORAL if v > 0 else TEAL for v in vals]
fig = go.Figure(go.Bar(
    x=vals, y=[f"{n}<br><span style='font-size:9px;color:#5C6088'>{r:,.2f}</span>" for n, r in zip(names, raw_vals)],
    orientation="h", marker_color=colors,
))
fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=420, xaxis_title="Contribution to predicted risk (log-odds)")
fig.update_yaxes(autorange="reversed")
st.plotly_chart(fig, use_container_width=True)

st.info(
    "This explanation is exact for the quick-score model (it's linear, so contributions are just "
    "coefficient × value — no approximation needed). For applicants already in the dataset, the "
    "**Applicant Explorer** page uses real SHAP values against the full 167-feature XGBoost model instead.",
    icon="ℹ️",
)
