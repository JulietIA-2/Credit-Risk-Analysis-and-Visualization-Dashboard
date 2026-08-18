import streamlit as st
import sys, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix,
                              accuracy_score, precision_score, recall_score, f1_score, log_loss)

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.theme import render_sidebar_brand, inject_css, PLOTLY_TEMPLATE, INDIGO, TEAL, AMBER, CORAL, TEXT_DIMMER
from src.model import load_model, load_selected_features, predict_proba, find_f1_optimal_threshold, models_are_ready
from src.data import load_test_data, data_is_ready

st.set_page_config(page_title="Model Performance", layout="wide")
inject_css()
render_sidebar_brand()

st.title("Model Performance")
st.caption("Trained model evaluation metrics and diagnostics — held-out test set.")

if not (models_are_ready() and data_is_ready()):
    st.warning("Model and/or data files aren't in place yet — see the Home page.")
    st.stop()

df = load_test_data()
booster = load_model()
features = load_selected_features()
proba = predict_proba(booster, df, features)
y_true = df["TARGET"].values

f1_optimal = find_f1_optimal_threshold(y_true, proba)
threshold = st.slider("Decision threshold", 0.0, 1.0, f1_optimal, 0.001)
st.caption(f"Defaults to this model's actual F1-optimal threshold ({f1_optimal:.3f}), computed live from this data.")

preds = (proba >= threshold).astype(int)
cm = confusion_matrix(y_true, preds)
tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_true, preds)
precision = precision_score(y_true, preds, zero_division=0)
recall = recall_score(y_true, preds, zero_division=0)
f1 = f1_score(y_true, preds, zero_division=0)
roc_auc = roc_auc_score(y_true, proba)
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
logloss = log_loss(y_true, proba)


def kpi_card(col, label, value, desc):
    with col:
        with st.container(border=True):
            st.markdown(
                f"""<div style="font-size:10.5px; color:{TEXT_DIMMER}; font-weight:700;
                text-transform:uppercase; letter-spacing:0.4px;">{label}</div>
                <div style="font-size:26px; font-weight:800; color:white; margin-top:4px;">{value}</div>
                <div style="font-size:10.5px; color:{TEXT_DIMMER}; margin-top:4px;">{desc}</div>""",
                unsafe_allow_html=True,
            )

row1 = st.columns(4)
kpi_card(row1[0], "Accuracy", f"{accuracy*100:.1f}%", "Percentage of all predictions that were correct")
kpi_card(row1[1], "Precision", f"{precision*100:.1f}%", "Of predicted defaults, how many actually defaulted")
kpi_card(row1[2], "Recall", f"{recall*100:.1f}%", "Of actual defaults, how many were correctly caught")
kpi_card(row1[3], "F1 Score", f"{f1*100:.1f}%", "Harmonic mean of precision and recall")

row2 = st.columns(4)
kpi_card(row2[0], "ROC-AUC", f"{roc_auc*100:.1f}%", "Area under the ROC curve — overall discriminative ability")
kpi_card(row2[1], "Specificity", f"{specificity*100:.1f}%", "Of non-defaults, how many were correctly identified")
kpi_card(row2[2], "Log Loss", f"{logloss:.3f}", "Measures calibration of predicted probabilities")
kpi_card(row2[3], "Total Test Samples", f"{len(y_true):,}", "Number of samples used for model evaluation")

st.markdown("---")
col3, col4 = st.columns(2)

with col3:
    with st.container(border=True):
        st.subheader("Confusion Matrix")
        st.caption("Predicted (left/right) vs Actual (top/bottom)")
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown(f"""<div style="background:rgba(0,217,163,0.14); border-radius:10px; padding:16px; text-align:center;">
                <div style="font-size:22px; font-weight:800; color:{TEAL};">{tn:,}</div>
                <div style="font-size:10.5px; color:{TEXT_DIMMER}; margin-top:2px;">True Negative</div></div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            st.markdown(f"""<div style="background:rgba(255,184,0,0.12); border-radius:10px; padding:16px; text-align:center;">
                <div style="font-size:22px; font-weight:800; color:{AMBER};">{fn:,}</div>
                <div style="font-size:10.5px; color:{TEXT_DIMMER}; margin-top:2px;">False Negative</div></div>""", unsafe_allow_html=True)
        with cc2:
            st.markdown(f"""<div style="background:rgba(255,92,108,0.1); border-radius:10px; padding:16px; text-align:center;">
                <div style="font-size:22px; font-weight:800; color:{CORAL};">{fp:,}</div>
                <div style="font-size:10.5px; color:{TEXT_DIMMER}; margin-top:2px;">False Positive</div></div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            st.markdown(f"""<div style="background:rgba(0,217,163,0.14); border-radius:10px; padding:16px; text-align:center;">
                <div style="font-size:22px; font-weight:800; color:{TEAL};">{tp:,}</div>
                <div style="font-size:10.5px; color:{TEXT_DIMMER}; margin-top:2px;">True Positive</div></div>""", unsafe_allow_html=True)

with col4:
    with st.container(border=True):
        st.subheader(f"ROC Curve (AUC = {roc_auc*100:.1f}%)")
        fpr, tpr, _ = roc_curve(y_true, proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=INDIGO, width=3)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(color="#3A3F5C", dash="dash")))
        fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=320, showlegend=False,
                           xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
with st.container(border=True):
    st.subheader("Full Classification Report")
    from sklearn.metrics import classification_report
    report = classification_report(y_true, preds, target_names=["No Default", "Default"], output_dict=True)
    report_df = pd.DataFrame(report).T.round(3)
    st.dataframe(report_df, use_container_width=True)
