"""Loads the tuned XGBoost model + selected-feature list saved by
015b_xgboost_dashboard_prep.ipynb. Cached so Streamlit doesn't reload the
model on every interaction. Falls back to downloading from Google Drive
if not found locally and Drive file IDs are configured in Streamlit
secrets (cloud deployment)."""

import os
import json
import streamlit as st
import xgboost as xgb
import pandas as pd
import numpy as np
from src.remote import ensure_file

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_selected_features.json")
FEATURES_PATH = os.path.join(MODEL_DIR, "selected_features.json")


def models_are_ready() -> bool:
    return ensure_file(MODEL_PATH, "xgboost_model") and ensure_file(FEATURES_PATH, "selected_features")


@st.cache_resource
def load_model():
    if not models_are_ready():
        return None
    booster = xgb.Booster()
    booster.load_model(MODEL_PATH)
    return booster


@st.cache_resource
def load_selected_features():
    if not ensure_file(FEATURES_PATH, "selected_features"):
        return None
    with open(FEATURES_PATH) as f:
        return json.load(f)


def predict_proba(booster, X: pd.DataFrame, features: list) -> np.ndarray:
    """X must already contain exactly `features` (order handled here).
    best_iteration only exists if the model was trained with early
    stopping — falls back to using all trees otherwise, rather than
    crashing."""
    dmatrix = xgb.DMatrix(X[features])
    best_iter = getattr(booster, "best_iteration", None)
    if best_iter is not None:
        return booster.predict(dmatrix, iteration_range=(0, best_iter + 1))
    return booster.predict(dmatrix)


@st.cache_resource
def get_shap_explainer(_booster):
    import shap
    return shap.TreeExplainer(_booster)


@st.cache_data
def find_f1_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Computed live from this model's actual predictions — not a
    hardcoded number. A fixed 0.527 was carried over by mistake from an
    earlier LightGBM analysis and doesn't apply to this XGBoost model."""
    from sklearn.metrics import f1_score
    thresholds = np.linspace(0.01, 0.99, 200)
    f1_scores = [f1_score(y_true, (y_proba >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(f1_scores))])
