"""Loads the dashboard-ready test set (trimmed to only the columns the
dashboard actually uses — see scripts/trim_dashboard_data.py). Falls
back to downloading from Google Drive if not found locally and Drive
file IDs are configured in Streamlit secrets (cloud deployment)."""

import os
import streamlit as st
import pandas as pd
from src.remote import ensure_file

DATA_DIR = os.environ.get("DATA_DIR", "data")
TEST_DATA_PATH = os.path.join(DATA_DIR, "dashboard_test_data.csv")


def data_is_ready() -> bool:
    return ensure_file(TEST_DATA_PATH, "test_data")


@st.cache_data
def load_test_data() -> pd.DataFrame:
    if not data_is_ready():
        return pd.DataFrame()
    return pd.read_csv(TEST_DATA_PATH)
