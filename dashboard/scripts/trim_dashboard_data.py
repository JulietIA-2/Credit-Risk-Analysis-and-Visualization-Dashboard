# Creates a dashboard-ready test CSV containing ONLY what the dashboard
# actually uses: SK_ID_CURR, TARGET, the 167 selected features, and one
# extra display-only column. The full 005_test_processed.csv (523+
# columns) is unnecessarily large to host/download for this purpose.

from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import json
import os

DRIVE_ROOT = "/content/drive/MyDrive/Colab Notebooks/credit_risk_analysis"
TEST_PATH = DRIVE_ROOT + "/data/processed/Master_dataset/005_test_processed.csv"
FEATURES_PATH = DRIVE_ROOT + "/models/xgboost_selected_features/selected_features.json"
OUT_PATH = DRIVE_ROOT + "/models/xgboost_selected_features/dashboard_test_data.csv"

with open(FEATURES_PATH) as f:
    selected_features = json.load(f)

df = pd.read_csv(TEST_PATH)

keep_cols = ["SK_ID_CURR", "TARGET"] + selected_features
if "NAME_EDUCATION_TYPE" in df.columns and "NAME_EDUCATION_TYPE" not in keep_cols:
    keep_cols.append("NAME_EDUCATION_TYPE")  # used by the Portfolio Overview segment chart

missing = [c for c in keep_cols if c not in df.columns]
if missing:
    raise KeyError(f"Expected columns not found in test data: {missing}")

trimmed = df[keep_cols]
trimmed.to_csv(OUT_PATH, index=False)

print(f"Original: {df.shape[1]} columns, {os.path.getsize(TEST_PATH)/1e6:.1f} MB")
print(f"Trimmed:  {trimmed.shape[1]} columns, {os.path.getsize(OUT_PATH)/1e6:.1f} MB")
print(f"\nSaved to: {OUT_PATH}")
print("This is the file to upload for the deployed dashboard, not the original.")
