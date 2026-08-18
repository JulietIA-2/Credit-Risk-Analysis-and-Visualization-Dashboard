# Trains a small, separate model using ONLY fields a stakeholder could
# type into a form directly — no bureau/previous-application joins needed.
# This deliberately is NOT the main 167-feature XGBoost model; it exists
# because that model's full feature set can't be computed from raw input
# without the upstream feature-engineering pipeline (see prior discussion).
# Same approach as github.com/ishitab02/credit-risk-dashboard's Default Scorer.

from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import numpy as np
import json
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DRIVE_ROOT = "/content/drive/MyDrive/Colab Notebooks/credit_risk_analysis"
TRAIN_PATH = DRIVE_ROOT + "/data/processed/Master_dataset/005_train_processed.csv"
OUT_DIR = DRIVE_ROOT + "/models/quick_score"
os.makedirs(OUT_DIR, exist_ok=True)

RAW_FIELDS = [
    'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'CNT_CHILDREN',
    'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
]

df = pd.read_csv(TRAIN_PATH)

# Age/employment: some processed datasets keep raw DAYS_BIRTH/DAYS_EMPLOYED,
# others already convert these to AGE_YEARS/YEARS_EMPLOYED upstream and drop
# the raw columns entirely — handle whichever is actually present rather
# than assume.
if 'DAYS_BIRTH' in df.columns:
    df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365
elif 'AGE_YEARS' not in df.columns:
    raise KeyError("Neither DAYS_BIRTH nor AGE_YEARS found in the processed data.")

if 'DAYS_EMPLOYED' in df.columns:
    df.loc[df['DAYS_EMPLOYED'] > 0, 'DAYS_EMPLOYED'] = 0  # sentinel value = not employed
    df['YEARS_EMPLOYED'] = -df['DAYS_EMPLOYED'] / 365
elif 'YEARS_EMPLOYED' not in df.columns:
    raise KeyError("Neither DAYS_EMPLOYED nor YEARS_EMPLOYED found in the processed data.")

RAW_FIELDS += ['AGE_YEARS', 'YEARS_EMPLOYED']

df['DEBT_TO_INCOME'] = df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1)
df['ANNUITY_TO_INCOME'] = df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] + 1)

QUICK_FEATURES = RAW_FIELDS + ['DEBT_TO_INCOME', 'ANNUITY_TO_INCOME']

X = df[QUICK_FEATURES].astype("float64")
y = df['TARGET']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler()),
    ('logreg', LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42)),
])
pipeline.fit(X_train, y_train)

proba = pipeline.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, proba)
print(f"Quick-score model ROC-AUC: {auc:.4f}")
print(f"(For reference, this is expected to be well below the full 167-feature "
      f"model's ~0.79 — it's trading accuracy for something a stakeholder can "
      f"fill in without any bureau/previous-application data.)")

joblib.dump(pipeline, os.path.join(OUT_DIR, "quick_score_model.pkl"))
with open(os.path.join(OUT_DIR, "quick_score_features.json"), "w") as f:
    json.dump(QUICK_FEATURES, f, indent=2)
with open(os.path.join(OUT_DIR, "quick_score_metadata.json"), "w") as f:
    json.dump({"test_roc_auc": auc, "features": QUICK_FEATURES, "n_train": len(X_train)}, f, indent=2)

print(f"\nSaved to: {OUT_DIR}")
print("Copy quick_score_model.pkl and quick_score_features.json into the Streamlit app's models/ folder.")
