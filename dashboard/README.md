# CreditRisk Dashboard — Setup & Deployment

## Local setup (for development / testing)

### 1. Install
```
pip install -r requirements.txt
```

### 2. Place the required files

```
models/
├── xgboost_selected_features.json   <- from 015b_xgboost_dashboard_prep.ipynb
├── selected_features.json           <- from 015b_xgboost_dashboard_prep.ipynb
└── quick_score/
    ├── quick_score_model.pkl        <- from scripts/train_quick_score_model.py
    └── quick_score_features.json    <- from scripts/train_quick_score_model.py

data/
└── dashboard_test_data.csv          <- from scripts/trim_dashboard_data.py (NOT the full 005_test_processed.csv)
```

Run `scripts/train_quick_score_model.py` and `scripts/trim_dashboard_data.py` in Colab
(both mount your Drive and read from files already there), then download their outputs
into the folders above.

### 3. Run
```
streamlit run app.py
```

## Page status

| Page | Status |
|---|---|
| Portfolio Overview | Full — real data, real model |
| Applicant Explorer | Full — real SHAP against the 167-feature model |
| Model Performance | Full — 8-metric KPI grid, confusion matrix, ROC curve, classification report |
| Feature Drivers | Full — gain importance + real SHAP beeswarm summary |
| Threshold Simulator | Full — real predictions, live band recalculation |
| Load New Data | Full — Quick Score (lightweight model) + Batch Upload (real model) |
| Explainability | Full — exact linear breakdown of the last Quick Score prediction |

## Why two different models

The main model (167 features) can't be scored from a simple form — most of its features need
bureau/previous-application/instalment data joined in, and that upstream pipeline lives in a
notebook that hasn't been located yet. The Quick Score model trades accuracy for usability: it
only needs fields a stakeholder can type in directly.

If the upstream feature-engineering notebook turns up later, Load New Data's Quick Score tab is
the piece to replace — everything else already uses the real model.

---

## Deploying for external stakeholders (Streamlit Community Cloud)

Streamlit Community Cloud is free, official, and gives you a permanent public URL
(`yourapp.streamlit.app`) — the right choice for a dissertation link.

**The one real challenge**: your model/data files are too large to commit to the GitHub
repo Streamlit Cloud deploys from. The fix used here: host those files on Google Drive
(where they already live) and have the app download them automatically the first time
it starts, using the `ensure_file()` helper in `src/remote.py`. You only have to set this
up once.

### Step 1 — Shrink the test data file

Run `scripts/trim_dashboard_data.py` in Colab if you haven't already — it keeps only the
167 selected features plus a couple of display columns, instead of the full 523+ column
file. Confirm `dashboard_test_data.csv` is meaningfully smaller than the original before
continuing (the script prints both sizes).

### Step 2 — Make the 5 required files accessible on Google Drive

You need these five files reachable from Drive:
1. `xgboost_selected_features.json`
2. `selected_features.json`
3. `dashboard_test_data.csv` (the trimmed one from Step 1)
4. `quick_score_model.pkl`
5. `quick_score_features.json`

For each one: right-click the file in Google Drive → **Share** → **General access** →
change to **"Anyone with the link"** (Viewer is enough). Then copy the share link — it
looks like:
```
https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/view?usp=sharing
```
The long string between `/d/` and `/view` is the **file ID** — copy just that part for
each of the 5 files. You'll need all 5 IDs in Step 5.

### Step 3 — Put the dashboard code in its own GitHub repo

A separate repo (not mixed in with your notebooks repo) keeps this simple — Streamlit
Cloud looks for `requirements.txt` and `app.py` at the repo root by default.

```
cd streamlit_app
git init
git add .
git commit -m "Initial dashboard commit"
```

On GitHub: create a new repository (public is simplest — private works too, Streamlit
Cloud can be granted access to private repos during connection). Then:
```
git remote add origin https://github.com/<your-username>/<repo-name>.git
git branch -M main
git push -u origin main
```

The `.gitignore` already included makes sure the actual model/data files never get
committed — only the code that knows how to fetch them.

### Step 4 — Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
2. Click **"New app"**
3. Select the repo you just created, branch `main`, main file path `app.py`
4. Click **Deploy** — it'll fail on the first attempt (no secrets configured yet), that's expected

### Step 5 — Add your Drive file IDs as secrets

In your deployed app's dashboard on Streamlit Cloud: **Settings → Secrets**, paste this
in (with your actual file IDs from Step 2):

```toml
[drive_files]
xgboost_model = "paste_file_id_here"
selected_features = "paste_file_id_here"
test_data = "paste_file_id_here"
quick_score_model = "paste_file_id_here"
quick_score_features = "paste_file_id_here"
```

Save, and the app will reboot automatically. On this run, `src/remote.py` downloads each
file from Drive the first time it's needed and caches it — after that first load, it's
as fast as local files.

### Step 6 — Share the link

Your app is live at `https://<something>.streamlit.app` — that's what goes in your
dissertation, and what you send to your supervisors. Anyone with the link can view it;
no login required on their end.

### If something goes wrong

The Home page checks for both the model and data files and tells you exactly what's
missing — that's true in the cloud too, so if the deployed app shows red errors, it's
telling you precisely which secret/file ID needs fixing rather than failing silently.
