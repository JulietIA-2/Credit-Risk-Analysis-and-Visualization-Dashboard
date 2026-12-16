# Credit Risk Analysis & Visualization Dashboard

**Fusing deep learning on structured data with LLM-generated semantic features, fusion strategy comparison, and explainable AI**

MSc Data Science Research Project (MA7443), School of Computing and Mathematical Sciences, University of Leicester, 2026.

**Live dashboard:** http://credit-risk-finalproduction.up.railway.app/

---

## Overview

Consumer credit risk models usually rely on structured borrower data alone. Lu et al. (2025) showed that LLM-generated text narratives, fused with tabular data, improve *corporate* credit risk prediction. This project tests whether that benefit carries over to *consumer* lending at a much larger scale, using the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset (307,507 applicants, 8% default rate, 7 relational tables).

**Research questions**

1. **RQ1:** Do LLM-generated narratives, standalone or fused with structured data, improve default prediction over structured-only baselines?
2. **RQ2:** How does tabular ensembling compare with multimodal LLM fusion at consumer scale?
3. **RQ3:** How can cross-modal explainability (SHAP) characterise the contribution of structured vs. LLM-generated features, and what does it reveal about fairness?

## Key findings

| Track | Best result (test ROC-AUC) | Takeaway |
|---|---|---|
| Tabular (full data, 523 features) | XGBoost **0.7911**, LightGBM 0.7910 | Gradient boosting beats Logistic Regression (0.7815) and TabNet (0.7807) |
| Tabular stacked ensemble | 0.7916 | Gain over XGBoost is **not statistically significant** (paired bootstrap 95% CI [-0.00044, 0.00111]); XGBoost and LightGBM predictions correlate at 0.9895 |
| Text-only (98.5k narratives) | RoBERTa **0.6695**, SBERT 0.6675, FinBERT 0.6422 | Trails a matched 37-feature tabular baseline (0.7096); finance-specific pretraining did not help |
| Multimodal fusion (98.5k subset) | Late fusion **0.7841** vs. tabular 0.7825 | Marginal gain (+0.0016). Early (0.7750) and intermediate (0.7674) fusion underperformed |

**Conclusion:** at consumer scale, well-tuned tabular models match or beat LLM-based fusion and stacking. The extra compute, latency and explainability cost is hard to justify, which matters under UK FCA and EU AI Act explainability expectations. This extends the diminishing-returns pattern visible in Lu et al.'s own results as dataset size grows.

**Fairness:** `CODE_GENDER` ranks in the top three SHAP features for XGBoost, LightGBM and Logistic Regression, and gendered words surface independently in word-level SHAP on the text models. A k-means segmentation analysis shows that a single decision threshold produces opposing false-positive and false-negative rates across gender-skewed segments, even though ROC-AUC stays stable. Threshold choice is therefore a fairness decision, not just a technical one.

## Pipeline

```
7 relational tables → cleaning, aggregation, feature engineering → master dataset (525 cols)
        ├── Tabular track:  Logistic Regression · XGBoost · LightGBM · TabNet → VIF + RFECV → stacked ensemble
        └── Text track:     37 key features → GPT-4o mini narratives → RoBERTa / FinBERT / Sentence-BERT embeddings
                                                         └── Fusion: early · intermediate · late
Evaluation (ROC-AUC, PR-AUC, paired bootstrap) → SHAP + fairness analysis + LLM reliability checks → Streamlit dashboard
```

**Method highlights**

- **Leakage discipline:** scalers, whitening, capping and feature selection are fitted on training data only.
- **Imbalance:** `scale_pos_weight` for tree models (keeps probabilities calibrated); SMOTE for Logistic Regression only.
- **Missingness as signal:** flags such as `HAS_NO_BUREAU` are created before imputation, so thin-file borrowers stay visible.
- **Feature reduction:** VIF + RFECV cut XGBoost from 523 to 187 features for a 0.0013 ROC-AUC cost. PCA was rejected to keep features interpretable.
- **Narrative generation:** 100,000 narratives via the OpenAI Batch API (98,500 usable), with a regex numeric fact-check (196/200 clean) and a speculative-language check (3.4% flagged).
- **Embeddings:** Ledoit-Wolf whitening to correct anisotropy, then Logistic Regression on the embeddings.

## Dashboard

A Streamlit app (deployed on Railway) built on the tuned, feature-reduced XGBoost model, with SHAP explanations for individual predictions. Six pages:

| Page | Purpose |
|---|---|
| Portfolio Overview | Applicant count, default rate, % flagged high-risk, ROC-AUC, risk distribution |
| Applicant Explorer | Look up an existing applicant with a SHAP explanation |
| Model Performance | Accuracy, precision, recall, ROC-AUC, confusion matrix, classification report |
| Feature Drivers | Global SHAP importance cross-checked against gain-based importance |
| Threshold Simulator | Explore auto-approve / auto-reject cut-offs in real time |
| Load New Data | Score and explain a new, hypothetical applicant |

## Repository structure

```
notebooks/
├── member1/   Bureau & bureau_balance preprocessing; Logistic Regression and TabNet; SHAP
├── member2/   previous_application & POS_CASH preprocessing; LightGBM; FinBERT; dashboard prep
├── member3/   application_train & master dataset; LLM narrative generation; SBERT; ensembling; fusion
└── member4/   Credit card & instalments preprocessing; XGBoost; RoBERTa; segmentation & fairness
```

Notebooks are numbered in execution order within each folder (cleaning → EDA → feature engineering → modelling → SHAP).

## Getting started

**Data:** the dataset is not included in this repository. Download the Home Credit Default Risk files from [Kaggle](https://www.kaggle.com/c/home-credit-default-risk) and check its terms of use. Generated narratives are also not included, and regenerating them requires your own OpenAI API key (store it as an environment variable or Colab secret, never in a notebook).

**Environment:** the notebooks were developed on Google Colab with Python 3. Main dependencies:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm pytorch-tabnet torch \
            transformers sentence-transformers shap optuna imbalanced-learn \
            streamlit plotly openai
```

**Run the dashboard locally:**

```bash
streamlit run app.py
```

## Limitations

- Text and fusion experiments use a 98,500-row subset; tabular ensembling uses the full ~300k rows, so cross-track comparisons are internally consistent but not strictly equivalent.
- The data is a single-institution static snapshot, so concept drift and temporal effects could not be tested.
- LLM reliability was checked with a lightweight regex fact-check on a 200-narrative sample, not a neural consistency classifier.
- LIME was not used; SHAP was applied alone. Word-level SHAP used 250-narrative samples, and TabNet SHAP used 200 rows.
- GPT-4o mini was chosen for cost and throughput; a larger generator may represent structured relationships better.

## Team

Himanshu Himanshu, Juliet Anaetoh, Steve Mathew and Veeksha Lobo.
Academic supervisor: Dr. Shamir Farasat.

## Reference

Lu S, Su Y, Zhang X, Chai J, Yu L. *LLM-infused bi-level semantic enhancement for corporate credit risk prediction.* Information Processing & Management. 2025;62(4):104091.
