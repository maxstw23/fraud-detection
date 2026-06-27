# Credit-Card Fraud Detection — Cost-Sensitive Pipeline

An end-to-end fraud-detection pipeline on the [ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284,807 transactions, 492 fraud = **0.17%**). The emphasis is not on squeezing the
last point of AUPRC out of the classifier, but on the part that actually decides whether
a fraud model is useful in production: **a business cost model that turns a probability
into a dollar-optimal decision threshold.**

## Why this is structured the way it is

Fraud detection is an extreme class-imbalance problem where the *cost of a mistake is
asymmetric* — a missed fraud (false negative) costs the transaction amount, while a false
alarm (false positive) costs only a few dollars of manual review. Optimizing accuracy, or
even F1, ignores this. So the pipeline:

1. **Respects time.** Train/test split is time-ordered (first 80% / last 20%), not random
   — a random split leaks future information and inflates results.
2. **Measures the right thing.** Uses **AUPRC** (area under precision–recall), the
   appropriate metric for a 0.17%-positive problem, not accuracy or ROC-AUC.
3. **Optimizes dollars, not a default 0.5 threshold.** Sweeps the decision threshold
   against an explicit cost model and picks the one that maximizes net savings.

## Cost model

| Outcome | Dollar impact |
|---|---|
| Missed fraud (FN) | − average fraud amount (~$122) |
| False alarm (FP) | − $5 manual-review cost |
| Caught fraud (TP) | + fraud amount, − $5 review |

The optimal threshold lands at **0.05** (not 0.5) — in a high-imbalance, high-FN-cost
setting it's worth flagging aggressively.

## Results (held-out test set, 56,962 transactions)

| Model | AUPRC |
|---|---|
| Logistic Regression (balanced) | 0.749 |
| **XGBoost** (`scale_pos_weight`) | **0.800** |

At the cost-optimal threshold (0.05):

- **Recall 81.3%**, **Precision 54.0%**, F1 0.649
- **Net savings: +$5,179** on the test set
- vs. a rule-based baseline (flag Amount > 95th pct): **+$25,408 better**
- vs. flag-everything and vs. no-model baselines: both dominated

## Feature engineering

On top of the 28 PCA components (`V1`–`V28`) provided by the dataset:

- `Log_Amount` — log1p transform for the heavy right-skewed amount distribution
- `Amount_Bin` — decile bins of transaction amount
- `Is_Night` — flag for 22:00–05:00 (fraud rate varies by hour)
- `Night_High_Amount` — interaction: high-value transaction at night

## Run it

```bash
# 1. Download creditcard.csv from Kaggle (link above) into this directory
pip install pandas numpy scikit-learn xgboost matplotlib
python fraud_pipeline.py
```

Outputs a metrics summary to `results_summary.json`.

## Files

- `fraud_pipeline.py` — full pipeline (EDA → features → models → cost-sensitive threshold → baselines)
- `results_summary.json` — saved run metrics

> Data files are not committed (210 MB) — download from the Kaggle link above.
