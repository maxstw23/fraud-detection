"""
Credit Card Fraud Detection Pipeline
Dataset: ULB Credit Card Fraud (284,807 transactions, 492 fraud = 0.17%)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, confusion_matrix,
    classification_report, f1_score
)
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import json

# ── 1. Load & EDA ──────────────────────────────────────────────────────────

df = pd.read_csv("creditcard.csv")
print("=== DATASET OVERVIEW ===")
print(f"Shape: {df.shape}")
print(f"Fraud rate: {df['Class'].mean():.4%} ({df['Class'].sum()} / {len(df)})")
print(f"\nAmount stats (legit):")
print(df[df.Class == 0]['Amount'].describe())
print(f"\nAmount stats (fraud):")
print(df[df.Class == 1]['Amount'].describe())
print(f"\nTotal fraud amount: ${df[df.Class == 1]['Amount'].sum():,.2f}")
print(f"Mean fraud amount: ${df[df.Class == 1]['Amount'].mean():,.2f}")
print(f"Mean legit amount: ${df[df.Class == 0]['Amount'].mean():,.2f}")

# Time analysis (seconds from first transaction)
df['Hour'] = (df['Time'] / 3600).astype(int) % 24
fraud_by_hour = df.groupby('Hour')['Class'].mean()
print(f"\nFraud rate by hour (top 5):")
print(fraud_by_hour.sort_values(ascending=False).head())

# ── 2. Feature Engineering ─────────────────────────────────────────────────

# Log-transform Amount (heavy right skew)
df['Log_Amount'] = np.log1p(df['Amount'])

# Amount percentile bins
df['Amount_Bin'] = pd.qcut(df['Amount'], q=10, labels=False, duplicates='drop')

# Hour-based features
df['Is_Night'] = ((df['Hour'] >= 22) | (df['Hour'] <= 5)).astype(int)

# Interaction: high amount at night
df['Night_High_Amount'] = df['Is_Night'] * (df['Amount'] > df['Amount'].quantile(0.95)).astype(int)

# Features
feature_cols = [f'V{i}' for i in range(1, 29)] + ['Log_Amount', 'Amount_Bin', 'Is_Night', 'Night_High_Amount']
X = df[feature_cols]
y = df['Class']

# ── 3. Train/Test Split ───────────────────────────────────────────────────

# Time-based split: first 80% for train, last 20% for test (respects temporal order)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"\n=== SPLIT ===")
print(f"Train: {len(X_train)} ({y_train.mean():.4%} fraud)")
print(f"Test:  {len(X_test)} ({y_test.mean():.4%} fraud)")

# Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ── 4. Logistic Regression Baseline ───────────────────────────────────────

print("\n=== LOGISTIC REGRESSION (baseline) ===")
lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
lr.fit(X_train_s, y_train)
lr_probs = lr.predict_proba(X_test_s)[:, 1]
lr_auprc = average_precision_score(y_test, lr_probs)
print(f"AUPRC: {lr_auprc:.4f}")

# ── 5. XGBoost ────────────────────────────────────────────────────────────

print("\n=== XGBOOST ===")
# Calculate scale_pos_weight for imbalance
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
spw = n_neg / n_pos

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=spw,
    eval_metric='aucpr',
    random_state=42,
    n_jobs=-1,
    tree_method='hist',
)
xgb.fit(X_train_s, y_train)
xgb_probs = xgb.predict_proba(X_test_s)[:, 1]
xgb_auprc = average_precision_score(y_test, xgb_probs)
print(f"AUPRC: {xgb_auprc:.4f}")

# ── 6. Cost-Sensitive Threshold Optimization ──────────────────────────────

# Realistic cost model:
# - Missed fraud (FN): costs the average fraud transaction amount
# - False alarm (FP): costs $5 in review/friction
# - Caught fraud (TP): saves the fraud amount minus $5 review cost

avg_fraud_amount = df[df.Class == 1]['Amount'].mean()
review_cost = 5.0  # cost per flagged transaction (manual review)

print(f"\n=== COST MODEL ===")
print(f"Avg fraud amount: ${avg_fraud_amount:.2f}")
print(f"Review cost per flag: ${review_cost:.2f}")

precisions, recalls, thresholds = precision_recall_curve(y_test, xgb_probs)

best_threshold = 0.5
best_net_savings = -np.inf
results = []

for t in np.arange(0.01, 0.99, 0.01):
    preds = (xgb_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    # Savings from caught fraud
    savings_from_tp = tp * avg_fraud_amount
    # Cost of missed fraud
    cost_of_fn = fn * avg_fraud_amount
    # Cost of reviewing flagged transactions (both TP and FP)
    cost_of_review = (tp + fp) * review_cost

    net_savings = savings_from_tp - cost_of_fn - cost_of_review

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    results.append({
        'threshold': t, 'precision': precision, 'recall': recall, 'f1': f1,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'net_savings': net_savings,
    })

    if net_savings > best_net_savings:
        best_net_savings = net_savings
        best_threshold = t

results_df = pd.DataFrame(results)

print(f"\nOptimal threshold: {best_threshold:.2f}")
opt = results_df[results_df.threshold == best_threshold].iloc[0]
print(f"At optimal threshold:")
print(f"  Precision: {opt.precision:.2%}")
print(f"  Recall:    {opt.recall:.2%}")
print(f"  F1:        {opt.f1:.4f}")
print(f"  TP={int(opt.tp)}, FP={int(opt.fp)}, FN={int(opt.fn)}, TN={int(opt.tn)}")
print(f"  Net savings (test set): ${opt.net_savings:,.2f}")

# ── 7. Compare vs Baselines ──────────────────────────────────────────────

# Baseline 1: No model (no fraud caught)
total_fraud_loss = y_test.sum() * avg_fraud_amount
print(f"\n=== COMPARISON ===")
print(f"No model (all fraud missed): -${total_fraud_loss:,.2f}")
print(f"XGBoost at optimal threshold: +${opt.net_savings:,.2f} net savings")
print(f"Improvement: ${total_fraud_loss + opt.net_savings:,.2f}")

# Baseline 2: Flag everything
all_flagged_cost = len(y_test) * review_cost
all_flagged_savings = y_test.sum() * avg_fraud_amount
all_flagged_net = all_flagged_savings - all_flagged_cost
print(f"\nFlag-all baseline: ${all_flagged_net:,.2f} (catches all fraud but reviews {len(y_test)} txns)")
print(f"XGBoost vs flag-all: ${opt.net_savings - all_flagged_net:,.2f} better")

# Baseline 3: Simple rule (flag if Amount > 95th percentile)
amount_95 = df['Amount'].quantile(0.95)
rule_preds = (df.iloc[split_idx:]['Amount'] > amount_95).astype(int).values
rule_tn, rule_fp, rule_fn, rule_tp = confusion_matrix(y_test, rule_preds).ravel()
rule_savings = rule_tp * avg_fraud_amount - rule_fn * avg_fraud_amount - (rule_tp + rule_fp) * review_cost
rule_recall = rule_tp / (rule_tp + rule_fn)
rule_precision = rule_tp / (rule_tp + rule_fp) if (rule_tp + rule_fp) > 0 else 0
print(f"\nRule-based (Amount > ${amount_95:.0f}): ${rule_savings:,.2f}")
print(f"  Precision: {rule_precision:.2%}, Recall: {rule_recall:.2%}")
print(f"XGBoost vs rule-based: ${opt.net_savings - rule_savings:,.2f} better")

# ── 8. Per-10K transaction summary ────────────────────────────────────────

scale = 10000 / len(y_test)
print(f"\n=== PER 10K TRANSACTIONS ===")
print(f"Fraud caught: {opt.tp * scale:.0f} / {y_test.sum() * scale:.0f}")
print(f"False alarms: {opt.fp * scale:.0f}")
print(f"Net savings per 10K txns: ${opt.net_savings * scale:,.2f}")
print(f"vs rule-based per 10K txns: ${(opt.net_savings - rule_savings) * scale:,.2f} better")

# ── 9. Save summary ──────────────────────────────────────────────────────

summary = {
    'dataset': 'ULB Credit Card Fraud (284,807 transactions)',
    'fraud_rate': f"{df['Class'].mean():.4%}",
    'fraud_count': int(df['Class'].sum()),
    'model': 'XGBoost',
    'lr_auprc': round(lr_auprc, 4),
    'xgb_auprc': round(xgb_auprc, 4),
    'optimal_threshold': round(best_threshold, 2),
    'precision_at_opt': round(float(opt.precision), 4),
    'recall_at_opt': round(float(opt.recall), 4),
    'f1_at_opt': round(float(opt.f1), 4),
    'net_savings_test': round(float(opt.net_savings), 2),
    'rule_based_savings': round(float(rule_savings), 2),
    'improvement_over_rule': round(float(opt.net_savings - rule_savings), 2),
    'test_size': int(len(y_test)),
    'avg_fraud_amount': round(avg_fraud_amount, 2),
}
with open('results_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("\n=== DONE ===")
print("Results saved to results_summary.json")
