# Phase 4 — Held-out Test Evaluation Summary

- **Test samples:** 636
- **Top test model:** XGBoost (`macro_f1=0.9424`, `accuracy=0.9450`)

## Model Comparison

| model_key | model_name | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | roc_auc_ovr_macro | pr_auc_macro | cv_f1_macro_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | XGBoost | 0.945 | 0.942 | 0.9438 | 0.9424 | 0.945 | 0.9967 | 0.9866 | 0.9351 |
| random_forest | Random Forest | 0.934 | 0.9357 | 0.9359 | 0.9356 | 0.9339 | 0.9959 | 0.9848 | 0.9371 |
| svm | SVM | 0.9355 | 0.9335 | 0.9309 | 0.9319 | 0.9357 | 0.9908 | 0.9719 | 0.925 |
| logistic_regression | Logistic Regression | 0.9182 | 0.9174 | 0.918 | 0.9176 | 0.9182 | 0.9874 | 0.9691 | 0.9203 |

## Per-Family Metrics (XGBoost)

| family | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| benign | 0.9792 | 0.9741 | 0.9766 | 193 |
| ransomware | 1.0 | 1.0 | 1.0 | 60 |
| trojan | 0.9323 | 0.9185 | 0.9254 | 135 |
| backdoor | 0.9487 | 0.881 | 0.9136 | 84 |
| worm | 0.9 | 0.9643 | 0.931 | 84 |
| spyware | 0.8916 | 0.925 | 0.908 | 80 |

## Error Analysis

35 of 636 held-out test samples were misclassified (`backdoor -> spyware` (5), `benign -> trojan` (5), `trojan -> spyware` (4), `trojan -> benign` (4), `trojan -> worm` (3), `backdoor -> worm` (3), `spyware -> worm` (3), `backdoor -> trojan` (2), `worm -> backdoor` (2), `spyware -> backdoor` (2), `spyware -> trojan` (1), `worm -> trojan` (1)). Errors concentrate on short/evasive traces or samples invoking shared Windows discovery, file-enumeration, and persistence APIs across related families.
