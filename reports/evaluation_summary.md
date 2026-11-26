# Phase 4 — Held-out Test Evaluation Summary

- **Test samples:** 636
- **Top test model:** XGBoost (`macro_f1=0.9425`, `accuracy=0.9450`)

## Model Comparison

| model_key | model_name | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | roc_auc_ovr_macro | pr_auc_macro | cv_f1_macro_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | XGBoost | 0.945 | 0.9436 | 0.9421 | 0.9425 | 0.9449 | 0.9968 | 0.987 | 0.9323 |
| random_forest | Random Forest | 0.9371 | 0.9373 | 0.9392 | 0.9382 | 0.9371 | 0.9961 | 0.9854 | 0.9318 |
| logistic_regression | Logistic Regression | 0.9135 | 0.9152 | 0.9147 | 0.9148 | 0.9134 | 0.9771 | 0.9551 | 0.9171 |
| svm | SVM | 0.9072 | 0.9164 | 0.9115 | 0.9137 | 0.9075 | 0.9776 | 0.9174 | 0.9186 |

## Per-Family Metrics (XGBoost)

| family | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| benign | 0.9792 | 0.9741 | 0.9766 | 193 |
| ransomware | 1.0 | 1.0 | 1.0 | 60 |
| trojan | 0.913 | 0.9333 | 0.9231 | 135 |
| backdoor | 0.9487 | 0.881 | 0.9136 | 84 |
| worm | 0.9205 | 0.9643 | 0.9419 | 84 |
| spyware | 0.9 | 0.9 | 0.9 | 80 |

## Error Analysis

35 of 636 held-out test samples were misclassified (`backdoor -> spyware` (5), `benign -> trojan` (5), `backdoor -> trojan` (4), `trojan -> benign` (4), `spyware -> worm` (4), `trojan -> spyware` (3), `spyware -> backdoor` (2), `spyware -> trojan` (2), `worm -> backdoor` (2), `trojan -> worm` (2), `backdoor -> worm` (1), `worm -> trojan` (1)). Errors concentrate on short/evasive traces or samples invoking shared Windows discovery, file-enumeration, and persistence APIs across related families.
