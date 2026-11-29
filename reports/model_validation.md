# SkillLens ML Model Validation & Calibration Report

**Training Timestamp:** 2026-11-28 06:33 UTC
**Selected Model:** Random Forest (Uncalibrated)
**Dataset:** 720 samples, 24 candidate profile families (`template_group`), 10 job roles, 0 duplicate pairs.

## 1. Leakage & Near-Duplicate Checks
- Shared `template_group`s across Train/Test: **0**
- Exact shared `resume_text` across Train/Test: **0**
- Near-duplicate test resumes (`cosine >= 0.92` vs train): **0** (max similarity = `0.8566`)
- Preprocessing (`SimpleImputer`, `StandardScaler`) fit strictly inside each training fold via `Pipeline`.

## 2. Model Comparison (Selected Strictly by 5-Fold Profile-Grouped CV Macro F1)

| Model | 5-Fold CV Macro F1 | Test Macro F1 | Balanced Acc | Test Acc | Log Loss | Mean Brier |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 0.2275 ± 0.0204 | 0.1808 | 0.3333 | 0.3722 | 22.6274 | 0.4185 |
| Logistic Regression | 0.6452 ± 0.1060 | 0.5131 | 0.5600 | 0.5389 | 1.2051 | 0.2139 |
| Random Forest | 0.6632 ± 0.1074 | 0.6357 | 0.6555 | 0.6611 | 0.6642 | 0.1384 |
| Gradient Boosting | 0.6133 ± 0.1288 | 0.6014 | 0.6154 | 0.6111 | 0.8080 | 0.1679 |
| HistGradientBoosting | 0.6179 ± 0.0875 | 0.6455 | 0.6844 | 0.6778 | 0.8384 | 0.1604 |

## 3. Probability Calibration Evaluation (Training Folds Only)

| Variant | CV OOF Macro F1 | CV OOF Log Loss | CV OOF Brier Score |
|---|---:|---:|---:|
| Uncalibrated | 0.6615 | 0.6946 | 0.1432 |
| Sigmoid Calibration | 0.6602 | 0.6817 | 0.1395 |
| Isotonic Calibration | 0.6434 | 0.8433 | 0.1409 |

**Final Untouched Test Set Calibration:** Log Loss = `0.6642`, Mean Brier = `0.1384` ({'Partially Suitable': 0.2101, 'Suitable': 0.1209, 'Unsuitable': 0.0842}).
**Unseen-Role 4-Fold CV Macro F1 (Random Forest):** `0.7213 ± 0.0735`.

## 4. Untouched Test Set Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Unsuitable | 0.7750 | 0.9254 | 0.8435 | 67 |
| Partially Suitable | 0.5366 | 0.3548 | 0.4272 | 62 |
| Suitable | 0.5932 | 0.6863 | 0.6364 | 51 |

## 5. Known Limitations
- Training labels are constructed from a documented human-aligned suitability rubric across synthetic/structured candidate profiles, not real employer hiring decisions.
- Even calibrated probabilities reflect likelihood under the training rubric distribution, NOT real-world probability of getting hired.
- With 19 candidate profile families, cross-validation variance reflects sensitivity when entire unseen profile styles are held out.