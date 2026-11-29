# SkillLens — Generalization & Leakage Audit Report

## 1. Audit of `template_group` Assignments
- **Finding**: In the prior dataset (`288` rows), `template_group` was set to `f"{role}::{archetype}::g{tmpl_id}"`, creating **288 unique group IDs** for 288 rows.
- **Why this failed to prevent leakage**: `StratifiedGroupKFold` with 1 row per group degenerates into ordinary `StratifiedKFold`. Across the 216/72 outer split:
  - `16` identical `resume_text` strings appeared in both training and test partitions (from shared-template archetypes across roles; `220` unique `resume_text`s across `288` rows).
  - All `12` candidate archetypes appeared in both training and test partitions.
- **Fix Applied**: Updated `scripts/build_dataset.py` so `template_group = archetype` (`12` meaningful candidate-generation families, guaranteeing `0` shared `resume_text`s and `0` shared archetypes across grouped splits).

---

## 2. Reproduction of Original Reported Results & Pipeline Integrity
Reproducing the original split (`216` train / `72` test) confirmed:
- **Majority Baseline**: CV Macro F1 = `0.1937 ± 0.0201`, Test Macro F1 = `0.1961`, Test Acc = `0.4167`
- **Logistic Regression**: CV Macro F1 = `0.8246 ± 0.0561`, Test Macro F1 = `0.8333`, Test Acc = `0.8472`
- **Random Forest**: CV Macro F1 = `0.8994 ± 0.0425`, Test Macro F1 = `0.9554`, Test Acc = `0.9583`
- **Gradient Boosting**: CV Macro F1 = `0.8793 ± 0.0358`, Test Macro F1 = `0.9411`, Test Acc = `0.9444`
- **Pipeline checks verified**: `SimpleImputer` and `StandardScaler` fit strictly inside CV training folds via scikit-learn `Pipeline`; test set is excluded from model selection; `model.classes_` order is `['Partially Suitable', 'Suitable', 'Unsuitable']` matching `predict_proba`.

---

## 3. Unseen-Archetype Generalization Evaluation (0 Shared Archetypes, 0 Shared Resumes)

### A. 4-Fold StratifiedGroupKFold Grouped by `archetype` (288 samples, 12 archetype groups)
| Model | Mean Fold CV Macro F1 | Out-of-Fold Macro F1 | Out-of-Fold Accuracy |
|---|---:|---:|---:|
| Majority Baseline | 0.1244 ± 0.0500 | 0.1743 | 0.2257 |
| **Logistic Regression** | **0.4639 ± 0.1811** | **0.5625** | **0.5833** |
| Random Forest | 0.4255 ± 0.1368 | 0.4895 | 0.5625 |
| Gradient Boosting | 0.4110 ± 0.1405 | 0.4719 | 0.5486 |

### B. Explicit 8-vs-4 Held-Out Unseen-Archetype Split
Held-out archetypes (`n = 96`, `0` shared `resume_text`s with `n = 192` train): `analytics_heavy_no_ml`, `confirmed_mand_gap`, `listed_only`, `strong_projects_sparse_skills` (`Unsuitable: 47`, `Suitable: 30`, `Partially Suitable: 19`).

| Model | Unseen-Archetype Macro F1 | Unseen-Archetype Accuracy | Unsuitable F1 | Partially Suitable F1 | Suitable F1 |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | 0.2191 | 0.4896 | 0.6573 | 0.0000 | 0.0000 |
| **Logistic Regression** | **0.6503** | **0.6354** | 0.5152 | **0.5429** | **0.8929** |
| Random Forest | 0.4628 | 0.5208 | 0.6575 | 0.0909 | 0.6400 |
| Gradient Boosting | 0.4718 | 0.5417 | 0.5758 | 0.1579 | 0.6818 |

**Key Finding**: On completely unseen candidate archetypes, **Random Forest does NOT remain the best model**—tree splits overfit to training archetypes (collapsing `Partially Suitable` F1 to `0.0909`), while **Logistic Regression** generalizes better (`0.6503` Macro F1 on holdout; `0.5625` OOF Macro F1).

---

## 4. Unseen-Role Generalization Evaluation (4-Fold StratifiedGroupKFold by `target_role`)
| Model | Mean Fold CV Macro F1 | Out-of-Fold Macro F1 | Out-of-Fold Accuracy |
|---|---:|---:|---:|
| Majority Baseline | 0.1947 ± 0.0100 | 0.1949 | 0.4132 |
| Logistic Regression | 0.8090 ± 0.0608 | 0.8119 | 0.8333 |
| **Random Forest** | **0.8201 ± 0.0396** | **0.8185** | **0.8403** |
| Gradient Boosting | 0.8020 ± 0.0279 | 0.8033 | 0.8194 |

*Caveat*: Although `target_role` is strictly disjoint across folds, shared candidate archetypes and `68` repeated `resume_text`s across roles make unseen-role evaluation easier than unseen-archetype evaluation.

---

## 5. Target Leakage & Rubric Coupling Audit
- **Direct leakage**: `False` — neither `suitability` nor `matching_score` is in `FEATURE_COLUMNS`.
- **Rubric coupling**: Strong conceptual coupling exists because synthetic labels are derived from the same evidence dimensions measured by the features. Top Mutual Information scores: `core_ml_skill_coverage` (`0.5311`), `demonstrated_ml_skill_ratio` (`0.4576`), `technical_evidence_coverage` (`0.3648`), `resume_word_count` (`0.3469`), `unknown_skill_ratio` (`0.3318`). A depth-2 `DecisionTreeClassifier` alone reaches `0.4920` unseen-archetype CV Macro F1.
- **Conclusion**: The classifier learns our synthetic suitability rubric, not real-world employer hiring outcomes.

---

## 6. Regression Scenario Verification (Data Analytics & Morgan)
- **Scenario A (Data Analytics Candidate -> ML Intern JD)**: Matching Score `30.9/100`, ML Prediction `Partially Suitable` (`0.6302`), `5.0 yrs` total professional experience, `0.0 yrs` direct ML experience (analytics evidence noted), `sql` Demonstrated, `python`/`pandas`/`numpy` Listed, `ml`/`scikit-learn`/`nlp` Unknown.
- **Scenario B (Morgan -> ML Intern JD)**: Matching Score `66.0/100`, ML Prediction `Suitable` (`0.9348`), `3.0 yrs` dataset coverage explicitly separated from `0.0 yrs` quantified employment (with unquantified internship mention), `python`/`pandas`/`scikit-learn`/`ml`/`feature_engineering` Demonstrated, `model evaluation` flagged as metric reported without full documented validation methodology.
