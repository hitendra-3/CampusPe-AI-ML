# SkillLens — Final Project Verification & Check Report

**Project Name:** SkillLens — Evidence-Based Candidate–Job Matching System  
**Core Philosophy:** *"Don't just measure how similar a resume is to a job description. Verify whether the candidate actually demonstrates the requirements of the role."*

---

## 1. System Overview & Differentiators

Baseline ATS screeners rely on TF-IDF cosine similarity or unverified skill counts, which fail when resumes stuff buzzwords, list skills without project proof, describe dataset durations (`"3 years of customer support data"`), or omit a skill vs. explicitly lacking it. SkillLens addresses these by separating:

1. **Rule-Grounded NLP & Evidence Extraction**: Transparent, line-by-line evidence across 5 explicit statuses (`Demonstrated (Project/Exp)`, `Listed in Skills`, `Transferable / Domain-Adjacent`, `Confirmed Gap`, `Unknown / Not Found`) and 4 skill domains (`ML / AI Core`, `Analytical / BI`, `Software / Engineering`, `Soft / Transferable`).
2. **Rubric Score Breakdown (`0–100`)**: Weighted rule-based score (`Mandatory Skills 45`, `Direct Experience 15`, `Preferred Skills 20`, `Qualification 10`, `TF-IDF Similarity 10`) with exact per-category point contributions, `0.35` soft-skill weighting, bonus gating below `50%` technical mandatory coverage or `<35%` ML-core coverage, and zero-verified-mandatory warnings.
3. **Independent ML Suitability Classifier**: Supervised `Random Forest` pipeline predicting `Unsuitable`, `Partially Suitable`, or `Suitable` over **30 structured evidence features** (never using `matching_score` or target labels as inputs).
4. **Rubric vs. ML Disagreement & Information Coverage**: Explicit alerts when the rubric score and ML classification diverge or when input resumes lack detail (`Sufficient`, `Limited`, or `Insufficient information`).

---

## 2. Key Recent Fixes Verified

1. **Coverage Arithmetic & Rubric Transparency (`src/evidence_engine.py`, `app.py`)**:
   - Fixed the stale KPI readout so it displays exact technical mandatory coverage alongside integer breakdowns (`Demonstrated`, `Listed`, `Adjacent` out of total mandatory technical skills) plus `ML Core` vs. `Analytical / BI` mandatory coverage.
   - Added `rubric_breakdown` showing exact earned points per category summing cleanly to the final `0–100` score, and gated unrequired-experience / bonus points when core ML mandatory skills are unverified.
2. **Soft Skills & Teamwork Classification (`src/config.py`, `src/resume_parser.py`)**:
   - Added alias coverage (`work collaboratively`, `cross-functional teams`, `team collaboration`, `managed a team`, `communicate insights`, `analytical thinking`) so real-world resumes properly classify `teamwork` and `communication` under `Soft / Transferable`.
3. **Backend vs. BI / SQL Project Separation (`src/resume_parser.py`, `app.py`)**:
   - Removed standalone SQL database names (`mysql`, `postgresql`, `sqlite`) from `BACKEND_PROJECT_RE` (keeping them in `DB_INTEGRATION_RE`) so Data Analyst / Power BI + MySQL portfolios are tagged **`Database Integration: Yes`**, **`Backend / Web / API Project: No`**, and **`BI / Dashboard Publishing: Yes`** rather than false backend or CI/CD deployment.
4. **JD Parsing (`src/jd_parser.py`)**:
   - Added compound `"Responsibilities & Required Skills"` header parsing, `"What We Look For"` / `"What We Offer"` handling, metadata noise filtering, and compound skill splitting (`"Object-Oriented Programming, Data Structures and Algorithms"`).
5. **Cloud Deployment Resilience (`requirements.txt`, `src/predictor.py`)**:
   - Pinned `scikit-learn==1.7.2` and added runtime fallback re-fitting in `load_trained_model()` if a pickled `.joblib` fails cross-version unpickling.

---

## 3. Dataset, ML Pipeline & Verified Model Metrics

- **Dataset (`data/dataset.csv`)**: **720** labeled Resume–JD pairs across **24 candidate profile families** (`template_group`) and **10 technical job roles** (`422` unique resumes, `0` duplicate pairs). Class breakdown: `Unsuitable`: `347` (`48.2%`), `Partially Suitable`: `224` (`31.1%`), `Suitable`: `149` (`20.7%`).
- **Leakage-Free Validation (`scripts/train_models.py`)**: `StratifiedGroupKFold(n_splits=4)` grouped by `template_group` holds out **540 train** vs. **180 untouched test** rows (`0` shared families, `0` shared resumes, `0` near-duplicates `>= 0.92`, max cosine similarity `0.8566`).
- **5-Fold Profile-Grouped CV & Untouched Test Set Comparison (`reports/model_validation.md`)**:

| Model | 5-Fold CV Macro F1 | Test Macro F1 | Balanced Acc | Test Acc | Test Log Loss | Test Brier |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | `0.2275 ± 0.0204` | `0.1808` | `0.3333` | `0.3722` | `22.6274` | `0.4185` |
| Logistic Regression | `0.6452 ± 0.1060` | `0.5131` | `0.5600` | `0.5389` | `1.2051` | `0.2139` |
| **Random Forest (Selected)** | **`0.6632 ± 0.1074`** | `0.6357` | `0.6555` | `0.6611` | **`0.6642`** | **`0.1384`** |
| Gradient Boosting | `0.6133 ± 0.1288` | `0.6014` | `0.6154` | `0.6111` | `0.8080` | `0.1679` |
| HistGradientBoosting | `0.6179 ± 0.0875` | `0.6455` | `0.6844` | `0.6778` | `0.8384` | `0.1604` |

- **Additional Checks**: Unseen-Role 4-fold CV Macro F1 = **`0.7213 ± 0.0735`**. Training-fold calibration audit confirmed uncalibrated Random Forest achieved the highest OOF CV Macro F1 (`0.6615` vs `0.6602` Sigmoid / `0.6434` Isotonic).

---

## 4. Latest Verification & Sample Case Outputs

- **Automated Test Suite (`pytest -v`)**: **40 passed, 0 failed** (`16` parser/evidence/regression tests in `tests/test_skilllens.py` + `24` behavioral ML tests in `tests/test_ml_behavior.py`).
- **Streamlit UI Check (`AppTest`)**: **2 tabs**, **0 exceptions**.
- **Sample Case Benchmark Runs**:
  1. **Data Analyst Portfolio vs. CampusPe ML Intern JD**: Rubric Score `17.7 / 100` (bonus & unrequired-experience gated `0.00x` due to `0%` ML-Core Mandatory coverage vs. `37.9%` Technical Mandatory [`5/12`: `2` demonstrated, `3` listed]), ML Prediction `Partially Suitable` (`0.5570`), `Backend: False`, `Database Integration: True`, `Teamwork` (`Listed in Skills`, `Soft / Transferable`), warning emitted.
  2. **Data Analyst Portfolio vs. Data Analyst JD**: Rubric Score `62.9 / 100`, ML Prediction `Suitable` (`0.6749`), `Backend: False`.
  3. **Morgan ML Portfolio vs. ML Intern JD**: Rubric Score `56.6 / 100`, ML Prediction `Suitable` (`0.5780`).
  4. **ML Projects Missing Deployment vs. ML Engineer JD**: Rubric Score `48.8 / 100`, ML Prediction `Partially Suitable` (`0.5779`).

---

## 5. Known Limitations

1. **Rubric-Labeled Training Set**: Labels come from a documented rubric across synthetic/structured profiles rather than real employer hiring outcomes.
2. **Probability Scope**: Class probabilities reflect rubric-distribution likelihoods rather than calibrated real-world hiring probabilities.
3. **Borderline Recall**: `Partially Suitable` recall is `0.3548` on unseen test profile families (`reports/error_analysis.md`), particularly on unquantified experience and compound negations.
4. **Formatting Coverage**: Rare abbreviations outside `SKILL_ALIASES` stay in unfamiliar skills, and undated internships remain at `0.0` quantified years.
