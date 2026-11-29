# SkillLens — Evidence-Based Candidate–Job Matching System

> *"Don't just measure how similar a resume is to a job description. Verify whether the candidate actually demonstrates the requirements of the role."*

**SkillLens** is an NLP and Machine Learning system for candidate–job evaluation. Instead of returning an opaque keyword-overlap percentage, it parses resumes and job descriptions into verifiable evidence, keeps a **rule-based matching rubric (`0–100`)** strictly separate from a **supervised ML suitability classifier**, highlights disagreements, and warns when input details are insufficient.

---

## 1. Objective & Suitability Classes

Given a candidate resume (`PDF` or `TXT`/text) and a target Job Description (`JD`), SkillLens predicts one of three suitability classes:

- **`Suitable`**: Candidate demonstrates core mandatory technical skills through projects or work experience, aligns with qualification/experience expectations (including strong project readiness for entry-level roles), and has no confirmed mandatory gaps.
- **`Partially Suitable`**: Partial alignment — such as skills only listed without project proof, domain-adjacent/transferable background (e.g., Analytics or Cyber Security projects for a Python/ML role), or strong ML modeling without mandatory deployment skills.
- **`Unsuitable`**: Missing core technical requirements, explicit confirmed skill gaps, buzzwords without execution, wrong domain without transferability, or overly sparse resumes.

---

## 2. Why This Approach (Key Problems Solved)

- **Demonstrated vs. Listed Skills**: Using Python or FastAPI inside a real project (`Demonstrated`) carries stronger weight than merely listing it under `Skills:` (`Listed in Skills`) or a bare project title.
- **Confirmed Gaps vs. Unknown Skills**: Explicit negations (`"never worked with Tableau"`) are tracked as `Confirmed Gap` first, distinct from unmentioned tools (`Unknown / Not Found`).
- **Dataset Coverage vs. Work Experience**: Phrases like `"Analysed 3 years of customer support data"` are isolated as dataset coverage and never counted as 3 years of employment.
- **3-Way Experience Relevance**: Work durations are separated into **Direct Role-Relevant**, **Transferable / Adjacent**, and **Unrelated** experience rather than treating all years equally.
- **GitHub URLs & Unfamiliar Tools**: URLs are stripped before skill matching (a GitHub link alone does not grant `Git` credit), while unseen technologies (e.g., `Snowflake`, `dbt`) are preserved verbatim.
- **JD Template Filtering & Compound Splitting**: Conversational/header text (`Job title`, `Location`, `Nice-to-have`, `Let me know`) is ignored, and compound skills (`"Object-Oriented Programming, Data Structures and Algorithms"`) split cleanly.

---

## 3. System Architecture

SkillLens separates **Offline Training & Validation** from **Online Candidate Evaluation** (`best_model.joblib` is trained once and loaded at inference time):

```text
+-----------------------------------------------------------------------+
|                WORKFLOW A: OFFLINE TRAINING & VALIDATION              |
+-----------------------------------------------------------------------+
  [build_dataset.py] ---> data/dataset.csv (720 pairs, 24 families, 10 roles)
         |
         +--> [run_eda.py] -----> reports/eda_findings.md + 5 EDA charts
         |
         +--> [train_models.py] -> StratifiedGroupKFold (CV=5, 5 models)
                   |               + calibration & leakage checks
                   v
              models/best_model.joblib + models/model_metadata.json
                   |
                   v
              [run_error_analysis.py] -> reports/error_analysis.md

+-----------------------------------------------------------------------+
|              WORKFLOW B: ONLINE INFERENCE & STREAMLIT UI              |
+-----------------------------------------------------------------------+
  Resume (PDF/Text) + Job Description
         |
         v
  [1. Data Processing]     src/text_processor.py + src/config.py
                           (PDF extraction, URL stripping, alias/date regex)
         |
         v
  [2. Parsers]             src/jd_parser.py & src/resume_parser.py
                           (JD sections, compound skills, ProjectBlocks, negations)
         |
         v
  [3. Evidence & Rubric]   src/evidence_engine.py
                           (5 skill statuses, 3-way exp, degree check,
                            Rule Score 0-100, Information Coverage indicator)
         |
         +------------------------------------+
         v                                    v
  [4. ML Features]                     [Rubric Matching Score]
  src/feature_engineering.py           (Kept separate from ML inputs)
  (30 numerical evidence features)            |
         |                                    |
         v                                    |
  [5. Predictor]   src/predictor.py <---------+
  (best_model.joblib -> Class + Probabilities + Rubric vs. ML Disagreement)
         |
         v
  [6. Web App]     app.py (Streamlit: Evaluate Candidate & Model Insights)
```

---

## 4. Core Components Explained

1. **JD & Resume Parsing (`src/jd_parser.py`, `src/resume_parser.py`)**:
   - Classifies JD requirements into `Mandatory`, `Preferred`, `Soft`, `Responsibilities`, and `Qualification` (supporting pursuing degrees and `"or equivalent practical experience"`).
   - Groups both bulleted and unbulleted resume project descriptions into `ProjectBlock`s and extracts capability signals (ML modeling, training, evaluation methodology vs. metric-only, feature engineering, backend/API, database integration, Git, OOP/DSA).
2. **Evidence & Scoring Engine (`src/evidence_engine.py`)**:
   - Evaluates each JD skill into 5 transparent statuses: `Demonstrated (Project/Exp)`, `Listed in Skills`, `Transferable / Domain-Adjacent`, `Confirmed Gap`, or `Unknown / Not Found`.
   - Computes the transparent **Rule-Based Matching Score (`0–100`)**: Mandatory Skills (`45`), Preferred Skills (`20`), Direct Experience (`15`), Qualification (`10`), TF-IDF Similarity (`10`), with reduced soft-skill weight (`0.35`) and bonus gating when technical mandatory coverage is below `50%`.
   - Reports an **Information-Coverage Indicator** (`Sufficient`, `Limited`, or `Insufficient information`) for short/incomplete resumes.
3. **ML Feature Vector (`src/feature_engineering.py`)**:
   - Generates **30 interpretable numerical features** covering requirement ratios (7), practical project/engineering signals (13), JD context flags (3), and experience/qualification/text similarity signals (7).
   - Neither `matching_score` nor suitability labels are included in ML features, and `src/predictor.py` surfaces a **Rubric vs. ML Disagreement** alert whenever the two perspectives diverge.

---

## 5. Dataset, Training & Model Results

- **Dataset (`data/dataset.csv`)**: **720** labeled Resume–JD pairs spanning **24 candidate profile families** and **10 technical job roles** (`422` unique resumes, `0` duplicate pairs). Class distribution: `Unsuitable` (`347`), `Partially Suitable` (`224`), `Suitable` (`149`).
- **Leakage-Free Validation (`scripts/train_models.py`)**:
  - `StratifiedGroupKFold(n_splits=4)` grouped by profile family holds out an untouched **180-sample test set** (`0` shared families, `0` shared resumes, `0` near-duplicates ≥ `0.92` cosine similarity).
  - Inside the `540`-row training split, **5-fold profile-grouped CV** compares 5 models (with `SimpleImputer`/`StandardScaler` fit per fold) and selects strictly by **CV Macro F1**:

| Model | 5-Fold CV Macro F1 | Untouched Test Macro F1 | Test Balanced Acc | Test Log Loss | Test Brier |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | `0.2275 ± 0.0204` | `0.1808` | `0.3333` | `22.6274` | `0.4185` |
| Logistic Regression | `0.6452 ± 0.1060` | `0.5131` | `0.5600` | `1.2051` | `0.2139` |
| **Random Forest (Selected)** | **`0.6632 ± 0.1074`** | `0.6357` | `0.6555` | **`0.6642`** | **`0.1384`** |
| Gradient Boosting | `0.6133 ± 0.1288` | `0.6014` | `0.6154` | `0.8080` | `0.1679` |
| HistGradientBoosting | `0.6179 ± 0.0875` | `0.6455` | `0.6844` | `0.8384` | `0.1604` |

- **Calibration & Cross-Role Check**: Training-fold calibration audit confirmed uncalibrated Random Forest achieved the top CV Macro F1 (`0.6615` OOF vs `0.6602` Sigmoid / `0.6434` Isotonic). Unseen-role 4-fold CV Macro F1 reached **`0.7213 ± 0.0735`**.

---

## 6. Project Structure & How to Run

```text
├── app.py                     # Streamlit web UI (Evaluate Candidate & Model Insights tabs)
├── requirements.txt           # Project dependencies
├── src/                       # Core NLP, parsing, evidence, features & prediction modules
├── scripts/                   # Offline dataset builder, EDA, training, calibration & audits
├── models/                    # Saved Random Forest pipeline (.joblib) & metadata (.json)
├── data/                      # 720-sample dataset & v1 backup
├── reports/                   # EDA findings, validation metrics, error analysis & charts
└── tests/                     # 38 automated unit, regression & ML behavior tests
```

### Run Locally
```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch Streamlit app
streamlit run app.py

# 3. Run automated test suite (38 tests)
pytest -v

# 4. Rebuild dataset, EDA, retrain model & run error audit
python scripts/build_dataset.py; if ($LASTEXITCODE -eq 0) { python scripts/run_eda.py }; if ($LASTEXITCODE -eq 0) { python scripts/train_models.py }; if ($LASTEXITCODE -eq 0) { python scripts/run_error_analysis.py }
```

---

## 7. Known Limitations

1. **Rubric-Labeled Training Set**: Labels come from a documented rubric over structured/synthetic profiles rather than real hiring outcomes.
2. **Probability Scope**: Class probabilities reflect rubric-distribution likelihoods (not calibrated real-world hiring probabilities).
3. **Borderline Sensitivity**: `Partially Suitable` remains the hardest class (`0.3548` test recall on held-out profile families), especially on unquantified experience or multi-skill negations.
4. **Formatting Coverage**: Rare abbreviations outside `SKILL_ALIASES` are preserved as unfamiliar terms rather than guessed, and undated internships stay at `0.0` quantified years.
