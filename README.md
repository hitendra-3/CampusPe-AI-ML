# SkillLens — Evidence-Based Candidate–Job Matching System

> *"Don't just calculate how similar a resume is to a job description. Understand whether the candidate actually demonstrates the requirements of the role."*

**SkillLens** is an end-to-end NLP and Machine Learning candidate–job evaluation system built to replace brittle keyword-matching ATS filters with **transparent, evidence-grounded assessment**. Given a candidate resume (PDF or text) and a target job description (JD), SkillLens extracts verifiable practical evidence, separates rule-based rubric scoring from supervised ML suitability prediction, surfaces disagreements cleanly, and flags sparse/incomplete inputs before decisions are made.

---

## Table of Contents

1. [Why SkillLens? (Problems Solved)](#1-why-skilllens-problems-solved)
2. [System Architecture](#2-system-architecture)
3. [How Every Layer Works](#3-how-every-layer-works)
4. [ML Pipeline: 30 Features, Grouped CV & Verified Results](#4-ml-pipeline-30-features-grouped-cv--verified-results)
5. [Repository Structure](#5-repository-structure)
6. [Quickstart: Setup, Run, Retrain & Test](#6-quickstart-setup-run-retrain--test)
7. [Known Limitations & Responsible Use](#7-known-limitations--responsible-use)

---

## 1. Why SkillLens? (Problems Solved)

Traditional resume screeners rely on raw keyword counts or TF-IDF similarity and output an opaque percentage match. That fails in common technical screening edge cases:

| Real-World Failure Mode | How Naive ATS Fails | How SkillLens Handles It |
|---|---|---|
| **Keyword stuffing / buzzwords** | High cosine similarity passes unqualified resumes | Separates practical proof (`Demonstrated`) from claims (`Listed in Skills`), uses 30 evidence features, and gates rubric bonuses below `50%` mandatory coverage |
| **Unmentioned vs. explicitly missing skills** | Treats unmentioned tools identically to lacking them | Distinguishes `Unknown / Not Found` (unverified uncertainty) from explicit `Confirmed Gap` (`"never worked with Tableau"`) |
| **Bare project titles** | Grants full credit for `"Project: Churn \| Docker"` | Requires supporting action narrative inside project blocks (`ProjectBlock.has_supporting_description`) before promoting skills to `Demonstrated` |
| **Dataset time vs. work experience** | Counts `"Analysed 3 years of data"` as 3 yrs employment | Extracts `dataset_coverage_years` separately and never counts it as employment/internship duration |
| **Domain-adjacent vs. unrelated work** | Counts Mechanical Engineer or Cyber Intern as direct SWE exp | Splits experience into **Direct Role-Relevant**, **Transferable / Adjacent**, and **Unrelated** years |
| **GitHub URLs** | Infers `Git` skill from `github.com/user` | Strips URLs prior to skill detection (`strip_urls`) and preserves links strictly as reference `profile_links` |
| **Unquantified internships & sparse CVs** | Invents years or outputs confident predictions on 2 lines | Preserves `0.0` yrs when dates are absent (`experience_evidence_quality=0.35`) and triggers an `Insufficient information` warning |
| **Noisy JD templates** | Extracts `"Job title"`, `"E.g."`, `"Nice-to-have"` as skills | Filters conversational/metadata template text and splits compound requirements cleanly |

---

## 2. System Architecture

SkillLens cleanly decouples **Workflow A (Offline Training, EDA & Validation)** from **Workflow B (Online Candidate Evaluation & UI)** so the ML classifier is trained once under strict group-isolation checks and loaded at inference time via `joblib`.

```mermaid
flowchart TB
    subgraph WF_A["Workflow A: Offline ML Training & Validation"]
        A1["scripts/build_dataset.py<br/>720 pairs · 24 profile families · 10 roles"] --> A2["data/dataset.csv"]
        A2 --> A3["scripts/run_eda.py<br/>5 EDA charts + eda_findings.md"]
        A2 --> A4["scripts/train_models.py<br/>StratifiedGroupKFold (CV=5)<br/>5 models + Calibration audit"]
        A4 --> A5["models/best_model.joblib<br/>models/model_metadata.json<br/>reports/model_validation.md"]
        A5 --> A6["scripts/run_error_analysis.py<br/>Untouched test errors + 6 stress tests"]
    end

    subgraph WF_B["Workflow B: Online Inference & Streamlit App"]
        B1["Inputs: Candidate Resume (PDF/TXT/Text) + JD"] --> B2["Data Processing (src/text_processor.py)<br/>PDF text extraction, hyphen-wrap repair,<br/>URL stripping, alias & date parsing"]
        B2 --> B3["JD & Resume Parsers<br/>src/jd_parser.py + src/resume_parser.py<br/>Sections, compound skills, ProjectBlocks,<br/>negations, 3-way exp, pursuing degrees"]
        B3 --> B4["Evidence & Rubric Engine (src/evidence_engine.py)<br/>5 skill statuses, 3-way experience split,<br/>Rule-Based Score (0-100), Info Coverage"]
        B4 --> B5["Feature Builder (src/feature_engineering.py)<br/>30 numerical evidence features<br/>(no matching_score or label leakage)"]
        B4 --> B6["Predictor & Explanation (src/predictor.py)<br/>Loads best_model.joblib -> Class & Probabilities<br/>+ Rubric vs. ML Disagreement check"]
        B5 --> B6
        B6 --> B7["Streamlit UI (app.py)<br/>Evaluate Candidate + Model Insights & Audit"]
    end
```

### Design Principle: Separate Rubric Scoring vs. Supervised ML

SkillLens intentionally produces **two independent evaluation perspectives** and never feeds `matching_score` or suitability labels into ML features:
1. **Rule-Based Matching Score (`0–100`)**: A deterministic, auditable weighted formula over mandatory skills (`45` pts), preferred skills (`20` pts), direct role-relevant experience (`15` pts), qualification (`10` pts), and TF-IDF similarity (`10` pts).
2. **ML Suitability Prediction**: A `scikit-learn` classifier (`Unsuitable`, `Partially Suitable`, `Suitable`) trained strictly on **30 structured evidence features**.
3. **Disagreement Indicator (`assess_rubric_ml_disagreement`)**: Explicitly highlights when the rule-based rubric and learned classifier diverge (for example, strong practical projects for an entry role offsetting low quantified experience years, or high transferable score masking a missing mandatory core technical domain).

---

## 3. How Every Layer Works

### 3.1 Text & Entity Processing ([`src/text_processor.py`](src/text_processor.py), [`src/config.py`](src/config.py))
- **PDF & Text Cleaning**: Uses PyMuPDF (`fitz`) when available and falls back to `pypdf`, rejoining PDF hyphenated line-wraps and normalizing bullets.
- **Alias & Boundary-Safe Skill Lookup**: `SKILL_ALIASES` and `KNOWN_SKILLS` cover technical stacks (`Python`, `FastAPI`, `REST APIs`, `SQL`/`PostgreSQL`/`MySQL`/`SQLite`, `Git`, `Object-Oriented Programming`, `Data Structures`, `Algorithms`, `Testing`, `Docker`, `RAG`, `Pinecone`, `Hugging Face Transformers`, `Power BI`, `DAX`, `Scikit-learn`, etc.). Patterns are precompiled with alphanumeric boundaries so short tokens like `ml` never match inside `html`, and `strip_urls()` removes web links before matching.
- **Date vs. Dataset Parsing**: Separates employment date ranges (`Nov 2017 - Nov 2022` -> `5.0` yrs) from `DATASET_COVERAGE_RE` (`"3 years of customer support data"` -> excluded from employment) and detects pursuing degrees (`Expected 2026`, `Pursuing`) via `is_degree_pursuing()`.

### 3.2 Job Description Parser ([`src/jd_parser.py`](src/jd_parser.py))
- Separates JD sections into `mandatory_skills`, `preferred_skills`, `soft_skills`, `responsibilities`, and `unfamiliar_skills`.
- Filters template/conversational metadata (`Job title`, `Target seniority`, `Entry to mid-level`, `E.g.`, `Nice-to-have`, `Let me know`, `Company details`, `Location`, `Primary focus`) via `NON_SKILL_LINE_PREFIX_RE` and `NON_SKILL_EXACT_OR_SUBSTR`.
- Splits compound requirements cleanly (`"Object-Oriented Programming, Data Structures and Algorithms"` -> 3 distinct skills) via `_split_jd_skill_tokens()`.
- Captures `is_entry_or_intern` and `accepts_equivalent_experience`.

### 3.3 Resume Parser & Evidence Classification ([`src/resume_parser.py`](src/resume_parser.py), [`src/evidence_engine.py`](src/evidence_engine.py))
- **Bulleted & Unbulleted `ProjectBlock` Grouping**: Groups multi-line unbulleted project entries (e.g., `MediBot:` followed by narrative + `Used Python, FastAPI, SQL, Git`) via `_looks_like_new_project_header()` so skills proven inside projects earn `Demonstrated (Project/Exp)`, while bare headers without action descriptions remain `Listed in Skills`.
- **Negation Guard**: Negative statements (`Note: I have never worked with Tableau.`) are excluded from `ProjectBlock`s and positive evidence, ensuring they resolve cleanly to `Confirmed Gap`.
- **5 Skill Evidence Statuses**:
  - `Demonstrated (Project/Exp)` (`1.0` credit)
  - `Listed in Skills` (`0.85` credit)
  - `Transferable / Domain-Adjacent` (`0.40` credit for Power BI UAT/validation vs. automated testing; `0.65` credit for metric-only evaluation without cross-validation/split methodology)
  - `Confirmed Gap` (`0.0` credit + mandatory penalty up to `-15` pts)
  - `Unknown / Not Found` (`0.0` credit; preserves unseen technical terms verbatim)
- **3-Way Experience Relevance**: `_classify_experience_entry()` separates **Direct** role experience, **Transferable / Adjacent** tech roles (e.g., `Cyber Security Intern` for `Entry-Level Python Software Engineer`, or `Mechanical Engineer` with SQL querying for `Data Analyst`), and **Unrelated** employment.
- **Qualification Assessment**: Distinguishes full match (`1.0`), pursuing matching degree (`0.85`), and non-CS degree when `"or equivalent practical experience"` is accepted (`0.75`).
- **Information-Coverage Indicator**: Classifies input sufficiency into `Sufficient information`, `Limited information`, or `Insufficient information` (documented as a heuristic reliability check, not calibrated statistical confidence).

---

## 4. ML Pipeline: 30 Features, Grouped CV & Verified Results

### 4.1 Engineered Feature Schema (30 Features, Zero Leakage)
Defined in [`src/feature_engineering.py`](src/feature_engineering.py) — neither `matching_score` nor target labels appear in `FEATURE_COLUMNS`:

- **Requirement Coverage Ratios (7)**: `core_ml_skill_coverage`, `technical_evidence_coverage`, `demonstrated_ml_skill_ratio`, `listed_ml_skill_ratio`, `preferred_skill_coverage`, `confirmed_gap_ratio`, `unknown_skill_ratio`
- **Practical Project & Applied Capability Signals (13)**: `python_demonstrated`, `ml_project_evidence`, `model_training_evidence`, `model_evaluation_evidence`, `feature_engineering_evidence`, `deployment_evidence`, `data_analysis_evidence`, `backend_project_evidence`, `api_development_evidence`, `database_integration_evidence`, `version_control_evidence`, `oop_dsa_evidence`, `role_relevant_project_count`
- **JD Context Flags (3)**: `jd_requires_deployment`, `jd_requires_ml`, `jd_is_entry_or_intern`
- **Experience, Qualification & Text Signals (7)**: `experience_match_ratio`, `transferable_experience_ratio`, `unrelated_experience_ratio`, `experience_evidence_quality`, `qualification_match`, `text_similarity`, `resume_word_count`

### 4.2 Dataset & Leakage Controls (`scripts/build_dataset.py`, `scripts/train_models.py`)
- **Dataset (`data/dataset.csv`)**: **720** Resume–JD pairs across **24** candidate profile families (`template_group`) and **10** technical job roles (`422` unique resumes, `0` duplicate pairs).
  - Class breakdown: `Unsuitable` (`347`), `Partially Suitable` (`224`), `Suitable` (`149`).
- **Strict Grouping**: `StratifiedGroupKFold(n_splits=4)` separates **540 training rows** from **180 untouched test rows** (`67` Unsuitable, `62` Partially Suitable, `51` Suitable) with **0 shared profile families (`template_group`)**, **0 exact shared resumes**, and **0 near-duplicate resumes** (`cosine >= 0.92`, max similarity `0.8566`). Preprocessing (`SimpleImputer`, `StandardScaler`) runs strictly inside each training fold.

### 4.3 Model Comparison, Calibration & Generalization (`reports/model_validation.md`)
Models are compared via **5-fold profile-grouped CV** on the 540-row training split and selected strictly by highest **CV Macro F1**:

| Model | 5-Fold Grouped CV Macro F1 | Untouched Test Macro F1 | Test Balanced Acc | Test Acc | Test Log Loss | Test Mean Brier |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline (`DummyClassifier`) | `0.2275 ± 0.0204` | `0.1808` | `0.3333` | `0.3722` | `22.6274` | `0.4185` |
| Logistic Regression | `0.6452 ± 0.1060` | `0.5131` | `0.5600` | `0.5389` | `1.2051` | `0.2139` |
| **Random Forest (Selected)** | **`0.6632 ± 0.1074`** | `0.6357` | `0.6555` | `0.6611` | **`0.6642`** | **`0.1384`** |
| Gradient Boosting | `0.6133 ± 0.1288` | `0.6014` | `0.6154` | `0.6111` | `0.8080` | `0.1679` |
| HistGradientBoosting | `0.6179 ± 0.0875` | `0.6455` | `0.6844` | `0.6778` | `0.8384` | `0.1604` |

- **Training-Fold Probability Calibration Check (Random Forest)**:
  - Uncalibrated: CV OOF Macro F1 = `0.6615`, Log Loss = `0.6946`, Brier = `0.1432`
  - Sigmoid Calibration: CV OOF Macro F1 = `0.6602`, Log Loss = `0.6817`, Brier = `0.1395`
  - Isotonic Calibration: CV OOF Macro F1 = `0.6434`, Log Loss = `0.8433`, Brier = `0.1409`
  - *(Uncalibrated Random Forest achieved the highest CV Macro F1 and was retained.)*
- **Additional Cross-Role Check**: Unseen-Role 4-fold CV Macro F1 (Random Forest) = **`0.7213 ± 0.0735`**.
- **Untouched Test Per-Class F1 (`n = 180`)**: `Unsuitable`: `0.8435` (`n=67`) | `Partially Suitable`: `0.4272` (`n=62`) | `Suitable`: `0.6364` (`n=51`).

---

## 5. Repository Structure

```text
├── app.py                          # Streamlit 2-tab app (Evaluate Candidate & Model Insights & Audit)
├── requirements.txt                # Python dependencies
├── src/
│   ├── config.py                   # Skill aliases, known/soft skills, degree rules, rubric weights
│   ├── text_processor.py           # PDF/text cleaning, URL stripping, compiled skill & date extraction
│   ├── jd_parser.py                # JD section parser, noise filter, compound skill splitter
│   ├── resume_parser.py            # ProjectBlock extraction, negations, practical capabilities, degrees
│   ├── evidence_engine.py          # 5-status evidence matching, 3-way experience split, rubric & coverage
│   ├── feature_engineering.py      # 30-feature numerical vector builder (zero score/label leakage)
│   └── predictor.py                # Inference wrapper, disagreement check, evidence-grounded explanation
├── scripts/
│   ├── build_dataset.py            # Generates 720 grouped Resume–JD pairs across 24 families & 10 roles
│   ├── run_eda.py                  # Produces 5 EDA plots & reports/eda_findings.md
│   ├── train_models.py             # Leakage-free grouped CV training, calibration audit & model export
│   ├── run_error_analysis.py       # Untouched test error audit + 6 targeted stress tests
│   └── run_validation_audit.py     # Additional leakage & generalization diagnostics
├── models/
│   ├── best_model.joblib           # Saved scikit-learn Random Forest pipeline
│   └── model_metadata.json         # Complete schema, CV/test metrics, and calibration metadata
├── data/
│   ├── dataset.csv                 # Current 720-sample 30-feature grouped dataset
│   └── dataset_v1_backup.csv       # Preserved v1 dataset snapshot
├── reports/
│   ├── eda_findings.md             # 5 data-backed EDA findings
│   ├── model_validation.md         # Model comparison, calibration & per-class metrics
│   ├── error_analysis.md           # Misclassification & stress-test audit
│   └── figures/                    # EDA, model comparison, confusion matrix, calibration & importance plots
└── tests/
    ├── test_skilllens.py           # 14 unit & parser/evidence regression tests
    └── test_ml_behavior.py         # 24 end-to-end ML behavioral validation scenarios
```

---

## 6. Quickstart: Setup, Run, Retrain & Test

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run the Streamlit Web Application
```powershell
streamlit run app.py
```
- **Evaluate Candidate tab**: Upload PDF/TXT or paste Resume & JD text, or test presets from the sidebar, inspecting **Rule-based Matching Score**, **ML Predicted Suitability**, **ML Class Probabilities**, **Evidence Coverage**, **Rubric vs. ML Disagreement**, **Skill & Evidence Breakdown**, **Experience & Qualification**, and **Practical Project Signals**.
- **Model Insights & Audit tab**: Inspect live model metrics, dataset composition (`720` samples, `24` families, `10` roles), calibration metrics, confusion matrix, and feature importance charts.

### 3. Rebuild Dataset, Run EDA, Retrain Models & Audit Errors
*(PowerShell)*
```powershell
python scripts/build_dataset.py; if ($LASTEXITCODE -eq 0) { python scripts/run_eda.py }; if ($LASTEXITCODE -eq 0) { python scripts/train_models.py }; if ($LASTEXITCODE -eq 0) { python scripts/run_error_analysis.py }
```
*(Bash / macOS / Linux)*
```bash
python scripts/build_dataset.py && python scripts/run_eda.py && python scripts/train_models.py && python scripts/run_error_analysis.py
```

### 4. Run Automated Verification Suite
```powershell
pytest -v
```
Runs **38 tests** (`14` parser/evidence unit & regression tests in [`tests/test_skilllens.py`](tests/test_skilllens.py) + `24` realistic ML behavioral tests in [`tests/test_ml_behavior.py`](tests/test_ml_behavior.py)).

---

## 7. Known Limitations & Responsible Use

1. **Rubric-Labeled Training Data**: Training targets reflect a documented human-aligned suitability rubric across structured/synthetic candidate profile families—**not** real employer hiring outcomes.
2. **Probability Interpretation**: Predicted class probabilities (`Unsuitable`, `Partially Suitable`, `Suitable`) are model likelihoods under the training rubric (uncalibrated on the selected Random Forest), **not** real-world hiring probabilities.
3. **Borderline Class Sensitivity**: `Partially Suitable` remains the hardest boundary (`0.3548` test recall on held-out profile families), particularly when implicit unquantified experience or multi-skill negations occur.
4. **Formatting & Alias Coverage**: Novel abbreviations not yet in `SKILL_ALIASES` fall back cleanly to `unfamiliar_skills` / exact-token matching rather than guessing synonyms, and internships without explicit dates stay conservatively at `0.0` quantified years.
