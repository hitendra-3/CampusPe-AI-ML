# SkillLens — Complete Project Check Report (How, What & Why)

**Project Name:** SkillLens — Evidence-Based Candidate–Job Matching System  
**Core Philosophy:** *"Don't just calculate how similar a resume is to a job description. Understand whether the candidate demonstrates the requirements of the role."*

This single document explains **what** every component does, **how** it works step-by-step, and **why** each engineering and ML decision was made—along with verified results, test outputs, and known limitations for your review.

---

## 1. Why This Approach Stands Out (Problem Statement & Strategy)

Most baseline resume screeners compute raw text similarity (e.g., TF-IDF cosine similarity) or train a classifier on bag-of-words and return a bare percentage like `"85% Match"`. That fails in real recruitment scenarios because:
1. A candidate who repeats job-description buzzwords can score high on text similarity while lacking mandatory skills.
2. Not mentioning a skill (`Unknown / Not Found`) is not the same as explicitly stating a lack of experience (`Confirmed Gap`).
3. Listing `Python, Pandas` under `Skills:` is weaker evidence than building a project with them.
4. A 2-line resume (`Name: Rahul, Skills: Python`) should trigger a reliability warning rather than a confident prediction.
5. Dataset time coverage (`"Analysed 3 years of customer support data"`) must never be confused with 3 years of employment.

**SkillLens solves these by separating:**
- **Rule-grounded NLP & Evidence Extraction** (transparent, line-by-line proof)
- **A Documented Weighted Matching Score (`0–100`)** (rule-based rubric)
- **An Independent Supervised ML Classifier** (`Unsuitable` / `Partially Suitable` / `Suitable`) trained on 19 structured evidence features
- **A Rubric vs. ML Disagreement Indicator** when the two perspectives diverge

---

## 2. System Architecture (7 Layers & 2 Workflows)

SkillLens separates **offline model development** from **online candidate prediction** (the model is trained once and saved via `joblib`, never retrained when a user uploads a resume).

```text
Workflow A (Offline Training):
  scripts/build_dataset.py -> data/dataset.csv (288 samples, 12 archetypes)
  scripts/run_eda.py       -> reports/eda_findings.md + 5 EDA charts
  scripts/train_models.py  -> models/best_model.joblib + models/model_metadata.json + 3 eval charts
  scripts/run_error_analysis.py -> reports/error_analysis.md

Workflow B (Online Prediction in app.py / src/predictor.py):
  [1. Input Layer]          PDF/TXT/Text Resume + Job Description
        │
        ▼
  [2. Data Processing]      src/text_processor.py (PDF extraction, cleaning, URL stripping,
                            SKILL_ALIASES normalization, date-range & dataset-coverage parsing)
        │
        ▼
  [3. Core Analysis Engine] src/jd_parser.py + src/resume_parser.py + src/evidence_engine.py
                            (Mandatory/Preferred/Soft/Responsibilities, 4-level skill evidence,
                             ML/Training/Evaluation/FE signals, Total vs Role-Relevant Experience,
                             Rubric Score 0-100, Information-Coverage Indicator)
        │
        ▼
  [4. ML Layer]             src/feature_engineering.py (19 numerical features)
                            -> models/best_model.joblib (Random Forest Pipeline)
        │
        ▼
  [5. Output & Explanation] src/predictor.py (Suitability, relative class probabilities,
                            Rubric vs ML Disagreement check, evidence-grounded explanation)
        │
        ▼
  [6. User Interface]       app.py (Streamlit: Evaluate Candidate + Model Insights & EDA tabs)
```

---

## 3. Repository Map (What Each File Does)

| Path | Role | What & Why |
|---|---|---|
| `src/config.py` | Configuration | Defines `SKILL_ALIASES`, `KNOWN_SKILLS`, `SOFT_SKILLS`, `DEGREE_LEVELS`, `SCORE_WEIGHTS`, and rubric calibration constants (`SOFT_SKILL_COVERAGE_WEIGHT = 0.35`, `ADJACENT_TESTING_CREDIT = 0.40`, `CORE_MANDATORY_GATE = 0.50`). |
| `src/text_processor.py` | Text & Parsing Utilities | Extracts PDF text (`fitz` if installed, `pypdf` fallback), cleans whitespace/bullets, strips URLs before skill matching, runs boundary-safe regex skill lookup, parses date ranges (`Nov 2017 - Nov 2022`), and isolates dataset coverage (`3 years of customer support data`) from work duration. |
| `src/jd_parser.py` | JD Requirement Parser | Splits JD into `mandatory_skills`, `preferred_skills`, `soft_skills`, `responsibilities` (so responsibility sentences do not turn into bogus unfamiliar skills), `unfamiliar_skills`, required experience years, and required degree level. |
| `src/resume_parser.py` | Resume & Evidence Extractor | Groups project headers + supporting bullets into `ProjectBlock`s; detects explicit negative statements first; detects contextual ML project, model training, model evaluation (`metric_only` vs `documented_methodology`), feature engineering, deployment, and data analysis; separates employment, internship, project, and dataset durations; records GitHub/GitLab URLs as `profile_links` without inferring Git skill; filters generic headings/prose out of unfamiliar skills. |
| `src/evidence_engine.py` | Evidence & Scoring Engine | Matches JD requirements against candidate evidence into 5 transparent statuses, separates Technical vs Soft skills, evaluates Total vs Direct Role-Relevant vs Analytics-Adjacent experience, computes the 0–100 Matching Score (kept separate from ML), and calculates the Information-Coverage reliability indicator. |
| `src/feature_engineering.py` | ML Feature Builder | Converts `AnalysisResult` into the exact 19-feature schema (`FEATURE_COLUMNS`) with documented definitions (`FEATURE_DEFINITIONS`). Never includes `matching_score` or target labels. |
| `src/predictor.py` | Inference & Explanation | Validates inputs, loads `models/best_model.joblib`, predicts suitability + relative class probabilities, runs `assess_rubric_ml_disagreement()`, and generates the human-readable explanation. |
| `scripts/build_dataset.py` | Dataset Generator | Generates 288 labeled Resume–JD pairs across 8 roles and 12 candidate archetypes with `template_group` IDs for leakage-free splitting. |
| `scripts/run_eda.py` | Exploratory Data Analysis | Produces 5 visualizations in `reports/figures/` and 5 data-backed findings in `reports/eda_findings.md`. |
| `scripts/train_models.py` | Grouped CV Training & Selection | Validates dataset, splits an untouched grouped test set via `StratifiedGroupKFold`, runs 5-fold `StratifiedGroupKFold` CV across 4 models, selects strictly by CV Macro F1, evaluates once on the untouched test set, and saves model + metadata + charts. |
| `scripts/run_error_analysis.py` | Error & Edge-Case Audit | Audits misclassifications on the untouched test set plus 6 targeted stress-test cases, writing `reports/error_analysis.md`. |
| `app.py` | Streamlit Web App | Two-tab UI: **Evaluate Candidate** (PDF/text upload, 4 presets, KPIs, disagreement check, reliability warning, ML evidence badges, skill table, experience/dataset breakdown) and **Model Insights & EDA** (live metadata, metrics, confusion matrix, feature importance, EDA & error reports). |
| `tests/test_skilllens.py` | Automated Test Suite | 10 unit, regression, and pipeline integration tests covering all differentiators plus Test Case A (Data Analytics Candidate) and Test Case B (ML Project Candidate / Morgan). |

---

## 4. How Core Logic Works in Detail

### 4.1 Skill Evidence Classification (4 Core Levels + Domain-Adjacent)
In `src/resume_parser.py` and `src/evidence_engine.py`, every JD skill receives one of five explicit statuses:
1. **`Demonstrated (Project/Exp)`** (`1.0` credit): Skill is used in a work experience action bullet or a `ProjectBlock` **that has supporting action descriptions** (e.g., *"Developed a logistic regression model using Python and Scikit-learn"*).
   - *Rule safeguard:* A bare project title/tech list with no supporting narrative (`"Project: Churn Model | Scikit-learn"`) stays `Listed in Skills`.
   - *Contextual ML detection:* When a supported project block describes ML modeling (e.g., logistic regression, random forest, churn prediction) or feature engineering (e.g., `"Engineered 20+ features"`), `machine learning` and `feature engineering` are marked `Demonstrated` with that exact sentence as evidence.
2. **`Listed in Skills`** (`0.85` credit): Appears in `Skills:` or summary/title without practical project/work proof.
   - *Bug fixed during testing:* Section detection (`_detect_resume_section`) requires standalone headers to be short (`<= 4` words, no commas or periods) so `"Analytical Tools: ... Experience with programming in Jupyter notebook"` no longer switches `section` from `"skills"` to `"experience"`.
3. **`Transferable / Domain-Adjacent`**:
   - Power BI `user acceptance testing (UAT)` or `A/B split testing` when JD asks for `testing` (`0.40` credit), explicitly distinguished from automated software/ML testing.
   - Reporting a metric without validation methodology (e.g., `"achieved 82% classification accuracy"`) when JD asks for `model evaluation` (`0.65` credit, flagged as `metric_only` vs `documented_methodology` such as cross-validation/confusion matrix).
4. **`Confirmed Gap`** (`0.0` credit + rubric penalty if mandatory): Detected **first** via `NEGATIVE_PATTERNS` (e.g., `"never worked with Tableau"`, `"no experience in Docker"`).
5. **`Unknown / Not Found`** (`0.0` credit): Skill is absent from the resume. SkillLens explicitly states this is unverified uncertainty rather than assuming the candidate lacks it. If a GitHub URL is present without explicit Git skills, `git` stays `Unknown / Not Found` with a profile-link note.

### 4.2 Handling Aliases, Unfamiliar Skills & URLs
- **Aliases (`SKILL_ALIASES`)**: Maps `ML -> machine learning`, `NLP -> natural language processing`, `Structured Query Language / MySQL / PostgreSQL -> sql`, `Python Programming -> python`, `Seaborne -> seaborn`, etc., using word-boundary regex so `ml` never matches inside `html`.
- **URL Stripping (`strip_urls`)**: Removes `http://...` / `https://...` before scanning skills so `https://github.com/username` never falsely grants `git` credit. GitHub/GitLab links are stored separately in `profile_links`.
- **Unfamiliar Skills Filtering (`_is_valid_unfamiliar_skill`)**: Preserves unseen technical tools (`Snowflake`, `dbt`, `Looker`, `Polars`, `LangGraph`, `GraphQL`) from structured skill/bullet lines while rejecting section headings (`CERTIFICATIONS`) and generic English phrases (`Cleaning and Modeling`).

### 4.3 Experience vs. Dataset Coverage Separation
- **Employment & Internship Duration**: Parsed from date ranges (`Nov 2017 - Nov 2022` -> `5.0 yrs`, `Jan 2024 - Sep 2024` -> `0.67 yrs`) or explicit work duration statements inside `Experience` sections. `Education` and `Certifications` dates (`2013-2017`) are ignored.
- **Unquantified Internships**: Mentions like `"Completed two data analyst internships"` increment `internship_count` without inventing fake duration years (`experience_years` remains `0.0`).
- **Dataset Coverage (`DATASET_COVERAGE_RE`)**: Phrases like `"3 years of customer support data"` or `"five years of sales records"` are extracted into `dataset_coverage_years` and scrubbed before computing employment years.
- **Role-Relevant Experience (`_assess_relevant_experience`)**: Separates **Total Professional Experience** (`5.0 yrs` Mechanical Design Engineer), **Direct Role-Relevant Experience** (`0.0 yrs` for ML Intern), and **Data Analytics / Adjacent Evidence** (SQL querying and Power BI projects).

### 4.4 Transparent Matching Score (0–100) vs. Reliability Indicator
- **Documented Rubric (`SCORE_WEIGHTS`)**:
  - `Mandatory Skills`: `45` pts (Technical skills weighted `1.0`, `SOFT_SKILLS` weighted `0.35`)
  - `Preferred Skills`: `20` pts
  - `Experience` (role-relevant vs. required): `15` pts
  - `Qualification` (degree level vs. required): `10` pts
  - `TF-IDF Cosine Similarity`: `10` pts
  - **Core Mandatory Gate (`0.50`)**: If `< 50%` of technical mandatory coverage is verified, non-mandatory bonuses (`preferred + qualification + similarity`) scale downward proportionally (`tech_mandatory_cov / 0.50`) so transferable skills cannot push an unverified match to `70/100`.
  - **Mandatory Gap Penalty**: Up to `-15` pts for explicit `Confirmed Gap`s on mandatory skills.
- **Information-Coverage Indicator (`assess_information_coverage`)**: Scores resume word count, presence of projects/experience, degree presence, and JD clarity into `Sufficient information`, `Limited information`, or `Insufficient information`. Explicitly labeled as an **information-coverage heuristic, not a statistically calibrated confidence score**.

---

## 5. ML Pipeline: Features, Dataset, Validation & Results

### 5.1 The 19 Engineered Features (`src/feature_engineering.py`)
1. `core_ml_skill_coverage` — Weighted coverage of core technical mandatory requirements (`1.0` demonstrated, `0.85` listed, `0.40` adjacent)
2. `technical_evidence_coverage` — Fraction of mandatory technical requirements with at least listed evidence
3. `demonstrated_ml_skill_ratio` — Fraction of required technical skills backed by practical project/work proof
4. `listed_ml_skill_ratio` — Fraction of required technical skills listed without practical proof
5. `preferred_skill_coverage` — Weighted coverage of preferred job requirements
6. `confirmed_gap_ratio` — Fraction of required skills explicitly negated
7. `unknown_skill_ratio` — Fraction of required skills not found in resume
8. `ml_project_evidence` — `1` if a practical ML modeling project with supporting description is detected, else `0`
9. `model_training_evidence` — `1` if model training/development/optimization is supported, else `0`
10. `model_evaluation_evidence` — `1` if model evaluation/testing metrics or validation methodology are supported, else `0`
11. `feature_engineering_evidence` — `1` if practical feature engineering is supported, else `0`
12. `deployment_evidence` — `1` if API/cloud/model deployment evidence is supported, else `0`
13. `data_analysis_evidence` — `1` if practical data analysis/EDA/SQL/BI work is demonstrated, else `0`
14. `role_relevant_project_count` — Count of supported projects relevant to the target JD
15. `experience_match_ratio` — Role-relevant work/internship years divided by required years (capped at `1.0`)
16. `experience_evidence_quality` — Extraction reliability (`1.0` date-range, `0.7` numeric, `0.35` unquantified mention, `0.0` none)
17. `qualification_match` — Degree match (`1.0` meets/exceeds, `0.5` partial, `0.0` not specified)
18. `text_similarity` — TF-IDF cosine similarity (1,2-gram)
19. `resume_word_count` — Word count of cleaned resume text

*(Neither `matching_score` nor `suitability` is used as a feature.)*

### 5.2 Dataset Design (`scripts/build_dataset.py`)
- **Dataset (`data/dataset.csv`)**: **288** labeled Resume–JD pairs across **8** roles (`Machine Learning Intern`, `Data Analyst`, `GenAI & NLP Engineer`, `Backend Developer`, `Data Engineer`, `Frontend Developer`, `QA Automation Engineer`, `Business Intelligence Analyst`) and **12** candidate archetypes (`strong_ml_projects`, `python_sql_no_ml`, `listed_only`, `strong_projects_low_exp`, `analytics_heavy_no_ml`, `unrelated_degree_strong_projects`, `transferable_skills`, `incomplete_sparse`, `buzzword_trap`, `strong_projects_sparse_skills`, `confirmed_mand_gap`, `wrong_domain`).
- **Leakage & Generalization Audit Note ([`reports/validation_audit.md`](reports/validation_audit.md))**: The initial `0.8994` CV / `0.9554` Test Macro F1 used `288` unique `template_group` IDs (so `16` shared `resume_text`s and all `12` archetypes appeared in both train and test—measuring within-archetype interpolation on synthetic labels). `template_group` is now grouped by `archetype` (`12` families). Under strict **Unseen-Archetype** holdout (`8` archetypes train / `4` unseen archetypes test, `0` shared resumes), **Logistic Regression (`0.6503` Macro F1; `0.5625` 4-fold OOF F1)** outperforms **Random Forest (`0.4628` holdout; `0.4895` OOF F1)**, whereas Random Forest leads across **Unseen Roles** (`0.8201` CV Macro F1).
- **Class Distribution**: `Unsuitable`: `119` (`41.3%`), `Suitable`: `99` (`34.4%`), `Partially Suitable`: `70` (`24.3%`).
- **Original v1 Dataset Preserved**: Saved at `data/dataset_v1_backup.csv`.
- **Leakage Safeguard**: Every pair has a unique `template_group` (`288` groups, `0` duplicate `(resume_text, jd_text)` pairs).

### 5.3 Leakage-Free Training & Model Selection (`scripts/train_models.py`)
1. **Outer Split**: `StratifiedGroupKFold(n_splits=4)` grouped by `template_group` separates **216 training samples** from an untouched **72-sample final test set** (zero group overlap).
2. **Inner CV**: 5-fold `StratifiedGroupKFold` inside the 216-sample training split, with `SimpleImputer` / `StandardScaler` fit strictly per fold inside a scikit-learn `Pipeline`.
3. **Model Selection Rule**: Best model chosen **strictly by 5-fold CV Macro F1** (never by test-set score).

| Model | 5-Fold Grouped CV Macro F1 | Untouched Test Macro F1 | Untouched Test Precision | Untouched Test Recall | Untouched Test Accuracy |
|---|---:|---:|---:|---:|---:|
| Majority Baseline (`DummyClassifier`) | 0.1937 ± 0.0201 | 0.1961 | 0.1389 | 0.3333 | 0.4167 |
| Logistic Regression (`Pipeline`) | 0.8246 ± 0.0561 | 0.8333 | 0.8320 | 0.8393 | 0.8472 |
| **Random Forest (Selected)** | **0.8994 ± 0.0425** | **0.9554** | **0.9500** | **0.9667** | **0.9583** |
| Gradient Boosting | 0.8793 ± 0.0358 | 0.9411 | 0.9365 | 0.9556 | 0.9444 |

- **Why Random Forest Was Selected**: Highest 5-fold grouped CV Macro F1 (`0.8994`), beating Logistic Regression (`+0.0748` CV F1) by capturing non-linear interactions (e.g., high preferred coverage cannot compensate for missing core technical mandatory skills or confirmed gaps).
- **Untouched Test Set Per-Class Metrics (`n = 72`)**:
  - `Unsuitable`: Precision `1.00`, Recall `0.90`, F1 `0.95` (`support = 30`)
  - `Partially Suitable`: Precision `0.85`, Recall `1.00`, F1 `0.92` (`support = 17`)
  - `Suitable`: Precision `1.00`, Recall `1.00`, F1 `1.00` (`support = 25`)

---

## 6. EDA, Error Analysis & Verification Results

### 6.1 Five Key EDA Findings (`reports/eda_findings.md`)
1. **Balanced 3-Class Representation**: `34.4%` Suitable, `24.3%` Partially Suitable, `41.3%` Unsuitable across 12 archetypes.
2. **Core Technical Mandatory Coverage Separates Classes**: Mean `core_ml_skill_coverage` is `0.93` (Suitable), `0.57` (Partially Suitable), `0.32` (Unsuitable), far clearer than preferred skills (`0.23` / `0.18` / `0.10`).
3. **Text Similarity Alone Is Misleading**: Mean TF-IDF similarity overlaps (`0.13` Suitable vs `0.08` Unsuitable), and **23 Unsuitable samples** still have similarity `>= 0.20`.
4. **Demonstrated vs. Listed-Only Proof**: Mean `demonstrated_ml_skill_ratio` is `0.45` (Suitable) vs `0.15` (Partially Suitable) vs `0.13` (Unsuitable).
5. **Score Overlap Motivates Disagreement & Reliability Warnings**: Mean Rubric Score is `68.0` (Suitable), `44.0` (Partially Suitable), `22.8` (Unsuitable), with overlap around transferable/sparse profiles.

### 6.2 Error Analysis (`reports/error_analysis.md`)
- **Untouched Test Set (`3` misclassifications out of `72`)**:
  - `CAND_013` (`Machine Learning Intern`, `analytics_heavy_no_ml`): Expected `Unsuitable`, Predicted `Partially Suitable` (`core_cov=0.34`, `demo_ratio=0.10`).
  - `CAND_115` (`Backend Developer`, `listed_only`) and `CAND_151` (`Data Engineer`, `listed_only`): Expected `Unsuitable`, Predicted `Partially Suitable` (`core_cov=0.85`, `demo_ratio=0.00`).
- **Targeted Stress-Test Suite (`6` edge cases, `2` failures)**:
  - Failures on borderline cases (`Data Analyst Intern` without explicit numeric dates; `Analysed 3 years of data` with `0` employment years where `core_cov=1.0` led Random Forest to predict `Suitable` instead of `Partially Suitable`). Both are documented with concrete threshold/archetype improvements.

### 6.3 Automated Test Suite & Regression Scenarios (`pytest -v`: 10/10 Passed in 3.02s)
- **Test Case A — Data Analytics Candidate (5 yrs Mechanical Design + SQL/Power BI projects + Python/Pandas listed -> ML Intern JD)**:
  - Rubric Score: `30.9 / 100` | ML Prediction: `Partially Suitable` (`0.6357` Partially Suitable, `0.2601` Unsuitable, `0.1042` Suitable) | Disagreement: `Mild Divergence (Low Score vs. Partially Suitable)`
  - Verified: `sql` Demonstrated; `python`, `pandas`, `numpy` Listed; `machine learning`, `scikit-learn`, `nlp`, `git` Unknown; `testing` Transferable/Domain-Adjacent; Total Experience `5.0 yrs`, Direct ML `0.0 yrs` (with analytics evidence noted); Bachelor's detected; no bogus unfamiliar skills (`CERTIFICATIONS`, `Cleaning and Modeling` filtered out).
- **Test Case B — ML Project Candidate / Morgan (NBA + Churn logistic regression + 20+ features + 82% accuracy + 3 yrs customer data + 2 internships without dates -> ML Intern JD)**:
  - Rubric Score: `66.0 / 100` | ML Prediction: `Suitable` (`0.9348` Suitable, `0.0567` Partially Suitable, `0.0085` Unsuitable) | Disagreement: `Agreement`
  - Verified: `python`, `pandas`, `scikit-learn`, `machine learning`, `feature engineering`, `sql`, `statistics` Demonstrated; `numpy`, `rest apis` Unknown; `model evaluation` & `testing` Transferable/Domain-Adjacent (reported accuracy without full documented validation methodology); `3.0 yrs` dataset coverage separated from `0.0 yrs` quantified employment; qualification not specified.
- **Streamlit UI Smoke Test (`AppTest`)**: Verified `app.py` loads cleanly (`2` tabs, `4` insight metrics, `0` exceptions).

---

## 7. Known Limitations & Honest Disclaimers (Interview Ready)

1. **Synthetic / Rubric-Derived Training Labels**: Labels come from a documented human-aligned suitability rubric across structured archetypes (`data/dataset.csv`), **not** real-world employer hiring outcomes.
2. **Uncalibrated Class Probabilities**: Classifier probabilities reflect relative class likelihood under the training rubric, not calibrated hiring probabilities.
3. **Unlisted Spelling Variants**: Minor variants not in `SKILL_ALIASES` (e.g., `SciKit` without `-learn`) lower rule coverage until added.
4. **Unquantified Internship Dates**: Phrases like `"two data analyst internships"` or `"Summer–Winter"` do not invent fake durations (`experience_years = 0.0`), though `internship_count` and `experience_evidence_quality` still record the mention.
5. **Summary Buzzwords**: Generic summary text repeating JD terms can raise TF-IDF `text_similarity`, which is why structured evidence features dominate the model.

---

## 8. Quick Reference Commands

- **Launch the Streamlit App**:
  ```powershell
  streamlit run app.py
  ```
- **Run All Automated Unit & Regression Tests**:
  ```powershell
  pytest -v
  ```
- **Retrain Dataset, EDA, Models & Error Analysis**:
  ```powershell
  python scripts/build_dataset.py; python scripts/run_eda.py; python scripts/train_models.py; python scripts/run_error_analysis.py
  ```
