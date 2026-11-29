# SkillLens — A-to-Z Interview Study Guide

Use this guide to explain **every single layer, file, function, and design decision** confidently in your technical interview.

---

## 1. The 30-Second Elevator Pitch
> *"Most resume screeners just compute text similarity or accuracy on keywords, which fails when a candidate uses synonyms, writes buzzwords without proof, or submits a 2-line resume. I built **SkillLens**, an evidence-first candidate–job matching system. It separates mandatory from preferred requirements, distinguishes **demonstrated skills** (with project/experience proof) from **listed-only skills**, **unknown/unmentioned skills**, and **confirmed negative gaps**, preserves unfamiliar terminology, flags sparse resumes with an information-coverage indicator, and combines those structured features with a validated ML classifier."*

---

## 2. Walkthrough of All 7 Architecture Layers

### Layer 1: Input Layer (`app.py`, `src/text_processor.py`)
- Accepts a **Resume** (PDF upload or plain text) and a **Job Description** (plain text).
- `extract_text_from_pdf(file_bytes)` uses **PyMuPDF (`fitz`)** if available and falls back cleanly to **`pypdf`** so PDF extraction works reliably across environments.

### Layer 2: Data Processing Layer (`src/config.py`, `src/text_processor.py`, `src/feature_engineering.py`)
1. **Text Cleaning (`clean_text`)**: Normalizes bullet symbols (`•`, `●`), line endings, and extra spaces while keeping line breaks intact so section headers (`Projects:`, `Skills:`) remain detectable.
2. **Skill Normalization (`SKILL_ALIASES`, `normalize_skill`, `find_known_skills_in_text`)**:
   - Maps common aliases like `"ML" -> "machine learning"`, `"NLP" -> "natural language processing"`, `"Structured Query Language" -> "sql"`, `"Python Programming" -> "python"`.
   - **Important interview detail**: Uses word-boundary regex (`(?<![a-z0-9])ml(?![a-z0-9])`) instead of naive substring checks so `"ml"` never falsely matches inside `"html"` or `"xml"`!
3. **Feature Engineering (`extract_features_from_analysis`)**:
   - Converts the parsed comparison into **12 interpretable numerical features** (`mandatory_skill_coverage`, `preferred_skill_coverage`, `demonstrated_skill_ratio`, `confirmed_gap_ratio`, `unknown_skill_ratio`, `experience_match_ratio`, `experience_gap_years`, `qualification_match`, `text_similarity`, `resume_word_count`, `has_project_evidence`, `mandatory_confirmed_gap_count`).

### Layer 3: Core Analysis Engine (`src/jd_parser.py`, `src/resume_parser.py`, `src/evidence_engine.py`)
1. **JD Requirement Understanding (`parse_job_description`)**:
   - Tracks section context (`Mandatory:` vs `Preferred:`) and inline cues (`preferred`, `required`, `nice to have`).
   - Extracts experience years (`1 year preferred`) and minimum degree (`Bachelor's`, `Master's`, `PhD`).
   - Preserves **unfamiliar skills** (like `Snowflake` or `dbt`) from requirement lines instead of silently dropping them, while ignoring prose lines like `Overview:`.
2. **Candidate Analysis (`parse_resume`)**:
   - Checks **explicit negative statements FIRST** (`NEGATIVE_PATTERNS`: `"never worked with Tableau"`, `"no experience in Docker"`). Why first? So `"never worked with Tableau"` is marked as a **Confirmed Gap**, NOT a positive skill match!
   - Distinguishes **Demonstrated (Project/Exp)** (skills used in action sentences/projects/work history) from **Listed in Skills** (merely listed in `Skills:`).
3. **Evidence & Reliability Engine (`analyze_candidate_job`, `assess_information_coverage`)**:
   - Scores demonstrated skills `1.0` and listed-only skills `0.85` (rewarding proof over keyword stuffing).
   - Computes a **transparent Matching Score (0–100)** using `SCORE_WEIGHTS` (`45` Mandatory + `20` Preferred + `15` Experience + `10` Qualification + `10` Text Similarity).
   - **Why keep Matching Score separate from ML Probability?** Because ML probabilities can be uncalibrated on small datasets, whereas a documented rubric gives recruiters an exact breakdown they can audit.
   - Computes an **Information-Coverage Indicator** (`Sufficient` / `Limited` / `Insufficient information`) based on word count, project/experience sections, degree presence, and JD clarity. **Explicit caveat:** It measures *input completeness*, not statistical confidence!

### Layer 4: Machine Learning Layer (`scripts/build_dataset.py`, `scripts/train_models.py`, `src/predictor.py`)
- **Dataset (`data/dataset.csv`)**: 240 labeled Resume–JD pairs across 8 roles, built from a defensible human-aligned rubric + realistic borderline cases (~8% ambiguity) and edge cases (aliases, confirmed gaps, sparse 2-line resumes, unfamiliar stacks, buzzword traps).
- **Models Compared**:
  1. `Majority Baseline` (`DummyClassifier`) — proves our ML models beat trivial guessing.
  2. `Logistic Regression` (with `StandardScaler`) — linear, interpretable baseline.
  3. `Random Forest` — captures non-linear feature interactions (e.g., high text similarity + confirmed mandatory gap = Unsuitable).
  4. `Gradient Boosting` — sequential tree ensemble comparison.
- **Model Selection Criterion**: Ranked by average of **5-fold Stratified CV Macro F1** and **Held-out Test Macro F1** (never raw accuracy alone, because Macro F1 weights all 3 classes equally).
- **Saved Model**: Stored once via `joblib` (`models/best_model.joblib`) so the Streamlit app loads it instantly without retraining on every upload.

### Layer 5 & 6: Output, Explanation & Streamlit UI (`src/predictor.py`, `app.py`)
- `predict_suitability` returns a `PredictionReport` with suitability class, class probabilities, matching score, reliability warning, skill evidence table, experience/qualification comparison, and a grounded text explanation.
- `app.py` provides PDF/TXT upload, preset demo cases, and a dedicated **Model Insights & EDA** tab displaying real charts and error analysis.

### Layer 7: Insights & Analytics (`scripts/run_eda.py`, `scripts/run_error_analysis.py`)
- **5 EDA Findings** (`reports/eda_findings.md`) with 5 saved plots in `reports/figures/`.
- **Error Analysis** (`reports/error_analysis.md`) inspecting real held-out test misclassifications + 6 stress-test edge cases with concrete engineering fixes.

---

## 3. Likely Interview Questions & Crisp Answers

1. **Q: Why didn't you just use TF-IDF + Cosine Similarity or an LLM API?**
   - *A:* Cosine similarity alone fails when a resume repeats buzzwords without mandatory skills (verified in EDA Finding #3: 20 Unsuitable resumes still had TF-IDF similarity >= 0.25). And paid LLM APIs add external dependency, cost, and latency. SkillLens uses transparent NLP rules + interpretable ML features that run locally in milliseconds.

2. **Q: Why did you choose Random Forest over Logistic Regression?**
   - *A:* Candidate suitability has non-linear rules—for example, high preferred coverage cannot compensate for a confirmed mandatory gap, and high text similarity on a sparse resume shouldn't override missing proof. Random Forest achieved higher 5-fold CV Macro F1 and lower fold-to-fold variance than Logistic Regression and Gradient Boosting.

3. **Q: How does your system handle a brand-new skill it has never seen before?**
   - *A:* Two ways: common synonyms are mapped via `SKILL_ALIASES` (e.g., `ML` -> `machine learning`), and genuinely unseen skills inside structured JD/resume lines (e.g., `Snowflake`, `dbt`) are preserved verbatim as `Unfamiliar / New` instead of being silently dropped.

4. **Q: What is the difference between "Unknown / Not Found" and "Confirmed Gap"?**
   - *A:* If a resume doesn't mention Tableau, we mark it `Unknown / Not Found` (honest uncertainty—maybe they forgot to list it). Only when the candidate explicitly writes `"never worked with Tableau"` or `"no experience in Tableau"` do we mark it `Confirmed Gap`.

5. **Q: What are the limitations of your current system?**
   - *A:* (Directly from `reports/error_analysis.md`!)
     1. Unlisted spelling variants like `SciKit` (without `-learn`) aren't matched unless added to aliases or fuzzy-matched carefully.
     2. Date ranges like `May 2025 – Nov 2025` without the word `months` yield conservative experience estimates.
     3. Buzzwords inside a `Summary:` line can still inflate TF-IDF similarity.
     4. Unfamiliar tools mentioned only inside free-form prose (not in a `Skills:` or bullet list) need NER to extract reliably.
