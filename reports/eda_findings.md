# Exploratory Data Analysis (EDA) — Five Key Findings

Dataset size: **720** labeled Resume–Job Description pairs across **10** technical roles and **24** candidate archetypes.

## Finding 1: Representative Class Balance Across 12 Archetypes
- **Suitable**: 149 samples (20.7%)
- **Partially Suitable**: 224 samples (31.1%)
- **Unsuitable**: 347 samples (48.2%)
- **Why it matters**: Balanced representation across diverse failure/partial modes ensures Macro F1 reflects genuine multi-class discrimination.
- Chart: `reports/figures/eda_1_class_distribution.png`

## Finding 2: Core Technical Mandatory Coverage Separates Classes Better Than Preferred Skills
- Average **Core Technical Mandatory Coverage**: Suitable = `0.94`, Partially Suitable = `0.57`, Unsuitable = `0.30`.
- Average **Preferred Skill Coverage**: Suitable = `0.52`, Partially Suitable = `0.22`, Unsuitable = `0.20`.
- **Why it matters**: Weighting core technical mandatory skills separately from preferred/soft requirements prevents minor nice-to-have gaps from masking missing core skills.
- Chart: `reports/figures/eda_2_mandatory_vs_preferred.png`

## Finding 3: Text Similarity Alone Is Misleading
- Average TF-IDF similarity overlaps across classes: Suitable = `0.19`, Partially Suitable = `0.10`, Unsuitable = `0.09`.
- Even among **Unsuitable** resumes, **39** cases have text similarity `>= 0.20` (due to buzzwords, role titles, or wrong-domain project overlap).
- **Why it matters**: Confirms why structured evidence features are essential alongside text similarity.
- Chart: `reports/figures/eda_3_similarity_vs_mandatory.png`

## Finding 4: Demonstrated Practical Evidence vs. Listed-Only Skills Distinguishes Real Readiness
- Average **Demonstrated Technical Skill Ratio**: Suitable = `0.66`, Partially Suitable = `0.34`, Unsuitable = `0.11`.
- Average **Listed-Only Skill Ratio**: Suitable = `0.12`, Partially Suitable = `0.09`, Unsuitable = `0.16`.
- **Why it matters**: Candidates who only list skills without project/work proof are systematically separated from candidates who demonstrate applied usage.
- Chart: `reports/figures/eda_4_gaps_vs_unknown.png`

## Finding 5: Information Coverage & Rubric Score Overlap Motivate Independent ML + Disagreement Checks
- Information coverage breakdown: `{'Sufficient information': 648, 'Limited information': 42, 'Insufficient information': 30}`.
- Mean Matching Score (0–100): Suitable = `73.4`, Partially Suitable = `40.5`, Unsuitable = `21.4`.
- Noticeable overlap exists between classes when candidates have transferable analytics skills or sparse resumes, motivating both our **Reliability Warning** and our **Rubric vs. ML Disagreement Indicator**.
- Chart: `reports/figures/eda_5_matching_score_boxplot.png`
