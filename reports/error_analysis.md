# Error Analysis & Challenging Cases Report

Evaluated on **180** untouched grouped test samples and **6** targeted stress-test cases.
- Untouched grouped test misclassifications found: **61**

## Part A: Untouched Grouped Test Set Misclassifications

| Sample ID | Target Role | Archetype | Expected | Predicted | Core Mand Cov | Demo Ratio | Root Cause |
|---|---|---|---|---|---|---|---|
| CAND_034 | Python Backend Developer | cyber_intern_with_python_backend_projects | Partially Suitable | Suitable | 1.00 | 0.67 | Archetype `cyber_intern_with_python_backend_projects`; core_cov=1.00, demo_ratio=0.67, exp_ratio=0.00 |
| CAND_035 | Python Backend Developer | cyber_intern_with_python_backend_projects | Partially Suitable | Suitable | 1.00 | 0.67 | Archetype `cyber_intern_with_python_backend_projects`; core_cov=1.00, demo_ratio=0.67, exp_ratio=0.00 |
| CAND_036 | Python Backend Developer | cyber_intern_with_python_backend_projects | Partially Suitable | Suitable | 1.00 | 0.67 | Archetype `cyber_intern_with_python_backend_projects`; core_cov=1.00, demo_ratio=0.67, exp_ratio=0.00 |
| CAND_067 | Python Backend Developer | low_sim_strong_evidence | Suitable | Partially Suitable | 1.00 | 0.56 | Archetype `low_sim_strong_evidence`; core_cov=1.00, demo_ratio=0.56, exp_ratio=1.00 |
| CAND_068 | Python Backend Developer | low_sim_strong_evidence | Suitable | Partially Suitable | 1.00 | 0.56 | Archetype `low_sim_strong_evidence`; core_cov=1.00, demo_ratio=0.56, exp_ratio=1.00 |
| CAND_069 | Python Backend Developer | low_sim_strong_evidence | Suitable | Partially Suitable | 1.00 | 0.56 | Archetype `low_sim_strong_evidence`; core_cov=1.00, demo_ratio=0.56, exp_ratio=1.00 |
| CAND_085 | Junior Python Developer | python_listed_no_projects | Partially Suitable | Suitable | 0.71 | 0.00 | Archetype `python_listed_no_projects`; core_cov=0.71, demo_ratio=0.00, exp_ratio=0.50 |
| CAND_086 | Junior Python Developer | python_listed_no_projects | Unsuitable | Suitable | 0.71 | 0.00 | Archetype `python_listed_no_projects`; core_cov=0.71, demo_ratio=0.00, exp_ratio=0.50 |

## Part B: Targeted Stress-Test & Challenging Cases

| # | Case | Expected | Predicted | Score | Reliability | Diagnosis & Proposed Fix |
|---|---|---|---|---|---|---|
| 1 | Implicit experience without duration ('Data Analyst Intern at Acme') (FAIL) | Partially Suitable | Suitable | 65.1/100 | Sufficient information | **Cause:** Borderline feature boundary (core_cov=1.00, exp_ratio=0.00, info=Sufficient information). **Fix:** Add more nuanced borderline examples and inspect class probability thresholds. |
| 2 | Abbreviated synonym not in alias map ('SciKit') (CHALLENGING PASS) | Suitable | Suitable | 73.0/100 | Sufficient information | **Cause:** Handled accurately (Suitable), though challenging edge case (Sufficient information). **Fix:** Continue monitoring similar real-world resume variations. |
| 3 | Negation applied across two skills ('never worked with Tableau or Power BI') (FAIL) | Unsuitable | Partially Suitable | 41.6/100 | Sufficient information | **Cause:** Borderline feature boundary (core_cov=0.50, exp_ratio=1.00, info=Sufficient information). **Fix:** Add more nuanced borderline examples and inspect class probability thresholds. |
| 4 | Sparse 2-line resume ('Name: Rahul, Skills: Python') (CHALLENGING PASS) | Unsuitable | Unsuitable | 19.5/100 | Insufficient information | **Cause:** Handled accurately (Unsuitable), though challenging edge case (Insufficient information). **Fix:** Continue monitoring similar real-world resume variations. |
| 5 | High keyword overlap buzzword resume missing core skills (CHALLENGING PASS) | Unsuitable | Unsuitable | 28.7/100 | Sufficient information | **Cause:** Handled accurately (Unsuitable), though challenging edge case (Sufficient information). **Fix:** Continue monitoring similar real-world resume variations. |
| 6 | Dataset coverage trap ('Analysed 3 years of data' with 0 work years) (CHALLENGING PASS) | Partially Suitable | Partially Suitable | 55.8/100 | Limited information | **Cause:** Handled accurately (Partially Suitable), though challenging edge case (Limited information). **Fix:** Continue monitoring similar real-world resume variations. |

## Summary of Key Limitations Identified
1. **Unlisted spelling variants**: Minor variants like `SciKit` (without `-learn`) lower mandatory coverage unless added to `SKILL_ALIASES`.
2. **Non-numeric internship dates**: Strings like `Summer–Winter` or `two internships` lack explicit durations, so `experience_years` stays conservatively at `0.0` rather than inventing years.
3. **Summary buzzword inflation**: Resumes repeating JD keywords in generic summary lines can raise TF-IDF similarity even when technical proof is missing.
4. **Sparse resumes**: Short 2-line resumes trigger `Insufficient information` warnings so recruiters know not to over-rely on the score.
5. **Synthetic/rubric training data**: Training labels reflect our documented rubric rather than real-world employer hiring outcomes.