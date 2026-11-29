"""
Phase 5: Error Analysis & Challenging Case Audit
Inspects real misclassifications on the untouched grouped test set AND runs a targeted
Challenge Stress-Test Suite of unseen edge cases to document genuine failures/challenges,
their root causes, and concrete engineering fixes.
"""

from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.predictor import load_trained_model, predict_suitability

CHALLENGE_CASES = [
    {
        "case_name": "Implicit experience without duration ('Data Analyst Intern at Acme')",
        "jd": (
            "Position: Data Analyst\n"
            "Mandatory:\n- Python\n- SQL\n- Bachelor's degree required\n"
            "Preferred:\n- Power BI\n- Tableau\n"
            "Experience:\n- 1 year preferred"
        ),
        "resume": (
            "Skills: Python, SQL, Power BI\n"
            "Projects:\nCustomer Segmentation\n- Built customer segmentation using Python and SQL queries.\n"
            "Experience:\n- Data Analyst Intern at Acme Corp (Summer–Winter, built KPI reports).\n"
            "Education:\n- B.Tech Computer Science"
        ),
        "expected": "Partially Suitable",
    },
    {
        "case_name": "Abbreviated synonym not in alias map ('SciKit')",
        "jd": (
            "Position: Machine Learning Intern\n"
            "Mandatory:\n- Python\n- Machine Learning\n- Scikit-learn\n- Bachelor's degree required\n"
            "Preferred:\n- SQL\n"
            "Experience:\n- 6 months preferred"
        ),
        "resume": (
            "Skills: Python, ML, SciKit, SQL\n"
            "Projects:\nChurn Classifier\n- Built churn classifier using Python and SciKit.\n"
            "Experience:\n- 6 months ML research intern.\n"
            "Education:\n- B.E. Information Technology"
        ),
        "expected": "Suitable",
    },
    {
        "case_name": "Negation applied across two skills ('never worked with Tableau or Power BI')",
        "jd": (
            "Position: BI Analyst\n"
            "Mandatory:\n- SQL\n- Power BI\n- Bachelor's degree required\n"
            "Preferred:\n- Tableau\n"
            "Experience:\n- 1 year preferred"
        ),
        "resume": (
            "Skills: SQL, Excel\n"
            "Projects:\nSales Reporting\n- Wrote SQL reporting queries for sales tracking.\n"
            "Experience:\n- 1 year junior analyst.\n"
            "Education:\n- B.Sc. Statistics\n"
            "Note: I have never worked with Tableau or Power BI."
        ),
        "expected": "Unsuitable",
    },
    {
        "case_name": "Sparse 2-line resume ('Name: Rahul, Skills: Python')",
        "jd": (
            "Position: Data Analyst\n"
            "Mandatory:\n- SQL\n- Python\n- Bachelor's degree required\n"
            "Preferred:\n- Power BI\n- Tableau\n"
            "Experience:\n- 1 year preferred"
        ),
        "resume": "Name: Rahul\nSkills: Python",
        "expected": "Unsuitable",
    },
    {
        "case_name": "High keyword overlap buzzword resume missing core skills",
        "jd": (
            "Position: Backend Developer\n"
            "Mandatory:\n- Python\n- FastAPI\n- SQL\n- REST APIs\n- Bachelor's degree required\n"
            "Preferred:\n- Docker\n"
            "Experience:\n- 1 year required"
        ),
        "resume": (
            "Summary: Passionate about Backend Developer architecture, scalable REST APIs, and SQL database teams.\n"
            "Skills: Communication, Agile, Excel\n"
            "Projects:\nSprint Coordination\n- Coordinated sprint planning and wrote documentation for Backend Developer team.\n"
            "Experience:\n- 2 years technical project coordinator.\n"
            "Education:\n- B.Com"
        ),
        "expected": "Unsuitable",
    },
    {
        "case_name": "Dataset coverage trap ('Analysed 3 years of data' with 0 work years)",
        "jd": (
            "Position: Data Analyst\n"
            "Mandatory:\n- SQL\n- Python\n- Bachelor's degree required\n"
            "Preferred:\n- Power BI\n"
            "Experience:\n- 2 years required"
        ),
        "resume": (
            "Skills: Python, SQL\n"
            "Projects:\nSupport Ticket Analysis\n- Analysed 3 years of customer support ticket data using Python and SQL.\n"
            "Education:\n- B.Tech Computer Science"
        ),
        "expected": "Partially Suitable",
    },
]


def diagnose_reason(expected: str, predicted: str, report) -> tuple[str, str]:
    f = report.features
    if expected != predicted:
        if f["core_ml_skill_coverage"] < 0.75 and expected == "Suitable":
            return (
                f"Core mandatory coverage dropped to {f['core_ml_skill_coverage']:.2f} because a variant alias was unrecognized.",
                "Expand SKILL_ALIASES (e.g., 'scikit' -> 'scikit-learn') or add controlled fuzzy matching for safe variants.",
            )
        if f["text_similarity"] >= 0.20 and expected == "Unsuitable":
            return (
                f"Buzzword overlap (text_similarity={f['text_similarity']:.2f}) inflated summary/coordination match despite lacking technical proof.",
                "Restrict skill matching in generic Summary/Coordination lines so only Skills/Projects/Work bullets count.",
            )
        return (
            f"Borderline feature boundary (core_cov={f['core_ml_skill_coverage']:.2f}, exp_ratio={f['experience_match_ratio']:.2f}, info={report.information_coverage_level}).",
            "Add more nuanced borderline examples and inspect class probability thresholds.",
        )

    return (
        f"Handled accurately ({predicted}), though challenging edge case ({report.information_coverage_level}).",
        "Continue monitoring similar real-world resume variations.",
    )


def main() -> None:
    model = load_trained_model()
    test_preds_path = ROOT_DIR / "reports" / "test_predictions.csv"
    test_df = pd.read_csv(test_preds_path)

    test_errors = test_df[test_df["suitability"] != test_df["predicted_suitability"]]

    lines = [
        "# Error Analysis & Challenging Cases Report",
        "",
        f"Evaluated on **{len(test_df)}** untouched grouped test samples and **{len(CHALLENGE_CASES)}** targeted stress-test cases.",
        f"- Untouched grouped test misclassifications found: **{len(test_errors)}**",
        "",
        "## Part A: Untouched Grouped Test Set Misclassifications",
        "",
    ]

    if len(test_errors) == 0:
        lines.append("No misclassifications occurred on the untouched grouped test split; see Part B for targeted stress-test & edge-case failures.")
    else:
        lines.append("| Sample ID | Target Role | Archetype | Expected | Predicted | Core Mand Cov | Demo Ratio | Root Cause |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for _, row in test_errors.head(8).iterrows():
            reason = (
                f"Archetype `{row.get('archetype', 'unknown')}`; core_cov={row['core_ml_skill_coverage']:.2f}, "
                f"demo_ratio={row['demonstrated_ml_skill_ratio']:.2f}, exp_ratio={row['experience_match_ratio']:.2f}"
            )
            lines.append(
                f"| {row['sample_id']} | {row['target_role']} | {row.get('archetype', '')} | {row['suitability']} | "
                f"{row['predicted_suitability']} | {row['core_ml_skill_coverage']:.2f} | "
                f"{row['demonstrated_ml_skill_ratio']:.2f} | {reason} |"
            )

    lines.extend([
        "",
        "## Part B: Targeted Stress-Test & Challenging Cases",
        "",
        "| # | Case | Expected | Predicted | Score | Reliability | Diagnosis & Proposed Fix |",
        "|---|---|---|---|---|---|---|",
    ])

    failures_or_challenges = 0
    for idx, case in enumerate(CHALLENGE_CASES, start=1):
        report = predict_suitability(case["resume"], case["jd"], model=model)
        diagnosis, fix = diagnose_reason(case["expected"], report.suitability, report)
        is_mismatch = report.suitability != case["expected"]
        if is_mismatch:
            failures_or_challenges += 1
        status_tag = "FAIL" if is_mismatch else "CHALLENGING PASS"
        lines.append(
            f"| {idx} | {case['case_name']} ({status_tag}) | {case['expected']} | "
            f"{report.suitability} | {report.matching_score}/100 | {report.information_coverage_level} | "
            f"**Cause:** {diagnosis} **Fix:** {fix} |"
        )

    lines.extend([
        "",
        "## Summary of Key Limitations Identified",
        "1. **Unlisted spelling variants**: Minor variants like `SciKit` (without `-learn`) lower mandatory coverage unless added to `SKILL_ALIASES`.",
        "2. **Non-numeric internship dates**: Strings like `Summer–Winter` or `two internships` lack explicit durations, so `experience_years` stays conservatively at `0.0` rather than inventing years.",
        "3. **Summary buzzword inflation**: Resumes repeating JD keywords in generic summary lines can raise TF-IDF similarity even when technical proof is missing.",
        "4. **Sparse resumes**: Short 2-line resumes trigger `Insufficient information` warnings so recruiters know not to over-rely on the score.",
        "5. **Synthetic/rubric training data**: Training labels reflect our documented rubric rather than real-world employer hiring outcomes.",
    ])

    out_path = ROOT_DIR / "reports" / "error_analysis.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote error analysis report to {out_path} (test errors: {len(test_errors)}, challenge mismatches: {failures_or_challenges})")


if __name__ == "__main__":
    main()
