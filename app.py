"""
SkillLens — Minimal, Professional Streamlit UI (Layer 6)
Evidence-Based Candidate–Job Matching Web Application.
"""

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import SCORE_WEIGHTS
from src.predictor import load_trained_model, predict_suitability
from src.text_processor import extract_text_from_pdf

st.set_page_config(
    page_title="SkillLens | Evidence-Based Candidate–Job Matching",
    layout="wide",
    initial_sidebar_state="expanded",
)

MINIMAL_CSS = """
<style>
    /* Proper top padding so the title never clips under Streamlit's top bar */
    .block-container {
        padding-top: 3.75rem;
        padding-bottom: 3rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        max-width: 1180px;
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.75rem;
    }
    .sl-header {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.9rem;
        margin-bottom: 1.5rem;
    }
    .sl-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }
    .sl-subtitle {
        font-size: 0.95rem;
        color: #475569;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .sl-sidebar-note {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #1E3A8A;
        border-radius: 6px;
        padding: 0.75rem 0.9rem;
        margin-top: 0.6rem;
        margin-bottom: 0.75rem;
        font-size: 0.86rem;
        line-height: 1.45;
        color: #334155;
    }
    .sl-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .sl-kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    .sl-kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .sl-kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
    }
    .sl-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 5px;
        font-size: 0.88rem;
        font-weight: 600;
    }
    .sl-badge-green { background-color: #DCFCE7; color: #166534; }
    .sl-badge-amber { background-color: #FEF3C7; color: #92400E; }
    .sl-badge-red   { background-color: #FEE2E2; color: #991B1B; }
    .sl-badge-slate { background-color: #E2E8F0; color: #334155; }
    .sl-section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin-top: 1.25rem;
        margin-bottom: 0.6rem;
    }
    textarea {
        border-radius: 6px !important;
    }
    /* Keep UI calm and minimal with zero animations */
    * {
        transition: none !important;
        animation: none !important;
    }
</style>
"""

SAMPLE_CASES = {
    "Custom Input (Upload or Paste)": {
        "resume": "",
        "jd": "",
        "description": (
            "Blank workspace. Upload a PDF/TXT resume or paste your own resume and job description, "
            "then click Evaluate Candidate."
        ),
    },
    "1. Strong ML Match (Churn + Feature Eng + Eval)": {
        "resume": (
            "Skills: Python, Scikit-learn, Pandas, SQL, ML\n\n"
            "Projects:\n"
            "Customer Churn Prediction Model | Python, SQL, Scikit-learn\n"
            "- Developed a logistic regression model using 3 years of customer support data and achieved 82% classification accuracy.\n"
            "- Engineered 20+ features and evaluated with 5-fold cross-validation.\n\n"
            "Experience:\n"
            "ML & Data Intern (Jan 2024 - Sep 2024)\n"
            "- Built predictive models in Python and Scikit-learn.\n\n"
            "Education:\n"
            "- B.Tech in Computer Science"
        ),
        "jd": (
            "Position: Machine Learning Intern\n"
            "Mandatory:\n- Python\n- Machine Learning\n- Scikit-learn\n- Pandas\n- Feature Engineering\n- Bachelor's degree required\n\n"
            "Preferred:\n- Natural Language Processing\n- SQL\n\n"
            "Experience:\n- 6 months preferred"
        ),
        "description": (
            "Demonstrates an ideal ML intern match: Python, Scikit-learn, ML modeling, 20+ engineered features, "
            "and cross-validation are backed by project proof, while 3 years of data is separated from 8 months of internship work."
        ),
    },
    "2. Missing Info vs Confirmed Gap (Tableau Negated)": {
        "resume": (
            "Skills: Python, SQL, Power BI\n\n"
            "Projects:\n"
            "Customer Segmentation | Python, SQL\n"
            "- Built customer segmentation model using Python and SQL.\n"
            "Sales Dashboard | Power BI\n"
            "- Created executive sales dashboard in Power BI.\n\n"
            "Experience:\n"
            "Data Analyst Intern (Jun 2024 - Dec 2024)\n\n"
            "Education:\n"
            "- B.E. Information Technology\n\n"
            "Note: I have never worked with Tableau."
        ),
        "jd": (
            "Position: Data Analyst\n"
            "Mandatory:\n- SQL\n- Python\n- Bachelor's degree required\n\n"
            "Preferred:\n- Power BI\n- Tableau\n- Statistics\n\n"
            "Experience:\n- 1 year preferred"
        ),
        "description": (
            "Tests honest gap handling: Tableau is explicitly negated ('never worked with Tableau' -> Confirmed Gap), "
            "whereas Statistics is simply unmentioned (Unknown / Not Found)."
        ),
    },
    "3. Sparse 2-Line Resume (Reliability Warning)": {
        "resume": "Name: Rahul\nSkills: Python",
        "jd": (
            "Position: Data Analyst\n"
            "Mandatory:\n- SQL\n- Python\n- Excel\n- Bachelor's degree required\n\n"
            "Preferred:\n- Power BI\n- Tableau\n\n"
            "Experience:\n- 1 year preferred"
        ),
        "description": (
            "Tests the Reliability / Information-Coverage warning on an incomplete 2-line resume so the user is warned "
            "not to over-trust predictions when details are missing."
        ),
    },
    "4. Unfamiliar Stack (Snowflake & dbt Preserved)": {
        "resume": (
            "Skills: SQL, Snowflake, dbt, Python\n\n"
            "Projects:\n"
            "Warehouse Modernization | Snowflake, dbt, SQL, Python\n"
            "- Built modular dbt transformation models on Snowflake using SQL and Python.\n\n"
            "Experience:\n"
            "Analytics Engineer (Jan 2023 - Jul 2024)\n\n"
            "Education:\n"
            "- B.Sc. Data Science"
        ),
        "jd": (
            "Position: Analytics Engineer\n"
            "Mandatory:\n- SQL\n- Snowflake\n- dbt\n- Bachelor's degree required\n\n"
            "Preferred:\n- Python\n\n"
            "Experience:\n- 1 year preferred"
        ),
        "description": (
            "Tests unseen terminology handling: Snowflake and dbt are outside the built-in vocabulary, "
            "yet SkillLens preserves and credits them instead of dropping them."
        ),
    },
}


@st.cache_resource
def get_model(model_mtime: float):
    _ = model_mtime
    return load_trained_model()


def _suitability_badge(label: str) -> str:
    cls = {
        "Suitable": "sl-badge-green",
        "Partially Suitable": "sl-badge-amber",
        "Unsuitable": "sl-badge-red",
    }.get(label, "sl-badge-slate")
    return f'<span class="sl-badge {cls}">{label}</span>'


def _coverage_badge(level: str) -> str:
    cls = {
        "Sufficient information": "sl-badge-green",
        "Limited information": "sl-badge-amber",
        "Insufficient information": "sl-badge-red",
    }.get(level, "sl-badge-slate")
    return f'<span class="sl-badge {cls}">{level}</span>'


def _init_session_state() -> None:
    if "selected_preset" not in st.session_state:
        st.session_state.selected_preset = "Custom Input (Upload or Paste)"
    if "resume_text" not in st.session_state:
        st.session_state.resume_text = ""
    if "jd_text" not in st.session_state:
        st.session_state.jd_text = ""
    if "last_uploaded_sig" not in st.session_state:
        st.session_state.last_uploaded_sig = None
    if "last_jd_uploaded_sig" not in st.session_state:
        st.session_state.last_jd_uploaded_sig = None


def _on_preset_change() -> None:
    choice = st.session_state.preset_selector
    st.session_state.selected_preset = choice
    st.session_state.resume_text = SAMPLE_CASES[choice]["resume"]
    st.session_state.jd_text = SAMPLE_CASES[choice]["jd"]


def main():
    _init_session_state()
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="sl-header">'
        '<p class="sl-title">SkillLens</p>'
        '<p class="sl-subtitle">Evidence-Based Candidate–Job Matching</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("#### Sample Cases")
        preset = st.selectbox(
            "Sample Case",
            list(SAMPLE_CASES.keys()),
            index=list(SAMPLE_CASES.keys()).index(st.session_state.selected_preset),
            key="preset_selector",
            on_change=_on_preset_change,
            label_visibility="collapsed",
        )

        # Simple explanation in the left bar describing what the selected state does
        st.markdown(
            f'<div class="sl-sidebar-note"><strong>What this state shows:</strong><br>'
            f'{SAMPLE_CASES[preset]["description"]}</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### Scoring Rubric (100 pts)")
        rubric_df = pd.DataFrame([
            {"Component": k.replace("_", " ").title(), "Weight": f"{w:.0f}"}
            for k, w in SCORE_WEIGHTS.items()
        ])
        st.dataframe(rubric_df, width="stretch", hide_index=True)
        st.caption(
            "Rule-based rubric (soft skills weighted 0.35; bonuses scaled down when "
            "<50% of core technical mandatory skills are verified). Kept separate from ML prediction."
        )

    tab_eval, tab_insights = st.tabs(["Evaluate Candidate", "Model Insights & Audit"])

    with tab_eval:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown('<p class="sl-section-title">Candidate Resume</p>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Upload Resume (PDF or TXT)",
                type=["pdf", "txt"],
                key="resume_uploader",
            )
            if uploaded is not None:
                sig = (uploaded.name, uploaded.size)
                if sig != st.session_state.last_uploaded_sig:
                    raw_bytes = uploaded.read()
                    if uploaded.name.lower().endswith(".pdf"):
                        st.session_state.resume_text = extract_text_from_pdf(raw_bytes)
                    else:
                        st.session_state.resume_text = raw_bytes.decode("utf-8", errors="ignore")
                    st.session_state.last_uploaded_sig = sig
            else:
                st.session_state.last_uploaded_sig = None

            resume_text = st.text_area(
                "Resume Text",
                key="resume_text",
                height=280,
                label_visibility="collapsed",
                placeholder="",
            )

        with col2:
            st.markdown('<p class="sl-section-title">Job Description</p>', unsafe_allow_html=True)
            jd_uploaded = st.file_uploader(
                "Upload Job Description (TXT)",
                type=["txt"],
                key="jd_uploader",
            )
            if jd_uploaded is not None:
                jd_sig = (jd_uploaded.name, jd_uploaded.size)
                if jd_sig != st.session_state.last_jd_uploaded_sig:
                    st.session_state.jd_text = jd_uploaded.read().decode("utf-8", errors="ignore")
                    st.session_state.last_jd_uploaded_sig = jd_sig
            else:
                st.session_state.last_jd_uploaded_sig = None

            jd_text = st.text_area(
                "Job Description Text",
                key="jd_text",
                height=280,
                label_visibility="collapsed",
                placeholder="",
            )

        st.markdown("<div style='margin-top: 0.65rem;'></div>", unsafe_allow_html=True)
        evaluate_clicked = st.button("Evaluate Candidate", type="primary", width="stretch")

        if evaluate_clicked:
            if not resume_text.strip() or not jd_text.strip():
                st.warning(
                    "Nothing to evaluate yet: please upload/paste a Candidate Resume and enter a Job Description "
                    "(or choose a sample case from the left sidebar)."
                )
            else:
                model_path = ROOT_DIR / "models" / "best_model.joblib"
                try:
                    model = get_model(model_path.stat().st_mtime if model_path.exists() else 0.0)
                except FileNotFoundError as exc:
                    st.error(str(exc))
                    return

                report = predict_suitability(resume_text, jd_text, model=model)
                c = report.analysis.candidate

                st.divider()
                st.markdown("#### Evaluation Summary")

                k1, k2, k3 = st.columns(3, gap="medium")
                with k1:
                    st.markdown(
                        f'<div class="sl-kpi-card"><div class="sl-kpi-label">Rule-based Matching Score</div>'
                        f'<div class="sl-kpi-value">{report.matching_score} / 100</div></div>',
                        unsafe_allow_html=True,
                    )
                with k2:
                    st.markdown(
                        f'<div class="sl-kpi-card"><div class="sl-kpi-label">ML Predicted Suitability</div>'
                        f'<div style="margin-top:0.3rem;">{_suitability_badge(report.suitability)}</div></div>',
                        unsafe_allow_html=True,
                    )
                with k3:
                    a = report.analysis
                    ml_note = (
                        f"<br>ML Core: {a.ml_mandatory_coverage:.0%} | Analytical: {a.analytical_mandatory_coverage:.0%}"
                        if any(i.requirement_type == "Mandatory" and i.skill_domain == "ML / AI Core" for i in a.skill_evidence)
                        else ""
                    )
                    st.markdown(
                        f'<div class="sl-kpi-card"><div class="sl-kpi-label">Mandatory Coverage & Readiness</div>'
                        f'<div style="margin-top:0.3rem;">{_coverage_badge(report.information_coverage_level)}</div>'
                        f'<div style="font-size:0.78rem; color:#475569; margin-top:0.35rem; line-height:1.45;">'
                        f'Tech Mandatory: {a.technical_mandatory_coverage:.1%} '
                        f'({a.verified_mandatory_count}/{a.total_mandatory_count}: '
                        f'{a.mand_demo_count} demo, {a.mand_listed_count} listed, {a.mand_adj_count} adj)<br>'
                        f'Demonstrated (All Tech): {a.demonstrated_tech_ratio:.0%}{ml_note}</div></div>',
                        unsafe_allow_html=True,
                    )

                prob_summary = " | ".join(f"{cls}: {prob:.1%}" for cls, prob in report.class_probabilities.items())
                st.caption(f"**ML Class Probabilities ({report.probability_label}):** {prob_summary}")

                if report.analysis.scoring_warnings:
                    for warn in report.analysis.scoring_warnings:
                        st.warning(f"**Mandatory Verification Warning:** {warn}")

                if "Disagreement" in report.disagreement_status:
                    st.warning(f"**Rubric vs. ML Disagreement ({report.disagreement_status}):** {report.disagreement_note}")
                else:
                    st.caption(f"**Rubric vs. ML Disagreement Check ({report.disagreement_status}):** {report.disagreement_note}")

                with st.expander("Rubric Score Breakdown (Exact Points Contribution to 0–100 Score)"):
                    if report.analysis.rubric_breakdown:
                        st.dataframe(pd.DataFrame(report.analysis.rubric_breakdown), width="stretch", hide_index=True)

                if report.information_coverage_level == "Insufficient information":
                    st.error(
                        f"**Reliability Warning:** {' '.join(report.information_coverage_notes)} "
                        "(Information-coverage heuristic, not calibrated statistical confidence.)"
                    )
                elif report.information_coverage_level == "Limited information":
                    st.warning(
                        f"**Reliability Notice:** {' '.join(report.information_coverage_notes)} "
                        "(Information-coverage heuristic, not calibrated statistical confidence.)"
                    )

                st.markdown(f'<div class="sl-card">{report.explanation}</div>', unsafe_allow_html=True)

                st.markdown('<p class="sl-section-title">Skill & Evidence Breakdown</p>', unsafe_allow_html=True)
                if report.analysis.skill_evidence:
                    ev_rows = [
                        {
                            "Requirement": item.requirement_type,
                            "Domain": item.skill_domain,
                            "Skill": item.skill + (" (New)" if item.is_unfamiliar else ""),
                            "Status": item.status,
                            "Section / Project": item.resume_section,
                            "Supporting Evidence": item.evidence,
                            "Reason": item.reason,
                        }
                        for item in report.analysis.skill_evidence
                    ]
                    st.dataframe(pd.DataFrame(ev_rows), width="stretch", hide_index=True)
                    st.caption(
                        "Note: `Unknown / Not Found` means the skill was not mentioned in the resume "
                        "(kept strictly separate from `Confirmed Gap`, where lack of experience is explicitly stated)."
                    )
                else:
                    st.caption("No explicit skill requirements parsed from the Job Description.")

                if c.profile_links:
                    st.caption(
                        "Profile link(s): " + ", ".join(c.profile_links)
                        + " (reference link only — not counted as verified Git proficiency)."
                    )

                if report.analysis.unfamiliar_jd_skills or report.analysis.unfamiliar_resume_skills:
                    st.caption(
                        f"Unfamiliar skills preserved — JD: {', '.join(report.analysis.unfamiliar_jd_skills) or 'None'} | "
                        f"Resume: {', '.join(report.analysis.unfamiliar_resume_skills) or 'None'}"
                    )

                left_col, right_col = st.columns([1.25, 1.0], gap="large")
                with left_col:
                    st.markdown('<p class="sl-section-title">Experience & Qualification</p>', unsafe_allow_html=True)
                    st.write(f"**Experience:** {report.experience_assessment}")
                    st.caption(report.analysis.experience_relevance_note)
                    st.caption(f"Employment/internship dates: {c.experience_evidence}")
                    if report.analysis.dataset_coverage_years > 0:
                        st.caption(
                            f"Dataset coverage ({report.analysis.dataset_coverage_years:.1f} yrs): "
                            f"{c.dataset_coverage_evidence} — excluded from employment years."
                        )
                    st.write(f"**Qualification:** {report.qualification_assessment}")
                    st.caption(f"Degree evidence: {c.degree_evidence}")

                with right_col:
                    st.markdown('<p class="sl-section-title">Practical Project Signals</p>', unsafe_allow_html=True)
                    eval_label = (
                        "Documented Methodology" if c.evaluation_methodology_detail == "documented_methodology"
                        else ("Metric Only (Unvalidated)" if c.model_evaluation_evidence else "No")
                    )
                    deploy_label = (
                        "Yes (App / API / Container / CI-CD)" if c.deployment_evidence
                        else ("BI Publishing Only (Power BI / Dashboard)" if c.bi_deployment_evidence else "No")
                    )
                    signals_df = pd.DataFrame([
                        {"Signal": "Backend / Web / API Project", "Detected": "Yes" if c.backend_project_evidence else "No"},
                        {"Signal": "API / Endpoint Development", "Detected": "Yes" if c.api_development_evidence else "No"},
                        {"Signal": "Database Integration", "Detected": "Yes" if c.database_integration_evidence else "No"},
                        {"Signal": "Version Control (Git)", "Detected": "Yes" if c.version_control_evidence else "No"},
                        {"Signal": "OOP / DSA Project Proof", "Detected": "Yes" if c.oop_dsa_evidence else "No"},
                        {"Signal": "ML Modeling Project", "Detected": "Yes" if c.ml_project_evidence else "No"},
                        {"Signal": "Model Training", "Detected": "Yes" if c.model_training_evidence else "No"},
                        {"Signal": "Model Evaluation", "Detected": eval_label},
                        {"Signal": "Feature Engineering", "Detected": "Yes" if c.feature_engineering_evidence else "No"},
                        {"Signal": "App / API / CI-CD Deployment", "Detected": deploy_label},
                        {"Signal": "BI / Dashboard Publishing", "Detected": "Yes" if c.bi_deployment_evidence else "No"},
                        {"Signal": "Data Analysis", "Detected": "Yes" if c.data_analysis_evidence else "No"},
                        {"Signal": "Relevant / ML / Supported Projects", "Detected": f"{report.analysis.role_relevant_project_count} relevant ({report.analysis.ml_specific_project_count} ML, {report.analysis.total_supported_project_count} total)"},
                    ])
                    st.dataframe(signals_df, width="stretch", hide_index=True)

                with st.expander("Technical Details: Engineered Features & Class Probabilities"):
                    p_col, f_col = st.columns(2)
                    with p_col:
                        st.markdown(f"**{report.probability_label}**")
                        prob_df = pd.DataFrame([
                            {"Class": k, "Probability": f"{v:.4f}"}
                            for k, v in report.class_probabilities.items()
                        ])
                        st.dataframe(prob_df, width="stretch", hide_index=True)
                        st.caption("Reflects model likelihood under the training rubric, NOT a real-world hiring probability.")
                    with f_col:
                        st.markdown(f"**{len(report.features)}-Feature Vector**")
                        st.json(report.features)

    with tab_insights:
        st.markdown('<p class="sl-section-title">Model Summary & Validation</p>', unsafe_allow_html=True)
        meta_path = ROOT_DIR / "models" / "model_metadata.json"

        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sel = meta.get("selected_model_test_metrics", {})
            ds_val = meta.get("dataset_validation", {})

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Selected Model", meta["best_model_name"])
            m2.metric("Dataset Size", f"{ds_val.get('total_samples', meta['train_size'] + meta['test_size'])}")
            m3.metric("Features", str(meta.get("num_features", len(meta["feature_columns"]))))
            m4.metric("CV Macro F1", f"{sel.get('cv_macro_f1_mean', 0):.3f} ± {sel.get('cv_macro_f1_std', 0):.3f}")
            m5.metric("Test Macro F1 / Bal Acc", f"{sel.get('test_macro_f1', 0):.3f} / {sel.get('test_balanced_accuracy', 0):.3f}")

            st.caption(
                f"**Training Date:** {meta.get('training_date', 'N/A')} | "
                f"**Split:** {meta['train_size']} train / {meta['test_size']} untouched test | "
                f"**Profile Families / Job Roles:** {ds_val.get('unique_groups', 'N/A')} families / {ds_val.get('unique_roles', 'N/A')} roles | "
                f"**Probability Type:** {meta.get('probability_label', 'Model-predicted class probability (uncalibrated)')}"
            )
            st.caption(f"**Selection Criterion:** {meta['selection_criterion']}")

            c_comp, c_per = st.columns([1.35, 1.0], gap="large")
            with c_comp:
                st.markdown("**Model Comparison (Profile-Grouped CV & Test Set)**")
                st.dataframe(pd.DataFrame(meta["all_model_metrics"]), width="stretch", hide_index=True)
            with c_per:
                st.markdown("**Per-Class Test Metrics**")
                if sel.get("per_class"):
                    st.dataframe(pd.DataFrame(sel["per_class"]).T, width="stretch")

            c_dist, c_cal = st.columns([0.9, 1.4], gap="large")
            with c_dist:
                st.markdown("**Dataset Class Distribution**")
                dist_dict = ds_val.get("class_distribution", meta.get("train_class_distribution", {}))
                dist_df = pd.DataFrame([{"Class": k, "Samples": v} for k, v in dist_dict.items()])
                st.dataframe(dist_df, width="stretch", hide_index=True)
            with c_cal:
                st.markdown("**Probability Calibration Results (Training Folds CV)**")
                if meta.get("calibration_comparison_cv"):
                    st.dataframe(pd.DataFrame(meta["calibration_comparison_cv"]), width="stretch", hide_index=True)
                st.caption(
                    f"Untouched Test Log Loss: `{sel.get('test_log_loss', 'N/A')}` | "
                    f"Mean Brier Score: `{sel.get('test_brier_score', 'N/A')}`"
                )

            if meta.get("unseen_role_4fold_cv_macro_f1"):
                ur = meta["unseen_role_4fold_cv_macro_f1"]
                st.caption(
                    f"**Unseen-Role 4-Fold CV Macro F1 ({meta['best_model_name']}):** "
                    f"`{ur['mean']:.4f} ± {ur['std']:.4f}`"
                )

            if meta.get("dataset_limitations"):
                st.info("**Known Model Limitations:** " + " ".join(meta["dataset_limitations"]))

        with st.expander("Charts: Model Comparison, Confusion Matrix, Calibration Curve & Feature Importance"):
            fig_dir = ROOT_DIR / "reports" / "figures"
            c1, c2 = st.columns(2)
            if (fig_dir / "model_comparison.png").exists():
                c1.image(str(fig_dir / "model_comparison.png"), caption="Model Comparison")
            if (fig_dir / "confusion_matrix.png").exists():
                c2.image(str(fig_dir / "confusion_matrix.png"), caption="Confusion Matrix (Untouched Test Set)")
            c3, c4 = st.columns(2)
            if (fig_dir / "calibration_curve.png").exists():
                c3.image(str(fig_dir / "calibration_curve.png"), caption="Reliability Diagram (Probability Calibration)")
            if (fig_dir / "feature_importance.png").exists():
                c4.image(
                    str(fig_dir / "feature_importance.png"),
                    caption="Feature Importance (predictive association only — not proof of causation)",
                )

        with st.expander("EDA Findings & Model Validation Report"):
            val_md = ROOT_DIR / "reports" / "model_validation.md"
            if val_md.exists():
                st.markdown(val_md.read_text(encoding="utf-8"))
            eda_md = ROOT_DIR / "reports" / "eda_findings.md"
            if eda_md.exists():
                st.divider()
                st.markdown(eda_md.read_text(encoding="utf-8"))

        with st.expander("Error Analysis Report"):
            err_md = ROOT_DIR / "reports" / "error_analysis.md"
            if err_md.exists():
                st.markdown(err_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
