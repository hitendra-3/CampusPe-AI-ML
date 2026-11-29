"""
End-to-End Prediction & Explanation Layer:
Combines the trained ML model (models/best_model.joblib) with the Evidence Engine
to output suitability, documented matching score, Rubric vs. ML disagreement analysis,
evidence breakdown, reliability indicator, and a natural-language explanation.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from src.config import DEGREE_LEVELS
from src.evidence_engine import AnalysisResult
from src.feature_engineering import FEATURE_COLUMNS, extract_features_from_texts

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"
DEFAULT_META_PATH = Path(__file__).resolve().parent.parent / "models" / "model_metadata.json"
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "dataset.csv"
LEVEL_TO_DEGREE_NAME = {v: k.title() for k, v in DEGREE_LEVELS.items()}


@dataclass
class PredictionReport:
    suitability: str
    class_probabilities: Dict[str, float]
    probability_label: str
    matching_score: float
    disagreement_status: str
    disagreement_note: str
    information_coverage_level: str
    information_coverage_notes: List[str]
    experience_assessment: str
    qualification_assessment: str
    explanation: str
    analysis: AnalysisResult
    features: Dict[str, float]


def _fit_runtime_fallback_model(data_path: Path = DEFAULT_DATA_PATH) -> Any:
    """
    Re-fit the selected Random Forest pipeline at runtime if a pre-saved joblib
    cannot be unpickled or transformed due to cross-version scikit-learn drift
    (e.g., SimpleImputer._fill_dtype mismatch between sklearn 1.7 and 1.8).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline

    if not data_path.exists():
        raise FileNotFoundError(
            f"Trained model incompatible with local scikit-learn and fallback dataset not found at {data_path}."
        )

    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS]
    y = df["suitability"]
    groups = df["template_group"]

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, _ = next(splitter.split(X, y, groups))

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=250, max_depth=8, min_samples_leaf=2, random_state=42
        )),
    ])
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
    return pipeline


def load_trained_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """
    Load the saved scikit-learn model pipeline from disk and verify compatibility
    with the active runtime scikit-learn version (refitting safely if incompatible).
    """
    probe_df = pd.DataFrame([{col: 0.0 for col in FEATURE_COLUMNS}])[FEATURE_COLUMNS]

    if model_path.exists():
        try:
            model = joblib.load(model_path)
            _ = model.predict(probe_df)
            _ = model.predict_proba(probe_df)
            return model
        except Exception:
            if DEFAULT_DATA_PATH.exists():
                fallback = _fit_runtime_fallback_model(DEFAULT_DATA_PATH)
                try:
                    joblib.dump(fallback, model_path)
                except OSError:
                    pass
                return fallback
            raise

    if DEFAULT_DATA_PATH.exists():
        return _fit_runtime_fallback_model(DEFAULT_DATA_PATH)

    raise FileNotFoundError(
        f"Trained model not found at {model_path}. Run 'python scripts/train_models.py' first."
    )


def _format_degree(level: int) -> str:
    if level == 0:
        return "Not specified"
    return LEVEL_TO_DEGREE_NAME.get(level, f"Level {level}")


def assess_rubric_ml_disagreement(matching_score: float, suitability: str) -> tuple[str, str]:
    """
    Compare the transparent weighted Rubric Matching Score (0-100) against the
    ML classifier's predicted suitability class without forcing them to agree.
    """
    if matching_score >= 65.0 and suitability == "Suitable":
        return "Agreement", "Both the weighted rubric score and the ML classifier identify a strong match."
    if matching_score < 50.0 and suitability == "Unsuitable":
        return "Agreement", "Both the weighted rubric score and the ML classifier identify a weak match."
    if matching_score >= 65.0 and suitability == "Unsuitable":
        return (
            "Disagreement (High Score vs. Unsuitable)",
            "Rubric score is elevated by transferable/preferred strengths, whereas the ML classifier flags weak core technical evidence.",
        )
    if matching_score < 50.0 and suitability == "Suitable":
        return (
            "Disagreement (Low Score vs. Suitable)",
            "Rubric score is conservative (e.g., due to missing degree/duration), while the ML classifier recognizes strong combined project and skill evidence.",
        )
    if matching_score >= 70.0 and suitability == "Partially Suitable":
        return (
            "Mild Divergence (High Score vs. Partially Suitable)",
            "Rubric score is high, while the ML classifier remains cautious because some practical proof or experience criteria are incomplete.",
        )
    if matching_score < 40.0 and suitability == "Partially Suitable":
        return (
            "Mild Divergence (Low Score vs. Partially Suitable)",
            "Rubric score is low due to missing requirements, while the ML classifier recognizes partial transferable or project evidence.",
        )
    return (
        "Aligned (Partial Match)",
        "Matching score and ML classification both reflect a partial or borderline candidate profile.",
    )


def build_explanation(
    suitability: str,
    analysis: AnalysisResult,
    exp_assessment: str,
    qual_assessment: str,
    disagreement_note: str,
) -> str:
    """Generate an honest, evidence-grounded explanation including limitations."""
    tech_demo = [
        i.skill for i in analysis.skill_evidence
        if i.skill_category == "Technical" and i.status == "Demonstrated (Project/Exp)"
    ]
    tech_listed = [
        i.skill for i in analysis.skill_evidence
        if i.skill_category == "Technical" and i.status == "Listed in Skills"
    ]
    adj_skills = [
        i.skill for i in analysis.skill_evidence
        if i.status == "Transferable / Domain-Adjacent"
    ]
    gaps = [i.skill for i in analysis.skill_evidence if i.status == "Confirmed Gap"]
    mand_unknown = [
        i.skill for i in analysis.skill_evidence
        if i.requirement_type == "Mandatory" and i.skill_category == "Technical" and i.status == "Unknown / Not Found"
    ]
    pref_unknown = [
        i.skill for i in analysis.skill_evidence
        if i.requirement_type == "Preferred" and i.skill_category == "Technical" and i.status == "Unknown / Not Found"
    ]

    parts: List[str] = [
        f"Predicted suitability: {suitability} (Rubric Matching Score: {analysis.matching_score}/100 | "
        f"Verified Mandatory Skills: {analysis.verified_mandatory_count}/{analysis.total_mandatory_count} "
        f"[{analysis.technical_mandatory_coverage:.0%}])."
    ]
    if any(i.requirement_type == "Mandatory" and i.skill_domain == "ML / AI Core" for i in analysis.skill_evidence):
        parts.append(
            f"Domain split — ML/AI Core Mandatory: {analysis.ml_mandatory_coverage:.0%}; "
            f"Analytical/BI Mandatory: {analysis.analytical_mandatory_coverage:.0%}."
        )

    if tech_demo:
        parts.append(f"Demonstrated technical skills (backed by projects/work): {', '.join(tech_demo)}.")
    if tech_listed:
        parts.append(
            f"Listed skills without practical project/work proof: {', '.join(tech_listed)}."
        )
    if adj_skills:
        parts.append(f"Partial/domain-adjacent evidence: {', '.join(adj_skills)}.")
    if gaps:
        parts.append(f"Confirmed gaps: {', '.join(gaps)}.")
    if mand_unknown:
        parts.append(f"Mandatory technical requirements not verified in resume: {', '.join(mand_unknown)}.")
    if pref_unknown:
        parts.append(f"Preferred technical skills not found: {', '.join(pref_unknown)}.")

    c = analysis.candidate
    ev_highlights = []
    if c.ml_project_evidence:
        ev_highlights.append("practical ML project")
    if c.model_training_evidence:
        ev_highlights.append("model training")
    if c.feature_engineering_evidence:
        ev_highlights.append("feature engineering")
    if c.model_evaluation_evidence:
        if c.evaluation_methodology_detail == "documented_methodology":
            ev_highlights.append("documented model evaluation methodology")
        else:
            ev_highlights.append("reported accuracy/metric (methodology not fully documented)")
    if c.data_analysis_evidence:
        ev_highlights.append("data analysis")
    if ev_highlights:
        parts.append(
            f"Project evidence detected ({analysis.role_relevant_project_count} role-relevant, "
            f"{analysis.ml_specific_project_count} ML-specific, "
            f"{analysis.total_supported_project_count} total supported): "
            + ", ".join(ev_highlights) + "."
        )

    if c.profile_links and "git" in (mand_unknown + pref_unknown):
        parts.append(
            f"Profile link detected ({c.profile_links[0]}), "
            "but Git proficiency is unverified without explicit Git workflow or skill mention."
        )

    parts.append(f"Experience: {analysis.experience_relevance_note}")
    parts.append(f"Qualification: {qual_assessment}.")
    parts.append(f"Model/Rubric comparison: {disagreement_note}")

    for warn in analysis.scoring_warnings:
        parts.append(f"Mandatory Warning: {warn}")

    if analysis.information_coverage_level != "Sufficient information":
        parts.append(
            f"Reliability warning ({analysis.information_coverage_level}): "
            "Input lacks full detail; treat prediction cautiously."
        )

    return " ".join(parts)


def predict_suitability(
    resume_text: str,
    jd_text: str,
    model: Optional[Any] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> PredictionReport:
    """
    Run the full Prediction Workflow:
    1. Validate non-empty inputs
    2. Parse resume & JD, extract evidence and 30 engineered features
    3. Predict suitability class + relative class probabilities using saved ML pipeline
    4. Compute disagreement analysis and evidence-grounded explanation
    """
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description text cannot be empty.")

    if model is None:
        model = load_trained_model(model_path)

    features, analysis = extract_features_from_texts(resume_text, jd_text)
    # Build DataFrame in exact FEATURE_COLUMNS order, safely defaulting missing keys to 0.0
    ordered_row = {col: float(features.get(col, 0.0)) for col in FEATURE_COLUMNS}
    feature_df = pd.DataFrame([ordered_row])[FEATURE_COLUMNS]

    predicted_label = str(model.predict(feature_df)[0])
    probs_raw = model.predict_proba(feature_df)[0]
    classes = [str(c) for c in model.classes_]
    class_probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs_raw)}

    req_exp = analysis.jd.required_experience_years
    total_exp = analysis.total_experience_years
    rel_exp = analysis.relevant_experience_years
    trans_exp = analysis.transferable_experience_years
    exp_target_label = "required" if analysis.jd.experience_is_mandatory else "preferred"

    if req_exp <= 0:
        exp_assessment = (
            f"Total professional/internship: {total_exp:.1f} yrs | Direct role-relevant: {rel_exp:.1f} yrs | "
            f"Transferable/adjacent: {trans_exp:.1f} yrs (no minimum experience specified)"
        )
    elif rel_exp >= req_exp:
        exp_assessment = (
            f"Meets role requirement (Direct role-relevant: {rel_exp:.1f} yrs, Transferable: {trans_exp:.1f} yrs, "
            f"Total work/internship: {total_exp:.1f} yrs vs {req_exp:.1f} yrs {exp_target_label})"
        )
    elif trans_exp >= req_exp or (rel_exp + trans_exp) >= req_exp:
        exp_assessment = (
            f"Adjacent/transferable experience only (Direct role-relevant: {rel_exp:.1f} yrs, "
            f"Transferable: {trans_exp:.1f} yrs, Total work/internship: {total_exp:.1f} yrs "
            f"vs {req_exp:.1f} yrs {exp_target_label})"
        )
    elif total_exp >= req_exp and rel_exp < req_exp:
        exp_assessment = (
            f"Total work/internship: {total_exp:.1f} yrs; Direct role-relevant: {rel_exp:.1f} yrs, "
            f"Transferable: {trans_exp:.1f} yrs (vs {req_exp:.1f} yrs {exp_target_label}; domain transfer not established)"
        )
    else:
        exp_assessment = (
            f"Below target (Direct role-relevant: {rel_exp:.1f} yrs, Transferable: {trans_exp:.1f} yrs, "
            f"Total work/internship: {total_exp:.1f} yrs vs {req_exp:.1f} yrs {exp_target_label})"
        )

    qual_assessment = analysis.qualification_note or (
        f"Candidate degree: {_format_degree(analysis.candidate.degree_level)}"
    )

    disagreement_status, disagreement_note = assess_rubric_ml_disagreement(
        analysis.matching_score, predicted_label
    )
    explanation = build_explanation(
        predicted_label, analysis, exp_assessment, qual_assessment, disagreement_note
    )

    prob_label = "Model-predicted class probability (uncalibrated)"
    if DEFAULT_META_PATH.exists():
        try:
            meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
            if meta.get("probability_label"):
                prob_label = str(meta["probability_label"])
        except (OSError, json.JSONDecodeError):
            pass

    return PredictionReport(
        suitability=predicted_label,
        class_probabilities=class_probs,
        probability_label=prob_label,
        matching_score=analysis.matching_score,
        disagreement_status=disagreement_status,
        disagreement_note=disagreement_note,
        information_coverage_level=analysis.information_coverage_level,
        information_coverage_notes=analysis.information_coverage_notes,
        experience_assessment=exp_assessment,
        qualification_assessment=qual_assessment,
        explanation=explanation,
        analysis=analysis,
        features=ordered_row,
    )
