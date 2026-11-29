"""
Feature Engineering Module (Data Processing Layer - Part C):
Converts structured AnalysisResult into a fixed, interpretable 30-feature numerical vector
for scikit-learn classifiers (Logistic Regression, Random Forest, Gradient Boosting, HistGradientBoosting).

IMPORTANT: Neither `matching_score` nor `suitability` is ever used as an input feature.
"""

import re
from typing import Dict, List

from src.evidence_engine import AnalysisResult, analyze_candidate_job
from src.jd_parser import parse_job_description
from src.resume_parser import parse_resume

FEATURE_DEFINITIONS: Dict[str, str] = {
    "core_ml_skill_coverage": "Weighted coverage of core technical mandatory requirements (1.0 demonstrated, 0.85 listed).",
    "technical_evidence_coverage": "Percentage of mandatory technical requirements with at least listed evidence.",
    "demonstrated_ml_skill_ratio": "Percentage of required technical skills backed by practical project/work evidence.",
    "listed_ml_skill_ratio": "Percentage of required technical skills listed without practical evidence.",
    "preferred_skill_coverage": "Weighted coverage of preferred job requirements.",
    "confirmed_gap_ratio": "Fraction of required skills explicitly negated by the candidate.",
    "unknown_skill_ratio": "Fraction of required skills not found in the resume.",
    "python_demonstrated": "1 if Python usage is demonstrated in projects or work experience, else 0.",
    "ml_project_evidence": "1 if a practical ML/AI/RAG modeling project is identified with supporting description, else 0.",
    "model_training_evidence": "1 if model training/development/optimization is explicitly supported, else 0.",
    "model_evaluation_evidence": "1 if model evaluation/testing metrics or validation methodology are supported, else 0.",
    "feature_engineering_evidence": "1 if practical feature engineering is supported, else 0.",
    "deployment_evidence": "1 if API/cloud/container deployment evidence is supported, else 0.",
    "data_analysis_evidence": "1 if practical data analysis/EDA/SQL/BI work is demonstrated, else 0.",
    "backend_project_evidence": "1 if practical backend/pipeline/service engineering is demonstrated, else 0.",
    "api_development_evidence": "1 if RESTful API / FastAPI / Flask / endpoint development is demonstrated, else 0.",
    "database_integration_evidence": "1 if SQL/NoSQL/vector database integration is demonstrated, else 0.",
    "version_control_evidence": "1 if Git/version control usage is demonstrated (never inferred from URLs), else 0.",
    "oop_dsa_evidence": "1 if OOP, Data Structures, or Algorithms usage is demonstrated, else 0.",
    "role_relevant_project_count": "Count of supported projects relevant to the target job description.",
    "jd_requires_deployment": "1 if JD mandatory skills require Docker/Kubernetes/Cloud/CI-CD/REST APIs, else 0.",
    "jd_requires_ml": "1 if JD mandatory skills require ML/Scikit-learn/DL/NLP/LLMs, else 0.",
    "jd_is_entry_or_intern": "1 if JD targets intern/fresher/junior/entry-level or prefers <= 1 yr experience, else 0.",
    "experience_match_ratio": "Direct role-relevant employment/internship years divided by required years (capped at 1.0).",
    "transferable_experience_ratio": "Transferable/adjacent employment/internship years divided by required years (capped at 1.0).",
    "unrelated_experience_ratio": "Fraction of total experience from unrelated domains (0.0 to 1.0).",
    "experience_evidence_quality": "Reliability of extracted work duration (1.0 date-range, 0.7 numeric, 0.35 unquantified, 0.0 none).",
    "qualification_match": "Educational degree & discipline match (1.0 full, 0.75-0.85 partial/pursuing, 0.5 lower, 0.0 missing).",
    "text_similarity": "TF-IDF cosine similarity (1,2-gram) between resume and job description.",
    "resume_word_count": "Word count of cleaned resume text (captures sparse/incomplete inputs).",
}

FEATURE_COLUMNS: List[str] = list(FEATURE_DEFINITIONS.keys())

DEPLOYMENT_MANDATORY_SKILLS = {"docker", "kubernetes", "aws", "gcp", "azure", "ci/cd", "rest apis"}
ML_MANDATORY_SKILLS = {
    "machine learning", "scikit-learn", "deep learning",
    "natural language processing", "large language models", "rag",
}


def extract_features_from_analysis(analysis: AnalysisResult) -> Dict[str, float]:
    """Convert an AnalysisResult object into a dictionary of 30 numerical features."""
    c = analysis.candidate
    jd = analysis.jd
    mand_tech = set(jd.technical_mandatory_skills)

    jd_req_deploy = 1.0 if (mand_tech & DEPLOYMENT_MANDATORY_SKILLS) else 0.0
    jd_req_ml = 1.0 if (mand_tech & ML_MANDATORY_SKILLS) else 0.0
    jd_is_entry = 1.0 if jd.is_entry_or_intern else 0.0

    unrel_ratio = 0.0
    if analysis.total_experience_years > 0:
        unrel_ratio = round(
            min(1.0, analysis.unrelated_experience_years / analysis.total_experience_years), 4
        )

    return {
        "core_ml_skill_coverage": float(analysis.technical_mandatory_coverage),
        "technical_evidence_coverage": float(analysis.technical_evidence_coverage),
        "demonstrated_ml_skill_ratio": float(analysis.demonstrated_tech_ratio),
        "listed_ml_skill_ratio": float(analysis.listed_tech_ratio),
        "preferred_skill_coverage": float(analysis.preferred_coverage),
        "confirmed_gap_ratio": float(analysis.confirmed_gap_ratio),
        "unknown_skill_ratio": float(analysis.unknown_skill_ratio),
        "python_demonstrated": 1.0 if "python" in c.demonstrated_skills else 0.0,
        "ml_project_evidence": 1.0 if c.ml_project_evidence else 0.0,
        "model_training_evidence": 1.0 if c.model_training_evidence else 0.0,
        "model_evaluation_evidence": 1.0 if c.model_evaluation_evidence else 0.0,
        "feature_engineering_evidence": 1.0 if c.feature_engineering_evidence else 0.0,
        "deployment_evidence": 1.0 if c.deployment_evidence else 0.0,
        "data_analysis_evidence": 1.0 if c.data_analysis_evidence else 0.0,
        "backend_project_evidence": 1.0 if c.backend_project_evidence else 0.0,
        "api_development_evidence": 1.0 if c.api_development_evidence else 0.0,
        "database_integration_evidence": 1.0 if c.database_integration_evidence else 0.0,
        "version_control_evidence": 1.0 if c.version_control_evidence else 0.0,
        "oop_dsa_evidence": 1.0 if c.oop_dsa_evidence else 0.0,
        "role_relevant_project_count": float(analysis.role_relevant_project_count),
        "jd_requires_deployment": jd_req_deploy,
        "jd_requires_ml": jd_req_ml,
        "jd_is_entry_or_intern": jd_is_entry,
        "experience_match_ratio": float(analysis.experience_match_ratio),
        "transferable_experience_ratio": float(analysis.transferable_experience_ratio),
        "unrelated_experience_ratio": float(unrel_ratio),
        "experience_evidence_quality": float(c.experience_evidence_quality),
        "qualification_match": float(analysis.qualification_match),
        "text_similarity": float(analysis.text_similarity),
        "resume_word_count": float(c.word_count),
    }


def extract_features_from_texts(resume_text: str, jd_text: str) -> tuple[Dict[str, float], AnalysisResult]:
    """Parse raw texts, analyze evidence, and return features + full AnalysisResult."""
    jd = parse_job_description(jd_text)
    candidate = parse_resume(resume_text)
    analysis = analyze_candidate_job(jd, candidate)
    features = extract_features_from_analysis(analysis)
    return features, analysis
