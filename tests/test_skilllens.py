"""
Automated Unit, Regression & Pipeline Integration Tests for SkillLens.
Covers core differentiators, Test Case A (Data Analytics Candidate),
and Test Case B (ML Project Candidate / Morgan).
"""

from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.evidence_engine import analyze_candidate_job
from src.feature_engineering import FEATURE_COLUMNS, extract_features_from_texts
from src.jd_parser import parse_job_description
from src.predictor import assess_rubric_ml_disagreement, predict_suitability
from src.resume_parser import parse_resume
from src.text_processor import (
    extract_dataset_coverage_years,
    extract_text_from_pdf,
    find_known_skills_in_text,
    normalize_skill,
)


def test_skill_alias_normalization_and_boundary_safety():
    assert normalize_skill("ML") == "machine learning"
    assert normalize_skill("NLP") == "natural language processing"
    assert normalize_skill("Python Programming") == "python"
    assert normalize_skill("Structured Query Language") == "sql"

    found = find_known_skills_in_text("Built UI with HTML and XML templates")
    assert "machine learning" not in found
    assert "html" in found


def test_jd_parser_separates_mandatory_preferred_soft_and_responsibilities():
    jd_text = (
        "Position: Machine Learning Intern\n"
        "Mandatory:\n- Python\n- Machine Learning\n- Scikit-learn\n- Communication\n- Bachelor's degree required\n\n"
        "Preferred:\n- SQL\n- NLP\n\n"
        "Responsibilities:\n"
        "- Build recommendation systems\n"
        "- Deploy ML models\n"
        "- Analyse user behaviour\n\n"
        "Experience:\n- 6 months preferred"
    )
    jd = parse_job_description(jd_text)
    assert "python" in jd.mandatory_skills
    assert "machine learning" in jd.mandatory_skills
    assert "communication" in jd.soft_skills
    assert "communication" not in jd.technical_mandatory_skills
    assert "sql" in jd.preferred_skills
    assert len(jd.responsibilities) == 3
    # Responsibilities must NOT turn into unfamiliar mandatory skills
    assert jd.unfamiliar_skills == []


def test_project_title_without_supporting_description_stays_listed():
    jd = parse_job_description("Mandatory:\n- Python\n- Scikit-learn")
    # Bare Skills list
    res_listed = parse_resume("Skills: Python, Scikit-learn")
    a1 = analyze_candidate_job(jd, res_listed)
    s1 = {i.skill: i.status for i in a1.skill_evidence}
    assert s1["python"] == "Listed in Skills"
    assert s1["scikit-learn"] == "Listed in Skills"

    # Bare project title with NO supporting action description
    res_bare_title = parse_resume("Projects:\nCustomer Churn Model | Python, Scikit-learn")
    a2 = analyze_candidate_job(jd, res_bare_title)
    s2 = {i.skill: i.status for i in a2.skill_evidence}
    assert s2["scikit-learn"] == "Listed in Skills"


def test_missing_vs_confirmed_gap_vs_demonstrated_evidence():
    jd = parse_job_description("Mandatory:\n- Python\n- SQL\n- Tableau\nPreferred:\n- Power BI")
    resume = parse_resume(
        "Skills: SQL, Power BI\n"
        "Projects:\nCustomer Churn Prediction\n- Developed a churn model using Python.\n"
        "Note: I have never worked with Tableau."
    )
    analysis = analyze_candidate_job(jd, resume)
    status_map = {item.skill: item.status for item in analysis.skill_evidence}

    assert status_map["python"] == "Demonstrated (Project/Exp)"
    assert status_map["sql"] == "Listed in Skills"
    assert status_map["tableau"] == "Confirmed Gap"

    resume_unknown = parse_resume(
        "Skills: SQL\nProjects:\nCustomer Churn Prediction\n- Built customer churn model using Python."
    )
    analysis_unknown = analyze_candidate_job(jd, resume_unknown)
    status_unknown = {item.skill: item.status for item in analysis_unknown.skill_evidence}
    assert status_unknown["tableau"] == "Unknown / Not Found"


def test_unfamiliar_skills_preserved_verbatim():
    jd = parse_job_description("Mandatory:\n- SQL\n- Snowflake\n- dbt\nPreferred:\n- Python")
    resume = parse_resume(
        "Skills: SQL, Snowflake, dbt, Python\n"
        "Projects:\nData Warehouse Build\n- Built Snowflake warehouse tables using dbt and SQL."
    )
    assert "Snowflake" in jd.unfamiliar_skills
    assert "dbt" in jd.unfamiliar_skills
    assert "Snowflake" in resume.unfamiliar_skills
    analysis = analyze_candidate_job(jd, resume)
    assert analysis.mandatory_coverage == 1.0


def test_dataset_coverage_never_counted_as_employment_experience():
    text = (
        "Projects:\nSupport Ticket Analysis\n"
        "- Analysed three years of customer support ticket data and five years of sales records."
    )
    cov_yrs, snippet = extract_dataset_coverage_years(text)
    assert cov_yrs == 5.0
    assert "sales records" in snippet
    prof = parse_resume(text)
    assert prof.experience_years == 0.0
    assert prof.dataset_coverage_years == 5.0


def test_reliability_and_input_validation():
    jd = parse_job_description(
        "Mandatory:\n- SQL\n- Python\n- Bachelor's degree required\nPreferred:\n- Tableau\n- Power BI"
    )
    sparse_resume = parse_resume("Name: Rahul\nSkills: Python")
    analysis = analyze_candidate_job(jd, sparse_resume)
    assert analysis.information_coverage_level == "Insufficient information"
    assert extract_text_from_pdf(b"") == ""

    with pytest.raises(ValueError):
        predict_suitability("   ", "Mandatory: Python")


def test_disagreement_indicator_and_feature_schema():
    status, note = assess_rubric_ml_disagreement(72.0, "Unsuitable")
    assert "Disagreement" in status
    assert "core" in note.lower()

    features, _ = extract_features_from_texts("Skills: Python", "Mandatory: Python")
    assert list(features.keys()) == FEATURE_COLUMNS


def test_case_a_data_analytics_candidate():
    """
    TEST CASE A: Data Analytics Candidate (Mechanical Engineering -> ML Intern JD).
    No hardcoded suitability class or matching score.
    """
    jd_text = (
        "Position: Machine Learning Intern\n"
        "Mandatory:\n- Python\n- Machine Learning\n- Scikit-learn\n- Pandas\n- NumPy\n"
        "- Feature Engineering\n- Communication\n- Bachelor's degree required\n"
        "Preferred:\n- Statistics\n- REST APIs\n- Git\n- Testing\n- Natural Language Processing\n- SQL\n"
        "Experience:\n- 6 months preferred"
    )
    resume_text = (
        "Portfolio Website: https://example.github.io | https://github.com/example-candidate\n\n"
        "PROJECT EXPERIENCE\n"
        "Business Insights 360 - Data Analyst Challenge\n"
        "- Analyzed sales data with MySQL, Stored Procedures, and Power BI.\n"
        "- Published report on Power BI service for user acceptance testing (UAT) and Data validation.\n"
        "- Effectively communicated insights with stakeholders.\n"
        "SQL - Data Exploration & Data Cleaning\n"
        "- Performed SQL data loading, cleaning, and exploration.\n\n"
        "PROFESSIONAL EXPERIENCE\n"
        "Senior Design Engineer - Mechanical\n"
        "Manufacturing Co. (Nov 2017 - Nov 2022)\n"
        "- Structural design and analysis; performed data querying using SQL.\n\n"
        "SKILLS\n"
        "Analytical Tools: Proficient in Power BI and MySQL, with Strong Excel Skills, "
        "Experience with programming in Jupyter notebook.\n"
        "Programming Languages: Expertise in SQL, Python and Libraries (NumPy, Pandas, "
        "Data Visualization through Matplotlib and Seaborne).\n"
        "Technical Skills: Experienced in Data Wrangling, Cleaning and Modeling.\n"
        "Core Competencies: Able to work collaboratively and communicate insights effectively.\n\n"
        "CERTIFICATIONS\n"
        "- Advanced SQL: MySQL Data Analysis\n\n"
        "EDUCATION\n"
        "BACHELOR OF ENGINEERING - MECHANICAL (2013-2017)"
    )

    jd = parse_job_description(jd_text)
    candidate = parse_resume(resume_text)
    analysis = analyze_candidate_job(jd, candidate)
    item_map = {item.skill: item for item in analysis.skill_evidence}

    assert item_map["sql"].status == "Demonstrated (Project/Exp)"
    assert item_map["python"].status == "Listed in Skills"
    assert item_map["pandas"].status == "Listed in Skills"
    assert item_map["machine learning"].status == "Unknown / Not Found"
    assert item_map["scikit-learn"].status == "Unknown / Not Found"
    assert item_map["natural language processing"].status == "Unknown / Not Found"
    assert item_map["git"].status == "Unknown / Not Found"
    assert item_map["testing"].status == "Transferable / Domain-Adjacent"
    assert 4.9 <= analysis.total_experience_years <= 5.1
    assert analysis.relevant_experience_years == 0.0
    assert "Direct Machine Learning Intern employment experience: Not established" in analysis.experience_relevance_note
    assert "demonstrates sql" in analysis.experience_relevance_note.lower()
    assert "Relevant projects:" in analysis.experience_relevance_note
    assert analysis.qualification_match == 1.0
    unfam_lower = {u.lower() for u in analysis.unfamiliar_resume_skills}
    assert "certifications" not in unfam_lower
    assert "cleaning and modeling" not in unfam_lower

    model_path = ROOT_DIR / "models" / "best_model.joblib"
    if model_path.exists():
        report = predict_suitability(resume_text, jd_text)
        assert report.suitability in {"Suitable", "Partially Suitable", "Unsuitable"}
        assert set(report.class_probabilities.keys()) == {"Suitable", "Partially Suitable", "Unsuitable"}


def test_case_b_ml_project_candidate_morgan():
    """
    TEST CASE B: ML Project Candidate (Morgan).
    No hardcoded suitability class or matching score.
    """
    jd_text = (
        "Position: Machine Learning Intern\n"
        "Mandatory:\n- Python\n- Machine Learning\n- Scikit-learn\n- Pandas\n- Feature Engineering\n"
        "Preferred:\n- NumPy\n- Statistics\n- Testing\n- REST APIs\n- Model Evaluation\n- SQL\n"
        "Experience:\n- 6 months preferred"
    )
    resume_text = (
        "Summary: Data enthusiast skilled in statistics and analytics.\n\n"
        "Skills: Python, Pandas, Matplotlib, SQL, Statistics\n\n"
        "Projects:\n"
        "NBA Player Performance Analysis | Python, Pandas, Matplotlib\n"
        "- Cleaned and analysed player stats and shooting trends across multiple games.\n"
        "Customer Churn Prediction Model | Python, SQL, Scikit-learn\n"
        "- Developed a logistic regression model using 3 years of customer support data and achieved 82% classification accuracy.\n"
        "- Engineered 20+ features from customer usage and support logs.\n\n"
        "Experience:\n"
        "- Completed two data analyst internships supporting reporting and analytics."
    )

    jd = parse_job_description(jd_text)
    candidate = parse_resume(resume_text)
    analysis = analyze_candidate_job(jd, candidate)
    item_map = {item.skill: item for item in analysis.skill_evidence}

    # Expected evidence classifications
    assert item_map["python"].status == "Demonstrated (Project/Exp)"
    assert item_map["pandas"].status == "Demonstrated (Project/Exp)"
    assert item_map["scikit-learn"].status == "Demonstrated (Project/Exp)"
    assert item_map["machine learning"].status == "Demonstrated (Project/Exp)"
    assert item_map["feature engineering"].status == "Demonstrated (Project/Exp)"
    assert item_map["numpy"].status == "Unknown / Not Found"
    assert item_map["rest apis"].status == "Unknown / Not Found"

    # Model development & evaluation distinction
    assert candidate.ml_project_evidence is True
    assert candidate.model_training_evidence is True
    assert candidate.feature_engineering_evidence is True
    assert candidate.model_evaluation_evidence is True
    assert candidate.evaluation_methodology_detail == "metric_only"
    assert item_map["model evaluation"].status == "Transferable / Domain-Adjacent"
    assert "validation methodology" in item_map["model evaluation"].reason

    # Dataset coverage (3 years) MUST NOT be counted as 3 years of employment!
    assert analysis.dataset_coverage_years == 3.0
    assert analysis.total_experience_years == 0.0
    assert candidate.internship_count >= 1
    # Qualification not specified
    assert candidate.degree_level == 0
    assert analysis.qualification_match == 1.0  # JD did not require a degree

    model_path = ROOT_DIR / "models" / "best_model.joblib"
    if model_path.exists():
        report = predict_suitability(resume_text, jd_text)
        assert report.suitability in {"Suitable", "Partially Suitable", "Unsuitable"}
        assert report.features["ml_project_evidence"] == 1.0
        assert report.features["feature_engineering_evidence"] == 1.0
        assert report.features["deployment_evidence"] == 0.0
        assert report.features["experience_match_ratio"] == 0.0


def test_case_c_data_bi_analyst_rich_project_evidence_and_degree_discipline():
    """
    Regression test for Data Analyst / BI Analyst JD against rich SQL + Power BI project resume
    with Mechanical Engineering work history:
    - Recognizes Stored Procedures, Snowflake Schema, ERD, Interactive Dashboards, KPI Reporting,
      DAX, Power Query, Data Transformation, Data Validation, Revenue Analysis, Sales Analytics,
      Trend Analysis, Business Reporting, Data Modeling, Data Analysis as Demonstrated
    - Keeps CTEs, Window Functions, Subqueries, SQL Joins, Time Intelligence, Pivot Tables Unknown
    - Keeps Python, NumPy, Pandas as Listed in Skills
    - Recognizes B.E. Mechanical as matching 'Engineering, Computer Science, Statistics, Mathematics, or a related discipline'
    - Does NOT count 5 yrs Mechanical Design Engineering as 5 yrs direct Data Analyst employment
    """
    jd_text = (
        "Position: Data Analyst / Business Intelligence Analyst\n"
        "Mandatory:\n"
        "- SQL, Stored Procedures, Snowflake Schema, ERD\n"
        "- Power BI, DAX Measures, Power Query, Interactive Dashboards, KPI Reporting\n"
        "- Data Transformation, Data Modeling, Data Validation, Data Analysis\n"
        "- Business Reporting, Sales Analytics, Revenue Analysis, Trend Analysis\n"
        "- Bachelor's degree in Engineering, Computer Science, Statistics, Mathematics, or a related discipline required\n"
        "Preferred:\n"
        "- CTEs, Window Functions, Subqueries, Joins\n"
        "- Time Intelligence, Pivot Tables\n"
        "- Python, NumPy, Pandas\n"
        "Experience:\n"
        "- 1 year preferred"
    )
    resume_text = (
        "PROJECT EXPERIENCE\n"
        "Business Insights 360 - Data Analyst Challenge at Codebasics.io\n"
        "SQL - Data Exploration & Power BI - Dashboard.\n"
        "- Analyzed sales data and generated insights; established relationships in a Snowflake schema format with ERD in MySQL.\n"
        "- Developed Stored Procedures for complex queries.\n"
        "- Connected Power BI to MySQL and Excel, transformed data using Power Query, Data Modelling, and initial Data validation against benchmark values.\n"
        "- Utilized DAX to create calculated columns and measures to build a dynamic dashboard with KPI’s, trends, and Top Performers.\n"
        "- Published a report on Power BI service for UAT and created an Executive Dashboard for stakeholders.\n\n"
        "eCommerce Database Analysis - SQL Data Analyst Challenge at Maven Analytics.\n"
        "- Analyzed seasonality and business patterns and generated user behavior reports.\n\n"
        "Provide Revenue Insights in Hospitality Domain. - Resume Challenge @ Codebasics.io.\n"
        "- Designed a dynamic dashboard for Pricing, Revenue, and occupancy trends.\n\n"
        "PROFESSIONAL EXPERIENCE\n"
        "Senior Design Engineer - Mechanical\n"
        "Industrial Pvt. Ltd. (Nov 2017 - Nov 2022)\n"
        "- Performed Data Querying and analysis using SQL for cost estimation and planning.\n\n"
        "SKILLS\n"
        "Programming Languages: Expertise in SQL, Python and Libraries (NumPy, Pandas, Matplotlib, Seaborne).\n\n"
        "EDUCATION\n"
        "BACHELOR OF ENGINEERING - MECHANICAL (2013-2017)"
    )

    jd = parse_job_description(jd_text)
    candidate = parse_resume(resume_text)
    analysis = analyze_candidate_job(jd, candidate)
    item_map = {item.skill: item for item in analysis.skill_evidence}

    # Degree discipline words must NOT become technical skills
    assert "computer science" not in item_map
    assert "mathematics" not in item_map
    assert "or a related discipline" not in item_map
    assert analysis.qualification_match == 1.0

    # Explicitly demonstrated skills in projects
    for expected_demo in [
        "sql", "stored procedures", "snowflake schema", "erd",
        "power bi", "dax", "power query", "interactive dashboards", "kpi reporting",
        "data transformation", "data modeling", "data validation", "data analysis",
        "business reporting", "sales analytics", "revenue analysis", "trend analysis",
    ]:
        assert item_map[expected_demo].status == "Demonstrated (Project/Exp)", f"Expected {expected_demo} Demonstrated"
        assert item_map[expected_demo].resume_section != "Not Found"
        assert item_map[expected_demo].reason

    # Listed-only skills
    for expected_listed in ["python", "numpy", "pandas"]:
        assert item_map[expected_listed].status == "Listed in Skills"

    # Legitimately unmentioned skills remain Unknown
    for expected_unk in ["ctes", "window functions", "subqueries", "sql joins", "time intelligence", "pivot tables"]:
        assert item_map[expected_unk].status == "Unknown / Not Found"

    # Experience separation: 5 yrs total, 0 yrs direct Data Analyst employment, SQL noted, projects >= 3
    assert 4.9 <= analysis.total_experience_years <= 5.1
    assert analysis.relevant_experience_years == 0.0
    assert analysis.role_relevant_project_count >= 3
    assert "Direct" in analysis.experience_relevance_note and "0.0 yrs" in analysis.experience_relevance_note
    assert "sql" in analysis.experience_relevance_note.lower()


def test_long_paragraph_punctuation_and_negation_variations():
    jd = parse_job_description("Mandatory:\n- Stored Procedures\n- Data Modeling\n- Tableau\n- Power BI")
    res = parse_resume(
        "Skills: Tableau\n"
        "Projects:\nAnalytics Pipeline\n"
        "- In a multi-department reporting initiative, we transformed raw exports and developed a stored procedure "
        "alongside careful data modelling (KPI's & dashboards) to standardize metrics.\n"
        "Note: I have never worked with Power BI."
    )
    analysis = analyze_candidate_job(jd, res)
    m = {i.skill: i for i in analysis.skill_evidence}
    assert m["stored procedures"].status == "Demonstrated (Project/Exp)"
    assert m["data modeling"].status == "Demonstrated (Project/Exp)"
    assert m["tableau"].status == "Listed in Skills"
    assert m["power bi"].status == "Confirmed Gap"


def test_jd_parser_filters_metadata_noise_and_splits_compound_skills():
    noisy_jd = """
    Job title: Python / Software Engineer
    Target seniority: Entry to mid-level (Fresher/intern / Junior)
    Location: Bengaluru, India
    Company details: Growing AI SaaS product team
    Primary focus: Backend and AI systems (E.g. FastAPI services, not Web development)

    Mandatory:
    - Python, FastAPI, REST APIs, SQL, Git
    - Object-Oriented Programming, Data Structures and Algorithms
    - Testing (unit tests with pytest)
    - Bachelor's degree in Computer Science, Information Technology, or a related field (or equivalent practical experience)

    Nice-to-have:
    - Docker, RAG, Pinecone, Hugging Face Transformers

    Let me know if you want to adjust the seniority or tech stack.
    """
    jd = parse_job_description(noisy_jd)
    extracted = set(jd.mandatory_skills + jd.preferred_skills)

    for noise in [
        "job title", "entry to mid-level", "e.g.", "nice-to-have", "let me know",
        "target seniority", "fresher/intern", "junior", "company details",
        "location", "primary focus", "web development", "computer science", "information technology",
    ]:
        assert noise not in extracted, f"Noise '{noise}' should not be extracted as a JD skill"

    for req in ["python", "fastapi", "rest apis", "sql", "git", "object-oriented programming", "data structures", "algorithms", "testing"]:
        assert req in jd.mandatory_skills, f"Expected '{req}' in mandatory skills"

    assert "docker" in jd.preferred_skills
    assert jd.is_entry_or_intern is True
    assert jd.accepts_equivalent_experience is True


def test_unbulleted_project_blocks_qualification_and_cyber_intern_separation():
    jd_text = (
        "Position: Entry-Level Python Software Engineer\n"
        "Target seniority: Entry-level / Fresher\n"
        "Mandatory:\n"
        "- Python, FastAPI, REST APIs, SQL, Git\n"
        "- Object-Oriented Programming, Data Structures and Algorithms\n"
        "- Testing\n"
        "- Bachelor's degree in Computer Science, Information Technology, or a related field (or equivalent practical experience)\n"
        "Preferred:\n"
        "- RAG, Pinecone, Docker\n"
        "Experience:\n"
        "- 0 to 1 year preferred\n"
    )
    resume_text = (
        "EDUCATION\n"
        "Bachelor of Engineering - Computer Science and Engineering (Expected 2026)\n\n"
        "EXPERIENCE\n"
        "Cyber Security Intern\n"
        "SecureLabs Pvt Ltd (Jun 2025 - Sep 2025)\n"
        "Analyzed network logs, assisted with vulnerability scanning, and wrote Python automation scripts.\n\n"
        "PROJECTS\n"
        "MediBot:\n"
        "Built a clinical assistant chatbot backend with retrieval-augmented generation and vector search.\n"
        "Used Python, FastAPI, REST APIs, Pinecone, RAG, Gemini API, and Git for version control.\n\n"
        "AI-Powered QA Test Case Generation:\n"
        "Automated generation of regression test cases and unit tests validated against SQL schemas.\n"
        "Used Python, FastAPI, SQL, Testing (Pytest), and Git.\n\n"
        "SKILLS\n"
        "Languages & Core: Python, SQL, Object-Oriented Programming, Data Structures, Algorithms, Git\n"
    )
    jd = parse_job_description(jd_text)
    cand = parse_resume(resume_text)
    analysis = analyze_candidate_job(jd, cand)
    m = {item.skill: item for item in analysis.skill_evidence}

    for skill in ["python", "fastapi", "rest apis", "sql", "git", "rag", "pinecone", "testing"]:
        assert m[skill].status == "Demonstrated (Project/Exp)", f"Expected {skill} Demonstrated, got {m[skill].status}"

    assert m["object-oriented programming"].status == "Listed in Skills"
    assert m["data structures"].status == "Listed in Skills"
    assert m["algorithms"].status == "Listed in Skills"
    assert m["docker"].status == "Unknown / Not Found"

    assert 0.80 <= analysis.qualification_match <= 0.90
    assert cand.degree_is_pursuing is True
    assert 0.24 <= analysis.total_experience_years <= 0.40
    assert analysis.relevant_experience_years == 0.0
    assert 0.24 <= analysis.transferable_experience_years <= 0.40
    assert analysis.role_relevant_project_count >= 2


def test_load_trained_model_recovers_from_incompatible_pickle(tmp_path):
    broken_model = tmp_path / "broken_model.joblib"
    broken_model.write_bytes(b"corrupted-or-incompatible-pickle")

    from src.predictor import load_trained_model
    recovered = load_trained_model(broken_model)
    assert hasattr(recovered, "predict")
    assert hasattr(recovered, "predict_proba")


def test_campuspe_jd_ml_vs_analytical_separation_bi_deploy_and_rubric_breakdown():
    cp_jd = (
        "About CampusPe\n"
        "We are looking for a Machine Learning Intern.\n"
        "Key Responsibilities & Required Skills\n"
        "Develop, train, test, evaluate, and continuously improve machine learning models.\n"
        "Analyse data and user behaviour to identify patterns, trends, and predictive insights.\n"
        "Collect, clean, preprocess, visualize, and validate real-world datasets.\n"
        "Apply machine learning concepts, statistics, probability, feature engineering, and optimization techniques.\n"
        "Work with Python and ML libraries such as NumPy, Pandas, and Scikit-learn.\n"
        "Integrate ML models into applications using APIs and assist with cloud deployment.\n"
        "Apply computer science fundamentals, data structures, algorithms, and software engineering best practices.\n"
        "Demonstrate strong analytical thinking, problem-solving, communication, and teamwork skills.\n"
        "What We Look For\n"
        "Candidates with practical AI/ML projects or deployed applications.\n"
    )
    resume = (
        "PROJECT EXPERIENCE\n"
        "Business Insights 360 - Data Analyst Challenge at Codebasics.io\n"
        "SQL - Data Exploration & Power BI - Dashboard.\n"
        "- Analyzed sales data with MySQL, Stored Procedures, Power Query ETL, and DAX KPI dashboards.\n"
        "- Published a report on Power BI service for UAT with gateway setup for automatic data refresh.\n\n"
        "eCommerce Database Analysis - SQL Data Analyst Challenge at Maven Analytics.\n"
        "- Conducted website traffic analysis and A/B split testing across seasonal patterns.\n\n"
        "PROFESSIONAL EXPERIENCE\n"
        "Senior Design Engineer - Mechanical\n"
        "Industrial Pvt. Ltd. (Nov 2017 - Nov 2022)\n"
        "- Performed Data Querying and analysis using SQL.\n\n"
        "SKILLS\n"
        "Programming Languages: SQL, Python, NumPy, Pandas, Matplotlib, Seaborn.\n"
        "Core Competencies: Able to work collaboratively with cross-functional teams and communicate insights.\n"
        "EDUCATION\nBACHELOR OF ENGINEERING - MECHANICAL (2013-2017)"
    )
    jd = parse_job_description(cp_jd)
    cand = parse_resume(resume)
    analysis = analyze_candidate_job(jd, cand)
    m = {i.skill: i for i in analysis.skill_evidence}

    # CampusPe JD extracted ML + analytical + API skills properly
    for req in ["machine learning", "scikit-learn", "feature engineering", "data analysis", "python", "pandas", "numpy", "rest apis"]:
        assert req in jd.mandatory_skills

    # ML vs Analytical separation + Unknown vs Confirmed Gap + Teamwork classification
    assert m["data analysis"].status == "Demonstrated (Project/Exp)"
    assert m["data analysis"].skill_domain == "Analytical / BI"
    assert m["machine learning"].status == "Unknown / Not Found"
    assert m["machine learning"].skill_domain == "ML / AI Core"
    assert m["teamwork"].skill_domain == "Soft / Transferable"
    assert m["teamwork"].status in ("Listed in Skills", "Demonstrated (Project/Exp)")
    assert analysis.ml_mandatory_coverage == 0.0
    assert analysis.analytical_mandatory_coverage > 0.5
    assert analysis.ml_specific_project_count == 0
    assert analysis.total_supported_project_count >= 2
    assert analysis.mand_demo_count + analysis.mand_listed_count + analysis.mand_adj_count == analysis.verified_mandatory_count

    # BI publishing & SQL DB separated from App/Backend/CI-CD deployment
    assert cand.bi_deployment_evidence is True
    assert cand.deployment_evidence is False
    assert cand.database_integration_evidence is True
    assert cand.backend_project_evidence is False

    # Missing ML core skills gates bonus padding and emits explicit warning
    assert analysis.scoring_warnings
    assert analysis.matching_score < 45.0

    # Rubric breakdown sums cleanly to final matching_score
    rows = analysis.rubric_breakdown
    final_row = rows[-1]
    assert final_row["Category"] == "Final Rubric Score"
    assert final_row["Earned Points"] == analysis.matching_score
    component_sum = round(sum(float(r["Earned Points"]) for r in rows[:-1]), 1)
    assert component_sum == analysis.matching_score




