"""
Independent ML Behavioral Validation Suite (24 Realistic Scenarios).
Tests end-to-end ML predictions & evidence consistency across diverse roles
and candidate profiles without hardcoding outputs.
"""

from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.predictor import load_trained_model, predict_suitability

ABHILASH_ANALYTICS_RESUME = """
PROJECT EXPERIENCE
Business Insights 360 - Data Analyst Challenge at Codebasics.io
SQL - Data Exploration & Power BI - Dashboard.
- Analyzed sales data and established relationships in a Snowflake schema format with ERD in MySQL. Developed Stored Procedures for complex queries.
- Connected Power BI to MySQL and Excel, transformed data using Power Query, Data Modelling, and initial Data validation against benchmark values.
- Utilized DAX to create calculated columns and measures to build a dynamic dashboard with KPI’s, trends, and Top Performers.
- Published a report on Power BI service for UAT and created an Executive Dashboard for stakeholders.

eCommerce Database Analysis - SQL Data Analyst Challenge at Maven Analytics.
- Analyzed seasonality and business patterns and generated user behavior reports.

Provide Revenue Insights in Hospitality Domain. - Resume Challenge @ Codebasics.io.
- Designed a dynamic dashboard for Pricing, Revenue, and occupancy trends.

PROFESSIONAL EXPERIENCE
Senior Design Engineer - Mechanical
Industrial Pvt. Ltd. (Nov 2017 - Nov 2022)
- Performed Data Querying and analysis using SQL for cost estimation and scheduling.

SKILLS
Analytical Tools: Proficient in Power BI and MySQL, with Strong Excel Skills.
Programming Languages: Expertise in SQL, Python and Libraries (NumPy, Pandas, Matplotlib, Seaborne).

EDUCATION
BACHELOR OF ENGINEERING - MECHANICAL (2013-2017)
"""

MORGAN_ML_RESUME = """
Summary: Data enthusiast skilled in statistics and analytics.

Skills: Python, Pandas, Matplotlib, SQL, Statistics

Projects:
NBA Player Performance Analysis | Python, Pandas, Matplotlib
- Cleaned and analysed player stats and shooting trends across multiple games.
Customer Churn Prediction Model | Python, SQL, Scikit-learn
- Developed a logistic regression model using 3 years of customer support data and achieved 82% classification accuracy.
- Engineered 20+ features from customer usage and support logs.

Experience:
- Completed two data analyst internships supporting reporting and analytics.
"""

DATA_ANALYST_JD = """
Position: Data Analyst / Business Intelligence Analyst
Mandatory:
- SQL, Stored Procedures, Snowflake Schema, ERD
- Power BI, DAX Measures, Power Query, Interactive Dashboards, KPI Reporting
- Data Transformation, Data Modeling, Data Validation, Data Analysis
- Business Reporting, Sales Analytics, Revenue Analysis, Trend Analysis
- Bachelor's degree in Engineering, Computer Science, Statistics, Mathematics, or a related discipline required
Preferred:
- CTEs, Window Functions, Subqueries, Joins
- Time Intelligence, Pivot Tables
- Python, NumPy, Pandas
Experience:
- 1 year preferred
"""

ML_INTERN_JD = """
Position: Machine Learning Intern
Mandatory:
- Python
- Machine Learning
- Scikit-learn
- Pandas
- Feature Engineering
- Bachelor's degree in Engineering, Computer Science, or a related discipline required
Preferred:
- Natural Language Processing
- SQL
- Model Evaluation
Experience:
- 6 months preferred
"""

ML_ENGINEER_JD = """
Position: Machine Learning Engineer
Mandatory:
- Python
- Machine Learning
- Scikit-learn
- Feature Engineering
- Docker
- REST APIs
- Bachelor's degree in Computer Science or Engineering required
Preferred:
- PyTorch
- AWS
- SQL
Experience:
- 1.5 years required
"""


@pytest.fixture(scope="module")
def model():
    return load_trained_model()


def test_scenario_a_abhilash_vs_data_analyst_jd(model):
    r = predict_suitability(ABHILASH_ANALYTICS_RESUME, DATA_ANALYST_JD, model=model)
    assert r.suitability in {"Suitable", "Partially Suitable"}
    assert r.features["data_analysis_evidence"] == 1.0
    assert r.features["qualification_match"] == 1.0


def test_scenario_b_abhilash_vs_ml_intern_jd(model):
    r = predict_suitability(ABHILASH_ANALYTICS_RESUME, ML_INTERN_JD, model=model)
    # Strong analytics + Python listed, but no practical ML modeling evidence -> must NOT be Suitable
    assert r.suitability in {"Partially Suitable", "Unsuitable"}
    assert r.features["ml_project_evidence"] == 0.0


def test_scenario_c_morgan_vs_ml_intern_jd(model):
    r = predict_suitability(MORGAN_ML_RESUME, ML_INTERN_JD, model=model)
    assert r.suitability in {"Suitable", "Partially Suitable"}
    assert r.features["ml_project_evidence"] == 1.0
    assert r.features["feature_engineering_evidence"] == 1.0
    assert r.analysis.dataset_coverage_years == 3.0
    assert r.analysis.total_experience_years == 0.0


def test_scenario_d_python_only_vs_ml_intern_jd(model):
    res = "Skills: Python\nProjects:\nFile Automation\n- Wrote Python scripts to rename CSV files.\nEducation:\nB.Tech Computer Science"
    r = predict_suitability(res, ML_INTERN_JD, model=model)
    assert r.suitability in {"Partially Suitable", "Unsuitable"}


def test_scenario_e_buzzword_heavy_no_projects(model):
    res = (
        "Summary: Passionate Machine Learning Intern eager to build predictive models using Scikit-learn, Pandas, and Feature Engineering.\n"
        "Skills: Communication, Teamwork, Agile\n"
        "Projects:\nWorkshop Coordination\n- Organized ML seminar logistics.\n"
        "Education:\nB.Com"
    )
    r = predict_suitability(res, ML_INTERN_JD, model=model)
    assert r.suitability in {"Unsuitable", "Partially Suitable"}


def test_scenario_f_strong_ml_projects_no_employment_vs_ml_intern(model):
    res = (
        "Skills: Python, Scikit-learn, Pandas, Feature Engineering, NLP\n"
        "Projects:\n"
        "Credit Default Classifier | Python, Scikit-learn, Pandas\n"
        "- Developed gradient boosting and logistic regression models, engineered 22 features, and evaluated 5-fold CV macro F1.\n"
        "Education:\nB.Tech Computer Science"
    )
    r = predict_suitability(res, ML_INTERN_JD, model=model)
    assert r.suitability == "Suitable"


def test_scenario_g_explicit_negative_ml_lowers_suitability(model):
    res_neg = (
        "Skills: Python, Pandas, SQL\n"
        "Projects:\nData Cleaning\n- Cleaned sales CSVs using Python and Pandas.\n"
        "Note: I have never worked with Machine Learning or Scikit-learn.\n"
        "Education:\nB.Tech Computer Science"
    )
    res_pos = (
        "Skills: Python, Pandas, Machine Learning, Scikit-learn, Feature Engineering\n"
        "Projects:\nChurn Classifier\n- Developed a logistic regression model using Scikit-learn and engineered 15 features.\n"
        "Education:\nB.Tech Computer Science"
    )
    r_neg = predict_suitability(res_neg, ML_INTERN_JD, model=model)
    r_pos = predict_suitability(res_pos, ML_INTERN_JD, model=model)
    assert r_neg.class_probabilities["Suitable"] < r_pos.class_probabilities["Suitable"]
    assert r_neg.suitability != "Suitable"


def test_scenario_h_high_similarity_weak_evidence(model):
    res = (
        "Summary: Machine Learning Engineer experienced in Python, Machine Learning, Scikit-learn, Feature Engineering, Docker, REST APIs.\n"
        "Projects:\nML Overview | Python, Docker\n"
        "Experience:\nOperations Assistant (Jan 2023 - Dec 2023)\n- Administrative coordination.\n"
        "Education:\nB.Com"
    )
    r = predict_suitability(res, ML_ENGINEER_JD, model=model)
    assert r.suitability != "Suitable"


def test_scenario_i_low_similarity_strong_practical_evidence(model):
    res = (
        "Skills: Python3, ML, sklearn, Feature Eng, Docker, RESTful API\n"
        "Projects:\nChurn API\n- Trained logistic regression classifiers, engineered 20 features, deployed API in Docker, verified 5-fold CV.\n"
        "Experience:\nML Developer (Jan 2023 - Jun 2024)\n"
        "Education:\nB.Tech CS"
    )
    r = predict_suitability(res, ML_ENGINEER_JD, model=model)
    assert r.suitability != "Unsuitable"


def test_scenario_j_strong_data_engineer(model):
    jd = "Position: Data Engineer\nMandatory:\n- Python\n- SQL\n- ETL\n- Spark\n- Bachelor's degree required\nPreferred:\n- AWS\n- Docker\nExperience:\n- 1.5 years required"
    res = (
        "Skills: Python, SQL, ETL, PySpark, AWS, Docker\n"
        "Projects:\nLakehouse ETL\n- Built Spark and Python ETL pipelines loading warehouse tables on AWS.\n"
        "Experience:\nData Engineer (Jan 2022 - Jan 2025)\n- Built batch ETL workflows.\n"
        "Education:\nB.Tech Computer Science"
    )
    r = predict_suitability(res, jd, model=model)
    assert r.suitability == "Suitable"


def test_scenario_k_strong_qa_automation(model):
    jd = "Position: QA Automation Engineer\nMandatory:\n- Python\n- Automated Testing\n- Selenium\n- Git\n- Bachelor's degree required\nPreferred:\n- CI/CD\nExperience:\n- 1 year preferred"
    res = (
        "Skills: Python, Pytest, Selenium, Git, CI/CD\n"
        "Projects:\nRegression Suite\n- Built automated Selenium and Pytest suites integrated with Git CI/CD.\n"
        "Experience:\nQA Automation Engineer (Jan 2023 - Jan 2025)\n- Automated UI and API tests.\n"
        "Education:\nB.E. Computer Science"
    )
    r = predict_suitability(res, jd, model=model)
    assert r.suitability == "Suitable"


def test_scenario_l_strong_frontend_vs_ml_engineer(model):
    res = (
        "Skills: JavaScript, React, HTML, CSS, TypeScript\n"
        "Projects:\nWeb Portal\n- Built interactive React UI components with TypeScript.\n"
        "Experience:\nFrontend Developer (Jan 2022 - Jan 2025)\n"
        "Education:\nB.Tech IT"
    )
    r = predict_suitability(res, ML_ENGINEER_JD, model=model)
    assert r.suitability == "Unsuitable"


def test_scenario_m_strong_sql_weak_python_vs_backend(model):
    jd = "Position: Backend Developer\nMandatory:\n- Python\n- FastAPI\n- SQL\n- REST APIs\nExperience:\n- 1 year required"
    res = (
        "Skills: SQL, PostgreSQL, Stored Procedures, Excel\n"
        "Projects:\nWarehouse Reporting\n- Wrote complex SQL stored procedures.\n"
        "Experience:\nSQL Analyst (Jan 2023 - Jan 2025)\n"
        "Education:\nB.Sc. Mathematics"
    )
    r = predict_suitability(res, jd, model=model)
    assert r.suitability != "Suitable"


def test_scenario_n_ml_projects_no_deployment_vs_ml_engineer(model):
    """
    Behavioral expectation: Partially Suitable / Unsuitable when deployment (Docker, REST APIs)
    is mandatory and deployment_evidence == 0.0.
    With `jd_requires_deployment` in the 30-feature schema, the model should recognize
    missing deployment evidence rather than confusing this with non-deployment ML Intern JDs.
    """
    res = (
        "Skills: Python, Machine Learning, Scikit-learn, Pandas, Feature Engineering\n"
        "Projects:\nChurn Classifier\n- Developed random forest model, engineered 15 features, evaluated ROC-AUC.\n"
        "Experience:\nML Intern (Jan 2024 - Dec 2024)\n"
        "Education:\nB.Tech Computer Science"
    )
    r = predict_suitability(res, ML_ENGINEER_JD, model=model)
    assert r.features["deployment_evidence"] == 0.0
    assert r.features["jd_requires_deployment"] == 1.0
    assert r.matching_score < 60.0
    assert r.suitability in {"Partially Suitable", "Unsuitable"}


def test_scenario_o_sparse_resume_warning_and_not_suitable(model):
    r = predict_suitability("Name: Rahul\nSkills: Python", ML_INTERN_JD, model=model)
    assert r.information_coverage_level == "Insufficient information"
    assert r.suitability != "Suitable"


PYTHON_SWE_ENTRY_JD = """
Position: Entry-Level Python / Software Engineer
Target seniority: Entry-level / Fresher
Mandatory:
- Python, FastAPI, REST APIs, SQL, Git
- Object-Oriented Programming, Data Structures and Algorithms
- Testing
- Bachelor's degree in Computer Science, Information Technology, or a related field (or equivalent practical experience)
Preferred:
- RAG, Pinecone, Docker
Experience:
- 0 to 1 year preferred
"""


def test_scenario_p_strong_python_fastapi_projects_no_employment_vs_entry_swe(model):
    res = (
        "EDUCATION\n"
        "Bachelor of Engineering - Computer Science and Engineering (Expected 2026)\n\n"
        "PROJECTS\n"
        "MediBot:\n"
        "Built a medical Q&A chatbot backend using Python, FastAPI, REST APIs, RAG, Pinecone, and Git.\n\n"
        "QA Automation Engine:\n"
        "Developed automated unit tests and schema validation against SQL databases using Python, FastAPI, Pytest, OOP, and Git.\n\n"
        "SKILLS\n"
        "Python, FastAPI, REST APIs, SQL, Git, Object-Oriented Programming, Data Structures, Algorithms, Testing\n"
    )
    r = predict_suitability(res, PYTHON_SWE_ENTRY_JD, model=model)
    assert r.features["python_demonstrated"] == 1.0
    assert r.features["backend_project_evidence"] == 1.0
    assert r.features["api_development_evidence"] == 1.0
    assert r.features["jd_is_entry_or_intern"] == 1.0
    assert 0.80 <= r.features["qualification_match"] <= 0.90
    assert r.suitability in {"Suitable", "Partially Suitable"}


def test_scenario_q_python_listed_only_vs_project_proven(model):
    listed_res = (
        "Skills: Python, FastAPI, SQL, Git, Object-Oriented Programming, Data Structures, Algorithms\n"
        "Projects:\nCampus Event Poster\n- Coordinated college club event promotions.\n"
        "Education:\nB.E. Computer Science\n"
    )
    proven_res = (
        "Skills: Python, FastAPI, REST APIs, SQL, Git, Object-Oriented Programming, Data Structures, Algorithms, Testing\n"
        "Projects:\nOrder API Service\n- Built REST APIs with FastAPI, Python, SQL, unit testing, and Git version control.\n"
        "Education:\nB.E. Computer Science\n"
    )
    r_listed = predict_suitability(listed_res, PYTHON_SWE_ENTRY_JD, model=model)
    r_proven = predict_suitability(proven_res, PYTHON_SWE_ENTRY_JD, model=model)
    assert r_listed.features["python_demonstrated"] == 0.0
    assert r_proven.features["python_demonstrated"] == 1.0
    assert r_listed.suitability != "Suitable"
    assert r_listed.class_probabilities["Suitable"] < r_proven.class_probabilities["Suitable"]


def test_scenario_r_cyber_intern_plus_backend_projects_vs_entry_python_swe(model):
    res = (
        "EDUCATION\n"
        "Bachelor of Engineering - Computer Science and Engineering\n\n"
        "EXPERIENCE\n"
        "Cyber Security Intern (Jun 2025 - Sep 2025)\n"
        "- Performed security log auditing and automated reporting checks in Python.\n\n"
        "PROJECTS\n"
        "MediBot:\n"
        "Built a RAG backend service using Python, FastAPI, REST APIs, Pinecone, SQL, and Git.\n\n"
        "AI-Powered QA Test Case Generation:\n"
        "Built automated testing workflows using Python, FastAPI, Testing (Pytest), SQL, and Git.\n\n"
        "SKILLS\n"
        "Python, FastAPI, REST APIs, SQL, Git, Object-Oriented Programming, Data Structures, Algorithms, Testing\n"
    )
    r = predict_suitability(res, PYTHON_SWE_ENTRY_JD, model=model)
    assert r.analysis.relevant_experience_years == 0.0
    assert 0.24 <= r.analysis.transferable_experience_years <= 0.40
    assert r.features["transferable_experience_ratio"] >= 0.24
    assert r.suitability in {"Suitable", "Partially Suitable"}


def test_scenario_s_cyber_intern_no_backend_projects_vs_python_swe(model):
    jd = (
        "Position: Python Backend Engineer\n"
        "Mandatory:\n- Python, FastAPI, REST APIs, SQL, Git, Testing\n"
        "Experience:\n- 1.5 years required\n"
    )
    res = (
        "EDUCATION\nB.E. Computer Science\n"
        "EXPERIENCE\nCyber Security Intern (Jun 2025 - Sep 2025)\n"
        "- Monitored SIEM alerts, conducted phishing drills, and reviewed firewall rules.\n"
        "PROJECTS\nVulnerability Checklist\n- Documented OWASP audit findings.\n"
        "SKILLS\nCyber Security, SIEM, Networking, Python\n"
    )
    r = predict_suitability(res, jd, model=model)
    assert r.suitability != "Suitable"


def test_scenario_t_python_backend_dev_vs_data_analyst_jd(model):
    res = (
        "Skills: Python, FastAPI, REST APIs, SQL, Docker, Git, Testing\n"
        "Projects:\nMicroservice Gateway\n- Built REST APIs with FastAPI, PostgreSQL queries, and unit tests in Docker.\n"
        "Experience:\nBackend Software Engineer (Jan 2023 - Jan 2025)\n"
        "Education:\nB.Tech Computer Science\n"
    )
    r = predict_suitability(res, DATA_ANALYST_JD, model=model)
    assert r.suitability != "Suitable"


def test_scenario_u_strong_skills_with_unrelated_degree_and_equivalent_jd(model):
    res = (
        "Skills: Python, FastAPI, REST APIs, SQL, Git, Object-Oriented Programming, Data Structures, Algorithms, Testing\n"
        "Projects:\nInventory API\n- Engineered FastAPI REST APIs with SQL schema migrations, pytest unit tests, OOP services, and Git.\n"
        "Experience:\nJunior Python Developer (Jan 2024 - Jan 2025)\n"
        "Education:\nB.A. History\n"
    )
    r = predict_suitability(res, PYTHON_SWE_ENTRY_JD, model=model)
    assert r.features["qualification_match"] >= 0.70
    assert r.suitability != "Unsuitable"


def test_scenario_v_strong_internship_with_minimal_projects(model):
    res = (
        "Skills: Python, FastAPI, REST APIs, SQL, Git, Testing\n"
        "Experience:\nPython Backend Intern (Jan 2024 - Jun 2025)\n"
        "- Built FastAPI endpoints, wrote SQL queries, implemented pytest unit tests, and managed PRs with Git.\n"
        "Projects:\nPortfolio Note App\n- Created a small Flask demo.\n"
        "Education:\nB.Tech Information Technology\n"
    )
    r = predict_suitability(res, PYTHON_SWE_ENTRY_JD, model=model)
    assert r.analysis.relevant_experience_years >= 1.0
    assert r.suitability in {"Suitable", "Partially Suitable"}


def test_scenario_w_github_url_without_git_skill(model):
    res = (
        "Profile: https://github.com/candidate123\n"
        "Skills: Python, FastAPI, SQL\n"
        "Projects:\nAPI Service\n- Built REST APIs with Python, FastAPI, and SQL queries.\n"
        "Education:\nB.E. Computer Science\n"
    )
    r = predict_suitability(res, PYTHON_SWE_ENTRY_JD, model=model)
    item_map = {item.skill: item for item in r.analysis.skill_evidence}
    assert item_map["git"].status == "Unknown / Not Found"
    assert r.features["version_control_evidence"] == 0.0


def test_scenario_x_unrelated_employment_with_strong_python_projects(model):
    res = (
        "Experience:\nRetail Sales Executive (Jan 2021 - Jan 2024)\n- Managed store inventory and customer billing.\n"
        "Projects:\nTask Tracker API\n- Developed FastAPI REST APIs backed by SQL, automated unit tests with pytest, OOP models, and Git.\n"
        "Skills: Python, FastAPI, REST APIs, SQL, Git, Object-Oriented Programming, Data Structures, Algorithms, Testing\n"
        "Education:\nB.Tech Computer Science\n"
    )
    r = predict_suitability(res, PYTHON_SWE_ENTRY_JD, model=model)
    assert r.analysis.relevant_experience_years == 0.0
    assert r.features["unrelated_experience_ratio"] == 1.0
    assert r.features["backend_project_evidence"] == 1.0
    assert r.suitability != "Unsuitable"
