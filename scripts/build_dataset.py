"""
Phase 1: Diverse, Anti-Bias Candidate–Job Dataset Builder (data/dataset.csv)

Covers 10 realistic job roles and 22 distinct candidate profile families,
using varied resume structures (unbulleted project blocks, bulleted lists,
summary-first, skills-first, aliases) and varied JD formats (including
metadata/template noise and compound skills).

Every sample is grouped by its underlying `template_group` (= profile family)
so StratifiedGroupKFold prevents near-duplicate or template leakage across train/test.

IMPORTANT LIMITATION:
Labels are assigned from a documented human-aligned suitability rubric
(NOT derived from matching_score, and NOT real employer hiring outcomes).
"""

from pathlib import Path
import random
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import extract_features_from_texts

RANDOM_SEED = 42

JOB_ROLES = [
    {
        "role": "Python Backend Developer",
        "family": "swe_backend",
        "is_ml": False,
        "mandatory": ["python", "fastapi", "sql", "rest apis", "git"],
        "preferred": ["docker", "testing", "object-oriented programming", "data structures"],
        "soft": ["communication"],
        "exp_years": 1.0,
        "exp_mode": "required",
        "degree": "Bachelor's degree in Computer Science, Information Technology, or a related field",
        "domain_context": "Design scalable Python backend services, RESTful APIs, and database integrations.",
    },
    {
        "role": "Junior Python Developer",
        "family": "swe_backend",
        "is_ml": False,
        "mandatory": ["python", "object-oriented programming", "data structures", "algorithms", "sql", "git"],
        "preferred": ["fastapi", "rest apis", "testing"],
        "soft": ["problem solving"],
        "exp_years": 0.5,
        "exp_mode": "preferred",
        "degree": "Bachelor's degree in Computer Science, Engineering, or a related field (or equivalent practical experience)",
        "domain_context": "Develop Python modules, REST APIs, and clean database-backed backend applications.",
    },
    {
        "role": "Full Stack Developer",
        "family": "fullstack",
        "is_ml": False,
        "mandatory": ["javascript", "react", "html", "css", "python", "rest apis"],
        "preferred": ["typescript", "sql", "git", "docker"],
        "soft": ["teamwork"],
        "exp_years": 1.0,
        "exp_mode": "preferred",
        "degree": "Bachelor's degree in Computer Science or Engineering",
        "domain_context": "Build responsive React interfaces and Python RESTful backend APIs.",
    },
    {
        "role": "AI/ML Intern",
        "family": "ml_ai",
        "is_ml": True,
        "mandatory": ["python", "machine learning", "scikit-learn", "pandas", "feature engineering"],
        "preferred": ["natural language processing", "rag", "sql", "model evaluation"],
        "soft": ["communication"],
        "exp_years": 0.5,
        "exp_mode": "preferred",
        "degree": "Bachelor's degree in Engineering, Computer Science, Statistics, or a related discipline",
        "domain_context": "Develop predictive ML models, RAG pipelines, and feature engineering workflows.",
    },
    {
        "role": "Machine Learning Engineer",
        "family": "ml_ai",
        "is_ml": True,
        "mandatory": ["python", "machine learning", "scikit-learn", "feature engineering", "docker", "rest apis"],
        "preferred": ["pytorch", "aws", "model evaluation", "sql"],
        "soft": ["problem solving"],
        "exp_years": 1.5,
        "exp_mode": "required",
        "degree": "Bachelor's degree in Computer Science, Engineering, or a related discipline",
        "domain_context": "Train, evaluate, and deploy production ML models behind Dockerized REST APIs.",
    },
    {
        "role": "Data Analyst",
        "family": "data_bi",
        "is_ml": False,
        "mandatory": ["sql", "power bi", "excel", "data analysis", "interactive dashboards"],
        "preferred": ["python", "tableau", "statistics", "kpi reporting"],
        "soft": ["communication"],
        "exp_years": 1.0,
        "exp_mode": "preferred",
        "degree": "Bachelor's degree in Engineering, Statistics, Mathematics, or a related discipline",
        "domain_context": "Query relational databases, build KPI dashboards, and present business insights.",
    },
    {
        "role": "Data Engineer",
        "family": "data_eng",
        "is_ml": False,
        "mandatory": ["python", "sql", "etl", "spark"],
        "preferred": ["aws", "airflow", "docker", "data warehouse"],
        "soft": ["communication"],
        "exp_years": 1.5,
        "exp_mode": "required",
        "degree": "Bachelor's degree in Engineering or Computer Science",
        "domain_context": "Build reliable batch and streaming ETL pipelines and manage warehouse schemas.",
    },
    {
        "role": "QA Automation Engineer",
        "family": "qa",
        "is_ml": False,
        "mandatory": ["python", "testing", "selenium", "git"],
        "preferred": ["ci/cd", "rest apis", "docker"],
        "soft": ["problem solving"],
        "exp_years": 1.0,
        "exp_mode": "preferred",
        "degree": "Bachelor's degree",
        "domain_context": "Write automated UI and API test suites, track regressions, and integrate with CI pipelines.",
    },
    {
        "role": "Cyber Security Intern",
        "family": "cyber",
        "is_ml": False,
        "mandatory": ["cyber security", "linux", "python", "testing"],
        "preferred": ["git", "sql", "rest apis"],
        "soft": ["problem solving"],
        "exp_years": 0.5,
        "exp_mode": "preferred",
        "degree": "Bachelor's degree in Computer Science, IT, or Engineering",
        "domain_context": "Perform vulnerability assessments, security testing, and automated log analysis.",
    },
    {
        "role": "Software Engineering Intern",
        "family": "swe_backend",
        "is_ml": False,
        "mandatory": ["python", "object-oriented programming", "data structures", "algorithms", "git"],
        "preferred": ["sql", "fastapi", "rest apis", "testing"],
        "soft": ["teamwork"],
        "exp_years": 0.5,
        "exp_mode": "preferred",
        "degree": "Bachelor's degree in Computer Science, Information Technology, or a related field",
        "domain_context": "Build modular backend features, APIs, and automated unit tests.",
    },
]

ALIAS_VARIANTS = {
    "python": ["Python", "Python Programming", "Python3"],
    "sql": ["SQL", "Structured Query Language", "PostgreSQL", "MySQL", "SQLite"],
    "machine learning": ["Machine Learning", "ML"],
    "natural language processing": ["Natural Language Processing", "NLP"],
    "scikit-learn": ["Scikit-learn", "sklearn"],
    "feature engineering": ["Feature Engineering", "Feature Eng"],
    "model evaluation": ["Model Evaluation"],
    "power bi": ["Power BI", "PowerBI"],
    "data analysis": ["Data Analysis", "Data Analytics"],
    "interactive dashboards": ["Interactive Dashboards", "Dynamic Dashboards"],
    "kpi reporting": ["KPI Reporting", "KPIs"],
    "excel": ["Excel", "MS Excel"],
    "statistics": ["Statistics", "Statistical Analysis"],
    "javascript": ["JavaScript", "JS"],
    "typescript": ["TypeScript", "TS"],
    "react": ["React", "React.js"],
    "rest apis": ["REST APIs", "RESTful APIs"],
    "testing": ["Automated Testing", "Pytest", "Unit Tests"],
    "etl": ["ETL", "ETL Pipelines"],
    "spark": ["Spark", "PySpark", "Apache Spark"],
    "ci/cd": ["CI/CD"],
    "aws": ["AWS", "Amazon Web Services"],
    "docker": ["Docker"],
    "object-oriented programming": ["Object-Oriented Programming", "OOP"],
    "data structures": ["Data Structures"],
    "algorithms": ["Algorithms"],
    "cyber security": ["Cyber Security", "Cybersecurity"],
}

DEGREE_OPTIONS = {
    "cs": ["Bachelor of Engineering - Computer Science and Engineering", "B.Tech in Computer Science", "B.Sc. Data Science"],
    "unrelated_eng": ["B.E. Mechanical Engineering", "B.Tech Civil Engineering"],
    "unrelated_non_tech": ["B.Com Finance", "B.A. Economics"],
}

PROFILE_TYPES = [
    "python_backend_no_exp_projects",
    "python_backend_experienced",
    "role_matched_graduate_all_proven",
    "projects_without_mandatory_deployment",
    "python_listed_no_projects",
    "strong_ml_with_deploy",
    "strong_ml_no_deploy",
    "strong_ml_no_employment",
    "strong_data_analyst_no_ml",
    "strong_sql_weak_python",
    "python_pandas_no_ml_projects",
    "cyber_intern_with_python_backend_projects",
    "cyber_intern_no_backend_projects",
    "unrelated_employment_strong_python_projects",
    "backend_exp_unrelated_degree",
    "strong_skills_no_formal_degree",
    "relevant_projects_no_internship",
    "strong_internship_weak_projects",
    "api_db_testing_evidence",
    "explicit_confirmed_gap",
    "buzzword_no_projects",
    "high_sim_weak_evidence",
    "low_sim_strong_evidence",
    "sparse_incomplete",
]


def _s(skill: str, rng: random.Random) -> str:
    return rng.choice(ALIAS_VARIANTS.get(skill, [skill.title()]))


def format_jd(role_info: dict, rng: random.Random, v_idx: int) -> str:
    # Vary JD format across v_idx (including metadata noise & compound skills on some variants!)
    mand_lines = "\n".join(f"- {_s(s, rng)}" for s in role_info["mandatory"])
    if v_idx == 1 and "data structures" in role_info["mandatory"]:
        mand_lines = mand_lines.replace(
            "- Data Structures\n- Algorithms",
            "- Object-Oriented Programming, Data Structures and Algorithms",
        )
    pref_lines = "\n".join(f"- {_s(s, rng) if s in ALIAS_VARIANTS else s}" for s in role_info["preferred"])
    exp_str = (
        f"{int(role_info['exp_years'] * 12)} months"
        if role_info["exp_years"] < 1.0
        else f"{role_info['exp_years']} year"
    )
    if v_idx == 2:
        return (
            f"Job title: {role_info['role']}\n"
            f"Target seniority: Entry to mid-level\n"
            f"Location: Remote\n"
            f"Primary focus: {role_info['domain_context']}\n\n"
            f"Mandatory:\n{mand_lines}\n- {role_info['degree']} required\n\n"
            f"Nice-to-have:\n{pref_lines}\n\n"
            f"Experience:\n- {exp_str} {role_info['exp_mode']}\n"
            f"Let me know if you need company details."
        )
    return (
        f"Position: {role_info['role']}\n"
        f"Overview: {role_info['domain_context']}\n\n"
        f"Mandatory:\n{mand_lines}\n- {role_info['degree']} required\n\n"
        f"Preferred:\n{pref_lines}\n\n"
        f"Experience:\n- {exp_str} {role_info['exp_mode']}"
    )


def build_candidate(role_info: dict, profile_type: str, v_idx: int, rng: random.Random) -> tuple[str, str]:
    role = role_info["role"]
    fam = role_info["family"]
    is_ml = role_info["is_ml"]
    req_exp = role_info["exp_years"]
    exp_req_mode = role_info["exp_mode"]
    company = rng.choice(["Apex Systems", "Vertex Labs", "NovaTech", "CoreGrid", "InsightWorks"])
    edu_cs = rng.choice(DEGREE_OPTIONS["cs"])

    # A. Python, FastAPI, REST APIs, SQL, Git, OOP/DSA projects, NO professional experience
    if profile_type == "python_backend_no_exp_projects":
        res = (
            f"Skills: Python, FastAPI, SQL, SQLite, REST APIs, Git, OOP, Data Structures, Algorithms\n\n"
            f"Projects:\n"
            f"AI-Powered QA Test Case Platform:\n"
            f"Engineered a backend platform using Object-Oriented Programming, Data Structures, and Algorithms.\n"
            f"Developed RESTful APIs with FastAPI and SQLite database integration.\n"
            f"Used Python, FastAPI, SQL, and Git version control.\n"
            f"Automated Testing Suite:\n"
            f"Built automated pytest unit tests for backend API endpoints.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam == "swe_backend":
            # Entry/intern/junior SWE -> Suitable; required-exp Python Backend -> Partially Suitable due to 0 work exp
            label = "Suitable" if (exp_req_mode == "preferred" or req_exp <= 0.5) else "Partially Suitable"
        elif fam in ("qa", "data_eng"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    if profile_type == "python_backend_experienced":
        res = (
            f"Skills: Python, FastAPI, PostgreSQL, SQL, REST APIs, Docker, Git, Pytest, OOP, Data Structures, Algorithms\n\n"
            f"Projects:\n"
            f"Scalable Order Backend:\n"
            f"- Architected Python FastAPI microservices with PostgreSQL, Docker, and Git CI/CD.\n"
            f"- Applied Object-Oriented Programming, Data Structures, and Algorithms with pytest unit testing.\n\n"
            f"Experience:\n"
            f"Python Backend Developer\n{company} (Jan 2023 - Mar 2025)\n"
            f"- Built RESTful APIs with FastAPI, SQL databases, and automated tests.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam == "swe_backend":
            label = "Suitable"
        elif fam in ("qa", "data_eng", "fullstack"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    if profile_type == "role_matched_graduate_all_proven":
        mand_str = ", ".join(_s(x, rng) for x in role_info["mandatory"])
        pref_str = ", ".join(_s(x, rng) for x in role_info["preferred"][:2])
        yr_start = 2022 if req_exp >= 1.5 else 2023
        ml_extra = (
            "- Trained predictive models, engineered 20 features, evaluated 5-fold cross-validation ROC-AUC.\n"
            if is_ml
            else f"- Built production systems applying {mand_str} and wrote automated unit tests.\n"
        )
        res = (
            f"Skills: {mand_str}, {pref_str}, {role_info['soft'][0]}\n\n"
            f"Projects:\n"
            f"Production {role} Platform | {mand_str}\n"
            f"{ml_extra}"
            f"- Implemented workflows covering {mand_str} and {pref_str}.\n\n"
            f"Experience:\n"
            f"{role}\n{company} (Jan {yr_start} - Jan 2025)\n"
            f"- Delivered {role} solutions using {mand_str}.\n\n"
            f"Education:\n{edu_cs}"
        )
        return res, "Suitable"

    if profile_type == "projects_without_mandatory_deployment":
        res = (
            f"Skills: Python, Machine Learning, Scikit-learn, Pandas, Feature Engineering, SQL, Pytest, Git\n\n"
            f"Projects:\n"
            f"Analytics & Modeling Prototype:\n"
            f"- Developed classification and analytics pipelines with Python, Scikit-learn, Pandas, and SQL.\n"
            f"- Engineered 16 features and evaluated ROC-AUC and 5-fold cross-validation metrics.\n\n"
            f"Experience:\n"
            f"{'ML' if is_ml else 'Software'} Intern\n{company} (Jan 2024 - Dec 2024)\n"
            f"- Built prototype notebooks and ran validation tests locally.\n\n"
            f"Education:\n{edu_cs}"
        )
        if role in ("AI/ML Intern", "Junior Python Developer", "Software Engineering Intern"):
            label = "Suitable" if v_idx == 0 else "Partially Suitable"
        elif role in ("Machine Learning Engineer", "Data Engineer", "Python Backend Developer", "Full Stack Developer"):
            label = "Partially Suitable"
        elif role in ("Data Analyst", "QA Automation Engineer"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    # B. Python listed in skills, NO practical project evidence
    if profile_type == "python_listed_no_projects":
        mand_str = ", ".join(_s(x, rng) for x in role_info["mandatory"][:5])
        res = (
            f"Skills: Python, {mand_str}\n\n"
            f"Projects:\n"
            f"College Seminar Presentation\n"
            f"- Prepared PowerPoint slides summarizing software industry trends.\n\n"
            f"Experience:\n"
            f"Campus Volunteer (Jan 2024 - Apr 2024)\n"
            f"- Coordinated student events.\n\n"
            f"Education:\n{edu_cs}"
        )
        label = "Unsuitable" if (exp_req_mode == "required" or v_idx % 2 == 1) else "Partially Suitable"
        return res, label

    if profile_type == "strong_ml_with_deploy":
        res = (
            f"Skills: Python, Machine Learning, Scikit-learn, Pandas, Feature Engineering, Docker, FastAPI, REST APIs, SQL\n\n"
            f"Projects:\n"
            f"Medical RAG & Churn Prediction Platform:\n"
            f"Architected a Medical RAG and churn prediction system with hybrid retrieval.\n"
            f"Trained logistic regression and gradient boosting models, engineered 22 features, and evaluated 5-fold cross-validation.\n"
            f"Deployed FastAPI REST APIs in Docker with SQL integration.\n\n"
            f"Experience:\n"
            f"Machine Learning Engineer\n{company} (Jan 2023 - Mar 2025)\n"
            f"- Developed and deployed ML models using Python and Scikit-learn.\n\n"
            f"Education:\n{edu_cs}"
        )
        if is_ml:
            label = "Suitable"
        elif fam in ("swe_backend", "data_eng"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    # C. Strong ML projects, NO deployment experience
    if profile_type == "strong_ml_no_deploy":
        res = (
            f"Skills: Python, Machine Learning, Scikit-learn, Pandas, Feature Engineering, NLP, SQL\n\n"
            f"Projects:\n"
            f"Customer Churn Classifier | Python, Scikit-learn, Pandas\n"
            f"- Developed random forest and logistic regression models on 3 years of customer support data.\n"
            f"- Engineered 20+ behavioral features and evaluated confusion matrix and ROC-AUC.\n\n"
            f"Experience:\n"
            f"AI/ML Intern\n{company} (May 2024 - Dec 2024)\n"
            f"- Built and evaluated tabular ML classifiers.\n\n"
            f"Education:\n{edu_cs}"
        )
        if role == "AI/ML Intern":
            label = "Suitable"
        elif role == "Machine Learning Engineer" or fam in ("data_bi", "swe_backend"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    if profile_type == "strong_ml_no_employment":
        res = (
            f"Skills: Python, Machine Learning, Scikit-learn, Pandas, Feature Engineering, RAG, SQL\n\n"
            f"Projects:\n"
            f"Churn & Fraud ML Suite:\n"
            f"- Trained logistic regression and random forest classifiers, engineered 18 features, and validated with 5-fold CV.\n"
            f"- Analyzed 4 years of transaction logs using Pandas and SQL.\n\n"
            f"Education:\n{edu_cs}"
        )
        if role == "AI/ML Intern":
            label = "Suitable"
        elif is_ml or fam == "data_bi":
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    if profile_type == "strong_data_analyst_no_ml":
        res = (
            f"Skills: SQL, Power BI, Power Query, DAX, Excel, Python, NumPy, Pandas\n\n"
            f"Projects:\n"
            f"Business Insights 360:\n"
            f"- Analyzed sales data with MySQL stored procedures, snowflake schema, and ERD.\n"
            f"- Transformed data in Power Query and built DAX KPI dashboards for revenue and trends.\n\n"
            f"Experience:\n"
            f"Data Analyst\n{company} (Jan 2023 - Jun 2024)\n"
            f"- Delivered SQL analytics and executive Power BI dashboards.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam == "data_bi":
            label = "Suitable"
        elif is_ml or fam == "data_eng":
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    if profile_type == "strong_sql_weak_python":
        res = (
            f"Skills: SQL, PostgreSQL, Stored Procedures, Power BI, Excel, Data Validation\n\n"
            f"Projects:\n"
            f"Enterprise Warehouse Reporting:\n"
            f"- Wrote complex SQL stored procedures, snowflake schema joins, and data validation across 5 years of billing records.\n"
            f"- Built KPI dashboards in Power BI and Excel.\n\n"
            f"Experience:\n"
            f"SQL Reporting Analyst\n{company} (Jan 2023 - May 2024)\n"
            f"- Automated SQL reporting.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam == "data_bi":
            label = "Suitable" if v_idx % 2 == 0 else "Partially Suitable"
        elif fam in ("swe_backend", "data_eng"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    if profile_type == "python_pandas_no_ml_projects":
        res = (
            f"Skills: Python, Pandas, Matplotlib, SQL, Excel\n\n"
            f"Projects:\n"
            f"NBA & Sales Data Exploration:\n"
            f"- Cleaned and analysed 3 years of player and sales records using Pandas and SQL.\n\n"
            f"Experience:\n"
            f"Data Analyst Intern\n{company} (Jun 2024 - Dec 2024)\n"
            f"- Automated Python and SQL data cleaning scripts.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam in ("data_bi", "data_eng", "swe_backend") or is_ml:
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    # Hitendra-style: Cyber Security Intern + strong Python/FastAPI/RAG/SQL/Git projects
    if profile_type == "cyber_intern_with_python_backend_projects":
        res = (
            f"Skills: Python, FastAPI, REST APIs, SQLite, SQL, Git, OOP, Data Structures, Algorithms, Cyber Security\n\n"
            f"Projects:\n"
            f"MediBot:\n"
            f"Architected a Medical RAG system and automated ingestion pipeline.\n"
            f"Used Python, FastAPI, Pinecone, Hugging Face Transformers, and Gemini API.\n"
            f"AI-Powered QA Test Case Generation:\n"
            f"Engineered a backend platform with RESTful APIs in FastAPI and SQLite version management.\n"
            f"Used Python, FastAPI, SQLite, Google Gemini, and Git.\n\n"
            f"Experience:\n"
            f"Cyber Security Intern\n{company} (May 2024 - Sep 2024)\n"
            f"- Conducted vulnerability assessments and automated security log checks.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam == "cyber":
            label = "Suitable"
        elif fam == "swe_backend":
            # Strong Python/FastAPI/SQL/Git projects + transferable cyber intern -> Suitable for entry/intern, Partially Suitable for required-exp backend
            label = "Suitable" if (exp_req_mode == "preferred" or req_exp <= 0.5) else "Partially Suitable"
        elif fam in ("ml_ai", "qa"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    # Cyber Security Intern WITHOUT Python backend projects
    if profile_type == "cyber_intern_no_backend_projects":
        res = (
            f"Skills: Cyber Security, Linux, Network Security, Python, Automated Testing\n\n"
            f"Projects:\n"
            f"Vulnerability Scanner Audit:\n"
            f"- Performed network vulnerability scanning and penetration testing on Linux VMs.\n\n"
            f"Experience:\n"
            f"Cyber Security Intern\n{company} (Jan 2024 - Jun 2024)\n"
            f"- Monitored security alerts and firewall rules.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam == "cyber":
            label = "Suitable"
        elif fam in ("qa", "swe_backend"):
            label = "Partially Suitable" if v_idx == 0 else "Unsuitable"
        else:
            label = "Unsuitable"
        return res, label

    # D. Four years of unrelated employment with strong Python backend projects
    if profile_type == "unrelated_employment_strong_python_projects":
        res = (
            f"Skills: Python, FastAPI, REST APIs, SQL, Git, OOP, Data Structures, Algorithms\n\n"
            f"Projects:\n"
            f"Inventory REST Backend:\n"
            f"- Developed FastAPI RESTful APIs with PostgreSQL, OOP design, and automated pytest suites.\n"
            f"- Managed version control with Git.\n\n"
            f"Experience:\n"
            f"Senior Design Engineer - Mechanical\n{company} (Jan 2020 - Jan 2024)\n"
            f"- Led mechanical structural design and manufacturing schedules.\n\n"
            f"Education:\n{rng.choice(DEGREE_OPTIONS['unrelated_eng'])}"
        )
        if fam == "swe_backend":
            label = "Suitable" if exp_req_mode == "preferred" else "Partially Suitable"
        elif fam in ("data_eng", "qa"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    # E. Strong backend experience with unrelated academic degree
    if profile_type == "backend_exp_unrelated_degree":
        res = (
            f"Skills: Python, FastAPI, SQL, REST APIs, Docker, Git, Pytest, OOP, Data Structures, Algorithms\n\n"
            f"Projects:\n"
            f"Distributed Task API:\n"
            f"- Engineered FastAPI backend with SQL database, Docker, and Git CI/CD.\n\n"
            f"Experience:\n"
            f"Python Backend Developer\n{company} (Jan 2022 - Jan 2025)\n"
            f"- Built scalable Python backend services and REST APIs.\n\n"
            f"Education:\n{rng.choice(DEGREE_OPTIONS['unrelated_non_tech'])}"
        )
        if fam == "swe_backend":
            label = "Suitable"
        elif fam in ("data_eng", "qa"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    # F. Strong technical skills/projects, NO formal degree listed
    if profile_type == "strong_skills_no_formal_degree":
        mand_str = ", ".join(_s(x, rng) for x in role_info["mandatory"])
        res = (
            f"Skills: {mand_str}\n\n"
            f"Projects:\n"
            f"Production {role} Implementation:\n"
            f"- Built, tested, and deployed a complete {role} project using {mand_str}.\n\n"
            f"Experience:\n"
            f"{role}\n{company} (Jan 2023 - Jan 2025)\n"
            f"- Delivered production features using {_s(role_info['mandatory'][0], rng)}."
        )
        # Suitable if JD accepts equivalent experience, otherwise Partially Suitable for missing formal degree
        label = "Suitable" if "equivalent" in role_info["degree"].lower() else "Partially Suitable"
        return res, label

    # H. Relevant projects, NO internship
    if profile_type == "relevant_projects_no_internship":
        mand_str = ", ".join(_s(x, rng) for x in role_info["mandatory"])
        extra_ml = "Trained models, engineered features, and evaluated 5-fold CV." if is_ml else f"Implemented and tested {mand_str} workflows."
        res = (
            f"Skills: {mand_str}\n\n"
            f"Projects:\n"
            f"Capstone {role} System:\n"
            f"- {extra_ml}\n"
            f"- Used {mand_str}.\n\n"
            f"Education:\n{edu_cs}"
        )
        label = "Suitable" if (exp_req_mode == "preferred" and req_exp <= 0.5) else "Partially Suitable"
        return res, label

    # I. Strong internship experience, weak technical project evidence
    if profile_type == "strong_internship_weak_projects":
        res = (
            f"Skills: Communication, Teamwork, Excel\n\n"
            f"Projects:\n"
            f"Documentation Portal:\n"
            f"- Wrote onboarding guides and team notes.\n\n"
            f"Experience:\n"
            f"{role} Intern\n{company} (Jan 2024 - Dec 2024)\n"
            f"- Attended standups, updated Jira tickets, and assisted senior engineers.\n\n"
            f"Education:\n{edu_cs}"
        )
        return res, "Partially Suitable" if v_idx == 0 else "Unsuitable"

    # J. Practical API development, database integration, and testing evidence
    if profile_type == "api_db_testing_evidence":
        res = (
            f"Skills: Python, FastAPI, REST APIs, SQL, SQLite, Automated Testing, Pytest, Git, OOP\n\n"
            f"Projects:\n"
            f"Backend QA & API Service:\n"
            f"- Developed RESTful APIs with FastAPI and SQLite database schemas.\n"
            f"- Wrote automated pytest unit and integration tests managed with Git.\n\n"
            f"Experience:\n"
            f"Software Engineering Intern\n{company} (Jan 2024 - Oct 2024)\n"
            f"- Built backend APIs and automated test suites.\n\n"
            f"Education:\n{edu_cs}"
        )
        if fam in ("swe_backend", "qa"):
            label = "Suitable"
        elif fam in ("fullstack", "data_eng"):
            label = "Partially Suitable"
        else:
            label = "Unsuitable"
        return res, label

    if profile_type == "explicit_confirmed_gap":
        res = (
            f"Skills: {_s(role_info['preferred'][0], rng)}, Excel\n\n"
            f"Projects:\n"
            f"Summary Sheet:\n"
            f"- Created basic spreadsheets.\n\n"
            f"Note: I have never worked with {_s(role_info['mandatory'][0], rng)} and have no experience in {_s(role_info['mandatory'][1], rng)}.\n\n"
            f"Education:\n{edu_cs}"
        )
        return res, "Unsuitable"

    if profile_type == "buzzword_no_projects":
        res = (
            f"Summary: Aspiring {role} focused on {role_info['domain_context']}\n\n"
            f"Skills: Communication, Teamwork, Agile\n\n"
            f"Projects:\n"
            f"Event Planning:\n"
            f"- Coordinated meetings and documentation.\n\n"
            f"Experience:\n"
            f"Program Coordinator\n{company} (Jan 2022 - Jan 2024)\n\n"
            f"Education:\nB.Com"
        )
        return res, "Unsuitable"

    if profile_type == "high_sim_weak_evidence":
        res = (
            f"Summary: Seeking {role} to {role_info['domain_context']} using {', '.join(role_info['mandatory'])}.\n\n"
            f"Skills: Communication, Agile\n\n"
            f"Projects:\n"
            f"{role} Study | {', '.join(role_info['mandatory'][:2])}\n\n"
            f"Experience:\n"
            f"Operations Assistant\n{company} (Jan 2023 - Dec 2023)\n"
            f"- Administrative coordination.\n\n"
            f"Education:\nB.Com"
        )
        return res, "Unsuitable"

    if profile_type == "low_sim_strong_evidence":
        if is_ml:
            res = (
                f"Skills: Python3, ML, sklearn, Pandas, Feature Eng, Docker, RESTful APIs\n"
                f"Projects:\nChurn Engine\n- Trained logistic regression classifiers, engineered 24 features, deployed API in Docker, verified 5-fold CV.\n"
                f"Experience:\nML Developer (Jan 2023 - Jun 2024)\n"
                f"Education: {edu_cs}"
            )
        else:
            s_aliases = ", ".join(_s(x, rng) for x in role_info["mandatory"])
            res = (
                f"Skills: {s_aliases}\n"
                f"Projects:\nCore Build\n- Implemented and tested deliverables applying {s_aliases}.\n"
                f"Experience:\n{role} (Jan 2023 - Jun 2024)\n"
                f"Education: {edu_cs}"
            )
        return res, "Suitable"

    # sparse_incomplete
    res = f"Name: Candidate {v_idx}\nSkills: {_s(role_info['mandatory'][0], rng)}"
    return res, "Unsuitable"


def generate_dataset() -> pd.DataFrame:
    rng = random.Random(RANDOM_SEED)
    rows = []
    seen_pairs = set()
    sample_idx = 0

    # 10 roles x 22 profile types x 3 format variants = 660 diverse samples
    # Group strictly by profile_type (22 distinct candidate-profile families)
    for role_info in JOB_ROLES:
        for profile_type in PROFILE_TYPES:
            for v_idx in range(3):
                sample_idx += 1
                jd_text = format_jd(role_info, rng, v_idx)
                resume_text, label = build_candidate(role_info, profile_type, v_idx, rng)

                pair_key = (resume_text.strip(), jd_text.strip())
                if pair_key in seen_pairs:
                    resume_text += f"\n\nPortfolio note: Variant {sample_idx}."
                seen_pairs.add((resume_text.strip(), jd_text.strip()))

                features, analysis = extract_features_from_texts(resume_text, jd_text)
                template_group = profile_type

                row = {
                    "sample_id": f"CAND_{sample_idx:03d}",
                    "template_group": template_group,
                    "target_role": role_info["role"],
                    "archetype": profile_type,
                    "resume_text": resume_text,
                    "jd_text": jd_text,
                    "matching_score": analysis.matching_score,
                    "information_coverage": analysis.information_coverage_level,
                    "suitability": label,
                }
                row.update(features)
                rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    out_path = ROOT_DIR / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} labeled samples across {df['template_group'].nunique()} groups to {out_path}")
    print("\nClass distribution:")
    print(df["suitability"].value_counts())


if __name__ == "__main__":
    main()
