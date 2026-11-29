"""
Central configuration for SkillLens:
- Skill alias normalization dictionary (handles unseen synonyms/abbreviations)
- Known skill vocabulary (used to detect genuinely unfamiliar/unseen skills)
- Soft/transferable skill separation
- Education degree hierarchy & accepted discipline matching
- Documented, transparent matching score weights (separate from ML probabilities)
"""

# 1. Skill Normalization Dictionary (lowercase keys -> canonical lowercase skill)
SKILL_ALIASES = {
    # Programming languages & CS fundamentals
    "python programming": "python",
    "python3": "python",
    "py": "python",
    "structured query language": "sql",
    "mysql": "sql",
    "postgresql": "sql",
    "postgres": "sql",
    "sqlite": "sql",
    "tsql": "sql",
    "t-sql": "sql",
    "javascript": "javascript",
    "js": "javascript",
    "ecmascript": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "c++": "cpp",
    "cplusplus": "cpp",
    "java programming": "java",
    "r programming": "r",
    "r language": "r",
    "oop": "object-oriented programming",
    "object oriented programming": "object-oriented programming",
    "dsa": "data structures",
    "data structures and algorithms": "data structures",
    "algorithm": "algorithms",

    # SQL / Database Concepts
    "stored procedure": "stored procedures",
    "snowflake schema": "snowflake schema",
    "entity relationship diagram": "erd",
    "entity-relationship diagram": "erd",
    "cte": "ctes",
    "common table expression": "ctes",
    "common table expressions": "ctes",
    "window function": "window functions",
    "subquery": "subqueries",
    "nested queries": "subqueries",
    "joins": "sql joins",
    "inner join": "sql joins",
    "left join": "sql joins",
    "vector database": "pinecone",
    "vector databases": "pinecone",
    "databases": "sql",
    "relational databases": "sql",
    "apis": "rest apis",
    "api integration": "rest apis",
    "application deployment": "docker",

    # Data, BI & AI / ML / RAG
    "ml": "machine learning",
    "machine-learning": "machine learning",
    "predictive modelling": "machine learning",
    "predictive modeling": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "seaborne": "seaborn",
    "tf": "tensorflow",
    "torch": "pytorch",
    "eda": "exploratory data analysis",
    "feature eng": "feature engineering",
    "model eval": "model evaluation",
    "stats": "statistics",
    "statistical analysis": "statistics",
    "statistical approach": "statistics",
    "data viz": "data visualization",
    "visualization": "data visualization",
    "powerbi": "power bi",
    "ms power bi": "power bi",
    "microsoft power bi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "spreadsheets": "excel",
    "pivot table": "pivot tables",
    "dax measures": "dax",
    "dax calculated columns": "dax",
    "calculated columns and measures": "dax",
    "calculated columns": "dax",
    "data modelling": "data modeling",
    "data model": "data modeling",
    "transformed data": "data transformation",
    "transform data": "data transformation",
    "data transformations": "data transformation",
    "data wrangling": "data cleaning",
    "validated data": "data validation",
    "benchmark validation": "data validation",
    "data analytics": "data analysis",
    "data exploration": "data analysis",
    "analyzing data": "data analysis",
    "analyze data": "data analysis",
    "analyse data": "data analysis",
    "analysing data": "data analysis",
    "interactive dashboard": "interactive dashboards",
    "dynamic dashboard": "interactive dashboards",
    "dynamic dashboards": "interactive dashboards",
    "executive dashboard": "interactive dashboards",
    "power bi dashboard": "interactive dashboards",
    "dashboards": "interactive dashboards",
    "dashboard": "interactive dashboards",
    "kpi": "kpi reporting",
    "kpis": "kpi reporting",
    "kpi's": "kpi reporting",
    "kpi dashboards": "kpi reporting",
    "key metrics": "kpi reporting",
    "trend": "trend analysis",
    "trends": "trend analysis",
    "seasonality": "trend analysis",
    "trends and seasonality": "trend analysis",
    "stakeholder reporting": "business reporting",
    "executive reporting": "business reporting",
    "reports to stakeholders": "business reporting",
    "generated valuable reports": "business reporting",
    "published a report": "business reporting",
    "sales analysis": "sales analytics",
    "analyzed sales data": "sales analytics",
    "analysed sales data": "sales analytics",
    "revenue insights": "revenue analysis",
    "revenue trends": "revenue analysis",
    "revenue dashboard": "revenue analysis",
    "revenue metrics": "revenue analysis",
    "genai": "generative ai",
    "llms": "large language models",
    "llm": "large language models",
    "retrieval augmented generation": "rag",
    "retrieval-augmented generation": "rag",
    "hybrid retrieval": "rag",
    "hugging face": "hugging face transformers",
    "transformers": "hugging face transformers",
    "google gemini": "gemini api",

    # Web, Backend & DevOps
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "fastapi": "fastapi",
    "rest api": "rest apis",
    "restful apis": "rest apis",
    "restful api": "rest apis",
    "apis": "rest apis",
    "html5": "html",
    "css3": "css",
    "git version control": "git",
    "git workflow": "git",
    "version control": "git",
    "docker containers": "docker",
    "k8s": "kubernetes",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "backend": "backend development",
    "backend platform": "backend development",
    "backend services": "backend development",

    # Engineering / Testing / Security / Data Engineering
    "unit testing": "testing",
    "unit tests": "testing",
    "automated testing": "testing",
    "software testing": "testing",
    "pytest": "testing",
    "test case generation": "testing",
    "etl pipelines": "etl",
    "extract transform load": "etl",
    "apache spark": "spark",
    "pyspark": "spark",
    "data warehousing": "data warehouse",
    "cybersecurity": "cyber security",
    "network security": "cyber security",
    "vulnerability assessment": "cyber security",
    "penetration testing": "cyber security",

    # Soft / Transferable
    "problem-solving": "problem solving",
    "analytical thinking": "problem solving",
    "team work": "teamwork",
    "collaborate": "teamwork",
    "collaboratively": "teamwork",
    "work collaboratively": "teamwork",
    "cross-functional teams": "teamwork",
    "cross functional teams": "teamwork",
    "team collaboration": "teamwork",
    "team player": "teamwork",
    "managed a team": "teamwork",
    "communicate insights": "communication",
    "effectively communicate": "communication",
    "communication skills": "communication",
}

# 2. Known canonical skills vocabulary.
KNOWN_SKILLS = {
    "python", "sql", "javascript", "typescript", "java", "cpp", "r",
    "object-oriented programming", "data structures", "algorithms",
    "stored procedures", "snowflake schema", "erd", "ctes", "window functions",
    "subqueries", "sql joins", "pinecone",
    "machine learning", "deep learning", "natural language processing",
    "computer vision", "scikit-learn", "tensorflow", "pytorch", "pandas",
    "numpy", "matplotlib", "seaborn", "statistics", "exploratory data analysis",
    "feature engineering", "model evaluation", "data visualization", "power bi",
    "power query", "dax", "time intelligence", "data modeling",
    "data transformation", "data validation", "data cleaning", "data analysis",
    "interactive dashboards", "kpi reporting", "trend analysis",
    "business reporting", "sales analytics", "revenue analysis",
    "generative ai", "large language models", "rag",
    "hugging face transformers", "gemini api",
    "tableau", "excel", "pivot tables",
    "streamlit", "flask", "django", "fastapi", "backend development",
    "react", "node.js", "html", "css",
    "rest apis", "git", "linux", "docker", "kubernetes", "aws", "gcp", "azure",
    "ci/cd", "testing", "selenium", "etl", "spark", "airflow", "data warehouse",
    "cyber security",
    "communication", "problem solving", "agile", "teamwork", "adaptability",
    "mongodb", "redis",
}

# Soft / transferable skills
SOFT_SKILLS = {"communication", "problem solving", "agile", "teamwork", "adaptability"}

# ML / AI modeling core vs general analytical / BI skills
ML_SPECIFIC_SKILLS = {
    "machine learning", "deep learning", "natural language processing",
    "computer vision", "scikit-learn", "tensorflow", "pytorch",
    "feature engineering", "model evaluation", "generative ai",
    "large language models", "rag", "hugging face transformers",
    "gemini api", "pinecone",
}

GENERAL_ANALYTICAL_SKILLS = {
    "sql", "pandas", "numpy", "matplotlib", "seaborn", "statistics",
    "exploratory data analysis", "data visualization", "power bi",
    "power query", "dax", "time intelligence", "data modeling",
    "data transformation", "data validation", "data cleaning", "data analysis",
    "interactive dashboards", "kpi reporting", "trend analysis",
    "business reporting", "sales analytics", "revenue analysis",
    "tableau", "excel", "pivot tables", "etl", "spark", "airflow",
    "data warehouse", "stored procedures", "snowflake schema", "erd",
    "ctes", "window functions", "subqueries", "sql joins",
}

# 3. Education degree ranking (higher = more advanced)
DEGREE_LEVELS = {
    "none": 0,
    "diploma": 1,
    "associate": 1,
    "bachelor": 2,
    "master": 3,
    "phd": 4,
}

DEGREE_PATTERNS = {
    4: [r"\bph\.?d\b", r"\bdoctorate\b", r"\bdoctoral\b"],
    3: [
        r"\bmaster'?s?\b", r"\bm\.?tech\b", r"\bm\.?sc\b", r"\bm\.?s\.?\b",
        r"\bmba\b", r"\bmca\b", r"\bm\.?e\.?\b", r"\bpostgraduate\b",
    ],
    2: [
        r"\bbachelor'?s?\b", r"\bb\.?tech\b", r"\bb\.?e\.?\b", r"\bb\.?sc\b",
        r"\bb\.?s\.?\b", r"\bbca\b", r"\bb\.?com\b", r"\bundergraduate\b",
        r"\bgraduate degree\b",
    ],
    1: [r"\bdiploma\b", r"\bassociate'?s?\b"],
}

DEGREE_DISCIPLINES = {
    "engineering": [r"\bengineering\b", r"\bb\.?e\.?\b", r"\bb\.?tech\b", r"\bm\.?tech\b", r"\bm\.?e\.?\b", r"\bmechanical\b", r"\belectrical\b", r"\bcivil\b", r"\belectronics\b"],
    "computer science": [r"\bcomputer science\b", r"\bcse\b", r"\bcs\b", r"\binformation technology\b", r"\bit\b", r"\bsoftware\b", r"\bbca\b", r"\bmca\b"],
    "data science": [r"\bdata science\b", r"\bdata analytics\b", r"\banalytics\b", r"\bartificial intelligence\b", r"\bmachine learning\b"],
    "mathematics": [r"\bmathematics\b", r"\bmath\b", r"\bmaths\b", r"\bapplied math\b"],
    "statistics": [r"\bstatistics\b", r"\bstatistical\b"],
    "commerce": [r"\bb\.?com\b", r"\bmba\b", r"\bfinance\b", r"\beconomics\b", r"\bbusiness\b"],
}

STEM_QUANT_DISCIPLINES = {"engineering", "computer science", "data science", "mathematics", "statistics"}

# 4. Documented Matching Score Rubric (0 to 100)
SCORE_WEIGHTS = {
    "mandatory_skills": 45.0,
    "preferred_skills": 20.0,
    "experience": 15.0,
    "qualification": 10.0,
    "text_similarity": 10.0,
}

SOFT_SKILL_COVERAGE_WEIGHT = 0.35
ADJACENT_TESTING_CREDIT = 0.40
CORE_MANDATORY_GATE = 0.50

# 5. Suitability class labels (ordered for consistency)
SUITABILITY_LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]
