"""
Candidate Resume Analysis Module (Core Analysis Engine - Part B):
Extracts:
- Contextual Project Blocks (handling unbulleted lines, multiline bullets, PDF artifacts)
- Skills demonstrated in Projects / Work Experience (with section/project provenance)
- Listed-only skills vs. Explicit negative statements / confirmed gaps
- Practical ML, Backend, API, Database, Version Control, OOP/DSA, and Data Analysis evidence
- Separate Employment Experience, Internship Experience, Project Duration, and Dataset Coverage
- Educational qualification (completed vs pursuing) + academic disciplines + profile links
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Set

from src.config import KNOWN_SKILLS
from src.text_processor import (
    DATASET_COVERAGE_RE,
    clean_text,
    extract_comma_or_bullet_items,
    extract_dataset_coverage_years,
    extract_date_range_years,
    extract_degree_disciplines,
    extract_highest_degree,
    find_known_skills_in_text,
    is_degree_pursuing,
    normalize_skill,
    split_sentences_and_lines,
)

NEGATIVE_PATTERNS = [
    r"\bnever\s+(?:worked|used|applied|learned)\b",
    r"\bno\s+(?:prior\s+)?(?:experience|exposure|knowledge|background|familiarity)\s+(?:in|with|of)\b",
    r"\bnot\s+(?:worked|used|familiar|experienced)\s+(?:with|in)\b",
    r"\bhaven'?t\s+(?:worked|used)\b",
    r"\bhave\s+not\s+(?:worked|used)\b",
    r"\bdo\s+not\s+(?:know|have\s+experience)\b",
    r"\bdon'?t\s+(?:know|have\s+experience)\b",
    r"\black(?:s|ing)?\s+(?:experience|knowledge|skills?)\s+(?:in|with|of)\b",
    r"\bwithout\s+(?:any\s+)?experience\s+(?:in|with)\b",
]

GENERIC_NON_SKILL_WORDS = {
    "and", "or", "with", "for", "of", "in", "to", "by", "from", "through", "into",
    "skills", "skill", "technical", "analytical", "tools", "technologies", "libraries",
    "frameworks", "programming", "languages", "core", "competencies", "certifications",
    "certification", "certificates", "education", "experience", "projects", "summary",
    "profile", "objective", "achievements", "awards", "courses", "training",
    "experienced", "proficient", "strong", "expertise", "knowledge", "understanding",
    "approach", "cleaning", "modeling", "modelling", "wrangling", "analysis",
    "visualization", "audiences", "teams", "team", "work", "collaboratively",
    "communicate", "effectively", "insights", "recommendations", "business", "domain",
    "able", "quickly", "develop", "etc",
}

ACTION_VERB_RE = re.compile(
    r"\b(architected|built|developed|created|designed|implemented|trained|analyzed|analysed|"
    r"cleaned|wrangled|preprocessed|engineered|achieved|evaluated|predicted|"
    r"deployed|automated|used|utilized|applied|queried|wrote|generated|led|"
    r"worked on|forecasted|classified|modeled|modelled|connected|transformed|"
    r"established|published|incorporated|resolved|optimized|conducted|derived|presented|"
    r"integrated|managed|tested|orchestrated|maintained)\b",
    flags=re.IGNORECASE,
)

STARTS_WITH_ACTION_OR_TECH_RE = re.compile(
    r"^(architected|built|developed|created|designed|implemented|trained|analyzed|analysed|"
    r"cleaned|wrangled|preprocessed|engineered|achieved|evaluated|predicted|"
    r"deployed|automated|used|utilized|applied|queried|wrote|generated|led|"
    r"worked|forecasted|classified|modeled|modelled|connected|transformed|"
    r"established|published|incorporated|resolved|optimized|conducted|derived|presented|"
    r"integrated|managed|tested|orchestrated|maintained|"
    r"tech\s*stack|technologies|tools\s*used)\b",
    flags=re.IGNORECASE,
)

ML_CONTEXT_RE = re.compile(
    r"\b(machine learning|logistic regression|linear regression|random forest|"
    r"decision tree|gradient boosting|xgboost|lightgbm|k-means|clustering|"
    r"classification model|regression model|predictive model(?:ing|ling)?|"
    r"churn prediction|recommendation system|neural network|scikit-learn|sklearn|"
    r"pytorch|tensorflow|nlp model|classifier|medical rag|rag system|hybrid retrieval|"
    r"hugging face|transformers)\b",
    flags=re.IGNORECASE,
)

TRAINING_CONTEXT_RE = re.compile(
    r"\b(trained|developed (?:a |an )?(?:\w+\s+){0,3}model|built (?:a |an )?(?:\w+\s+){0,3}model|"
    r"logistic regression|random forest|decision tree|gradient boosting|"
    r"hyperparameter|model optimi[sz]ation|cross[\s\-]validation|train[\s/]test split|fine[\s\-]tun)\b",
    flags=re.IGNORECASE,
)

EVAL_METHODOLOGY_RE = re.compile(
    r"\b(cross[\s\-]validation|k[\s\-]fold|confusion matrix|roc[\s\-]?auc|"
    r"macro[\s\-]?f1|precision and recall|train[\s/]test split|validation set|held[\s\-]out)\b",
    flags=re.IGNORECASE,
)

EVAL_METRIC_RE = re.compile(
    r"\b(accuracy|f1[\s\-]?score|precision|recall|rmse|mae|r2|auc|model evaluation|evaluated model)\b",
    flags=re.IGNORECASE,
)

FEATURE_ENG_RE = re.compile(
    r"\b(feature engineering|engineered\s+(?:over\s+)?\d*\+?\s*(?:\w+\s+){0,2}features?|"
    r"built\s+(?:over\s+)?\d+\+?\s*(?:\w+\s+){0,2}features?|"
    r"created\s+(?:over\s+)?\d+\+?\s*(?:\w+\s+){0,2}features?|"
    r"feature selection|feature extraction|one[\s\-]hot encoding|tf[\s\-]idf)\b",
    flags=re.IGNORECASE,
)

DEPLOYMENT_RE = re.compile(
    r"\b(deployed\s+(?:to|on|using|via|the\s+(?:model|api|app|service|backend|pipeline))|"
    r"fastapi|flask|django|streamlit|rest\s*apis?|restful\s*apis?|docker|kubernetes|"
    r"aws|gcp|azure|ci/cd|endpoint)\b",
    flags=re.IGNORECASE,
)

BI_DEPLOYMENT_RE = re.compile(
    r"\b(power bi service|published\s+(?:a |the )?(?:report|dashboard)|"
    r"deployed\s+(?:the )?dashboard|tableau server|looker studio|"
    r"gateway setup|automatic data refresh|scheduled refresh)\b",
    flags=re.IGNORECASE,
)

DATA_ANALYSIS_RE = re.compile(
    r"\b(exploratory data analysis|eda|analysed|analyzed|data cleaning|data wrangling|"
    r"pandas|sql|power bi|tableau|matplotlib|seaborn|kpi|dashboard|stored procedures?|"
    r"power query|dax|snowflake schema|erd)\b",
    flags=re.IGNORECASE,
)

BACKEND_PROJECT_RE = re.compile(
    r"\b(backend|backend development|fastapi|flask|django|rest\s*apis?|restful\s*apis?|"
    r"endpoints?|microservices?|server[\s\-]side|web\s*api|ingestion pipeline|version management)\b",
    flags=re.IGNORECASE,
)

API_DEV_RE = re.compile(
    r"\b(rest\s*apis?|restful\s*apis?|fastapi|flask|django|endpoints?|api integration|gemini api)\b",
    flags=re.IGNORECASE,
)

DB_INTEGRATION_RE = re.compile(
    r"\b(sql|sqlite|mysql|postgresql|postgres|mongodb|redis|pinecone|vector database|"
    r"snowflake schema|erd|stored procedures?|database)\b",
    flags=re.IGNORECASE,
)


@dataclass
class ExperienceEntry:
    header: str
    duration_years: float
    text: str
    entry_type: str = "employment"
    duration_source: str = "date_range"


@dataclass
class ProjectBlock:
    header: str
    body_lines: List[str] = field(default_factory=list)
    duration_years: float = 0.0

    @property
    def full_text(self) -> str:
        return "\n".join([self.header] + self.body_lines).strip()

    @property
    def has_supporting_description(self) -> bool:
        if not self.body_lines:
            return bool(ACTION_VERB_RE.search(self.header)) and len(self.header.split()) >= 6
        return any(ACTION_VERB_RE.search(line) for line in self.body_lines)


@dataclass
class CandidateProfile:
    raw_text: str
    demonstrated_skills: Dict[str, List[str]] = field(default_factory=dict)
    listed_skills: Dict[str, List[str]] = field(default_factory=dict)
    skill_sources: Dict[str, str] = field(default_factory=dict)
    confirmed_gaps: Dict[str, List[str]] = field(default_factory=dict)
    adjacent_testing_evidence: List[str] = field(default_factory=list)
    profile_links: List[str] = field(default_factory=list)
    unfamiliar_skills: List[str] = field(default_factory=list)
    experience_years: float = 0.0
    internship_years: float = 0.0
    project_duration_years: float = 0.0
    dataset_coverage_years: float = 0.0
    dataset_coverage_evidence: str = ""
    experience_evidence: str = "Not mentioned"
    experience_evidence_quality: float = 0.0
    experience_entries: List[ExperienceEntry] = field(default_factory=list)
    internship_count: int = 0
    project_blocks: List[ProjectBlock] = field(default_factory=list)
    ml_project_evidence: bool = False
    ml_project_snippet: str = ""
    model_training_evidence: bool = False
    model_training_snippet: str = ""
    model_evaluation_evidence: bool = False
    evaluation_methodology_detail: str = "none"
    model_evaluation_snippet: str = ""
    feature_engineering_evidence: bool = False
    feature_engineering_snippet: str = ""
    deployment_evidence: bool = False
    deployment_snippet: str = ""
    bi_deployment_evidence: bool = False
    bi_deployment_snippet: str = ""
    data_analysis_evidence: bool = False
    data_analysis_snippet: str = ""
    backend_project_evidence: bool = False
    api_development_evidence: bool = False
    database_integration_evidence: bool = False
    version_control_evidence: bool = False
    oop_dsa_evidence: bool = False
    degree_level: int = 0
    degree_evidence: str = "Not mentioned"
    degree_disciplines: Set[str] = field(default_factory=set)
    degree_is_pursuing: bool = False
    has_projects_section: bool = False
    has_experience_section: bool = False
    has_skills_section: bool = False
    word_count: int = 0

    @property
    def all_positive_skills(self) -> Set[str]:
        return set(self.demonstrated_skills.keys()) | set(self.listed_skills.keys())


def _is_negative_sentence(sentence: str) -> bool:
    lower = sentence.lower()
    return any(re.search(pat, lower) for pat in NEGATIVE_PATTERNS)


def _detect_resume_section(line: str) -> str | None:
    stripped = line.strip()
    lower = stripped.lower().strip(" :-")
    words = lower.split()

    if lower.startswith(("skills:", "technical skills:", "core skills:", "tech stack:")):
        return "skills"
    if lower.startswith(("summary:", "objective:")):
        return "summary"

    if len(words) > 4 or "," in stripped or "." in stripped:
        return None

    if any(k in lower for k in ["project experience", "projects", "academic projects", "personal projects", "key projects"]):
        return "projects"
    if any(k in lower for k in ["certifications", "certification", "certificates", "awards", "achievements"]):
        return "certifications"
    if any(k in lower for k in ["education", "academic background", "qualification", "qualifications"]):
        return "education"
    if any(k in lower for k in ["professional experience", "work experience", "experience", "employment", "internship", "internships", "work history"]):
        return "experience"
    if lower in {"skills", "technical skills", "core skills", "tools & technologies", "tech stack", "key skills", "core competencies"}:
        return "skills"
    if lower in {"summary", "profile", "objective", "about", "about me"}:
        return "summary"
    return None


def _is_valid_unfamiliar_skill(raw_token: str) -> bool:
    tok = raw_token.strip(" .-:()")
    if not tok or len(tok) < 2 or len(tok) > 35:
        return False
    words = re.findall(r"[a-zA-Z0-9\+\#\.\-]+", tok.lower())
    if not words or len(words) > 3:
        return False
    if tok.isupper() and len(tok) > 5 and tok.lower() in GENERIC_NON_SKILL_WORDS:
        return False
    if any(w in GENERIC_NON_SKILL_WORDS for w in words):
        return False
    if all(w.isdigit() for w in words):
        return False
    return True


def _looks_like_new_project_header(line: str, current: ProjectBlock | None) -> bool:
    """
    Distinguish a new project header (e.g., 'MediBot:', 'AI-Powered QA Test Case Generation:',
    'Customer Churn Prediction Model | Python, SQL') from unbulleted body sentences
    (e.g., 'Architected a Medical RAG system.', 'Used Python, FastAPI, SQLite, and Git.').
    """
    if line.startswith(("-", "*", "•")):
        return False
    clean_line = line.strip()
    if STARTS_WITH_ACTION_OR_TECH_RE.search(clean_line):
        return False
    if clean_line.endswith(":"):
        return True
    if "|" in clean_line or "@" in clean_line or "Challenge" in clean_line:
        return True
    # Short title-like line without ending period (and not a continuation of a sentence)
    if not clean_line.endswith(".") and len(clean_line.split()) <= 10 and not ACTION_VERB_RE.search(clean_line):
        return True
    return current is None


def _extract_project_blocks(cleaned_text: str) -> List[ProjectBlock]:
    """
    Group project entries (header + optional subtitle + bulleted OR unbulleted action lines).
    Handles PDF extraction artifacts where bullets are missing.
    """
    blocks: List[ProjectBlock] = []
    section = "general"
    current: ProjectBlock | None = None

    def flush():
        nonlocal current
        if current is not None:
            blocks.append(current)
            current = None

    for raw_line in cleaned_text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        detected = _detect_resume_section(line)
        if detected:
            flush()
            section = detected
            if ":" not in line:
                continue

        if _is_negative_sentence(line) or line.lower().startswith(("note:", "disclaimer:", "limitation:")):
            flush()
            continue

        if section == "projects":
            is_bullet = line.startswith(("-", "*", "•"))
            clean_line = line.lstrip("-*• ").strip()
            if not is_bullet and _looks_like_new_project_header(line, current):
                # Merge subtitle line only if current block has 0 body lines and isn't already ending with ':'
                if (
                    current is not None
                    and not current.body_lines
                    and not current.header.rstrip().endswith(":")
                    and len(current.header.splitlines()) == 1
                ):
                    current.header = f"{current.header} | {clean_line}"
                    if current.duration_years == 0.0:
                        current.duration_years = extract_date_range_years(clean_line, allow_year_only=False) or 0.0
                else:
                    flush()
                    proj_dur = extract_date_range_years(clean_line, allow_year_only=False) or 0.0
                    current = ProjectBlock(header=clean_line, duration_years=proj_dur)
            else:
                if current is None:
                    current = ProjectBlock(header=clean_line)
                else:
                    current.body_lines.append(clean_line)
        elif section == "general":
            clean_line = line.lstrip("-*• ").strip()
            if (
                not _is_negative_sentence(clean_line)
                and ACTION_VERB_RE.search(clean_line)
                and not clean_line.lower().startswith(("skills:", "summary:"))
            ):
                if not re.search(r"\b(intern|internship|years? experience|months? experience)\b", clean_line.lower()):
                    blocks.append(ProjectBlock(header=clean_line, body_lines=[clean_line]))

    flush()
    return blocks


def _extract_experience_entries(cleaned_text: str) -> tuple[List[ExperienceEntry], int]:
    entries: List[ExperienceEntry] = []
    internship_mentions_without_dates = 0
    section = "general"
    current_lines: List[str] = []
    current_header = ""
    current_dur = 0.0
    current_source = "date_range"

    def flush_entry():
        nonlocal current_lines, current_header, current_dur, current_source
        if current_dur > 0 and current_lines:
            joined = "\n".join(current_lines)
            e_type = "internship" if re.search(r"\bintern(ship)?\b", joined.lower()) else "employment"
            entries.append(
                ExperienceEntry(
                    header=current_header or current_lines[0],
                    duration_years=round(current_dur, 2),
                    text=joined,
                    entry_type=e_type,
                    duration_source=current_source,
                )
            )
        current_lines = []
        current_header = ""
        current_dur = 0.0
        current_source = "date_range"

    for raw_line in cleaned_text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        detected = _detect_resume_section(line)
        if detected:
            flush_entry()
            section = detected
            if ":" not in line:
                continue

        if section in ("education", "certifications", "projects", "skills"):
            continue

        scrubbed = DATASET_COVERAGE_RE.sub(" ", line)
        range_yrs = extract_date_range_years(scrubbed, allow_year_only=(section == "experience"))
        explicit_yrs = None
        if not _is_negative_sentence(line) and not re.search(r"\bno experience|0 years|fresher\b", scrubbed.lower()):
            m_yr = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", scrubbed.lower())
            m_mo = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:months?|mos?)\b", scrubbed.lower())
            if m_yr:
                val = float(m_yr.group(1))
                if 0 < val <= 40:
                    explicit_yrs = val
            elif m_mo:
                val = float(m_mo.group(1)) / 12.0
                if 0 < val <= 10:
                    explicit_yrs = round(val, 2)

        dur_found = range_yrs if range_yrs is not None else explicit_yrs
        src_found = "date_range" if range_yrs is not None else "explicit_duration"

        if section == "experience":
            if dur_found is not None:
                if current_dur > 0 and current_lines and not line.startswith("-"):
                    flush_entry()
                if current_dur == 0:
                    current_dur = dur_found
                    current_source = src_found
                if not current_header:
                    current_header = " | ".join(current_lines[-1:] + [line]) if current_lines else line
            elif re.search(r"\bintern(ship|ships)?\b", line.lower()):
                internship_mentions_without_dates += 1
            current_lines.append(line)
        elif dur_found is not None:
            e_type = "internship" if re.search(r"\bintern(ship)?\b", line.lower()) else "employment"
            entries.append(
                ExperienceEntry(
                    header=line,
                    duration_years=round(dur_found, 2),
                    text=line,
                    entry_type=e_type,
                    duration_source=src_found,
                )
            )
        elif re.search(r"\b(intern|internship|internships)\b", line.lower()) and not _is_negative_sentence(line):
            num_interns = 2 if re.search(r"\b(two|2)\s+(?:\w+\s+){0,2}internships\b", line.lower()) else 1
            internship_mentions_without_dates += num_interns
            entries.append(
                ExperienceEntry(
                    header=line,
                    duration_years=0.0,
                    text=line,
                    entry_type="internship",
                    duration_source="unquantified_mention",
                )
            )

    flush_entry()
    return entries, internship_mentions_without_dates


def parse_resume(resume_text: str) -> CandidateProfile:
    """
    Parse a candidate resume into evidence-verified skills, section/project provenance,
    ML/Backend/API/DB/Git/OOP signals, separate employment vs. dataset coverage durations, and education.
    """
    cleaned = clean_text(resume_text)
    if not cleaned:
        return CandidateProfile(raw_text="")

    demonstrated: Dict[str, List[str]] = {}
    listed: Dict[str, List[str]] = {}
    skill_sources: Dict[str, str] = {}
    confirmed_gaps: Dict[str, List[str]] = {}
    adjacent_testing: List[str] = []
    profile_links: List[str] = []
    unfamiliar: List[str] = []

    for url_match in re.findall(r"https?://(?:www\.)?(?:github|gitlab)\.com/[^\s|;,]+", cleaned, flags=re.IGNORECASE):
        if url_match not in profile_links:
            profile_links.append(url_match)

    project_blocks = _extract_project_blocks(cleaned)
    supported_project_clauses: Set[str] = set()

    for block in project_blocks:
        short_name = block.header.split("|")[0].strip(" :")[:65]
        if block.has_supporting_description:
            for sent in split_sentences_and_lines(block.full_text):
                if _is_negative_sentence(sent):
                    continue
                supported_project_clauses.add(sent)
                for skill in find_known_skills_in_text(sent, allow_bare_testing=False):
                    demonstrated.setdefault(skill, []).append(sent)
                    skill_sources.setdefault(skill, f"Project: {short_name}")
            ev_fallback = block.body_lines[0] if block.body_lines else block.header
            if not _is_negative_sentence(block.header):
                for skill in find_known_skills_in_text(block.header, allow_bare_testing=False):
                    demonstrated.setdefault(skill, []).append(ev_fallback)
                    skill_sources.setdefault(skill, f"Project: {short_name}")
        else:
            for line in [block.header] + block.body_lines:
                if _is_negative_sentence(line):
                    continue
                for skill in find_known_skills_in_text(line, allow_bare_testing=False):
                    listed.setdefault(skill, []).append(f"Project title/list without supporting detail: {line}")
                    skill_sources.setdefault(skill, f"Project Header (No Detail): {short_name}")

    section = "general"
    has_projects = bool(project_blocks)
    has_experience = False
    has_skills = False

    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        detected = _detect_resume_section(line)
        if detected:
            section = detected
            if detected == "projects":
                has_projects = True
            elif detected == "experience":
                has_experience = True
            elif detected == "skills":
                has_skills = True
            if ":" not in line:
                continue

        clauses = split_sentences_and_lines(line)
        for clause in clauses:
            if re.search(r"\b(user acceptance testing|uat|a/b split testing|data validation)\b", clause.lower()):
                if clause not in adjacent_testing:
                    adjacent_testing.append(clause)

            found_known = find_known_skills_in_text(
                clause,
                allow_bare_testing=(section == "skills"),
            )

            if _is_negative_sentence(clause):
                for skill in found_known:
                    confirmed_gaps.setdefault(skill, []).append(clause)
                    skill_sources[skill] = f"Section: {section.title()}"
                neg_unfamiliar = re.findall(
                    r"(?:worked with|used|experience (?:in|with)|familiar with|know)\s+([a-zA-Z0-9\+\#\.\-]{2,25})",
                    clause.lower(),
                )
                for tok in neg_unfamiliar:
                    norm = normalize_skill(tok)
                    if norm and norm not in confirmed_gaps and norm not in {"any", "it", "this", "that", "them"}:
                        confirmed_gaps.setdefault(norm, []).append(clause)
                        skill_sources[norm] = f"Section: {section.title()}"
                continue

            if section == "experience" and ACTION_VERB_RE.search(clause):
                has_experience = True
                for skill in found_known:
                    demonstrated.setdefault(skill, []).append(clause)
                    skill_sources.setdefault(skill, "Professional Experience")
            elif section in ("projects", "general") and clause in supported_project_clauses:
                for skill in found_known:
                    demonstrated.setdefault(skill, []).append(clause)
                    skill_sources.setdefault(skill, "Project Experience")
            else:
                for skill in found_known:
                    if skill not in demonstrated:
                        listed.setdefault(skill, []).append(clause)
                        skill_sources.setdefault(skill, f"{section.title()} Section" if section != "general" else "Profile")

            if section == "skills" or line.lower().startswith(("skills:", "technical skills:", "tools:")):
                has_skills = True
                tokens = extract_comma_or_bullet_items(clause)
                for tok in tokens:
                    if not _is_valid_unfamiliar_skill(tok):
                        continue
                    norm = normalize_skill(tok)
                    if not norm or norm in KNOWN_SKILLS:
                        continue
                    if not find_known_skills_in_text(tok):
                        if tok.strip() not in unfamiliar:
                            unfamiliar.append(tok.strip())
                        listed.setdefault(norm, []).append(clause)
                        skill_sources.setdefault(norm, "Skills Section")

    if unfamiliar:
        all_clauses = split_sentences_and_lines(cleaned)
        for raw_u in unfamiliar:
            norm_u = normalize_skill(raw_u)
            pat = rf"(?<![a-z0-9]){re.escape(norm_u)}(?![a-z0-9])"
            for clause in all_clauses:
                if clause.lower().startswith(("skills:", "technical skills:", "tools:", "analytical tools:", "programming languages:")):
                    continue
                if _is_negative_sentence(clause):
                    continue
                if ACTION_VERB_RE.search(clause) and re.search(pat, clause.lower()):
                    demonstrated.setdefault(norm_u, []).append(clause)
                    skill_sources.setdefault(norm_u, "Project / Work Experience")

    # Contextual capability signals extracted from supported projects & work experience
    ml_project_ev = False
    ml_project_snip = ""
    training_ev = False
    training_snip = ""
    eval_ev = False
    eval_detail = "none"
    eval_snip = ""
    fe_ev = False
    fe_snip = ""
    deploy_ev = False
    deploy_snip = ""
    bi_deploy_ev = False
    bi_deploy_snip = ""
    da_ev = False
    da_snip = ""
    backend_ev = False
    api_ev = False
    db_ev = False

    practical_texts: List[str] = [b.full_text for b in project_blocks if b.has_supporting_description]
    exp_entries, unquant_interns = _extract_experience_entries(cleaned)
    for entry in exp_entries:
        if ACTION_VERB_RE.search(entry.text):
            practical_texts.append(entry.text)

    for block_text in practical_texts:
        for sent in split_sentences_and_lines(block_text):
            if _is_negative_sentence(sent):
                continue
            if not ml_project_ev and ML_CONTEXT_RE.search(sent) and (ACTION_VERB_RE.search(sent) or len(sent.split()) >= 5):
                ml_project_ev = True
                ml_project_snip = sent
                demonstrated.setdefault("machine learning", []).append(sent)
                skill_sources.setdefault("machine learning", "Project Experience")
            if not training_ev and TRAINING_CONTEXT_RE.search(sent):
                training_ev = True
                training_snip = sent
            if EVAL_METHODOLOGY_RE.search(sent):
                eval_ev = True
                eval_detail = "documented_methodology"
                eval_snip = sent
                demonstrated.setdefault("model evaluation", []).append(sent)
                skill_sources.setdefault("model evaluation", "Project Experience")
            elif EVAL_METRIC_RE.search(sent) and eval_detail == "none":
                eval_ev = True
                eval_detail = "metric_only"
                eval_snip = sent
                demonstrated.setdefault("model evaluation", []).append(sent)
                skill_sources.setdefault("model evaluation", "Project Experience")
            if not fe_ev and FEATURE_ENG_RE.search(sent):
                fe_ev = True
                fe_snip = sent
                demonstrated.setdefault("feature engineering", []).append(sent)
                skill_sources.setdefault("feature engineering", "Project Experience")
            if not bi_deploy_ev and BI_DEPLOYMENT_RE.search(sent):
                bi_deploy_ev = True
                bi_deploy_snip = sent
            if not deploy_ev and DEPLOYMENT_RE.search(sent) and not BI_DEPLOYMENT_RE.search(sent):
                deploy_ev = True
                deploy_snip = sent
            if not da_ev and DATA_ANALYSIS_RE.search(sent):
                da_ev = True
                da_snip = sent
            if not backend_ev and BACKEND_PROJECT_RE.search(sent):
                backend_ev = True
            if not api_ev and API_DEV_RE.search(sent):
                api_ev = True
            if not db_ev and DB_INTEGRATION_RE.search(sent):
                db_ev = True

    for block in project_blocks:
        if block.has_supporting_description and not ml_project_ev:
            if ML_CONTEXT_RE.search(block.full_text):
                ml_project_ev = True
                ml_project_snip = block.body_lines[0] if block.body_lines else block.header
                demonstrated.setdefault("machine learning", []).append(ml_project_snip)
                skill_sources.setdefault("machine learning", f"Project: {block.header.split('|')[0].strip()[:50]}")

    for s in list(demonstrated.keys()):
        if s in listed:
            del listed[s]

    for gap_skill in list(confirmed_gaps.keys()):
        if gap_skill in listed and gap_skill not in demonstrated:
            del listed[gap_skill]

    vc_ev = "git" in demonstrated
    oop_dsa_ev = bool({"object-oriented programming", "data structures", "algorithms"} & set(demonstrated.keys()))

    emp_years = round(sum(e.duration_years for e in exp_entries if e.entry_type == "employment"), 2)
    intern_years = round(sum(e.duration_years for e in exp_entries if e.entry_type == "internship"), 2)
    total_exp_years = round(emp_years + intern_years, 2)
    proj_dur_years = round(sum(b.duration_years for b in project_blocks), 2)
    dataset_cov_years, dataset_cov_snip = extract_dataset_coverage_years(cleaned)

    intern_entries_count = sum(1 for e in exp_entries if e.entry_type == "internship")
    internship_count = max(intern_entries_count, unquant_interns)

    quantified_entries = [e for e in exp_entries if e.duration_years > 0]
    if any(e.duration_source == "date_range" for e in quantified_entries):
        exp_quality = 1.0
    elif quantified_entries:
        exp_quality = 0.7
    elif exp_entries or internship_count > 0:
        exp_quality = 0.35
    else:
        exp_quality = 0.0

    if quantified_entries:
        exp_evidence = "; ".join(f"{e.header} (~{e.duration_years:.1f} yrs)" for e in quantified_entries)
    elif exp_entries:
        exp_evidence = "; ".join(f"{e.header} (dates/duration not specified)" for e in exp_entries)
    else:
        exp_evidence = "No employment or internship dates specified"

    deg_level, deg_evidence = extract_highest_degree(cleaned)
    deg_disciplines = extract_degree_disciplines(deg_evidence if deg_level > 0 else cleaned)
    deg_pursuing = is_degree_pursuing(deg_evidence)
    words = re.findall(r"\b\w+\b", cleaned)

    return CandidateProfile(
        raw_text=cleaned,
        demonstrated_skills=demonstrated,
        listed_skills=listed,
        skill_sources=skill_sources,
        confirmed_gaps=confirmed_gaps,
        adjacent_testing_evidence=adjacent_testing,
        profile_links=profile_links,
        unfamiliar_skills=unfamiliar,
        experience_years=total_exp_years,
        internship_years=intern_years,
        project_duration_years=proj_dur_years,
        dataset_coverage_years=dataset_cov_years,
        dataset_coverage_evidence=dataset_cov_snip,
        experience_evidence=exp_evidence,
        experience_evidence_quality=exp_quality,
        experience_entries=exp_entries,
        internship_count=internship_count,
        project_blocks=project_blocks,
        ml_project_evidence=ml_project_ev,
        ml_project_snippet=ml_project_snip,
        model_training_evidence=training_ev,
        model_training_snippet=training_snip,
        model_evaluation_evidence=eval_ev,
        evaluation_methodology_detail=eval_detail,
        model_evaluation_snippet=eval_snip,
        feature_engineering_evidence=fe_ev,
        feature_engineering_snippet=fe_snip,
        deployment_evidence=deploy_ev,
        deployment_snippet=deploy_snip,
        bi_deployment_evidence=bi_deploy_ev,
        bi_deployment_snippet=bi_deploy_snip,
        data_analysis_evidence=da_ev,
        data_analysis_snippet=da_snip,
        backend_project_evidence=backend_ev,
        api_development_evidence=api_ev,
        database_integration_evidence=db_ev,
        version_control_evidence=vc_ev,
        oop_dsa_evidence=oop_dsa_ev,
        degree_level=deg_level,
        degree_evidence=deg_evidence,
        degree_disciplines=deg_disciplines,
        degree_is_pursuing=deg_pursuing,
        has_projects_section=has_projects,
        has_experience_section=has_experience or bool(quantified_entries),
        has_skills_section=has_skills,
        word_count=len(words),
    )
