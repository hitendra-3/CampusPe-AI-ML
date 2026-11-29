"""
Evidence & Reliability Engine (Core Analysis Engine - Part C):
Combines parsed JobRequirements and CandidateProfile to produce:
1. Skill-by-skill evidence table (Status, Section/Project, Quote, Reason)
2. Unfamiliar multi-word JD skill matching across supported project descriptions
3. Three-way Experience Separation:
   - Total professional/internship experience
   - Direct role-relevant experience
   - Transferable / adjacent experience (e.g. Cyber Security Intern -> Python SWE)
4. Degree hierarchy + completed/pursuing + accepted-discipline + equivalent-experience qualification matching
5. Documented Matching Score (0–100, separate from ML classifier)
6. Information-Coverage Reliability Indicator
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    ADJACENT_TESTING_CREDIT,
    CORE_MANDATORY_GATE,
    DEGREE_LEVELS,
    GENERAL_ANALYTICAL_SKILLS,
    KNOWN_SKILLS,
    ML_SPECIFIC_SKILLS,
    SCORE_WEIGHTS,
    SOFT_SKILLS,
    SOFT_SKILL_COVERAGE_WEIGHT,
    STEM_QUANT_DISCIPLINES,
)
from src.jd_parser import JobRequirements
from src.resume_parser import CandidateProfile
from src.text_processor import find_known_skills_in_text, split_sentences_and_lines

UNRELATED_OR_ADJACENT_MARKERS = {
    "cyber", "cybersecurity", "security", "mechanical", "civil", "electrical",
    "retail", "customer support", "sales", "hr", "human resources", "accounting",
    "structural", "manufacturing", "design engineer", "operations", "coordinator",
}

ANALYTICS_SKILLS = {
    "sql", "power bi", "power query", "dax", "tableau", "excel",
    "data visualization", "exploratory data analysis", "pandas",
    "data analysis", "data modeling", "interactive dashboards",
    "kpi reporting", "business reporting", "sales analytics", "revenue analysis",
}

LEVEL_TO_DEGREE_NAME = {v: k.title() for k, v in DEGREE_LEVELS.items()}


@dataclass
class SkillEvidenceItem:
    skill: str
    requirement_type: str
    status: str
    evidence: str
    resume_section: str = "Not Found"
    reason: str = ""
    skill_category: str = "Technical"
    skill_domain: str = "Software / Engineering"
    is_unfamiliar: bool = False


@dataclass
class AnalysisResult:
    jd: JobRequirements
    candidate: CandidateProfile
    skill_evidence: List[SkillEvidenceItem] = field(default_factory=list)
    mandatory_coverage: float = 0.0
    technical_mandatory_coverage: float = 0.0
    technical_evidence_coverage: float = 0.0
    ml_mandatory_coverage: float = 1.0
    analytical_mandatory_coverage: float = 1.0
    verified_mandatory_count: int = 0
    mand_demo_count: int = 0
    mand_listed_count: int = 0
    mand_adj_count: int = 0
    total_mandatory_count: int = 0
    preferred_coverage: float = 0.0
    demonstrated_tech_ratio: float = 0.0
    listed_tech_ratio: float = 0.0
    confirmed_gap_ratio: float = 0.0
    unknown_skill_ratio: float = 0.0
    role_relevant_project_count: int = 0
    ml_specific_project_count: int = 0
    total_supported_project_count: int = 0
    total_experience_years: float = 0.0
    relevant_experience_years: float = 0.0
    transferable_experience_years: float = 0.0
    unrelated_experience_years: float = 0.0
    dataset_coverage_years: float = 0.0
    experience_relevance_note: str = ""
    experience_match_ratio: float = 0.0
    transferable_experience_ratio: float = 0.0
    qualification_match: float = 0.0
    qualification_note: str = ""
    text_similarity: float = 0.0
    matching_score: float = 0.0
    rubric_breakdown: List[Dict[str, object]] = field(default_factory=list)
    scoring_warnings: List[str] = field(default_factory=list)
    information_coverage_level: str = "Sufficient information"
    information_coverage_notes: List[str] = field(default_factory=list)
    unfamiliar_jd_skills: List[str] = field(default_factory=list)
    unfamiliar_resume_skills: List[str] = field(default_factory=list)


def compute_tfidf_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform([text_a, text_b])
        sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        return round(max(0.0, min(1.0, sim)), 4)
    except ValueError:
        return 0.0


def _extract_jd_title_and_keywords(jd: JobRequirements) -> tuple[str, Set[str]]:
    first_lines = jd.raw_text.split("\n")[:4]
    role_title = "target role"
    for ln in first_lines:
        if ln.lower().startswith(("position:", "role:", "title:", "job title:")):
            role_title = ln.split(":", 1)[1].strip()
            break
    stop = {
        "position", "role", "title", "job", "intern", "junior", "senior", "lead",
        "associate", "engineer", "developer", "analyst", "required", "preferred",
        "mandatory", "experience", "degree", "bachelor", "master", "year", "years",
        "months", "overview", "with", "and", "the", "for", "entry", "mid", "level",
    }
    words = set(re.findall(r"[a-z]{2,}", role_title.lower()))
    return role_title, (words - stop)


def _detect_role_family(title_lower: str) -> str:
    if any(k in title_lower for k in ["cyber", "security", "infosec", "soc"]):
        return "cyber"
    if any(k in title_lower for k in ["machine learning", "ml ", " ml", "ai ", "genai", "nlp", "data scientist"]):
        return "ml_ai"
    if any(k in title_lower for k in ["data engineer", "etl"]):
        return "data_eng"
    if any(k in title_lower for k in ["data analyst", "business intelligence", "bi analyst", "analytics"]):
        return "data_bi"
    if any(k in title_lower for k in ["qa", "quality assurance", "test", "sdet"]):
        return "qa"
    if any(k in title_lower for k in ["frontend", "front-end", "react", "ui "]):
        return "frontend"
    if any(k in title_lower for k in ["software", "python", "backend", "full stack", "fullstack", "developer", "sde"]):
        return "swe_backend"
    return "general"


def _classify_experience_entry(
    entry_header: str,
    entry_text: str,
    jd_role_title: str,
    jd_domain_kws: Set[str],
) -> str:
    """
    Classify an experience entry strictly into 'direct', 'transferable', or 'unrelated'.
    - Cyber Security Intern applying for Python Software Engineer -> 'transferable' (NOT 'direct'!)
    - Mechanical Design Engineer with SQL bullet -> 'transferable' (NOT 'direct'!)
    - Software / Python Backend / ML Intern applying for matching role -> 'direct'
    """
    header_lower = entry_header.lower()
    jd_family = _detect_role_family(jd_role_title.lower())
    entry_family = _detect_role_family(header_lower)

    # 1. Explicit conflicting domain marker (cyber, mechanical, civil, retail, etc.)
    if any(m in header_lower for m in UNRELATED_OR_ADJACENT_MARKERS):
        if entry_family == jd_family and jd_family != "general":
            return "direct"
        if entry_family in ("cyber", "qa", "data_bi", "data_eng", "ml_ai", "swe_backend", "frontend"):
            return "transferable"
        return "unrelated"

    # 2. If entry header clearly identifies a specific technical role family
    if entry_family != "general" and jd_family != "general":
        if entry_family == jd_family:
            return "direct"
        # Adjacent tech role families (e.g., Data Engineer -> Backend, ML -> SWE) are transferable
        return "transferable"

    # 3. Direct domain keyword match in entry title
    if jd_domain_kws and any(re.search(rf"\b{re.escape(kw)}\b", header_lower) for kw in jd_domain_kws):
        return "direct"

    # 4. Generic synthetic internship/experience line with no conflicting domain marker
    if re.search(r"\b(intern|internship|experience|deliverables)\b", entry_text.lower()):
        return "direct"

    return "transferable"


def _count_relevant_projects(jd: JobRequirements, candidate: CandidateProfile) -> int:
    jd_skills = set(jd.all_required_skills)
    _, domain_kws = _extract_jd_title_and_keywords(jd)
    count = 0
    for block in candidate.project_blocks:
        if not block.has_supporting_description:
            continue
        block_skills = find_known_skills_in_text(block.full_text)
        block_lower = block.full_text.lower()
        if (block_skills & jd_skills) or any(re.search(rf"\b{re.escape(kw)}\b", block_lower) for kw in domain_kws):
            count += 1
        elif candidate.ml_project_evidence and ("machine learning" in jd_skills or "scikit-learn" in jd_skills):
            count += 1
    return count


def _assess_relevant_experience(
    jd: JobRequirements,
    candidate: CandidateProfile,
    relevant_project_count: int,
) -> tuple[float, float, float, float, str]:
    """
    Separate:
    - Total professional/internship experience
    - Direct role-relevant experience
    - Transferable / adjacent experience
    - Unrelated experience
    """
    total_yrs = candidate.experience_years
    role_title, domain_kws = _extract_jd_title_and_keywords(jd)
    mand_set = set(jd.mandatory_skills)
    pref_set = set(jd.preferred_skills)
    demonstrated_analytics = sorted(set(candidate.demonstrated_skills.keys()) & ANALYTICS_SKILLS)

    direct_yrs = 0.0
    transferable_yrs = 0.0
    unrelated_yrs = 0.0
    detail_notes: List[str] = []

    if candidate.experience_entries:
        for entry in candidate.experience_entries:
            if entry.duration_years <= 0:
                continue
            bucket = _classify_experience_entry(entry.header, entry.text, role_title, domain_kws)
            entry_skills = find_known_skills_in_text(entry.text)
            overlap = sorted(entry_skills & (mand_set | pref_set | ANALYTICS_SKILLS))

            if bucket == "direct":
                direct_yrs += entry.duration_years
            elif bucket == "transferable" or overlap:
                transferable_yrs += entry.duration_years
                detail_notes.append(
                    f"Transferable / adjacent experience: ~{entry.duration_years:.2f} yrs ({entry.header})"
                    + (f" — demonstrates {', '.join(overlap)}" if overlap else "")
                )
            else:
                unrelated_yrs += entry.duration_years
                detail_notes.append(f"Non-target domain role: ~{entry.duration_years:.2f} yrs ({entry.header}).")
    else:
        direct_yrs = total_yrs

    direct_yrs = round(direct_yrs, 2)
    transferable_yrs = round(transferable_yrs, 2)
    unrelated_yrs = round(unrelated_yrs, 2)

    parts: List[str] = []
    if total_yrs > 0:
        parts.append(f"Total professional/internship experience: {total_yrs:.2f} yrs.")
        if direct_yrs > 0:
            parts.append(f"Direct {role_title} experience: {direct_yrs:.2f} yrs.")
        else:
            parts.append(f"Direct {role_title} employment experience: Not established (0.0 yrs).")
    elif candidate.internship_count > 0:
        parts.append(
            f"Internship history mentioned ({candidate.internship_count} internship(s)), "
            "but exact dates are not stated (duration not invented)."
        )
    else:
        parts.append("Professional employment duration: Not stated in resume.")

    parts.extend(detail_notes)

    if relevant_project_count > 0:
        parts.append(
            f"Relevant projects: {relevant_project_count} project(s) demonstrated"
            + (f" ({', '.join(demonstrated_analytics[:5])})." if demonstrated_analytics else ".")
        )
    elif candidate.ml_project_evidence:
        parts.append("ML project experience: Practical ML project(s) documented.")

    if candidate.dataset_coverage_years > 0:
        parts.append(
            f"Dataset coverage period: {candidate.dataset_coverage_years:.1f} yrs of data analysed "
            "(explicitly separated from employment duration)."
        )

    return total_yrs, direct_yrs, transferable_yrs, unrelated_yrs, " ".join(parts)


def _assess_qualification(jd: JobRequirements, candidate: CandidateProfile) -> tuple[float, str]:
    req_deg = jd.required_degree_level
    cand_deg = candidate.degree_level
    req_name = LEVEL_TO_DEGREE_NAME.get(req_deg, "Specified")
    cand_name = LEVEL_TO_DEGREE_NAME.get(cand_deg, "Not specified")
    status_tag = " (pursuing)" if candidate.degree_is_pursuing else ""

    if req_deg <= 0:
        return 1.0, f"Candidate degree: {cand_name}{status_tag} (no specific degree required)"

    if cand_deg == 0:
        if jd.accepts_equivalent_experience and (candidate.experience_years >= 1.0 or len(candidate.project_blocks) >= 2):
            return 0.75, "Formal degree not specified, but JD accepts equivalent practical experience."
        return 0.0, f"Degree not specified in resume ({req_name} required)"

    if cand_deg < req_deg:
        return 0.5, f"Partial degree match ({cand_name}{status_tag} vs {req_name} required)"

    if candidate.degree_is_pursuing:
        return 0.85, f"Pursuing {cand_name} ({candidate.degree_evidence}); meets discipline target when completed."

    if not jd.accepted_disciplines:
        return 1.0, f"Meets degree requirement ({candidate.degree_evidence})"

    overlap = jd.accepted_disciplines & candidate.degree_disciplines
    if overlap:
        return 1.0, (
            f"Meets degree and discipline requirement ({candidate.degree_evidence} matches "
            f"{', '.join(sorted(overlap))})"
        )

    if jd.accepts_related_discipline and (candidate.degree_disciplines & STEM_QUANT_DISCIPLINES):
        return 1.0, (
            f"Meets degree requirement via related quantitative/engineering discipline "
            f"({candidate.degree_evidence})"
        )

    return 0.75, (
        f"Meets {req_name} degree level, though discipline ({', '.join(sorted(candidate.degree_disciplines)) or 'unstated'}) "
        f"differs from {', '.join(sorted(jd.accepted_disciplines))}"
    )


def _match_unfamiliar_skill_in_projects(skill: str, candidate: CandidateProfile) -> tuple[str, str] | None:
    stop = {"and", "or", "in", "of", "for", "with", "the", "a", "to"}
    tokens = [re.sub(r"s$", "", t) for t in re.findall(r"[a-z0-9]+", skill.lower()) if t not in stop and len(t) >= 2]
    if not tokens:
        return None

    for block in candidate.project_blocks:
        if not block.has_supporting_description:
            continue
        proj_name = f"Project: {block.header.split('|')[0].strip(' :')[:65]}"
        for sent in split_sentences_and_lines(block.full_text):
            sent_words = {re.sub(r"s$", "", w) for w in re.findall(r"[a-z0-9]+", sent.lower())}
            if all(tok in sent_words for tok in tokens):
                return sent, proj_name

    for entry in candidate.experience_entries:
        for sent in split_sentences_and_lines(entry.text):
            sent_words = {re.sub(r"s$", "", w) for w in re.findall(r"[a-z0-9]+", sent.lower())}
            if all(tok in sent_words for tok in tokens):
                return sent, "Professional Experience"

    return None


def assess_information_coverage(
    jd: JobRequirements,
    candidate: CandidateProfile,
) -> tuple[str, List[str]]:
    notes: List[str] = []
    score = 0

    if candidate.word_count >= 60:
        score += 2
    elif candidate.word_count >= 25:
        score += 1
        notes.append(f"Resume is relatively short ({candidate.word_count} words); some details may be omitted.")
    else:
        notes.append(f"Resume is very sparse ({candidate.word_count} words); missing skills are likely unstated rather than absent.")

    if candidate.has_projects_section or candidate.has_experience_section:
        score += 2
    else:
        notes.append("No explicit project or work experience evidence found; skills could not be verified through application.")

    if candidate.degree_level > 0:
        score += 1
    else:
        notes.append("Educational qualification not clearly stated in resume.")

    if len(jd.all_required_skills) >= 2:
        score += 1
    else:
        notes.append("Job description lists very few explicit technical requirements.")

    if score >= 5:
        level = "Sufficient information"
        if not notes:
            notes.append("Resume includes skills, applied evidence, and background details.")
    elif score >= 3:
        level = "Limited information"
    else:
        level = "Insufficient information"

    return level, notes


def analyze_candidate_job(jd: JobRequirements, candidate: CandidateProfile) -> AnalysisResult:
    """Run full evidence-first comparison between a parsed JD and a parsed Resume."""
    skill_items: List[SkillEvidenceItem] = []

    def _classify_skill_domain(skill: str) -> str:
        if skill in SOFT_SKILLS:
            return "Soft / Transferable"
        if skill in ML_SPECIFIC_SKILLS:
            return "ML / AI Core"
        if skill in GENERAL_ANALYTICAL_SKILLS:
            return "Analytical / BI"
        return "Software / Engineering"

    def evaluate_skill(skill: str, req_type: str) -> SkillEvidenceItem:
        is_unfamiliar = skill not in KNOWN_SKILLS
        category = "Soft / Transferable" if skill in SOFT_SKILLS else "Technical"
        domain = _classify_skill_domain(skill)
        src = candidate.skill_sources.get(skill, "Resume")

        if skill in candidate.confirmed_gaps and skill not in candidate.demonstrated_skills:
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Confirmed Gap",
                evidence=candidate.confirmed_gaps[skill][0],
                resume_section=src,
                reason="Candidate explicitly stated a lack of experience with this skill.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        if skill == "model evaluation" and candidate.model_evaluation_evidence:
            if candidate.evaluation_methodology_detail == "documented_methodology":
                return SkillEvidenceItem(
                    skill=skill,
                    requirement_type=req_type,
                    status="Demonstrated (Project/Exp)",
                    evidence=candidate.model_evaluation_snippet,
                    resume_section=src,
                    reason="Documented validation methodology found in project work.",
                    skill_category=category,
                    skill_domain=domain,
                    is_unfamiliar=is_unfamiliar,
                )
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Transferable / Domain-Adjacent",
                evidence=candidate.model_evaluation_snippet,
                resume_section=src,
                reason="Evaluation metric reported, but full validation methodology (CV/split/confusion matrix) is not documented.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        if skill in candidate.demonstrated_skills:
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Demonstrated (Project/Exp)",
                evidence=candidate.demonstrated_skills[skill][0],
                resume_section=src,
                reason="Practical action or applied usage identified in project or work experience.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        if is_unfamiliar:
            proj_match = _match_unfamiliar_skill_in_projects(skill, candidate)
            if proj_match is not None:
                snippet, proj_src = proj_match
                return SkillEvidenceItem(
                    skill=skill,
                    requirement_type=req_type,
                    status="Demonstrated (Project/Exp)",
                    evidence=snippet,
                    resume_section=proj_src,
                    reason="Core terms of unseen skill matched directly inside an action-backed project/work description.",
                    skill_category=category,
                    skill_domain=domain,
                    is_unfamiliar=True,
                )

        if skill in candidate.listed_skills:
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Listed in Skills",
                evidence=candidate.listed_skills[skill][0],
                resume_section=src,
                reason="Mentioned in skills/summary section without explicit project or work application.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        if skill == "testing" and candidate.adjacent_testing_evidence:
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Transferable / Domain-Adjacent",
                evidence=candidate.adjacent_testing_evidence[0],
                resume_section="Project Experience",
                reason="Domain-adjacent BI UAT / data validation found, rather than automated software or ML unit testing.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        if skill == "testing" and candidate.model_evaluation_evidence:
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Transferable / Domain-Adjacent",
                evidence=candidate.model_evaluation_snippet,
                resume_section="Project Experience",
                reason="Model metric reported, though automated testing methodology is not explained.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        if skill in candidate.confirmed_gaps:
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Confirmed Gap",
                evidence=candidate.confirmed_gaps[skill][0],
                resume_section=src,
                reason="Candidate explicitly stated a lack of experience with this skill.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        if skill == "git" and candidate.profile_links:
            return SkillEvidenceItem(
                skill=skill,
                requirement_type=req_type,
                status="Unknown / Not Found",
                evidence=f"Profile link detected: {candidate.profile_links[0]}",
                resume_section="Header / Links",
                reason="Profile URL detected, but Git workflow or version-control usage is not explicitly stated.",
                skill_category=category,
                skill_domain=domain,
                is_unfamiliar=is_unfamiliar,
            )

        return SkillEvidenceItem(
            skill=skill,
            requirement_type=req_type,
            status="Unknown / Not Found",
            evidence="Not mentioned in resume.",
            resume_section="Not Found",
            reason="No supporting mention found (not treated as a confirmed gap).",
            skill_category=category,
            skill_domain=domain,
            is_unfamiliar=is_unfamiliar,
        )

    for skill in jd.mandatory_skills:
        skill_items.append(evaluate_skill(skill, "Mandatory"))
    for skill in jd.preferred_skills:
        skill_items.append(evaluate_skill(skill, "Preferred"))

    def item_credit(item: SkillEvidenceItem) -> float:
        if item.status == "Demonstrated (Project/Exp)":
            return 1.0
        if item.status == "Listed in Skills":
            return 0.85
        if item.status == "Transferable / Domain-Adjacent":
            if item.skill == "model evaluation" and candidate.evaluation_methodology_detail == "metric_only":
                return 0.65
            return ADJACENT_TESTING_CREDIT
        return 0.0

    def calc_weighted_coverage(items: List[SkillEvidenceItem]) -> float:
        if not items:
            return 1.0
        weighted_sum = 0.0
        weight_total = 0.0
        for item in items:
            w = SOFT_SKILL_COVERAGE_WEIGHT if item.skill_category == "Soft / Transferable" else 1.0
            weighted_sum += w * item_credit(item)
            weight_total += w
        return round(weighted_sum / weight_total, 4) if weight_total > 0 else 1.0

    mand_items = [i for i in skill_items if i.requirement_type == "Mandatory"]
    pref_items = [i for i in skill_items if i.requirement_type == "Preferred"]
    tech_mand_items = [i for i in mand_items if i.skill_category == "Technical"]
    ml_mand_items = [i for i in tech_mand_items if i.skill_domain == "ML / AI Core"]
    analytical_mand_items = [i for i in tech_mand_items if i.skill_domain == "Analytical / BI"]
    all_tech_items = [i for i in skill_items if i.skill_category == "Technical"]

    mandatory_cov = calc_weighted_coverage(mand_items)
    tech_mandatory_cov = calc_weighted_coverage(tech_mand_items)
    ml_mandatory_cov = calc_weighted_coverage(ml_mand_items) if ml_mand_items else 1.0
    analytical_mandatory_cov = calc_weighted_coverage(analytical_mand_items) if analytical_mand_items else 1.0
    preferred_cov = calc_weighted_coverage(pref_items)

    total_mand_count = len(tech_mand_items)
    mand_demo_count = sum(1 for i in tech_mand_items if i.status == "Demonstrated (Project/Exp)")
    mand_listed_count = sum(1 for i in tech_mand_items if i.status == "Listed in Skills")
    mand_adj_count = sum(1 for i in tech_mand_items if i.status == "Transferable / Domain-Adjacent")
    verified_mand_count = mand_demo_count + mand_listed_count + mand_adj_count
    verified_ml_count = sum(
        1 for i in ml_mand_items
        if i.status in ("Demonstrated (Project/Exp)", "Listed in Skills", "Transferable / Domain-Adjacent")
    )

    if tech_mand_items:
        tech_evidence_cov = round(verified_mand_count / len(tech_mand_items), 4)
    else:
        tech_evidence_cov = 1.0

    if all_tech_items:
        demo_tech = sum(1 for i in all_tech_items if i.status == "Demonstrated (Project/Exp)")
        listed_tech = sum(1 for i in all_tech_items if i.status == "Listed in Skills")
        demo_tech_ratio = round(demo_tech / len(all_tech_items), 4)
        listed_tech_ratio = round(listed_tech / len(all_tech_items), 4)
    else:
        demo_tech_ratio = listed_tech_ratio = 0.0

    total_skills = len(skill_items)
    if total_skills > 0:
        gap_count = sum(1 for i in skill_items if i.status == "Confirmed Gap")
        unk_count = sum(1 for i in skill_items if i.status == "Unknown / Not Found")
        gap_ratio = round(gap_count / total_skills, 4)
        unk_ratio = round(unk_count / total_skills, 4)
    else:
        gap_ratio = unk_ratio = 0.0

    relevant_proj_count = _count_relevant_projects(jd, candidate)
    total_supported_proj_count = sum(1 for b in candidate.project_blocks if b.has_supporting_description)
    ml_proj_count = sum(
        1 for b in candidate.project_blocks
        if b.has_supporting_description
        and (find_known_skills_in_text(b.full_text) & ML_SPECIFIC_SKILLS)
    )
    total_exp, direct_exp, transf_exp, unrel_exp, exp_rel_note = _assess_relevant_experience(
        jd, candidate, relevant_proj_count
    )

    if jd.required_experience_years <= 0:
        exp_match = 1.0
        transf_exp_ratio = 0.0
    else:
        exp_match = round(min(1.0, direct_exp / jd.required_experience_years), 4)
        transf_exp_ratio = round(min(1.0, transf_exp / jd.required_experience_years), 4)

    qual_match, qual_note = _assess_qualification(jd, candidate)
    text_sim = compute_tfidf_similarity(jd.raw_text, candidate.raw_text)

    bonus_scale = 1.0
    gate_reason = "None (1.00x)"
    if tech_mand_items and tech_mandatory_cov < CORE_MANDATORY_GATE:
        bonus_scale = max(0.0, tech_mandatory_cov / CORE_MANDATORY_GATE)
        gate_reason = f"Core mandatory < 50% ({bonus_scale:.2f}x)"
    if ml_mand_items and ml_mandatory_cov < 0.35:
        ml_gate = max(0.0, ml_mandatory_cov / 0.35)
        if ml_gate < bonus_scale:
            bonus_scale = ml_gate
            gate_reason = f"Missing core ML mandatory skills ({bonus_scale:.2f}x)"

    mand_pts = round(SCORE_WEIGHTS["mandatory_skills"] * mandatory_cov, 2)
    exp_gate = bonus_scale if (jd.required_experience_years <= 0 and direct_exp == 0) else 1.0
    exp_gate_note = gate_reason if (jd.required_experience_years <= 0 and direct_exp == 0 and bonus_scale < 1.0) else "—"
    exp_pts = round(exp_gate * SCORE_WEIGHTS["experience"] * exp_match, 2)
    pref_pts = round(bonus_scale * SCORE_WEIGHTS["preferred_skills"] * preferred_cov, 2)
    qual_pts = round(bonus_scale * SCORE_WEIGHTS["qualification"] * qual_match, 2)
    sim_pts = round(bonus_scale * SCORE_WEIGHTS["text_similarity"] * text_sim, 2)

    raw_score = mand_pts + exp_pts + pref_pts + qual_pts + sim_pts
    mandatory_gaps = sum(1 for i in mand_items if i.status == "Confirmed Gap")
    gap_penalty = round(min(15.0, 7.5 * mandatory_gaps), 2) if (mandatory_gaps > 0 and mand_items) else 0.0
    raw_score -= gap_penalty

    matching_score = round(max(0.0, min(100.0, raw_score)), 1)

    pref_raw_label = f"{preferred_cov:.1%}" if pref_items else "No preferred listed (100% neutral)"
    rubric_breakdown: List[Dict[str, object]] = [
        {"Category": "Mandatory Skills Coverage", "Max Points": SCORE_WEIGHTS["mandatory_skills"], "Raw Match": f"{mandatory_cov:.1%}", "Gate / Penalty": "—", "Earned Points": mand_pts},
        {"Category": "Direct Role-Relevant Experience", "Max Points": SCORE_WEIGHTS["experience"], "Raw Match": f"{exp_match:.1%}", "Gate / Penalty": exp_gate_note, "Earned Points": exp_pts},
        {"Category": "Preferred Skills", "Max Points": SCORE_WEIGHTS["preferred_skills"], "Raw Match": pref_raw_label, "Gate / Penalty": gate_reason, "Earned Points": pref_pts},
        {"Category": "Qualification Match", "Max Points": SCORE_WEIGHTS["qualification"], "Raw Match": f"{qual_match:.1%}", "Gate / Penalty": gate_reason, "Earned Points": qual_pts},
        {"Category": "TF-IDF Text Similarity", "Max Points": SCORE_WEIGHTS["text_similarity"], "Raw Match": f"{text_sim:.1%}", "Gate / Penalty": gate_reason, "Earned Points": sim_pts},
    ]
    if gap_penalty > 0:
        rubric_breakdown.append(
            {"Category": "Confirmed Mandatory Gap Penalty", "Max Points": 0.0, "Raw Match": f"{mandatory_gaps} gap(s)", "Gate / Penalty": f"-{gap_penalty:.1f}", "Earned Points": -gap_penalty}
        )
    rubric_breakdown.append(
        {"Category": "Final Rubric Score", "Max Points": 100.0, "Raw Match": "—", "Gate / Penalty": "—", "Earned Points": matching_score}
    )

    scoring_warnings: List[str] = []
    if tech_mand_items and verified_mand_count == 0:
        scoring_warnings.append(
            f"Zero verified technical mandatory skills (0/{total_mand_count}). "
            "Do not treat non-mandatory bonuses or similarity as role readiness."
        )
    elif ml_mand_items and verified_ml_count == 0:
        scoring_warnings.append(
            f"Zero verified ML-specific mandatory skills (0/{len(ml_mand_items)}), even though analytical/BI skills are present; "
            "preferred, qualification, similarity, and unrequired-experience bonuses have been gated."
        )

    cov_level, cov_notes = assess_information_coverage(jd, candidate)

    return AnalysisResult(
        jd=jd,
        candidate=candidate,
        skill_evidence=skill_items,
        mandatory_coverage=mandatory_cov,
        technical_mandatory_coverage=tech_mandatory_cov,
        technical_evidence_coverage=tech_evidence_cov,
        ml_mandatory_coverage=ml_mandatory_cov,
        analytical_mandatory_coverage=analytical_mandatory_cov,
        verified_mandatory_count=verified_mand_count,
        mand_demo_count=mand_demo_count,
        mand_listed_count=mand_listed_count,
        mand_adj_count=mand_adj_count,
        total_mandatory_count=total_mand_count,
        preferred_coverage=preferred_cov,
        demonstrated_tech_ratio=demo_tech_ratio,
        listed_tech_ratio=listed_tech_ratio,
        confirmed_gap_ratio=gap_ratio,
        unknown_skill_ratio=unk_ratio,
        role_relevant_project_count=relevant_proj_count,
        ml_specific_project_count=ml_proj_count,
        total_supported_project_count=total_supported_proj_count,
        total_experience_years=total_exp,
        relevant_experience_years=direct_exp,
        transferable_experience_years=transf_exp,
        unrelated_experience_years=unrel_exp,
        dataset_coverage_years=candidate.dataset_coverage_years,
        experience_relevance_note=exp_rel_note,
        experience_match_ratio=exp_match,
        transferable_experience_ratio=transf_exp_ratio,
        qualification_match=qual_match,
        qualification_note=qual_note,
        text_similarity=text_sim,
        matching_score=matching_score,
        rubric_breakdown=rubric_breakdown,
        scoring_warnings=scoring_warnings,
        information_coverage_level=cov_level,
        information_coverage_notes=cov_notes,
        unfamiliar_jd_skills=jd.unfamiliar_skills,
        unfamiliar_resume_skills=candidate.unfamiliar_skills,
    )
