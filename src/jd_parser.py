"""
Job Description Requirement Understanding Module (Core Analysis Engine - Part A):
Separates:
- JD metadata / conversational / template noise (Job title, Target seniority, Location, Company details, E.g., Let me know)
- Core technical mandatory skills vs. Preferred technical skills
- Soft / transferable skills
- Compound skills ('Object-Oriented Programming, Data Structures and Algorithms')
- Responsibilities
- Qualification requirements (degree level + accepted disciplines + equivalent practical experience)
- Required vs. preferred experience (in years)
"""

from dataclasses import dataclass, field
import re
from typing import List, Set

from src.config import KNOWN_SKILLS, SOFT_SKILLS
from src.text_processor import (
    clean_text,
    extract_comma_or_bullet_items,
    extract_degree_disciplines,
    extract_experience_years,
    extract_highest_degree,
    find_known_skills_in_text,
    normalize_skill,
)

QUALIFICATION_LINE_RE = re.compile(
    r"\b(degree|bachelor'?s?|master'?s?|ph\.?d|doctorate|diploma|"
    r"b\.?tech|b\.?e\.?|b\.?sc|m\.?tech|m\.?sc|bca|mca|discipline|major|field of study)\b",
    flags=re.IGNORECASE,
)

# Metadata, template instructions, and non-skill JD headers to ignore for skill extraction
NON_SKILL_LINE_PREFIX_RE = re.compile(
    r"^(job\s*title|title|position|target\s*seniority|seniority|company\s*details?|"
    r"company|about\s*(?:the\s*)?(?:company|role)|location|work\s*mode|salary|"
    r"compensation|stipend|duration|primary\s*focus|overview|summary|"
    r"let\s*me\s*know|note|instructions?|how\s*to\s*apply)\b\s*[:\-]?",
    flags=re.IGNORECASE,
)

# Phrases that must NEVER be extracted as unfamiliar technical skills
NON_SKILL_EXACT_OR_SUBSTR = {
    "job title", "entry to mid-level", "entry level", "mid-level", "mid level",
    "e.g", "e.g.", "nice-to-have", "nice to have", "let me know",
    "target seniority", "fresher/intern", "fresher", "intern", "junior",
    "senior", "company details", "location", "primary focus", "web development",
    "and", "or", "etc", "etc.", "remote", "hybrid", "onsite", "on-site",
    "full-time", "part-time", "full time", "part time",
    "bachelor", "bachelor's", "bachelor's degree", "master", "master's",
    "degree", "experience", "preferred", "required", "mandatory", "strong",
    "good", "knowledge", "skills", "years", "year", "months", "position",
    "role", "candidate", "team", "work", "ability", "understanding",
    "related discipline", "or a related discipline", "related field",
    "or a related field", "equivalent practical experience",
    "computer science", "mathematics", "statistics", "engineering",
    "information technology",
}


@dataclass
class JobRequirements:
    raw_text: str
    mandatory_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    soft_skills: List[str] = field(default_factory=list)
    responsibilities: List[str] = field(default_factory=list)
    unfamiliar_skills: List[str] = field(default_factory=list)
    required_experience_years: float = 0.0
    experience_is_mandatory: bool = False
    experience_evidence: str = "Not specified"
    required_degree_level: int = 0
    required_degree_evidence: str = "Not specified"
    accepted_disciplines: Set[str] = field(default_factory=set)
    accepts_related_discipline: bool = False
    accepts_equivalent_experience: bool = False
    degree_is_mandatory: bool = True
    is_entry_or_intern: bool = False

    @property
    def technical_mandatory_skills(self) -> List[str]:
        return [s for s in self.mandatory_skills if s not in SOFT_SKILLS]

    @property
    def all_required_skills(self) -> List[str]:
        seen: Set[str] = set()
        ordered: List[str] = []
        for s in self.mandatory_skills + self.preferred_skills:
            if s not in seen:
                seen.add(s)
                ordered.append(s)
        return ordered


def _detect_section_mode(line: str) -> str | None:
    lower = line.lower().strip()
    if (
        re.search(r"responsibilit", lower)
        and re.search(r"(required\s+skills?|skills?|qualifications?|requirements?)", lower)
    ):
        return "responsibilities_and_skills"
    if re.search(
        r"^(mandatory|required|must[\s\-]have|essential|core requirements?|minimum qualifications?|technical skills)\b",
        lower,
    ):
        return "mandatory"
    if re.search(
        r"^(preferred|nice[\s\-]to[\s\-]have|good[\s\-]to[\s\-]have|bonus|desired|optional|plus|what we look for)\b",
        lower,
    ):
        return "preferred"
    if re.search(r"^(soft\s*skills?|interpersonal|competencies)\b", lower):
        return "soft"
    if re.search(r"^(responsibilities|key responsibilities|what you will do|duties)\b", lower):
        return "responsibilities"
    if re.search(r"^(qualification|qualifications|education)\b", lower):
        return "qualification"
    if NON_SKILL_LINE_PREFIX_RE.search(lower) or re.search(r"^(benefits|experience|about|role|what we offer)\b", lower):
        return "neutral"
    return None


def _is_non_skill_phrase(token: str) -> bool:
    lower = re.sub(r"\s+", " ", token.lower().strip(" .-:()[]"))
    if len(lower) < 2 or len(lower.split()) > 4:
        return True
    if any(ch.isdigit() for ch in lower) and "3" not in lower and "2" not in lower:
        return True
    if lower in NON_SKILL_EXACT_OR_SUBSTR:
        return True
    if any(w in lower for w in ["degree", "experience", "preferred", "required", "discipline", "seniority", "company", "location", "fresher", "let me know"]):
        return True
    first_word = lower.split()[0]
    if first_word in {
        "build", "develop", "deploy", "analyse", "analyze", "design",
        "create", "collaborate", "work", "support", "assist", "maintain",
        "write", "or", "and", "e.g.", "e.g", "such", "including",
    }:
        return True
    return False


def _split_jd_skill_tokens(line: str) -> List[str]:
    """
    Split structured JD skill lines cleanly while supporting compound lists like:
    'Object-Oriented Programming, Data Structures and Algorithms' ->
    ['Object-Oriented Programming', 'Data Structures', 'Algorithms'].
    """
    stripped = line.lstrip("-• ").strip()
    # Strip leading 'e.g.,' / 'such as'
    stripped = re.sub(r"\b(e\.?g\.?|such as|including)\s*[:\-]?\s*", "", stripped, flags=re.IGNORECASE)
    items = extract_comma_or_bullet_items(stripped)
    expanded: List[str] = []
    for item in items:
        sub_items = item.split(":") if ":" in item else [item]
        for sub in sub_items:
            # Split 'Data Structures and Algorithms' on ' and ' without breaking known phrases
            if re.search(r"\s+and\s+", sub, flags=re.IGNORECASE) and normalize_skill(sub) not in KNOWN_SKILLS:
                parts = re.split(r"\s+\band\b\s+", sub, flags=re.IGNORECASE)
                for p in parts:
                    p = p.strip(" .-/")
                    if p:
                        expanded.append(p)
            else:
                sub = sub.strip(" .-/")
                if sub:
                    expanded.append(sub)
    return expanded


def parse_job_description(jd_text: str) -> JobRequirements:
    """Parse a job description cleanly while filtering metadata, examples, and conversational text."""
    cleaned = clean_text(jd_text)
    if not cleaned:
        return JobRequirements(raw_text="")

    mandatory: List[str] = []
    preferred: List[str] = []
    soft: List[str] = []
    responsibilities: List[str] = []
    unfamiliar: List[str] = []
    mode = "mandatory"

    exp_years = 0.0
    exp_mandatory = False
    exp_evidence = "Not specified"

    accepted_disciplines: Set[str] = set()
    accepts_related = False
    accepts_equiv_exp = False

    for line in cleaned.split("\n"):
        if not line.strip():
            continue

        new_mode = _detect_section_mode(line)
        if new_mode is not None:
            mode = new_mode
            if mode == "responsibilities" and ":" in line and line.rstrip().endswith(":"):
                continue

        lower = line.lower()

        # Skip conversational/template instructions and pure metadata lines (Location, Company details, Let me know...)
        if NON_SKILL_LINE_PREFIX_RE.search(lower):
            if re.search(r"\b(years?|yrs?|months?|mos?|experience)\b", lower):
                yrs, snippet = extract_experience_years(line)
                if yrs > 0 and yrs >= exp_years:
                    exp_years = yrs
                    exp_evidence = snippet
            continue

        if mode == "responsibilities":
            item_text = line.lstrip("-• ").strip()
            if item_text and not item_text.lower().startswith("responsibilities"):
                responsibilities.append(item_text)
            continue

        if mode == "neutral":
            if re.search(r"\b(years?|yrs?|months?|mos?|experience)\b", lower):
                yrs, snippet = extract_experience_years(line)
                if yrs > 0 and yrs >= exp_years:
                    exp_years = yrs
                    exp_evidence = snippet
                    exp_mandatory = bool(re.search(r"\b(required|mandatory|minimum|at least|must)\b", lower))
            continue

        if mode == "responsibilities_and_skills":
            item_text = line.lstrip("-• ").strip()
            if item_text and not ("responsibilit" in lower and "skill" in lower):
                responsibilities.append(item_text)
            elif "responsibilit" in lower and "skill" in lower:
                continue

        # Handle qualification/degree lines strictly as Education/Qualification
        if mode == "qualification" or QUALIFICATION_LINE_RE.search(lower):
            accepted_disciplines |= extract_degree_disciplines(line)
            if re.search(r"\b(related|equivalent|similar)\s+(discipline|field|degree|background)\b", lower):
                accepts_related = True
            if re.search(r"\bequivalent\s+(?:practical\s+)?experience\b", lower):
                accepts_equiv_exp = True
            if not find_known_skills_in_text(line) or re.search(r"\b(degree|discipline|major|field)\b", lower):
                continue

        line_mode = "mandatory" if mode == "responsibilities_and_skills" else mode
        if re.search(r"\b(preferred|nice[\s\-]to[\s\-]have|good[\s\-]to[\s\-]have|bonus|optional|plus)\b", lower):
            line_mode = "preferred"
        elif re.search(r"\b(mandatory|required|must[\s\-]have|essential)\b", lower):
            line_mode = "mandatory"

        # Expand compound skills like 'Data Structures and Algorithms' when scanning known skills
        expanded_for_known = " , ".join(_split_jd_skill_tokens(line)) if (line.strip().startswith("-") or ":" in line) else line
        found_known = find_known_skills_in_text(line) | find_known_skills_in_text(expanded_for_known)

        for skill in sorted(found_known):
            if skill in SOFT_SKILLS:
                if skill not in soft:
                    soft.append(skill)
                if line_mode == "preferred":
                    if skill not in preferred and skill not in mandatory:
                        preferred.append(skill)
                elif skill not in mandatory:
                    mandatory.append(skill)
                continue

            if line_mode == "preferred":
                if skill not in preferred and skill not in mandatory:
                    preferred.append(skill)
            else:
                if skill not in mandatory:
                    mandatory.append(skill)
                    if skill in preferred:
                        preferred.remove(skill)

        # Unfamiliar skills ONLY from requirement/skill lines or short bullets (never neutral metadata/prose)
        if line_mode in ("mandatory", "preferred") and (
            line.strip().startswith("-")
            or re.match(r"^(skills|mandatory|required|preferred|nice[\s\-]to[\s\-]have|must[\s\-]have)\s*:", lower)
            or ":" in line
        ):
            tokens = _split_jd_skill_tokens(line)
            if len(tokens) >= 2 or (line.strip().startswith("-") and len(line.split()) <= 6):
                for tok in tokens:
                    norm = normalize_skill(tok)
                    if not norm or norm in KNOWN_SKILLS or _is_non_skill_phrase(tok):
                        continue
                    if not find_known_skills_in_text(tok):
                        if tok.strip() not in unfamiliar:
                            unfamiliar.append(tok.strip())
                        if line_mode == "preferred" and norm not in preferred and norm not in mandatory:
                            preferred.append(norm)
                        elif line_mode != "preferred" and norm not in mandatory:
                            mandatory.append(norm)

        if re.search(r"\b(years?|yrs?|months?|mos?|experience)\b", lower):
            yrs, snippet = extract_experience_years(line)
            if yrs > 0:
                is_req_line = bool(re.search(r"\b(required|mandatory|minimum|at least|must)\b", lower))
                is_pref_line = bool(re.search(r"\b(preferred|nice to have|desired|plus)\b", lower))
                if yrs >= exp_years:
                    exp_years = yrs
                    exp_evidence = snippet
                    exp_mandatory = is_req_line and not is_pref_line

    if not mandatory and not preferred:
        for s in sorted(find_known_skills_in_text(cleaned)):
            if s in SOFT_SKILLS and s not in soft:
                soft.append(s)
            mandatory.append(s)

    deg_level, deg_evidence = extract_highest_degree(cleaned)
    deg_mandatory = True
    if deg_level > 0 and "preferred" in deg_evidence.lower() and "required" not in deg_evidence.lower():
        deg_mandatory = False

    header_lines = " ".join(cleaned.split("\n")[:5]).lower()
    is_entry = bool(
        re.search(r"\b(intern|internship|fresher|junior|entry[\s\-]level|new\s*grad)\b", header_lines)
        or (exp_years <= 1.0 and not exp_mandatory)
    )

    return JobRequirements(
        raw_text=cleaned,
        mandatory_skills=mandatory,
        preferred_skills=preferred,
        soft_skills=soft,
        responsibilities=responsibilities,
        unfamiliar_skills=unfamiliar,
        required_experience_years=exp_years,
        experience_is_mandatory=exp_mandatory,
        experience_evidence=exp_evidence,
        required_degree_level=deg_level,
        required_degree_evidence=deg_evidence,
        accepted_disciplines=accepted_disciplines,
        accepts_related_discipline=accepts_related,
        accepts_equivalent_experience=accepts_equiv_exp,
        degree_is_mandatory=deg_mandatory,
        is_entry_or_intern=is_entry,
    )
