"""
Data Processing Layer:
- PDF and plain-text extraction (uses PyMuPDF if installed, falls back to pypdf)
- Text cleaning and normalization
- Skill alias normalization (handling synonyms like ML -> Machine Learning)
- Degree, date-range, dataset-coverage vs. employment-duration extraction helpers
"""

from datetime import date
import io
import re
from typing import Dict, List, Optional, Pattern, Set, Tuple

from src.config import DEGREE_PATTERNS, KNOWN_SKILLS, SKILL_ALIASES

MONTH_TO_NUM = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

NUMBER_WORDS = {
    "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "twelve": 12.0,
}

# Phrases like '3 years of customer support data', 'five years of sales records'
# describe dataset time coverage, NOT employment duration!
DATASET_COVERAGE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\+?\s+"
    r"(years?|yrs?|months?|mos?|seasons?)\s+of\s+"
    r"(?:[a-zA-Z0-9\-]+\s+){0,4}"
    r"(?:data|dataset|datasets|records|history|tickets|logs|transactions|sales|events|metrics|stats|billing|customer)\b",
    flags=re.IGNORECASE,
)

# Common non-skill prefixes inside resume skill bullets
SKILL_LINE_PREFIX_RE = re.compile(
    r"^(skills|technical skills|analytical tools|programming languages|"
    r"core competencies|tools|technologies|libraries|frameworks|"
    r"mandatory|required|preferred|nice to have|good to have|"
    r"must have|requirements|core skills)\s*[:\-]\s*",
    flags=re.IGNORECASE,
)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from PDF bytes.
    Prefers PyMuPDF (fitz) if available, otherwise uses pypdf.
    """
    if not file_bytes:
        return ""

    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return clean_text("\n".join(pages))
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return clean_text("\n".join(pages))


def clean_text(text: str) -> str:
    """
    Clean raw resume or job description text while preserving line breaks
    so section headers and bullet points remain parseable.
    Normalizes smart quotes/apostrophes/dashes, PDF line-wrap hyphenation, and varied bullet symbols.
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    # Rejoin hyphenated line-wraps from PDF extraction (e.g., 'REST-\nful' -> 'RESTful')
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    text = re.sub(r"[•●▪▫◦►❖✓✔➢➤]+", "- ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def normalize_skill(raw_skill: str) -> str:
    """Normalize a skill string using SKILL_ALIASES."""
    cleaned = re.sub(r"\s+", " ", raw_skill.strip().lower())
    cleaned = cleaned.strip(".,;:()[]{}-• ")
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned, cleaned)


def split_sentences_and_lines(text: str) -> List[str]:
    """Split text into meaningful lines/clauses for evidence extraction."""
    chunks: List[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip(" -•\t")
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        for part in parts:
            part = part.strip()
            if part:
                chunks.append(part)
    return chunks


def _build_skill_search_terms() -> Dict[str, str]:
    term_map: Dict[str, str] = {skill: skill for skill in KNOWN_SKILLS}
    term_map.update(SKILL_ALIASES)
    return term_map


TERM_TO_CANONICAL = _build_skill_search_terms()
SORTED_SEARCH_TERMS = sorted(TERM_TO_CANONICAL.keys(), key=len, reverse=True)

_TESTING_NO_BARE_RE = re.compile(r"(?<!user acceptance )(?<!split )(?<!a/b )(?<![a-z0-9])testing(?![a-z0-9])")


def _compile_term_patterns() -> List[Tuple[str, str, Pattern[str]]]:
    compiled: List[Tuple[str, str, Pattern[str]]] = []
    for term in SORTED_SEARCH_TERMS:
        canonical = TERM_TO_CANONICAL[term]
        if term == "r":
            pattern = r"(?<![a-z0-9])r(?![a-z0-9+#])"
        elif term == "cpp" or term == "c++":
            pattern = r"(?<![a-z0-9])c\+\+(?![a-z0-9])|(?<![a-z0-9])cpp(?![a-z0-9])"
        else:
            escaped = re.escape(term)
            pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        compiled.append((term, canonical, re.compile(pattern)))
    return compiled


_COMPILED_SKILL_PATTERNS = _compile_term_patterns()


def strip_urls(text: str) -> str:
    """Remove HTTP/HTTPS/www URLs so profile links (e.g. github.com) do not auto-trigger skills."""
    return re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)


def find_known_skills_in_text(text: str, allow_bare_testing: bool = True) -> Set[str]:
    """
    Find all known canonical skills (including via aliases) in a piece of text
    using boundary-safe regex so 'ml' does not match inside 'html' and URLs do not
    falsely infer skills like Git from a GitHub profile link.
    """
    if not text:
        return set()

    lowered = strip_urls(text).lower()
    found: Set[str] = set()

    for term, canonical, regex in _COMPILED_SKILL_PATTERNS:
        if term not in lowered:
            continue
        if canonical in found:
            continue
        if term == "testing" and not allow_bare_testing:
            if _TESTING_NO_BARE_RE.search(lowered):
                found.add(canonical)
        elif regex.search(lowered):
            found.add(canonical)

    return found


def extract_comma_or_bullet_items(line: str) -> List[str]:
    """Extract candidate skill tokens from structured skill/requirement lines."""
    cleaned = SKILL_LINE_PREFIX_RE.sub("", line.strip())
    cleaned = cleaned.replace("(", ", ").replace(")", "")
    raw_items = re.split(r"[,|;•]+", cleaned)
    items: List[str] = []
    for item in raw_items:
        item = item.strip(" .-:")
        if 1 <= len(item) <= 45:
            items.append(item)
    return items


def extract_highest_degree(text: str) -> Tuple[int, str]:
    """
    Detect the highest educational degree mentioned in text.
    Returns (degree_level_int, matched_evidence_phrase).
    """
    if not text:
        return 0, "Not mentioned"

    lowered = text.lower()
    for level in sorted(DEGREE_PATTERNS.keys(), reverse=True):
        for pattern in DEGREE_PATTERNS[level]:
            match = re.search(pattern, lowered)
            if match:
                for line in text.split("\n"):
                    if re.search(pattern, line.lower()):
                        return level, line.strip()
                return level, match.group(0)
    return 0, "Not mentioned"


def is_degree_pursuing(degree_evidence: str) -> bool:
    """Return True if the degree line indicates an ongoing / pursuing degree."""
    if not degree_evidence or degree_evidence == "Not mentioned":
        return False
    return bool(
        re.search(
            r"\b(pursuing|ongoing|in progress|currently enrolled|expected|appearing|final year)\b",
            degree_evidence.lower(),
        )
    )


def extract_degree_disciplines(text: str) -> Set[str]:
    """Extract academic disciplines (e.g. 'engineering', 'computer science', 'mathematics') from text."""
    from src.config import DEGREE_DISCIPLINES

    if not text:
        return set()
    lowered = text.lower()
    found: Set[str] = set()
    for disc, patterns in DEGREE_DISCIPLINES.items():
        if any(re.search(pat, lowered) for pat in patterns):
            found.add(disc)
    return found


def _parse_num_or_word(token: str) -> Optional[float]:
    tok = token.strip().lower()
    if tok in NUMBER_WORDS:
        return NUMBER_WORDS[tok]
    try:
        return float(tok)
    except ValueError:
        return None


def extract_dataset_coverage_years(text: str) -> Tuple[float, str]:
    """
    Detect dataset time coverage phrases such as:
      - '3 years of customer support ticket data'
      - 'five years of sales records'
      - '10 years of billing history'
    Returns (max_coverage_years, evidence_snippet). Never counted as employment!
    """
    if not text:
        return 0.0, ""

    best_yrs = 0.0
    best_snippet = ""
    for line in split_sentences_and_lines(text):
        for m in DATASET_COVERAGE_RE.finditer(line):
            num = _parse_num_or_word(m.group(1))
            unit = m.group(2).lower()
            if num is None or num <= 0:
                continue
            yrs = num / 12.0 if unit.startswith("mo") else num
            if yrs > best_yrs and yrs <= 100:
                best_yrs = round(yrs, 2)
                best_snippet = line
    return best_yrs, best_snippet


def is_dataset_coverage_phrase(clause: str) -> bool:
    """Return True if the clause's duration phrase refers to dataset coverage rather than employment."""
    return bool(DATASET_COVERAGE_RE.search(clause))


def extract_date_range_years(
    line: str,
    allow_year_only: bool = False,
    reference_date: Optional[date] = None,
) -> Optional[float]:
    """
    Parse employment/internship date ranges into duration in years.
    Supports:
      - 'Nov 2017 - Nov 2022', 'January 2020 – Present', 'Dec 2022 to Current'
      - '06/2019 - 08/2021'
      - Optional year-only ranges like '2018 - 2022' when inside Experience section.
    """
    if not line:
        return None

    ref = reference_date or date.today()
    lower = line.lower()

    month_names = "|".join(sorted(MONTH_TO_NUM.keys(), key=len, reverse=True))
    pat_month_range = re.compile(
        rf"\b({month_names})\.?\s*,?\s*((?:19|20)\d{{2}})\s*(?:-|–|—|\bto\b)\s*"
        rf"(?:({month_names})\.?\s*,?\s*((?:19|20)\d{{2}})|(present|current|now|till\s*date))\b",
        flags=re.IGNORECASE,
    )
    m = pat_month_range.search(lower)
    if m:
        s_month = MONTH_TO_NUM[m.group(1).lower()]
        s_year = int(m.group(2))
        if m.group(5):
            e_year, e_month = ref.year, ref.month
        else:
            e_month = MONTH_TO_NUM[m.group(3).lower()]
            e_year = int(m.group(4))
        months = (e_year - s_year) * 12 + (e_month - s_month)
        if 0 <= months <= 480:
            return round(max(1, months) / 12.0, 2)

    pat_num_range = re.compile(
        r"\b(0?[1-9]|1[0-2])[/\-]((?:19|20)\d{2})\s*(?:-|–|—|\bto\b)\s*"
        r"(?:(0?[1-9]|1[0-2])[/\-]((?:19|20)\d{2})|(present|current|now|till\s*date))\b",
        flags=re.IGNORECASE,
    )
    m2 = pat_num_range.search(lower)
    if m2:
        s_month, s_year = int(m2.group(1)), int(m2.group(2))
        if m2.group(5):
            e_year, e_month = ref.year, ref.month
        else:
            e_month, e_year = int(m2.group(3)), int(m2.group(4))
        months = (e_year - s_year) * 12 + (e_month - s_month)
        if 0 <= months <= 480:
            return round(max(1, months) / 12.0, 2)

    if allow_year_only:
        pat_year_range = re.compile(
            r"\b((?:19|20)\d{2})\s*(?:-|–|—|\bto\b)\s*((?:19|20)\d{2}|present|current|now)\b",
            flags=re.IGNORECASE,
        )
        m3 = pat_year_range.search(lower)
        if m3:
            s_year = int(m3.group(1))
            e_year = ref.year if not m3.group(2).isdigit() else int(m3.group(2))
            years = e_year - s_year
            if 0 < years <= 40:
                return round(float(years), 2)

    return None


def extract_experience_years(text: str) -> Tuple[float, str]:
    """
    Extract explicit years of experience (from JD requirement lines or fallback resume lines).
    Explicitly ignores dataset-coverage phrases like '3 years of customer data' and Education/Project sections.
    """
    if not text:
        return 0.0, "No experience duration explicitly mentioned"

    year_matches: List[Tuple[float, str]] = []
    month_matches: List[Tuple[float, str]] = []
    range_matches: List[Tuple[float, str]] = []

    in_non_work_section = False
    in_experience_section = False

    for raw_line in text.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            continue
        low_header = stripped.lower().strip(" :-")
        if any(k in low_header for k in ["education", "academic", "certification", "certificate"]) and len(low_header.split()) <= 4:
            in_non_work_section = True
            in_experience_section = False
            continue
        if any(k in low_header for k in ["project"]) and len(low_header.split()) <= 4:
            in_non_work_section = True
            in_experience_section = False
            continue
        if any(k in low_header for k in ["experience", "employment", "work history", "internship"]) and len(low_header.split()) <= 4:
            in_non_work_section = False
            in_experience_section = True
            continue
        if low_header in {"skills", "technical skills", "core competencies"}:
            in_non_work_section = False
            in_experience_section = False
            continue

        if in_non_work_section:
            continue

        range_yrs = extract_date_range_years(stripped, allow_year_only=in_experience_section)
        if range_yrs is not None:
            range_matches.append((range_yrs, stripped))

        for line in split_sentences_and_lines(stripped):
            lower = line.lower()
            if re.search(r"\b(no experience|never worked|0 years|fresher)\b", lower):
                continue
            # Remove dataset coverage spans before checking work duration!
            scrubbed = DATASET_COVERAGE_RE.sub(" ", lower)

            for m in re.finditer(
                r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b(?:\s+of)?(?:\s+\w+){0,3}\s*(?:experience|exp|in|with|work|preferred|required)?",
                scrubbed,
            ):
                val = float(m.group(1))
                if 0 < val <= 40:
                    year_matches.append((val, line))

            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:months?|mos?)\b", scrubbed):
                val = float(m.group(1)) / 12.0
                if 0 < val <= 10:
                    month_matches.append((val, line))

    if range_matches:
        total_range = round(sum(v for v, _ in range_matches), 2)
        snippets = "; ".join(s for _, s in range_matches)
        return total_range, snippets
    if year_matches:
        best_val, best_line = max(year_matches, key=lambda x: x[0])
        return round(best_val, 2), best_line
    if month_matches:
        best_val, best_line = max(month_matches, key=lambda x: x[0])
        return round(best_val, 2), best_line

    return 0.0, "No experience duration explicitly mentioned"
