"""Text processing for first rulings: RTF -> plain text -> masked claim section -> party type.

The same functions run in the Airflow `transform` task and in
`courtcls.training.train --source files`, so the features of a reproduced run are computed by
exactly the code that built the feature table.

Every function that shapes the model's input takes a feature version. "v1" is the behaviour the
first models were trained on and is kept as it was, so a v1 model is still served and reproduced
with v1 text. "v2" fixes three faults found in v1:
- the claim section was cut at any "постанови в" in the text (the heading pattern allows spaces
  between letters), and panel rulings ("УХВАЛИЛА:") had no end at all: v2 ends it only at an
  operative heading followed by a colon, in either gender;
- a short header put the ruling's own date next to a filing verb, so it was taken as the filing
  date: v2 skips a date equal to the ruling date that stands before the claim heading;
- case numbers with a four-digit year (640/12345/2021) were not masked: v2 masks them.
"""

import re
from datetime import date

from courtcls.config import FEATURE_VERSION

FEATURE_VERSIONS = ("v1", "v2")

MONTHS = {"січня": 1, "лютого": 2, "березня": 3, "квітня": 4, "травня": 5, "червня": 6,
          "липня": 7, "серпня": 8, "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12}
DATE = re.compile(r"(\d{1,2})[.\s](\d{2}|" + "|".join(MONTHS) + r")[.\s](\d{4})")
FILING_VERB = re.compile(r"надійш|звернув|звернул|подан|подав|подал|зареєстр", re.I)
CLAIM_HEADING = re.compile(r"[ву]\s*с\s*т\s*а\s*н\s*о\s*в\s*и\s*(?:в|л\s*а)", re.I)
OPERATIVE_HEADING = re.compile(r"у\s*х\s*в\s*а\s*л\s*и\s*в|п\s*о\s*с\s*т\s*а\s*н\s*о\s*в\s*и\s*в",
                               re.I)
# v2: an operative heading is followed by a colon; "ухвалила/постановила" are panel rulings
OPERATIVE_HEADING_V2 = re.compile(r"(?:у\s*х\s*в\s*а\s*л\s*и\s*(?:в|л\s*а)|"
                                  r"п\s*о\s*с\s*т\s*а\s*н\s*о\s*в\s*и\s*(?:в|л\s*а))\s*:", re.I)
CATEGORY_LEAK = re.compile(r"категорі[яї]\s*(?:справи\s*)?(?:№\s*)?\d{3,}", re.I)
JUDGE = re.compile(r"[Сс]удд[яіею]\s+[А-ЯІЇЄҐ][а-яіїєґ'’]+(?:\s+[А-ЯІЇЄҐ]\.\s*[А-ЯІЇЄҐ]\.)?")
CASE_NUMBER = re.compile(r"\b\d{2,6}/\d{1,7}/\d{2}\b")
CASE_NUMBER_V2 = re.compile(r"\b\d{2,6}/\d{1,7}/(?:\d{2}|(?:19|20)\d{2})\b")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Defendant type from the claim's opening ("... до <defendant> про ..."). Order matters: the first
# matching rule wins, so the specific agencies come before the generic "рада".
DEFENDANT_RULES = [
    ("pension_fund", re.compile(r"пенсійн\w*\s+фонд|\bПФУ\b|\bГУ\s+ПФУ", re.I)),
    ("military", re.compile(r"військов|\bТЦК|комплектуванн|оборони|збройних\s+сил|"
                            r"національн\w*\s+гварді", re.I)),
    ("tax", re.compile(r"податков|\bДПС\b|фіскальн", re.I)),
    ("police", re.compile(r"поліці|патрульн", re.I)),
    ("customs", re.compile(r"митн", re.I)),
    ("migration", re.compile(r"міграційн", re.I)),
    ("social_protection", re.compile(r"соціальн\w*\s+(?:захист|політик)|соцзахист", re.I)),
    ("enforcement", re.compile(r"виконавч\w*\s+служб|виконавц|юстиці", re.I)),
    ("local_council", re.compile(r"\bрад[аиіу]\b|сільськ|селищн|міськ\w*\s+голов", re.I)),
]
DEFENDANT_SPAN = re.compile(r"\bдо\s+(.{5,300}?)\s+про\b", re.S)


def rtf_to_text(raw: bytes) -> str:
    """Minimal RTF -> text for the register's cp1251 files."""
    s = raw.decode("latin-1")
    s = re.sub(r"\{\\fonttbl.*?\}\}", "", s, flags=re.S)
    s = re.sub(r"\{\\\*[^{}]*\}", "", s)
    s = re.sub(r"\\par(?![a-z])", "\n", s).replace("\\tab", " ").replace("\\~", " ")
    s = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes([int(m.group(1), 16)]).decode("cp1251"), s)
    s = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) % 65536), s)
    s = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", s)
    s = CONTROL_CHARS.sub(" ", s)  # NUL and other control bytes some RTF files carry
    return re.sub(r"\s+", " ", s.replace("{", "").replace("}", "")).strip()


def check_version(feature_version: str) -> str:
    if feature_version not in FEATURE_VERSIONS:
        raise ValueError(f"unknown feature version {feature_version!r}; known: {FEATURE_VERSIONS}")
    return feature_version


def operative_split(body: str, feature_version: str) -> str:
    """The text before the operative part ('ухвалив:'/'постановив:')."""
    if check_version(feature_version) == "v1":
        return OPERATIVE_HEADING.split(body, maxsplit=1)[0]
    return (OPERATIVE_HEADING_V2.split(body, maxsplit=1)[0] if OPERATIVE_HEADING_V2.search(body)
            else OPERATIVE_HEADING.split(body, maxsplit=1)[0])     # no heading with a colon


def claim_section(text: str, feature_version: str = FEATURE_VERSION) -> str:
    """The part after the first 'встановив' and before 'ухвалив'/'постановив'; '' if none."""
    head = CLAIM_HEADING.search(text)
    if not head:
        return ""
    return operative_split(text[head.end():], feature_version).strip(" :.-")


def mask(text: str, feature_version: str = FEATURE_VERSION) -> str:
    """Remove what leaks the label or is not known at registration."""
    text = CATEGORY_LEAK.sub("[CATEGORY]", text)
    text = JUDGE.sub("суддя [JUDGE]", text)
    numbers = CASE_NUMBER if check_version(feature_version) == "v1" else CASE_NUMBER_V2
    return numbers.sub("[CASE]", text)


def _parse_date(match: re.Match) -> date | None:
    day, month, year = match.groups()
    month_num = int(month) if month.isdigit() else MONTHS[month]
    try:
        return date(int(year), month_num, int(day))
    except ValueError:
        return None


def filing_date(text: str, ruled: date, feature_version: str = FEATURE_VERSION) -> date | None:
    """Latest date within 120 characters of a filing verb, before the operative part,
    no later than the ruling and at most a year before it."""
    v1 = check_version(feature_version) == "v1"
    body = OPERATIVE_HEADING.split(text)[0] if v1 else operative_split(text, feature_version)
    head = CLAIM_HEADING.search(body)
    header_end = head.start() if head and not v1 else -1
    found = []
    for m in DATE.finditer(body):
        d = _parse_date(m)
        if d == ruled and m.start() < header_end:   # the ruling's own date in its header
            continue
        window = body[max(0, m.start() - 120): m.end() + 120]
        if d and FILING_VERB.search(window) and 0 <= (ruled - d).days <= 365:
            found.append(d)
    return max(found) if found else None


def defendant_type(claim: str) -> str:
    """Rule-based party type: the defendant ("до <defendant> про"), else the agency in the claim's
    opening (an agency suing a private party, e.g. the tax service collecting a debt)."""
    span = DEFENDANT_SPAN.search(claim[:1500])
    for target in ([span.group(1)] if span else []) + [claim[:300]]:
        for name, rule in DEFENDANT_RULES:
            if rule.search(target):
                return name
    return "other"
