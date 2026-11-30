"""Phase 2: Specification Knowledge Graph (SpecKG) builder for Markdown, TXT and PDF specs."""
from __future__ import annotations

import codecs
import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Iterable, NamedTuple

import networkx as nx
from loguru import logger

from core.llm_client import BaseLLM, LLMError, detect_prompt_injection, wrap_untrusted
from core.schemas import (
    Constraint,
    Modality,
    Operator,
    Priority,
    SpecDocument,
    SpecEdge,
    SpecKGData,
    SpecRelation,
    SpecRule,
)

__all__ = [
    "SpecParseError",
    "ParsedSpec",
    "SpecKG",
    "SpecKGBuilder",
    "extract_constraints",
    "normalize_path",
    "detect_format",
]


class SpecParseError(ValueError):
    """Raised when a specification file cannot be parsed at all (binary, corrupt PDF, ...)."""


class ParsedSpec(NamedTuple):
    document: SpecDocument
    rules: list[SpecRule]
    warnings: list[str]


# --------------------------------------------------------------------------- #
# Paths and formats
# --------------------------------------------------------------------------- #
def normalize_path(path: str | Path) -> str:
    """Normalise Windows/POSIX/mixed separators into a clean POSIX-style relative string."""
    text = str(path).replace("\\", "/")
    text = re.sub(r"/{2,}", "/", text)
    return PurePosixPath(text).as_posix() if text else ""


def _resolve_existing(path: str | Path) -> Path:
    direct = Path(path)
    if direct.exists():
        return direct
    alternative = Path(normalize_path(path))
    if alternative.exists():
        return alternative
    raise FileNotFoundError(f"Specification file not found: {path}")


_FORMAT_BY_SUFFIX = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".text": "text",
    ".rst": "text",
    ".pdf": "pdf",
}


def detect_format(name: str | Path) -> str:
    suffix = PurePosixPath(normalize_path(name)).suffix.lower()
    return _FORMAT_BY_SUFFIX.get(suffix, "text")


# --------------------------------------------------------------------------- #
# Text decoding / PDF extraction
# --------------------------------------------------------------------------- #
def _decode(data: bytes) -> str:
    is_utf16 = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    if b"\x00" in data[:4096] and not is_utf16:
        raise SpecParseError("File looks binary (NUL bytes found); expected text")
    if is_utf16:
        text = data.decode("utf-16")
    else:
        text = None
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = data.decode("utf-8", errors="replace")
    return text.replace("\u00a0", " ")


def _import_pymupdf():
    try:
        import pymupdf  # type: ignore

        return pymupdf
    except ImportError:
        try:
            import fitz  # type: ignore

            return fitz
        except ImportError as exc:
            raise SpecParseError("PDF support requires the 'pymupdf' package") from exc


_PDF_BULLETS = re.compile(r"^\s*[•●▪◦‣]\s*")


def _extract_pdf(data: bytes) -> tuple[list[str], list[int], int]:
    pymupdf = _import_pymupdf()
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise SpecParseError(f"Could not open PDF: {exc}") from exc
    try:
        if getattr(doc, "needs_pass", False):
            raise SpecParseError("PDF is password protected")
        lines: list[str] = []
        pages: list[int] = []
        count = 0
        for page_no, page in enumerate(doc, start=1):
            count += 1
            raw = page.get_text("text") or ""
            for line in _split_lines(raw):
                cleaned = unicodedata.normalize("NFKC", line).replace("\u00ad", "")
                cleaned = _PDF_BULLETS.sub("- ", cleaned)
                lines.append(cleaned.rstrip())
                pages.append(page_no)
        return lines, pages, count
    except SpecParseError:
        raise
    except Exception as exc:
        raise SpecParseError(f"Failed to extract PDF text: {exc}") from exc
    finally:
        doc.close()


def _split_lines(text: str) -> list[str]:
    return re.split(r"\r\n|\r|\n", text)


# --------------------------------------------------------------------------- #
# Constraint extraction
# --------------------------------------------------------------------------- #
_OP_PHRASES: dict[str, str] = {}


def _register(symbol: str, *phrases: str) -> None:
    for phrase in phrases:
        _OP_PHRASES[phrase] = symbol


_register(
    "<=",
    "at most", "no more than", "not more than", "not exceed", "not exceeding", "up to",
    "maximum of", "maximum", "max of", "max", "within", "at or below", "no greater than",
    "not greater than", "not be more than", "not be greater than", "not be above", "not above",
    "no higher than", "≤", "<=", "=<",
)
_register(
    ">=",
    "at least", "no less than", "not less than", "minimum of", "minimum", "min of", "at or above",
    "no fewer than", "not fewer than", "not be less than", "not be fewer than", "not be below",
    "not below", "after", "≥", ">=", "=>",
)
_register("<", "fewer than", "less than", "below", "under", "lower than", "strictly less than", "<")
_register(
    ">",
    "more than", "greater than", "exceeds", "exceeding", "exceed", "above", "over", "higher than",
    "strictly greater than", ">",
)
_register("==", "exactly", "equal to", "equals", "equal", "precisely", "==")
_register("!=", "not equal to", "not equal", "differ from", "other than", "≠", "!=")

_OP_ALT = "|".join(re.escape(p) for p in sorted(_OP_PHRASES, key=len, reverse=True))
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CUR = r"(?:[₹$€£]|(?:INR|USD|EUR|GBP|Rs)\.?(?![A-Za-z]))"

_CONSTRAINT_RE = re.compile(
    rf"(?<![A-Za-z])(?P<op>{_OP_ALT})(?![A-Za-z])\s*(?:(?:of|to|be)\s+)?"
    rf"(?:(?P<cur>{_CUR})\s*)?(?P<num>{_NUM})(?P<pct>\s*%)?"
    rf"(?=(?P<tail>(?:\s+[A-Za-z]+){{0,3}}))",
    re.IGNORECASE,
)
_BARE_RE = re.compile(
    rf"(?<![A-Za-z])(?:for|of|at|every|each|is|be|equals?)\s+(?:(?P<cur>{_CUR})\s*)?(?P<num>{_NUM})"
    rf"(?P<pct>\s*%)?(?=(?P<tail>(?:\s+[A-Za-z]+){{0,3}}))",
    re.IGNORECASE,
)

_CUR_CODES = {
    "₹": "INR", "$": "USD", "€": "EUR", "£": "GBP",
    "inr": "INR", "usd": "USD", "eur": "EUR", "gbp": "GBP", "rs": "INR",
}
_UNIT_MAP = {
    "day": "day", "days": "day", "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
    "minute": "minute", "minutes": "minute", "second": "second", "seconds": "second",
    "week": "week", "weeks": "week", "month": "month", "months": "month", "year": "year", "years": "year",
    "attempt": "attempt", "attempts": "attempt", "retry": "retry", "retries": "retry",
    "character": "character", "characters": "character", "char": "character", "chars": "character",
    "percent": "%", "time": "time", "times": "time", "request": "request", "requests": "request",
    "transaction": "transaction", "transactions": "transaction", "session": "session",
    "sessions": "session", "item": "item", "items": "item", "byte": "byte", "bytes": "byte",
    "kb": "kb", "mb": "mb", "gb": "gb", "inr": "INR", "usd": "USD", "eur": "EUR", "gbp": "GBP",
    "rupee": "INR", "rupees": "INR", "dollar": "USD", "dollars": "USD", "euro": "EUR", "euros": "EUR",
}
_UNIT_ADJECTIVES = frozenset(
    {"failed", "consecutive", "unsuccessful", "invalid", "additional", "more", "total", "business", "calendar"}
)
_SUBJECT_STOP = frozenset(
    {
        "must", "shall", "should", "may", "can", "will", "could", "would", "be", "been", "is", "are", "was",
        "not", "no", "the", "a", "an", "only", "to", "for", "of", "that", "which", "if", "when", "then",
        "and", "or", "with", "by", "in", "on", "at", "per", "each", "every", "it", "its", "this", "than",
        "any", "all", "also", "least", "most", "up", "have", "has", "being", "as", "from", "into",
    }
) | frozenset(_UNIT_MAP)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9₹$€£])")


def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]


def _resolve_unit(cur: str | None, pct: str | None, tail: str) -> str | None:
    if cur:
        return _CUR_CODES.get(cur.strip().rstrip(".").lower())
    if pct:
        return "%"
    for word in re.findall(r"[A-Za-z]+", tail)[:2]:
        lowered = word.lower()
        if lowered in _UNIT_MAP:
            return _UNIT_MAP[lowered]
        if lowered in _UNIT_ADJECTIVES:
            continue
        break
    return None


def _subject_from(segment: str) -> str:
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_]*", re.split(r"[.;:!?]", segment)[-1])]
    kept = [w for w in words if w not in _SUBJECT_STOP]
    return " ".join(kept[-4:])


def extract_constraints(text: str, fallback_subject: str = "") -> list[Constraint]:
    """Deterministically extract relational constraints (``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``)."""
    results: list[Constraint] = []
    seen: set[tuple[str, str, float, str | None]] = set()

    def add(subject: str, op: str, number: str, unit: str | None, raw: str) -> None:
        value = float(number.replace(",", ""))
        key = (subject, op, value, unit)
        if key in seen:
            return
        seen.add(key)
        results.append(
            Constraint(subject=subject, operator=Operator(op), value=value, unit=unit, raw=raw.strip())
        )

    for sentence in _split_sentences(text):
        found_in_sentence = False
        previous_end = 0
        previous_subject = ""
        for match in _CONSTRAINT_RE.finditer(sentence):
            segment = sentence[previous_end : match.start()]
            subject = _subject_from(segment) or previous_subject or fallback_subject
            unit = _resolve_unit(match.group("cur"), match.group("pct"), match.group("tail") or "")
            add(subject, _OP_PHRASES[match.group("op").lower()], match.group("num"), unit, match.group(0))
            previous_end = match.end()
            previous_subject = subject
            found_in_sentence = True
        if found_in_sentence:
            continue
        for match in _BARE_RE.finditer(sentence):
            unit = _resolve_unit(match.group("cur"), match.group("pct"), match.group("tail") or "")
            if unit is None:
                continue
            subject = _subject_from(sentence[: match.start()]) or fallback_subject
            add(subject, "==", match.group("num"), unit, match.group(0))
    return results


# --------------------------------------------------------------------------- #
# Rule parsing
# --------------------------------------------------------------------------- #
_ID_PREFIXES = r"(?:RULE|REQUIREMENT|REQ|SPEC|FR|NFR|BR|SEC|POL|R)"
_ID = rf"{_ID_PREFIXES}-\d{{1,4}}"
RULE_ID_RE = re.compile(rf"(?<![A-Za-z0-9]){_ID}(?![A-Za-z0-9])", re.IGNORECASE)

_RULE_START_RE = re.compile(
    r"^\s*(?P<hashes>#{1,6}\s+)?(?:[-*+•●▪◦‣]\s+)?(?:\d+[.)]\s+)?(?:\*\*|__)?\[?"
    rf"(?P<id>{_ID})"
    r"(?![A-Za-z0-9])\]?(?:\*\*|__)?(?:\s*\((?P<paren>[^)]*)\))?\s*(?:[:\-–—.]\s*)?(?P<rest>.*)$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^\s{0,3}(?P<hashes>#{1,6})\s+(?P<title>.*?)\s*#*\s*$")
_REL_RE = re.compile(
    r"\b(?P<kw>OVERRIDDEN\s+BY|SUPERSEDED\s+BY|OVERRIDES|OVERRIDE|SUPERSEDES|DEPENDS\s+ON|REQUIRES|"
    r"EXTENDS|REFERS\s+TO|SEE)\s*:?\s*"
    rf"(?P<ids>{_ID}(?:\s*(?:,|and|&)\s*{_ID})*)",
    re.IGNORECASE,
)
_PRIORITY_RE = re.compile(r"priority\s*[:=]\s*(critical|high|medium|low)|\bP([0-3])\b", re.IGNORECASE)
_P_LEVELS = {"0": Priority.CRITICAL, "1": Priority.HIGH, "2": Priority.MEDIUM, "3": Priority.LOW}
_NORMATIVE_RE = re.compile(r"\b(?:MUST(?:\s+NOT)?|SHALL(?:\s+NOT)?|SHOULD(?:\s+NOT)?|REQUIRED)\b")

_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CONST_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_CAMEL_RE = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b")
_FILE_RE = re.compile(r"\b[\w./\\-]+\.py\b")

_KEYWORD_STOP = frozenset(
    "a an the and or but if then else when while of to for in on at by with without from into onto over under "
    "is are was were be been being it its this that these those as than so such not no nor only also any all each "
    "every per must shall should may can will would could might have has had do does did their there which who whom "
    "whose what where why how more most less least very rule rules priority".split()
)


def _uniq(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _clean_inline(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\*\*|__|`", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _first_sentence(text: str, limit: int) -> str:
    parts = _SENT_SPLIT_RE.split(text.strip(), maxsplit=1)
    return (parts[0] if parts else "")[:limit].rstrip()


def _detect_modality(text: str) -> Modality:
    if re.search(r"\b(?:MUST|SHALL)\s+NOT\b", text, re.IGNORECASE):
        return Modality.MUST_NOT
    if re.search(r"\bSHOULD\s+NOT\b", text, re.IGNORECASE):
        return Modality.SHOULD_NOT
    if re.search(r"\b(?:MUST|SHALL|REQUIRED)\b", text, re.IGNORECASE):
        return Modality.MUST
    if re.search(r"\b(?:SHOULD|RECOMMENDED)\b", text, re.IGNORECASE):
        return Modality.SHOULD
    if re.search(r"\bMAY\b", text):
        return Modality.MAY
    return Modality.INFO


def _detect_priority(text: str) -> Priority:
    match = _PRIORITY_RE.search(text)
    if not match:
        return Priority.MEDIUM
    if match.group(1):
        return Priority(match.group(1).lower())
    return _P_LEVELS[match.group(2)]


def _extract_entities(raw: str) -> list[str]:
    found: list[str] = []
    for token in _BACKTICK_RE.findall(raw):
        token = token.strip().rstrip("()").strip()
        if token and not RULE_ID_RE.fullmatch(token):
            found.append(token)
    for pattern in (_CONST_RE, _SNAKE_RE, _CAMEL_RE, _FILE_RE):
        found.extend(pattern.findall(raw))
    return _uniq(e.strip() for e in found if e.strip())


def _extract_keywords(text: str, entities: list[str]) -> list[str]:
    blob = (text + " " + " ".join(entities)).lower().replace("_", " ")
    words = re.findall(r"[a-z][a-z0-9]{2,}", blob)
    return _uniq(w for w in words if w not in _KEYWORD_STOP)[:40]


def _extract_relations(blob: str, own_id: str) -> dict[str, list[str]]:
    overrides: list[str] = []
    overridden_by: list[str] = []
    depends_on: list[str] = []
    references: list[str] = []
    for match in _REL_RE.finditer(blob):
        keyword = re.sub(r"\s+", " ", match.group("kw").upper())
        ids = [i.upper() for i in RULE_ID_RE.findall(match.group("ids"))]
        if keyword in ("OVERRIDES", "OVERRIDE", "SUPERSEDES"):
            overrides.extend(ids)
        elif keyword in ("OVERRIDDEN BY", "SUPERSEDED BY"):
            overridden_by.extend(ids)
        elif keyword in ("DEPENDS ON", "REQUIRES", "EXTENDS"):
            depends_on.extend(ids)
        else:
            references.extend(ids)
    overrides = [i for i in _uniq(overrides) if i != own_id]
    overridden_by = [i for i in _uniq(overridden_by) if i != own_id]
    depends_on = [i for i in _uniq(depends_on) if i != own_id]
    typed_references = [i for i in _uniq(references) if i != own_id]
    assigned = set(overrides) | set(overridden_by) | set(depends_on) | set(typed_references)
    mentioned = [i.upper() for i in RULE_ID_RE.findall(blob)]
    extra = [i for i in _uniq(mentioned) if i != own_id and i not in assigned]
    return {
        "overrides": overrides,
        "overridden_by": overridden_by,
        "depends_on": depends_on,
        "references": typed_references + extra,
    }


def _finalize_rule(
    *,
    rule_id: str,
    title: str,
    text: str,
    raw_text: str,
    relation_blob: str,
    source: str,
    section: str | None,
    line_start: int,
    line_end: int,
    page: int | None,
    auto: bool,
) -> SpecRule:
    entities = _extract_entities(raw_text)
    relations = _extract_relations(relation_blob, rule_id)
    return SpecRule(
        id=rule_id,
        title=title or rule_id,
        text=text,
        source_file=source,
        section=section,
        line_start=line_start,
        line_end=max(line_end, line_start),
        page=page,
        modality=_detect_modality(text),
        priority=_detect_priority(relation_blob),
        constraints=extract_constraints(text, fallback_subject=_subject_from(title)),
        entities=entities,
        keywords=_extract_keywords(text, entities),
        auto_generated=auto,
        **relations,
    )


@dataclass
class _Pending:
    rule_id: str
    paren: str
    rest: str
    kind: str  # "heading" | "inline"
    line_start: int
    last_line: int
    page: int | None
    section: str | None
    body: list[str] = field(default_factory=list)


def _rule_from_pending(pending: _Pending, source: str) -> SpecRule:
    rest_raw = pending.rest.strip().lstrip("*_ ").strip()
    raw_text = "\n".join([rest_raw] + pending.body)
    rest = _clean_inline(rest_raw)
    body = _clean_inline(" ".join(pending.body))
    if pending.kind == "heading":
        if rest and body:
            head = rest.rstrip(" :;,")
            text = f"{head}{'' if head[-1:] in '.!?' else '.'} {body}"
        else:
            text = rest or body
        title = rest or _first_sentence(body, 100)
    else:
        text = " ".join(part for part in (rest, body) if part)
        title = _first_sentence(text, 100)
    relation_blob = f"{pending.paren}. {text}" if pending.paren else text
    return _finalize_rule(
        rule_id=pending.rule_id,
        title=title,
        text=text,
        raw_text=raw_text,
        relation_blob=relation_blob,
        source=source,
        section=pending.section,
        line_start=pending.line_start,
        line_end=pending.last_line,
        page=pending.page,
        auto=False,
    )


def _parse_lines(lines: list[str], pages: list[int], source: str) -> list[SpecRule]:
    rules: list[SpecRule] = []
    stack: list[tuple[int, str]] = []
    pending: _Pending | None = None
    in_fence = False

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            rules.append(_rule_from_pending(pending, source))
            pending = None

    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence:
            match = _RULE_START_RE.match(line)
            if match:
                flush()
                pending = _Pending(
                    rule_id=match.group("id").upper(),
                    paren=match.group("paren") or "",
                    rest=match.group("rest") or "",
                    kind="heading" if match.group("hashes") else "inline",
                    line_start=index,
                    last_line=index,
                    page=pages[index - 1] if pages else None,
                    section=" > ".join(title for _, title in stack) or None,
                )
                continue
            heading = _HEADING_RE.match(line)
            if heading:
                flush()
                level = len(heading.group("hashes"))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, _clean_inline(heading.group("title"))))
                continue
            if pending is not None and pending.kind == "inline" and not stripped:
                flush()
                continue
        if pending is not None and stripped:
            pending.body.append(stripped)
            pending.last_line = index
    flush()
    return rules


def _auto_rules(lines: list[str], pages: list[int], source: str) -> list[SpecRule]:
    """Fallback for specs without rule IDs: uppercase MUST/SHALL/SHOULD sentences become AUTO rules."""
    rules: list[SpecRule] = []
    paragraph: list[tuple[int, str]] = []
    in_fence = False

    def flush() -> None:
        if not paragraph:
            return
        start, end = paragraph[0][0], paragraph[-1][0]
        text = _clean_inline(" ".join(chunk for _, chunk in paragraph))
        for sentence in _split_sentences(text):
            if _NORMATIVE_RE.search(sentence):
                rid = f"AUTO-{len(rules) + 1:03d}"
                rules.append(
                    _finalize_rule(
                        rule_id=rid,
                        title=sentence[:80].rstrip(),
                        text=sentence,
                        raw_text=sentence,
                        relation_blob=sentence,
                        source=source,
                        section=None,
                        line_start=start,
                        line_end=end,
                        page=pages[start - 1] if pages else None,
                        auto=True,
                    )
                )
        paragraph.clear()

    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            flush()
            continue
        if in_fence or _HEADING_RE.match(line) or not stripped:
            flush()
            continue
        paragraph.append((index, stripped))
    flush()
    return rules


# --------------------------------------------------------------------------- #
# SpecKG
# --------------------------------------------------------------------------- #
class SpecKG:
    """Specification Knowledge Graph: documents, sections, rules, entities and rule relations."""

    def __init__(self) -> None:
        self._documents: dict[str, SpecDocument] = {}
        self._rules: dict[str, SpecRule] = {}
        self._parse_warnings: list[str] = []
        self._graph_warnings: list[str] = []
        self._edges: list[SpecEdge] = []
        self._overridden: set[str] = set()
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()

    # ---- mutation -------------------------------------------------------- #
    def remove_document(self, source_file: str, rebuild: bool = True) -> None:
        source = normalize_path(source_file)
        self._documents.pop(source, None)
        for rid in [rid for rid, rule in self._rules.items() if rule.source_file == source]:
            del self._rules[rid]
        if rebuild:
            self.rebuild()

    def add_document(
        self,
        document: SpecDocument,
        rules: Iterable[SpecRule],
        warnings: Iterable[str] = (),
        rebuild: bool = True,
    ) -> None:
        if document.source_file in self._documents:
            self.remove_document(document.source_file, rebuild=False)
        self._documents[document.source_file] = document
        self._parse_warnings.extend(warnings)
        for rule in rules:
            if rule.id in self._rules:
                suffix = 2
                while f"{rule.id}#{suffix}" in self._rules:
                    suffix += 1
                new_id = f"{rule.id}#{suffix}"
                self._parse_warnings.append(
                    f"Duplicate rule id {rule.id} in {rule.source_file}; renamed to {new_id}"
                )
                rule = rule.model_copy(update={"id": new_id})
            self._rules[rule.id] = rule
        if rebuild:
            self.rebuild()

    # ---- read access ----------------------------------------------------- #
    @property
    def documents(self) -> list[SpecDocument]:
        return list(self._documents.values())

    @property
    def rules(self) -> list[SpecRule]:
        return list(self._rules.values())

    @property
    def warnings(self) -> list[str]:
        return self._parse_warnings + self._graph_warnings

    @property
    def edges(self) -> list[SpecEdge]:
        return list(self._edges)

    def __len__(self) -> int:
        return len(self._rules)

    def __contains__(self, rule_id: object) -> bool:
        return rule_id in self._rules

    def get_rule(self, rule_id: str) -> SpecRule:
        try:
            return self._rules[rule_id]
        except KeyError as exc:
            raise KeyError(f"Unknown rule id {rule_id!r}") from exc

    def overridden_ids(self) -> set[str]:
        return set(self._overridden)

    def overridden_by(self, rule_id: str) -> list[str]:
        return sorted(e.source for e in self._edges if e.relation == SpecRelation.OVERRIDES and e.target == rule_id)

    def effective_rules(self) -> list[SpecRule]:
        """Rules that are not superseded by an OVERRIDES relation (these are the ones to audit)."""
        return [rule for rule in self._rules.values() if rule.id not in self._overridden]

    # ---- graph construction --------------------------------------------- #
    def rebuild(self) -> None:
        graph = nx.MultiDiGraph()
        warnings: list[str] = []

        for source, document in self._documents.items():
            graph.add_node(f"doc:{source}", kind="document", label=source, format=document.format)

        for rule in self._rules.values():
            rule_node = f"rule:{rule.id}"
            graph.add_node(
                rule_node,
                kind="rule",
                label=rule.id,
                title=rule.title,
                text=rule.text,
                source_file=rule.source_file,
                modality=rule.modality.value,
                priority=rule.priority.value,
            )
            doc_node = f"doc:{rule.source_file}"
            if rule.section:
                section_node = f"sec:{rule.source_file}::{rule.section}"
                if not graph.has_node(section_node):
                    graph.add_node(section_node, kind="section", label=rule.section)
                    graph.add_edge(doc_node, section_node, key="CONTAINS", relation="CONTAINS")
                graph.add_edge(section_node, rule_node, key="HAS_RULE", relation="HAS_RULE")
            else:
                graph.add_edge(doc_node, rule_node, key="HAS_RULE", relation="HAS_RULE")
            for entity in rule.entities:
                entity_node = f"ent:{entity.lower()}"
                if not graph.has_node(entity_node):
                    graph.add_node(entity_node, kind="entity", label=entity)
                graph.add_edge(rule_node, entity_node, key="MENTIONS", relation="MENTIONS")

        declared: list[tuple[str, str, SpecRelation]] = []
        for rule in self._rules.values():
            declared.extend((rule.id, target, SpecRelation.OVERRIDES) for target in rule.overrides)
            declared.extend((source, rule.id, SpecRelation.OVERRIDES) for source in rule.overridden_by)
            declared.extend((rule.id, target, SpecRelation.DEPENDS_ON) for target in rule.depends_on)
            declared.extend((rule.id, target, SpecRelation.REFERENCES) for target in rule.references)

        edges: list[SpecEdge] = []
        seen: set[tuple[str, str, SpecRelation]] = set()
        for source, target, relation in declared:
            if source == target:
                continue
            missing = [rid for rid in (source, target) if rid not in self._rules]
            if missing:
                warnings.append(
                    f"Unresolved reference: {source} -{relation.value}-> {target} ({', '.join(missing)} not defined)"
                )
                continue
            key = (source, target, relation)
            if key in seen:
                continue
            seen.add(key)
            edges.append(SpecEdge(source=source, target=target, relation=relation))

        override_graph = nx.DiGraph()
        override_graph.add_edges_from(
            (e.source, e.target) for e in edges if e.relation == SpecRelation.OVERRIDES
        )
        cyclic: set[tuple[str, str]] = set()
        for component in nx.strongly_connected_components(override_graph):
            if len(component) > 1:
                members = sorted(component)
                warnings.append(f"OVERRIDES cycle detected among {', '.join(members)}; ignoring those overrides")
                cyclic.update(
                    (u, v) for u, v in override_graph.edges if u in component and v in component
                )
        edges = [
            e for e in edges
            if not (e.relation == SpecRelation.OVERRIDES and (e.source, e.target) in cyclic)
        ]

        for edge in edges:
            graph.add_edge(
                f"rule:{edge.source}",
                f"rule:{edge.target}",
                key=edge.relation.value,
                relation=edge.relation.value,
            )

        self.graph = graph
        self._edges = edges
        self._graph_warnings = _uniq(warnings)
        self._overridden = {e.target for e in edges if e.relation == SpecRelation.OVERRIDES}

    # ---- retrieval helpers ---------------------------------------------- #
    def rule_adjacency(self, max_entity_fanout: int = 8) -> nx.Graph:
        """Undirected rule-to-rule graph: explicit relations plus shared-entity links."""
        adjacency = nx.Graph()
        adjacency.add_nodes_from(self._rules)
        for edge in self._edges:
            if not adjacency.has_edge(edge.source, edge.target):
                adjacency.add_edge(edge.source, edge.target, relation=edge.relation.value)
        by_entity: dict[str, list[str]] = {}
        for rule in self._rules.values():
            for entity in rule.entities:
                by_entity.setdefault(entity.lower(), []).append(rule.id)
        for entity, rule_ids in by_entity.items():
            if 1 < len(rule_ids) <= max_entity_fanout:
                for first, second in combinations(rule_ids, 2):
                    if not adjacency.has_edge(first, second):
                        adjacency.add_edge(first, second, relation=SpecRelation.SHARES_ENTITY.value, via=entity)
        return adjacency

    def related_rules(self, rule_id: str, hops: int = 2) -> list[tuple[str, int]]:
        """Rules reachable within ``hops`` rule-to-rule hops, as ``(rule_id, distance)`` pairs."""
        if rule_id not in self._rules:
            raise KeyError(f"Unknown rule id {rule_id!r}")
        lengths = nx.single_source_shortest_path_length(self.rule_adjacency(), rule_id, cutoff=hops)
        return sorted(((rid, dist) for rid, dist in lengths.items() if rid != rule_id), key=lambda p: (p[1], p[0]))

    def stats(self) -> dict[str, int]:
        kinds: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            kinds[data.get("kind", "?")] = kinds.get(data.get("kind", "?"), 0) + 1
        return {
            "documents": len(self._documents),
            "rules": len(self._rules),
            "effective_rules": len(self.effective_rules()),
            "constraints": sum(len(r.constraints) for r in self._rules.values()),
            "entities": kinds.get("entity", 0),
            "relations": len(self._edges),
            "nodes": self.graph.number_of_nodes(),
            "graph_edges": self.graph.number_of_edges(),
        }

    # ---- serialisation --------------------------------------------------- #
    def to_data(self) -> SpecKGData:
        return SpecKGData(
            documents=self.documents,
            rules=self.rules,
            edges=self.edges,
            warnings=list(self._parse_warnings),
        )

    @classmethod
    def from_data(cls, data: SpecKGData) -> "SpecKG":
        kg = cls()
        for document in data.documents:
            kg.add_document(
                document,
                [r for r in data.rules if r.source_file == document.source_file],
                rebuild=False,
            )
        kg._parse_warnings = list(data.warnings)
        kg.rebuild()
        return kg

    def to_json(self) -> str:
        return self.to_data().model_dump_json(indent=2)

    @classmethod
    def from_json(cls, payload: str) -> "SpecKG":
        return cls.from_data(SpecKGData.model_validate_json(payload))


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
class SpecKGBuilder:
    """Parses specification files into a :class:`SpecKG`.

    Structure and constraints are extracted deterministically. If ``use_llm`` is set, rules for which
    regex found no constraints get an optional LLM enrichment pass; text that trips the prompt-injection
    heuristics is never sent to the LLM.
    """

    def __init__(self, llm: BaseLLM | None = None, use_llm: bool = False) -> None:
        self.llm = llm
        self.use_llm = use_llm and llm is not None

    def parse_bytes(self, data: bytes, source_name: str) -> ParsedSpec:
        source = normalize_path(source_name)
        fmt = detect_format(source)
        warnings: list[str] = []
        pages: list[int] = []
        num_pages: int | None = None
        if fmt == "pdf":
            lines, pages, num_pages = _extract_pdf(data)
        else:
            lines = _split_lines(_decode(data))
        document = SpecDocument(
            source_file=source,
            format=fmt,
            sha256=hashlib.sha256(data).hexdigest(),
            num_lines=len(lines),
            num_pages=num_pages,
        )
        if not any(line.strip() for line in lines):
            warnings.append(f"{source}: document is empty")
            return ParsedSpec(document, [], warnings)

        rules = _parse_lines(lines, pages, source)
        if not rules:
            rules = _auto_rules(lines, pages, source)
            if rules:
                warnings.append(f"{source}: no rule IDs found; derived {len(rules)} AUTO rule(s) from normative sentences")
        if not rules:
            warnings.append(f"{source}: no specification rules found")
        if self.use_llm and rules:
            self._enrich(rules, warnings)
        document.num_rules = len(rules)
        return ParsedSpec(document, rules, warnings)

    def parse_text(self, text: str, source_name: str = "inline.md") -> ParsedSpec:
        return self.parse_bytes(text.encode("utf-8"), source_name)

    def parse_file(self, path: str | Path) -> ParsedSpec:
        resolved = _resolve_existing(path)
        return self.parse_bytes(resolved.read_bytes(), normalize_path(path))

    def build(self, paths: Iterable[str | Path]) -> SpecKG:
        kg = SpecKG()
        for path in paths:
            try:
                parsed = self.parse_file(path)
            except SpecParseError as exc:
                message = f"{normalize_path(path)}: skipped ({exc})"
                logger.warning(message)
                kg._parse_warnings.append(message)
                continue
            kg.add_document(parsed.document, parsed.rules, parsed.warnings, rebuild=False)
        kg.rebuild()
        return kg

    def build_from_text(self, text: str, source_name: str = "inline.md") -> SpecKG:
        parsed = self.parse_text(text, source_name)
        kg = SpecKG()
        kg.add_document(parsed.document, parsed.rules, parsed.warnings)
        return kg

    def _enrich(self, rules: list[SpecRule], warnings: list[str]) -> None:
        assert self.llm is not None
        for rule in rules:
            if rule.constraints:
                continue
            flags = detect_prompt_injection(rule.text)
            if flags:
                warnings.append(
                    f"{rule.id}: possible prompt injection ({', '.join(flags)}); LLM enrichment skipped"
                )
                continue
            try:
                reply = self.llm.invoke_json(
                    "EXTRACT_CONSTRAINTS",
                    {"rule_id": rule.id, "subject": rule.title, "text": wrap_untrusted("spec_rule", rule.text)},
                )
            except LLMError as exc:
                warnings.append(f"{rule.id}: LLM enrichment failed ({exc})")
                continue
            parsed: list[Constraint] = []
            for item in reply if isinstance(reply, list) else []:
                try:
                    parsed.append(Constraint.model_validate(item))
                except Exception:
                    warnings.append(f"{rule.id}: discarded invalid LLM constraint {item!r}")
            if parsed:
                rule.constraints = parsed
