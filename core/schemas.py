"""Phase 1: Pydantic v2 domain models shared by every SpecGuard module."""
from __future__ import annotations

import operator as _operator
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SGModel(BaseModel):
    """Base model: strict about unknown fields, validates on assignment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- #
# Operators & constraints
# --------------------------------------------------------------------------- #
class Operator(str, Enum):
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    EQ = "=="
    NE = "!="

    def apply(self, left: Any, right: Any) -> bool:
        return bool(_OPS[self.value](left, right))

    def flipped(self) -> "Operator":
        """Operator after swapping operands: ``a < b`` is ``b > a``."""
        return _FLIP[self]

    def negated(self) -> "Operator":
        """Logical negation: ``not (a < b)`` is ``a >= b``."""
        return _NEGATE[self]

    @classmethod
    def parse(cls, symbol: str) -> "Operator":
        key = _ALIASES.get(symbol.strip(), symbol.strip())
        return cls(key)


_OPS = {
    "<": _operator.lt,
    "<=": _operator.le,
    ">": _operator.gt,
    ">=": _operator.ge,
    "==": _operator.eq,
    "!=": _operator.ne,
}
_ALIASES = {"=": "==", "≤": "<=", "≥": ">=", "≠": "!=", "<>": "!=", "=<": "<=", "=>": ">="}
_FLIP = {
    Operator.LT: Operator.GT,
    Operator.LE: Operator.GE,
    Operator.GT: Operator.LT,
    Operator.GE: Operator.LE,
    Operator.EQ: Operator.EQ,
    Operator.NE: Operator.NE,
}
_NEGATE = {
    Operator.LT: Operator.GE,
    Operator.LE: Operator.GT,
    Operator.GT: Operator.LE,
    Operator.GE: Operator.LT,
    Operator.EQ: Operator.NE,
    Operator.NE: Operator.EQ,
}


class Constraint(SGModel):
    """A machine-checkable numeric/relational constraint extracted from spec text."""

    subject: str = ""
    operator: Operator
    value: float | str
    unit: str | None = None
    raw: str = ""

    def evaluate(self, actual: float) -> bool:
        if isinstance(self.value, str):
            raise TypeError("Cannot numerically evaluate a non-numeric constraint")
        return self.operator.apply(actual, self.value)

    def describe(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        subject = f"{self.subject} " if self.subject else ""
        return f"{subject}{self.operator.value} {self.value:g}{unit}" if isinstance(
            self.value, (int, float)
        ) else f"{subject}{self.operator.value} {self.value}{unit}"


class Modality(str, Enum):
    MUST = "MUST"
    MUST_NOT = "MUST_NOT"
    SHOULD = "SHOULD"
    SHOULD_NOT = "SHOULD_NOT"
    MAY = "MAY"
    INFO = "INFO"


class Priority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SpecRelation(str, Enum):
    OVERRIDES = "OVERRIDES"
    DEPENDS_ON = "DEPENDS_ON"
    REFERENCES = "REFERENCES"
    SHARES_ENTITY = "SHARES_ENTITY"


# --------------------------------------------------------------------------- #
# Specification knowledge graph data
# --------------------------------------------------------------------------- #
class SpecDocument(SGModel):
    source_file: str
    format: str
    sha256: str
    num_lines: int = 0
    num_pages: int | None = None
    num_rules: int = 0


class SpecRule(SGModel):
    id: str
    title: str
    text: str
    source_file: str
    section: str | None = None
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    page: int | None = None
    modality: Modality = Modality.INFO
    priority: Priority = Priority.MEDIUM
    constraints: list[Constraint] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    overrides: list[str] = Field(default_factory=list)
    overridden_by: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    auto_generated: bool = False

    @model_validator(mode="after")
    def _check_lines(self) -> "SpecRule":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class SpecEdge(SGModel):
    source: str
    target: str
    relation: SpecRelation


class SpecKGData(SGModel):
    """JSON-serialisable snapshot of a SpecKG."""

    documents: list[SpecDocument] = Field(default_factory=list)
    rules: list[SpecRule] = Field(default_factory=list)
    edges: list[SpecEdge] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Code knowledge graph data (populated in Phase 3)
# --------------------------------------------------------------------------- #
class SymbolKind(str, Enum):
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    CONSTANT = "constant"


class CodeLiteral(SGModel):
    name: str | None = None
    value: float | int | str | bool | None = None
    line: int = 0
    context: str = ""


class CodeComparison(SGModel):
    left: str
    operator: str
    right: str
    line: int = 0


class CodeSymbol(SGModel):
    id: str  # "<relative/posix/path.py>::<qualname>"
    name: str
    qualname: str
    kind: SymbolKind
    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    source: str = ""
    signature: str = ""
    docstring: str | None = None
    decorators: list[str] = Field(default_factory=list)
    parent_class: str | None = None
    bases: list[str] = Field(default_factory=list)
    calls: list[str] = Field(default_factory=list)
    resolved_calls: list[str] = Field(default_factory=list)
    literals: list[CodeLiteral] = Field(default_factory=list)
    comparisons: list[CodeComparison] = Field(default_factory=list)
    reachable: bool = True


class CodeEdge(SGModel):
    source: str
    target: str
    relation: str  # CALLS | DEFINES | IMPORTS | INHERITS | USES_CONSTANT


class SkippedFile(SGModel):
    file: str
    reason: str


class CodeKGData(SGModel):
    root: str = ""
    symbols: list[CodeSymbol] = Field(default_factory=list)
    edges: list[CodeEdge] = Field(default_factory=list)
    skipped_files: list[SkippedFile] = Field(default_factory=list)
    file_hashes: dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Alignment, drift audit and self-healing results (Phases 4 and 5)
# --------------------------------------------------------------------------- #
class Alignment(SGModel):
    rule_id: str
    symbol_id: str
    score: float
    hops: int = 0
    evidence: list[str] = Field(default_factory=list)


class DriftKind(str, Enum):
    THRESHOLD_MISMATCH = "threshold_mismatch"
    OFF_BY_ONE = "off_by_one"
    INVERTED_LOGIC = "inverted_logic"
    MISSING_CHECK = "missing_check"
    WRONG_CONSTANT = "wrong_constant"
    OTHER = "other"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DriftFinding(SGModel):
    finding_id: str
    rule_id: str
    kind: DriftKind = DriftKind.OTHER
    severity: Severity = Severity.MEDIUM
    symbol_ids: list[str] = Field(default_factory=list)
    file_paths: list[str] = Field(default_factory=list)
    expected: str = ""
    actual: str = ""
    explanation: str = ""
    evidence_lines: list[int] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class DriftReport(SGModel):
    findings: list[DriftFinding] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=100.0)
    rules_checked: int = 0
    rules_compliant: int = 0
    rules_drifted: int = 0
    rules_skipped: int = 0

    @property
    def is_compliant(self) -> bool:
        return not self.findings and self.score == 0.0


class PatchProposal(SGModel):
    diff: str
    files: list[str] = Field(default_factory=list)
    finding_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    attempt: int = 1


class SandboxResult(SGModel):
    applied: bool = False
    passed: bool = False
    timed_out: bool = False
    tests_modified: bool = False
    blocked_paths: list[str] = Field(default_factory=list)
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    failed_tests: list[str] = Field(default_factory=list)
    duration_s: float = 0.0
    error: str | None = None


class AttemptRecord(SGModel):
    attempt: int
    proposal: PatchProposal | None = None
    sandbox: SandboxResult | None = None
    note: str = ""


class HealingStatus(str, Enum):
    COMPLIANT = "COMPLIANT"
    PATCHED = "PATCHED"
    MANUAL_REVIEW_REQUIRED = "MANUAL_REVIEW_REQUIRED"


class HealingOutcome(SGModel):
    status: HealingStatus
    initial_report: DriftReport
    final_report: DriftReport | None = None
    attempts: list[AttemptRecord] = Field(default_factory=list)
    final_diff: str = ""
    message: str = ""

    @property
    def needs_manual_review(self) -> bool:
        return self.status == HealingStatus.MANUAL_REVIEW_REQUIRED
