"""Reproducible, labelled mutations for the synthetic FinVault benchmark."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

SAMPLE_APP = Path(__file__).resolve().parent / "sample_app"


@dataclass(frozen=True)
class Edit:
    path: str
    old: str
    new: str


@dataclass(frozen=True)
class Truth:
    rule_id: str
    symbol_id: str


@dataclass(frozen=True)
class Scenario:
    id: str
    description: str
    edits: tuple[Edit, ...]
    truth: tuple[Truth, ...]


SCENARIOS = (
    Scenario("FV-01", "Authentication UI lockout notice drift", (
        Edit("auth.py", "return failed_attempts >= 5", "return failed_attempts >= 3"),
    ), (Truth("RULE-001", "auth.py::show_lockout_notice"),)),
    Scenario("FV-02", "Session reminder display window drift", (
        Edit("auth.py", "return notice_minutes <= 15", "return notice_minutes <= 20"),
    ), (Truth("RULE-002", "auth.py::keep_session_notice"),)),
    Scenario("FV-03", "Login history display cap drift", (
        Edit("auth.py", "return history_entries <= 20", "return history_entries <= 30"),
    ), (Truth("RULE-003", "auth.py::show_login_history"),)),
    Scenario("FV-04", "Daily withdrawal limit drift", (
        Edit("config_rules.py", "DAILY_LIMIT = 50000", "DAILY_LIMIT = 75000"),
    ), (Truth("RULE-004", "wallet.py::within_daily_limit"),)),
    Scenario("FV-05", "Maximum transfer amount drift", (
        Edit("wallet.py", "return transfer_amount <= 25000", "return transfer_amount <= 40000"),
    ), (Truth("RULE-005", "wallet.py::within_transfer_limit"),)),
    Scenario("FV-06", "Minimum deposit drift", (
        Edit("wallet.py", "return deposit_amount >= 100", "return deposit_amount >= 50"),
    ), (Truth("RULE-006", "wallet.py::meets_deposit_minimum"),)),
    Scenario("FV-07", "KYC review reminder drift", (
        Edit("kyc.py", "return review_days >= 30", "return review_days >= 45"),
    ), (Truth("RULE-007", "kyc.py::schedule_review"),)),
    Scenario("FV-08", "KYC document batch cap drift", (
        Edit("kyc.py", "return document_count <= 5", "return document_count <= 8"),
    ), (Truth("RULE-008", "kyc.py::within_document_batch"),)),
    Scenario("FV-09", "KYC reminder interval drift", (
        Edit("kyc.py", "return reminder_days >= 7", "return reminder_days >= 3"),
    ), (Truth("RULE-009", "kyc.py::can_send_reminder"),)),
    Scenario("FV-10", "Statement archive interval drift", (
        Edit("retention.py", "return statement_days >= 365", "return statement_days >= 400"),
    ), (Truth("RULE-010", "retention.py::archive_statement"),)),
    Scenario("FV-11", "Export expiration interval drift", (
        Edit("retention.py", "return export_hours >= 24", "return export_hours >= 48"),
    ), (Truth("RULE-011", "retention.py::expire_export"),)),
    Scenario("FV-12", "Activity summary window drift", (
        Edit("retention.py", "return summary_days <= 90", "return summary_days <= 120"),
    ), (Truth("RULE-012", "retention.py::keep_activity_summary"),)),
    Scenario("FV-13", "Off-by-one transfer boundary", (
        Edit("wallet.py", "return transfer_amount <= 25000", "return transfer_amount < 25000"),
    ), (Truth("RULE-005", "wallet.py::within_transfer_limit"),)),
    Scenario("FV-14", "Two-file deposit and statement drift", (
        Edit("wallet.py", "return deposit_amount >= 100", "return deposit_amount >= 60"),
        Edit("retention.py", "return statement_days >= 365", "return statement_days >= 400"),
    ), (Truth("RULE-006", "wallet.py::meets_deposit_minimum"),
        Truth("RULE-010", "retention.py::archive_statement"))),
    Scenario("FV-15", "Compliant formatting control", (
        Edit("kyc.py", "return document_count <= 5", "return (document_count <= 5)"),
    ), ()),
)


def inject(scenario: Scenario, destination: Path) -> Path:
    """Copy the fixture to a new directory and apply checked replacements there."""
    if scenario not in SCENARIOS:
        raise ValueError("Unknown FinVault scenario")
    shutil.copytree(
        SAMPLE_APP, destination,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    pending: dict[Path, str] = {}
    for edit in scenario.edits:
        path = destination / edit.path
        source = pending[path] if path in pending else path.read_text(encoding="utf-8")
        if source.count(edit.old) != 1:
            raise ValueError(f"{scenario.id}: expected one replacement in {edit.path}")
        pending[path] = source.replace(edit.old, edit.new, 1)
    for path, source in pending.items():
        path.write_text(source, encoding="utf-8")
    return destination

