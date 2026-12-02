"""Evidence selection and remediation behaviour with tricky source structure."""
from app import analyze_project


def _project(tmp_path, source, specification):
    (tmp_path / "limits.py").write_text(source, encoding="utf-8")
    spec = tmp_path / "spec.md"
    spec.write_text(specification, encoding="utf-8")
    return spec


def test_hc02_dead_code_cannot_mask_live_drift(tmp_path):
    spec = _project(tmp_path, (
        "def _unused(amount):\n    return amount <= 10\n"
        "def allowed(amount):\n    return amount <= 12\n"
    ), "- RULE-001: Amount MUST be <= 10.\n")
    snapshot = analyze_project(tmp_path, spec)
    assert [finding["symbol_ids"] for finding in snapshot["report"]["findings"]] == [["limits.py::allowed"]]
    assert next(item for item in snapshot["symbols"] if item["id"] == "limits.py::_unused")["group"] == "unreachable"


def test_hc04_dashboard_marks_shadowed_rule_and_audits_override(tmp_path):
    spec = _project(tmp_path, "def allowed(amount):\n    return amount <= 8\n", (
        "- RULE-001: Amount MUST be <= 10.\n"
        "- RULE-002: Amount MUST be <= 8. Overrides RULE-001.\n"
    ))
    snapshot = analyze_project(tmp_path, spec)
    assert {item["id"]: item["group"] for item in snapshot["rules"]} == {
        "RULE-001": "overridden", "RULE-002": "rule",
    }
    assert snapshot["report"]["rules_compliant"] == 1


def test_hc01_shadowed_import_alias_does_not_get_a_call_edge(tmp_path):
    (tmp_path / "helper.py").write_text("def check(value):\n    return value\n", encoding="utf-8")
    spec = _project(tmp_path, (
        "from helper import check as guard\n"
        "def call_alias(value):\n    return guard(value)\n"
        "def shadow(guard, value):\n    return guard(value)\n"
    ), "- RULE-001: Value MUST be <= 10.\n")
    snapshot = analyze_project(tmp_path, spec)
    calls = {item["source"] for item in snapshot["code_edges"] if item["relation"] == "CALLS"
             and item["target"] == "helper.py::check"}
    assert calls == {"limits.py::call_alias"}

