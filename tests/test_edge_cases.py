"""Dashboard edges and EC-06 headless startup."""
import pytest

import app
from app import TABS, analyze_project


def _project(tmp_path, source, specification):
    (tmp_path / "limits.py").write_text(source, encoding="utf-8")
    spec = tmp_path / "spec.md"
    spec.write_text(specification, encoding="utf-8")
    return spec

RULE = "- RULE-001: Amount MUST be <= 10.\n"


def test_ec06_dashboard_import_and_headless_smoke(monkeypatch):
    tabs = []
    titles = []
    native_tabs = app.st.tabs

    def record_tabs(labels):
        tabs.extend(labels)
        return native_tabs(labels)

    monkeypatch.setattr(app.st, "tabs", record_tabs)
    monkeypatch.setattr(app.st, "title", titles.append)
    monkeypatch.setattr(app.st, "session_state", {})
    app.main()

    assert tabs == list(TABS)
    assert titles == ["SpecGuard"]


@pytest.mark.parametrize("prose", ["", "# Overview\nThis is an illustrative document.\n"])
def test_ec03_dashboard_rejects_specs_without_rules(tmp_path, prose):
    spec = _project(tmp_path, "def allowed(amount):\n    return amount <= 10\n", prose)
    with pytest.raises(ValueError, match="No actionable rules"):
        analyze_project(tmp_path, spec)


def test_ec02_ec04_skips_invalid_python_in_unicode_project(tmp_path):
    root = tmp_path / "projet-é"
    root.mkdir()
    spec = _project(root, "def allowed(amount):\n    return amount <= 10\n", RULE)
    (root / "invalid.py").write_text("def broken(\n", encoding="utf-8")
    snapshot = analyze_project(root, spec)
    assert snapshot["report"]["rules_compliant"] == 1
    assert all(not symbol["id"].startswith("invalid.py::") for symbol in snapshot["symbols"])


def test_ec01_recursive_graph_can_be_rendered(tmp_path):
    from app import graph_html

    spec = _project(tmp_path, (
        "def allowed(amount):\n    return helper(amount)\n"
        "def helper(amount):\n    return allowed(amount - 1) if amount > 10 else True\n"
    ), RULE)
    snapshot = analyze_project(tmp_path, spec)
    calls = {(edge["source"], edge["target"]) for edge in snapshot["code_edges"]
             if edge["relation"] == "CALLS"}
    assert ("limits.py::allowed", "limits.py::helper") in calls
    assert ("limits.py::helper", "limits.py::allowed") in calls
    assert "limits.py::allowed" in graph_html(snapshot["symbols"], snapshot["code_edges"])

