"""End-to-end tests for the Phase 7 dashboard and FinVault workflow."""
from contextlib import nullcontext

import app
from app import analyze_project
from benchmark.drift_injector import SCENARIOS, inject


def test_tc09_demo_displays_verified_patch(monkeypatch):
    metrics = {}
    rendered_code = []
    state = {}
    downloads = {}

    def record_metric(label, value):
        metrics[label] = value

    monkeypatch.setattr(app.st, "session_state", state)
    monkeypatch.setattr(app.st, "button", lambda label, **options: label == "Analyse project")
    monkeypatch.setattr(app.st, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(app.st, "download_button", lambda label, data, name, mime: downloads.update({name: data}))
    monkeypatch.setattr(app.st, "metric", record_metric)
    monkeypatch.setattr(app.st, "code", lambda value, **options: rendered_code.append(value))
    app.main()

    assert metrics["Post-patch drift score"] == "0.00 / 100"
    assert any("DAILY_LIMIT = 50000" in code for code in rendered_code)
    assert state["analysis"]["outcome"]["status"] == "PATCHED"
    assert downloads["specguard.patch"] == state["analysis"]["outcome"]["final_diff"]


def test_tc10_two_file_repair_preserves_input_project(tmp_path):
    scenario = next(item for item in SCENARIOS if item.id == "FV-14")
    root = inject(scenario, tmp_path / "sample_app")
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    result = analyze_project(root, root / "PRD_SPECIFICATION.md", verify_patches=True)
    outcome = result["outcome"]

    assert {finding["rule_id"] for finding in result["report"]["findings"]} == {"RULE-006", "RULE-010"}
    assert outcome["status"] == "PATCHED"
    assert outcome["final_report"]["score"] == 0
    assert "+++ b/wallet.py" in outcome["final_diff"]
    assert "+++ b/retention.py" in outcome["final_diff"]
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before

