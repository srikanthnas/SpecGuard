"""Evaluate flat-vector and Graph-RAG retrieval with the same Phase 5 workflow."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmark.drift_injector import SAMPLE_APP, SCENARIOS, inject
from config import Settings
from core.agents import Auditor, HealingPipeline
from core.code_graph import CodeKGBuilder
from core.cross_rag import CrossModalAligner, FlatVectorRAGBaseline, HashingEmbedder
from core.llm_client import MockLLM
from core.schemas import HealingStatus
from core.spec_graph import SpecKGBuilder

TOP_K = 5
METHODS = ("FlatVectorRAGBaseline", "SpecGuard")


class FlatEvidence:
    """Expose flat retrieval through the auditor's evidence interface."""

    def __init__(self, spec_kg, code_kg):
        self.spec_kg = spec_kg
        self.code_kg = code_kg
        self.index = FlatVectorRAGBaseline(
            code_kg, backend="memory", embedder=HashingEmbedder(), top_k=TOP_K,
        )

    def align_rule(self, rule):
        if isinstance(rule, str):
            rule = self.spec_kg.get_rule(rule)
        return self.index.retrieve(rule)


@contextmanager
def flat_evidence(spec_kg, code_kg):
    evidence = FlatEvidence(spec_kg, code_kg)
    try:
        yield evidence
    finally:
        evidence.index.close()


class FlatAuditor(Auditor):
    """Use flat evidence on both the first audit and the post-patch audit."""

    def audit(self, aligner):
        with flat_evidence(aligner.spec_kg, aligner.code_kg) as evidence:
            return super().audit(evidence)


def _retrieved(evidence, expected):
    return sum(
        any(hit.symbol_id == item.symbol_id for hit in evidence.align_rule(item.rule_id))
        for item in expected
    )


def evaluate_method(method, root, scenario, spec, code, settings):
    started = perf_counter()
    with_aligner = CrossModalAligner(
        spec, code, backend="memory", embedder=HashingEmbedder(), top_k=TOP_K,
        settings=settings,
    )
    llm = MockLLM()
    try:
        pipeline = HealingPipeline(with_aligner, root, llm=llm, settings=settings)
        if method == METHODS[0]:
            pipeline.auditor = FlatAuditor(llm, settings)
            with flat_evidence(spec, code) as evidence:
                retrieved = _retrieved(evidence, scenario.truth)
        else:
            retrieved = _retrieved(with_aligner, scenario.truth)
        result = pipeline.run()
    finally:
        with_aligner.close()

    expected = {item.rule_id for item in scenario.truth}
    detected = {finding.rule_id for finding in result.initial_report.findings}
    attempts = [attempt.sandbox for attempt in result.attempts if attempt.sandbox is not None]
    patched = result.status == HealingStatus.PATCHED
    initial_score = result.initial_report.score
    verified_score = result.final_report.score if patched and result.final_report is not None else initial_score
    return {
        "expected_rules": sorted(expected),
        "detected_rules": sorted(detected),
        "true_positives": len(detected & expected),
        "false_positives": len(detected - expected),
        "false_negatives": len(expected - detected),
        "retrieval_hits": retrieved,
        "retrieval_targets": len(scenario.truth),
        "status": result.status.value,
        "patch_success": patched and detected == expected and bool(expected),
        "regression_pass": bool(attempts) and attempts[-1].returncode == 0 and not attempts[-1].tests_modified,
        "attempts": len(result.attempts),
        "verification_errors": [record.note or record.sandbox.error for record in result.attempts
                                if record.note or (record.sandbox is not None and record.sandbox.error)],
        "initial_drift_score": initial_score,
        "verified_drift_score": verified_score,
        "drift_score_reduction": round(initial_score - verified_score, 2),
        "execution_seconds": round(perf_counter() - started, 4),
    }


def _ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else 0.0


def summarize(rows):
    tp = sum(row["true_positives"] for row in rows)
    fp = sum(row["false_positives"] for row in rows)
    fn = sum(row["false_negatives"] for row in rows)
    drifted = [row for row in rows if row["expected_rules"]]
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "retrieval_recall": _ratio(sum(row["retrieval_hits"] for row in rows),
                                   sum(row["retrieval_targets"] for row in rows)),
        "patch_success_rate": _ratio(sum(row["patch_success"] for row in drifted), len(drifted)),
        "regression_pass_rate": _ratio(sum(row["regression_pass"] for row in drifted), len(drifted)),
        "mean_drift_score_reduction": round(mean(row["drift_score_reduction"] for row in drifted), 4),
        "execution_seconds": round(sum(row["execution_seconds"] for row in rows), 4),
        "compliant_controls": sum(
            not row["expected_rules"] and row["status"] == HealingStatus.COMPLIANT.value
            for row in rows
        ),
    }


def _markdown(results):
    lines = [
        "# FinVault Phase 6 benchmark", "",
        f"Baseline regression suite passed. Evaluated {len(results['scenarios'])} scenarios with top-{TOP_K} retrieval and deterministic mock auditing and patching.", "",
        "| Metric | FlatVectorRAGBaseline | SpecGuard |", "|---|---:|---:|",
    ]
    flat, graph = (results["summary"][name] for name in METHODS)
    for key in flat:
        lines.append(f"| {key.replace('_', ' ').capitalize()} | {flat[key]} | {graph[key]} |")
    lines.extend([
        "", "Detection metrics are micro-averaged at the rule level. Retrieval recall counts labelled enforcement symbols.",
        "Patch success and regression pass rates use all drift scenarios as the denominator.",
        "Only a verified patch contributes to drift-score reduction. Timing includes retrieval setup and verification.",
        "Both methods share the same auditor, patcher, and sandbox. Only evidence retrieval differs.",
        "", "| Scenario | Ground truth | Flat result | SpecGuard result |", "|---|---|---|---|",
    ])
    for scenario in results["scenarios"]:
        flat, graph = (scenario["methods"][name] for name in METHODS)
        expected = ", ".join(graph["expected_rules"]) or "Compliant control"
        lines.append(f"| {scenario['id']} {scenario['description']} | {expected} | {flat['status']} | {graph['status']} |")
    return "\n".join(lines) + "\n"


def run(output_dir: Path):
    settings = Settings(specguard_mock_llm=True)
    baseline = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(SAMPLE_APP / "tests")],
        capture_output=True, text=True, timeout=60,
        env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),
    )
    if baseline.returncode:
        raise RuntimeError(f"FinVault baseline failed:\n{baseline.stdout}\n{baseline.stderr}")
    spec = SpecKGBuilder().build([SAMPLE_APP / "PRD_SPECIFICATION.md"])
    if len(spec.effective_rules()) != 12:
        raise ValueError("FinVault must have 12 effective rules")
    scenarios = []
    for scenario in SCENARIOS:
        with TemporaryDirectory(prefix="finvault-") as temp:
            root = inject(scenario, Path(temp) / "sample_app")
            code = CodeKGBuilder().build(root)
            methods = {
                method: evaluate_method(method, root, scenario, spec, code, settings)
                for method in METHODS
            }
        scenarios.append({
            "id": scenario.id, "description": scenario.description,
            "ground_truth": [{"rule_id": item.rule_id, "symbol_id": item.symbol_id} for item in scenario.truth],
            "methods": methods,
        })
    results = {
        "baseline_pytest": baseline.stdout.strip(), "retrieval_top_k": TOP_K,
        "summary": {
            method: summarize([item["methods"][method] for item in scenarios])
            for method in METHODS
        },
        "scenarios": scenarios,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (output_dir / "results.md").write_text(_markdown(results), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.output_dir)
    print(f"Benchmark results saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

