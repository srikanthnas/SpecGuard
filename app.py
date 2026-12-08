"""Streamlit dashboard for the local SpecGuard workflow."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile, ZipFile

import pandas as pd
from pyvis.network import Network
import streamlit as st

from benchmark.drift_injector import SAMPLE_APP, SCENARIOS, inject
from config import Settings
from core.agents import Auditor, HealingPipeline
from core.code_graph import CodeKGBuilder
from core.cross_rag import CrossModalAligner, HashingEmbedder
from core.llm_client import get_llm
from core.spec_graph import SpecKGBuilder

BENCHMARK_REPORT = SAMPLE_APP.parent / "results.json"
GRAPH_NODE_LIMIT = 150
TABS = ("Project Input", "Knowledge Graphs", "Drift & Remediation", "Compare with requirements", "Benchmark")
COLORS = {
    "rule": "#4bbba5", "overridden": "#9ba8b8", "module": "#98a6be",
    "class": "#ac8de8", "function": "#5a9eee", "method": "#5a9eee",
    "constant": "#d9a85e", "unreachable": "#9ba8b8",
}


def graph_html(
    nodes: list[dict], edges: list[dict], highlighted: set[str] | None = None,
) -> str:
    """Render an interactive network from structured graph data."""
    network = Network(height="500px", width="100%", directed=True,
                      bgcolor="#111c2d", font_color="#e4ebf6", cdn_resources="in_line")
    ids = set()
    highlighted = highlighted or set()
    visible_nodes = sorted(nodes, key=lambda node: node["id"] not in highlighted)
    for node in visible_nodes[:GRAPH_NODE_LIMIT]:
        ids.add(node["id"])
        network.add_node(
            node["id"], label=node["label"], title=node["detail"],
            color="#f5a623" if node["id"] in highlighted else COLORS[node["group"]], shape="dot",
        )
    for edge in edges:
        if edge["source"] in ids and edge["target"] in ids:
            emphasized = edge["source"] in highlighted and edge["target"] in highlighted
            network.add_edge(
                edge["source"], edge["target"], title=edge["relation"],
                **({"color": "#f5a623", "width": 3} if emphasized else {}),
            )
    network.set_options(json.dumps({
        "edges": {"arrows": "to", "color": "#65758e", "smooth": False},
        "interaction": {"hover": True, "navigationButtons": True},
        "physics": {"stabilization": {"iterations": 130}},
    }))
    # PyVis uses a separate popup for titles containing 'href'.
    return network.generate_html().replace(
        "popup.innerHTML = nodeData[0].title;",
        "popup.textContent = nodeData[0].title;",
    )


def analyze_project(
    root: Path, specification: Path, *, verify_patches: bool = False, offline: bool = True,
) -> dict[str, Any]:
    """Index the project and return a serialisable snapshot for the dashboard."""
    root = root.resolve(strict=True)
    specification = specification.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Select a Python project directory.")
    if not specification.is_file() or specification.suffix.lower() not in {".md", ".txt", ".pdf"}:
        raise ValueError("Select a Markdown, text, or PDF specification file.")

    settings = Settings(specguard_mock_llm=offline)
    llm = get_llm(settings)
    spec = SpecKGBuilder().build([specification])
    code = CodeKGBuilder().build(root)
    if not spec.rules:
        raise ValueError("No actionable rules were found in the specification.")
    if not code.symbols:
        raise ValueError("No Python symbols were found in the project.")

    aligner = CrossModalAligner(spec, code, backend="memory", embedder=HashingEmbedder(), settings=settings)
    try:
        alignments = aligner.align_all()
        outcome = HealingPipeline(aligner, root, llm=llm, settings=settings).run() if verify_patches else None
        report = outcome.initial_report if outcome is not None else Auditor(llm, settings).audit(aligner)
        effective = {rule.id for rule in spec.effective_rules()}
        return {
            "project": root.name,
            "model": llm.name,
            "rule_count": len(spec.rules),
            "symbol_count": len(code.symbols),
            "rules": [
                {"id": rule.id, "label": rule.id, "detail": rule.text,
                 "group": "rule" if rule.id in effective else "overridden"}
                for rule in spec.rules
            ],
            "spec_edges": [edge.model_dump(mode="json") for edge in spec.edges],
            "symbols": [
                {"id": symbol.id, "label": symbol.qualname,
                 "detail": f"{symbol.file}:{symbol.start_line}-{symbol.end_line}",
                 "group": symbol.kind.value if symbol.reachable else "unreachable",
                 "source": symbol.source}
                for symbol in code.symbols
            ],
            "code_edges": [edge.model_dump(mode="json") for edge in code.edges],
            "alignments": [
                {"Rule": rule_id, "Symbol": item.symbol_id, "Score": item.score,
                 "Hops": item.hops, "Evidence": ", ".join(item.evidence)}
                for rule_id, items in alignments.items() for item in items
            ],
            "report": report.model_dump(mode="json"),
            "outcome": outcome.model_dump(mode="json") if outcome is not None else None,
        }
    finally:
        aligner.close()


def _extract_python_project(upload: Any, root: Path) -> Path:
    """Copy bounded Python source files from an uploaded archive."""
    if upload.size > 10 * 1024 * 1024:
        raise ValueError("Upload a project ZIP of 10 MB or less.")
    try:
        with ZipFile(upload) as archive:
            entries = archive.infolist()
            if len(entries) > 2000:
                raise ValueError("The project ZIP exceeds 2,000 entries.")
            files = {}
            total = 0
            for entry in entries:
                path = PurePosixPath(entry.filename.replace(chr(92), "/"))
                if (path.is_absolute() or ".." in path.parts
                        or any(":" in part for part in path.parts)):
                    raise ValueError("The project ZIP contains an invalid path.")
                if entry.is_dir() or path.suffix.lower() != ".py":
                    continue
                if any(part.startswith(".") or part in {"venv", "__pycache__", "__MACOSX"}
                       for part in path.parts[:-1]):
                    continue
                if path.as_posix().casefold() in files:
                    raise ValueError("The project ZIP contains duplicate Python paths.")
                total += entry.file_size
                if total > 5 * 1024 * 1024 or len(files) >= 500:
                    raise ValueError("The project ZIP exceeds 500 Python files or 5 MB of Python source.")
                files[path.as_posix().casefold()] = (path, entry)
            if not files:
                raise ValueError("The project ZIP contains no Python source files.")
            paths = [path for path, _ in files.values()]
            wrapper = paths[0].parts[0]
            strip_wrapper = (
                all(len(path.parts) > 1 and path.parts[0] == wrapper for path in paths)
                and PurePosixPath(wrapper, "__init__.py") not in paths
            )
            for path, entry in files.values():
                target = root.joinpath(*(path.parts[1:] if strip_wrapper else path.parts))
                if not target.resolve().is_relative_to(root.resolve()):
                    raise ValueError("The project ZIP contains an invalid path.")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
    except (BadZipFile, NotImplementedError, RuntimeError) as exc:
        raise ValueError("Upload a readable, unencrypted project ZIP.") from exc
    return root


@contextmanager
def _inputs(source: str, scenario_id: str, upload: Any, project_zip: Any = None):
    with TemporaryDirectory(prefix="specguard-dashboard-") as temp:
        folder = Path(temp)
        if source == "FinVault demo":
            scenario = next(item for item in SCENARIOS if item.id == scenario_id)
            root = inject(scenario, folder / "sample_app")
            yield root, root / "PRD_SPECIFICATION.md"
            return
        if project_zip is None or upload is None:
            raise ValueError("Upload both a Python project ZIP and its specification.")
        if upload.size > 5 * 1024 * 1024:
            raise ValueError("Upload a specification of 5 MB or less.")
        suffix = Path(upload.name).suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            raise ValueError("Upload a Markdown, text, or PDF specification.")
        specification = folder / ("specification" + suffix)
        specification.write_bytes(upload.getvalue())
        yield _extract_python_project(project_zip, folder / "uploaded_project"), specification


def _project_input() -> None:
    source = st.radio("Source", ("FinVault demo", "Upload Python project ZIP"), horizontal=True)
    scenario_id, project_zip, upload = "FV-04", None, None
    if source == "FinVault demo":
        labels = {item.id: item.description for item in SCENARIOS}
        scenario_id = st.selectbox(
            "FinVault scenario", list(labels), index=3,
            format_func=lambda value: f"{value} · {labels[value]}",
        )
    else:
        project_zip = st.file_uploader("Python project ZIP", type=["zip"])
        upload = st.file_uploader("Specification", type=["md", "txt", "pdf"])
        st.caption("Uploaded projects are analysed without executing their code.")

    verify = source == "FinVault demo" and st.checkbox(
        "Run patch verification with pytest", value=True,
    )
    if st.button("Analyse project", type="primary"):
        st.session_state.pop("analysis", None)
        try:
            with st.spinner("Building graphs and auditing specification rules…"):
                with _inputs(source, scenario_id, upload, project_zip) as (root, specification):
                    st.session_state["analysis"] = analyze_project(
                        root, specification, verify_patches=verify, offline=True,
                    )
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
    snapshot = st.session_state.get("analysis")
    if snapshot:
        st.success(f"Analysis ready for {snapshot['project']} ({snapshot['model']}).")
        rules, symbols = st.columns(2)
        rules.metric("Specification rules", snapshot["rule_count"])
        symbols.metric("Python symbols", snapshot["symbol_count"])


def _rule_code_evidence(code_symbols: list[dict], finding_ids: set[str], aligned_ids: set[str]) -> None:
    symbols = {item["id"]: item for item in code_symbols}
    drift_evidence = [symbols[key] for key in sorted(finding_ids & symbols.keys())]
    candidates = [
        symbols[key] for key in sorted((aligned_ids - finding_ids) & symbols.keys())
    ]

    if drift_evidence:
        st.caption("Drift evidence")
        for symbol in drift_evidence:
            st.markdown(f"**{symbol['label']}**")
            st.caption(symbol["detail"])
            st.code(symbol.get("source") or symbol["detail"], language="python")

    if candidates:
        label = "Additional candidates" if finding_ids else "Retrieved code candidates"
        with st.expander(f"{label} ({len(candidates)})", expanded=False):
            for symbol in candidates:
                st.markdown(f"**{symbol['label']}**")
                st.caption(symbol["detail"])
                st.code(symbol.get("source") or symbol["detail"], language="python")

    if not drift_evidence and not candidates:
        st.info("No implementation evidence was retrieved for this rule.")


def _knowledge_graphs(snapshot: dict) -> None:
    report = snapshot["report"]
    rules = {rule["id"]: rule for rule in snapshot["rules"]}
    findings = report["findings"]
    default_rule = next((item["rule_id"] for item in findings), next(iter(rules)))
    rule_id = st.selectbox("Inspect rule", list(rules), index=list(rules).index(default_rule))
    rule = rules[rule_id]
    rule_findings = [item for item in findings if item["rule_id"] == rule_id]
    alignments = [item for item in snapshot["alignments"] if item["Rule"] == rule_id]
    finding_ids = {symbol_id for item in rule_findings for symbol_id in item["symbol_ids"]}
    aligned_ids = {item["Symbol"] for item in alignments}

    selected = st.radio("Graph", ("Specification", "Python code"), horizontal=True)
    if selected == "Specification":
        nodes, edges, highlighted = snapshot["rules"], snapshot["spec_edges"], {rule_id}
    else:
        nodes, edges, highlighted = snapshot["symbols"], snapshot["code_edges"], finding_ids

    graph, details = st.columns([3, 2])
    with details:
        st.subheader(rule_id)
        st.caption("Specification")
        st.text(rule["detail"])
        if rule_findings:
            st.warning("Drift detected")
            for finding in rule_findings:
                st.text(f"Expected: {finding['expected']}\nFound: {finding['actual']}")
                st.text(finding["explanation"])
        elif rule["group"] == "overridden":
            st.info("This rule is overridden.")
        elif report["rules_skipped"] == 0 and report["rules_checked"] > 0:
            st.success("Requirement met in this audit")
        else:
            st.info("No drift reported for this rule. Some rules could not be verified.")
        _rule_code_evidence(snapshot["symbols"], finding_ids, aligned_ids)

    with graph:
        if len(nodes) > GRAPH_NODE_LIMIT:
            st.caption(f"Showing {GRAPH_NODE_LIMIT} of {len(nodes)} nodes.")
        document = graph_html(nodes, edges, highlighted)
        if hasattr(st, "iframe"):
            st.iframe(document, height=520)
        else:
            from streamlit.components.v1 import html
            html(document, height=520)
    if alignments:
        with st.expander("Retrieval scores and match details", expanded=False):
            st.dataframe(alignments, hide_index=True)


def _remediation(snapshot: dict) -> None:
    report = snapshot["report"]
    score, checked, skipped = st.columns(3)
    score.metric("Drift score", f"{report['score']:.2f} / 100")
    checked.metric("Rules checked", report["rules_checked"])
    skipped.metric("Rules skipped", report["rules_skipped"])
    findings = report["findings"]
    if findings:
        for finding in findings:
            with st.expander(f"{finding['rule_id']} · {finding['kind'].replace('_', ' ')}"):
                st.text(f"Expected: {finding['expected']}\nObserved: {finding['actual']}")
                st.write(finding["explanation"])
                st.code("\n".join(finding["file_paths"]), language="text")
    else:
        st.info("No drift findings were reported for the available evidence.")

    outcome = snapshot["outcome"]
    if outcome is None:
        return
    st.subheader("Remediation outcome")
    st.write(outcome["status"])
    st.write(outcome["message"])
    for attempt in outcome["attempts"]:
        with st.expander(f"Attempt {attempt['attempt']}"):
            if attempt["note"]:
                st.text(attempt["note"])
            result = attempt["sandbox"]
            if result is not None:
                st.write("Verification passed" if result["passed"] else "Verification failed")
                if result["error"]:
                    st.text(result["error"])
                logs = "\n".join(filter(None, (result["stdout"], result["stderr"])))
                if logs:
                    st.code(logs, language="text")
    if outcome["final_diff"]:
        st.metric("Post-patch drift score", f"{outcome['final_report']['score']:.2f} / 100")
        st.code(outcome["final_diff"], language="diff")
        st.download_button("Download verified diff", outcome["final_diff"], "specguard.patch", "text/plain")


def _scenario_comparison() -> None:
    scenarios = {scenario.id: scenario.description for scenario in SCENARIOS}
    scenario_ids = list(scenarios)
    scenario_id = st.selectbox(
        "FinVault scenario",
        scenario_ids,
        index=scenario_ids.index("FV-04"),
        format_func=lambda key: f"{key} - {scenarios[key]}",
        key="requirements_scenario",
    )

    if st.button("Compare with requirements"):
        st.session_state.pop("requirement_comparison", None)
        try:
            with st.spinner("Analysing the selected scenario in offline mode."):
                with _inputs("FinVault demo", scenario_id, None) as (root, specification):
                    result = analyze_project(root, specification, offline=True)
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
            return
        st.session_state["requirement_comparison"] = (scenario_id, result)

    saved = st.session_state.get("requirement_comparison")
    if saved is None or saved[0] != scenario_id:
        return

    result = saved[1]
    report = result["report"]
    rules = {item["id"]: item for item in result["rules"]}
    rule_ids = list(rules)
    default_rule = next(
        (finding["rule_id"] for finding in report["findings"] if finding["rule_id"] in rules),
        rule_ids[0],
    )
    rule_id = st.selectbox(
        "Rule to inspect",
        rule_ids,
        index=rule_ids.index(default_rule),
        key=f"requirements_rule_{scenario_id}",
    )
    rule = rules[rule_id]
    findings = [item for item in report["findings"] if item["rule_id"] == rule_id]

    requirement, implementation = st.columns(2)
    with requirement:
        st.subheader("Written requirement")
        st.caption(rule_id)
        st.text(rule["detail"])
        for finding in findings:
            st.text(f"Expected: {finding['expected']}")

    with implementation:
        st.subheader(f"{scenario_id} implementation")
        if findings:
            st.warning("Drift detected")
            for finding in findings:
                st.text(f"Found: {finding['actual']}")
                st.text(finding["explanation"])
        elif rule["group"] == "overridden":
            st.info("This requirement is overridden.")
        elif report["rules_checked"] > 0 and report["rules_skipped"] == 0:
            st.success("Requirement met in this audit")
        else:
            st.info("No finding for this rule. The audit did not verify every rule.")

        finding_ids = {
            symbol_id for finding in findings for symbol_id in finding["symbol_ids"]
        }
        aligned_ids = {
            item["Symbol"] for item in result["alignments"] if item["Rule"] == rule_id
        }
        _rule_code_evidence(result["symbols"], finding_ids, aligned_ids)


def _benchmark() -> None:
    try:
        report = json.loads(BENCHMARK_REPORT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("Run python -m benchmark.evaluate from the project root to generate results.")
        return
    st.subheader("FinVault benchmark")
    st.caption(f"{len(report['scenarios'])} scenarios · top-{report['retrieval_top_k']} retrieval")
    metrics = pd.DataFrame(report["summary"])
    ratios = ["precision", "recall", "f1", "retrieval_recall", "patch_success_rate", "regression_pass_rate"]
    st.bar_chart(metrics.loc[ratios])
    st.dataframe(metrics)
    st.subheader("Scenario outcomes")
    st.dataframe([
        {"Scenario": item["id"], "Description": item["description"],
         **{name: result["status"] for name, result in item["methods"].items()}}
        for item in report["scenarios"]
    ], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="SpecGuard", page_icon=":material/fact_check:", layout="wide")
    st.title("SpecGuard")
    st.caption("Audit Python code against its specification and verify candidate fixes.")
    inputs, graphs, remediation, comparison, benchmark = st.tabs(TABS)
    with inputs:
        _project_input()
    snapshot = st.session_state.get("analysis")
    with graphs:
        if snapshot is None:
            st.info("Analyse a project to view its knowledge graphs.")
        else:
            _knowledge_graphs(snapshot)
    with remediation:
        if snapshot is None:
            st.info("Analyse a project to view its drift report.")
        else:
            _remediation(snapshot)
    with comparison:
        _scenario_comparison()
    with benchmark:
        _benchmark()


if __name__ == "__main__":
    main()

