# SpecGuard

**A self-healing Cross-Modal Graph-RAG framework for detecting and repairing software specification drift**

SpecGuard compares natural-language requirements with the Python code that implements them. For example, it can flag a daily withdrawal limit of ₹75,000 in code when the specification allows only ₹50,000.

[Live Demo](https://specguard.streamlit.app/) · [Hosted demo source branch](https://github.com/srikanthnas/SpecGuard/tree/streamlit-demo) · [FinVault benchmark results](benchmark/results.md)

The framework builds knowledge graphs from the specification and source code, retrieves implementation evidence, and audits it for drift. When it finds a discrepancy, SpecGuard can propose a patch, run regression tests in a temporary project copy, and re-audit the patched code before returning a verified diff.

> **Status: All seven phases are complete.**

## Roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Shared models, configuration, and multi-provider LLM client | Complete |
| 2 | Specification Knowledge Graph | Complete |
| 3 | Python Code Knowledge Graph | Complete |
| 4 | Cross-Modal Graph-RAG and flat-vector retrieval baseline | Complete |
| 5 | LangGraph auditing, patch generation, and sandbox verification | Complete |
| 6 | FinVault sample application and 15-scenario drift benchmark | Complete |
| 7 | Streamlit dashboard, PyVis graphs, and end-to-end verification | Complete |

## How It Works

1. **Parse the specification.** Extract rules, numeric constraints, and relationships from Markdown, text, or PDF. Resolve effective rules while accounting for overrides.
2. **Analyse the implementation.** Use Tree-sitter to identify Python symbols, comparisons, constants, and call relationships. Track reachability to distinguish live code from dead code.
3. **Retrieve implementation evidence.** Cross-Modal Graph-RAG combines vector retrieval with structural relationships and numeric anchors.
4. **Audit for drift.** The auditor compares effective rules with retrieved code and records findings and a drift score from 0 to 100.
5. **Propose and verify a patch.** Apply the candidate diff in a temporary project copy, protect test files, and run pytest with a configurable timeout.
6. **Re-audit the candidate.** Return a verified diff after pytest and a fresh audit confirm compliance. If verification fails, use the feedback for the next attempt. If compliance remains unresolved, return `MANUAL_REVIEW_REQUIRED`.

The sandbox runs Python with the current user's operating-system permissions. Use it with trusted repositories and candidate patches.

## Architecture

```mermaid
flowchart TD
    Spec["Specification"] --> SpecKG["Specification graph"]
    Source["Python project"] --> CodeKG["Code graph"]
    SpecKG --> Retrieve["Cross-Modal Graph-RAG"]
    CodeKG --> Retrieve
    Retrieve --> Audit["Audit rules"]
    Audit -->|Drift found| Patch["Propose patch"]
    Patch --> Tests["Run pytest in temporary copy"]
    Tests -->|Pass| Reaudit["Re-audit patched code"]
    Tests -->|Fail| Retry{"Attempts remaining?"}
    Reaudit -->|Compliant| Verified["Verified diff"]
    Reaudit -->|Unresolved| Retry
    Retry -->|Yes| Patch
    Retry -->|No| Review["Manual review"]
```

## Phase 6 — FinVault Benchmark

FinVault is a synthetic banking policy application with **12 specification rules**, **12 regression tests**, and **15 labelled benchmark scenarios**. The scenarios include 14 drifted cases and one compliant control. They cover policy thresholds, an off-by-one boundary, and a two-file regression.

The benchmark compares `FlatVectorRAGBaseline` with SpecGuard's graph-based retrieval. Both methods share the same deterministic offline auditor, patcher, and sandbox.

| Metric | FlatVectorRAGBaseline | SpecGuard |
|---|---:|---:|
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| F1 | 1.00 | 1.00 |
| Retrieval recall at top 5 | 1.00 | 1.00 |
| Verified repairs | 14/14 | 14/14 |
| Regression pass rate on drifted scenarios | 100% | 100% |
| Compliant controls correctly classified | 1/1 | 1/1 |

Both methods achieved the same detection and repair results on this synthetic benchmark using deterministic mock auditing and patching. Their rule-level totals were 15 true positives, zero false positives, and zero false negatives. All 15 scenarios were correctly classified, including the compliant control. These results describe FinVault under the tested setup. See [benchmark/results.md](benchmark/results.md) for the full comparison and [benchmark/results.json](benchmark/results.json) for scenario-level metrics.

## Setup

Requires Python 3.11 or higher. Run the commands from the `SpecGuard` project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

For custom configuration, copy `.env.example` to `.env`. The offline benchmark runs without API keys. SpecGuard supports Groq, Gemini, and Ollama for live use.

| Setting | Purpose |
|---|---|
| `SPECGUARD_MOCK_LLM=true` | Force the deterministic offline model |
| `GROQ_API_KEY` | Configure Groq |
| `GEMINI_API_KEY` | Configure Gemini |
| `OLLAMA_BASE_URL` | Configure an Ollama server |
| `MAX_PATCH_ATTEMPTS` | Set the maximum number of patch attempts |
| `SANDBOX_TIMEOUT_S` | Set the pytest timeout per candidate |

## Run the Tests

```powershell
# Phase 2 — Specification Knowledge Graph
python -m pytest tests/test_spec_graph.py -v

# Phase 3 — Code Knowledge Graph
python -m pytest tests/test_code_graph.py -v

# Phase 4 — Cross-Modal Graph-RAG
python -m pytest tests/test_cross_rag.py -v

# Phase 5 — Sandbox and self-healing agents
python -m pytest tests/test_sandbox_and_agents.py -v

# Phase 6 — FinVault regression tests
python -m pytest benchmark/sample_app/tests/test_finvault.py -v

# Complete suite
python -m pytest -q
```

**Verification result: 136 tests passed**, including all 12 FinVault regression tests.

## Reproduce the Benchmark

```powershell
python -m benchmark.evaluate
```

The command runs all 15 scenarios and refreshes `benchmark/results.md` and `benchmark/results.json`.

## Project Layout

```text
SpecGuard/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── README.md
├── LICENSE
├── core/
│   ├── schemas.py
│   ├── llm_client.py
│   ├── spec_graph.py
│   ├── code_graph.py
│   ├── cross_rag.py
│   ├── sandbox.py
│   └── agents.py
├── tests/
│   ├── test_spec_graph.py
│   ├── test_code_graph.py
│   ├── test_cross_rag.py
│   └── test_sandbox_and_agents.py
└── benchmark/
    ├── drift_injector.py
    ├── evaluate.py
    ├── results.json
    ├── results.md
    └── sample_app/
        ├── PRD_SPECIFICATION.md
        ├── config_rules.py
        ├── auth.py
        ├── wallet.py
        ├── kyc.py
        ├── retention.py
        └── tests/
            └── test_finvault.py
```

## Interactive dashboard

Launch Streamlit from the project root after installing the dependencies.

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

The hosted Streamlit deployment uses the `streamlit-demo` branch. To run the same upload-enabled dashboard locally, use that branch. The `main` dashboard accepts a local Python project directory and a separate specification upload.

### Try FinVault

1. Under **Project Input**, choose **FinVault demo**.
2. Select **FV-04** and click **Analyse project**. The specification expects a withdrawal limit of 50,000, while the scenario uses 75,000.
3. Open **Drift & Remediation** to inspect RULE-004. Enable pytest verification before analysing if you want to see the proposed repair and verification outcome.
4. Try **FV-15** to see a compliant control.

### Analyse your own Python project

1. Create a ZIP containing your Python project. Leave virtual environments and generated files out of the archive.
2. Select **Upload Python project ZIP** and attach the archive.
3. Upload the specification separately as Markdown, plain text, or PDF.
4. Select **Analyse project**, then review **Knowledge Graphs** and **Drift & Remediation**.

Upload limits are 10 MB for the ZIP and 5 MB for the specification. The archive can contain up to 2,000 entries, with up to 500 extracted Python files and 5 MB of extracted Python source. The hosted dashboard uses deterministic offline analysis and requires no API key. Uploaded Python is read as source. Pytest-based patch verification on the hosted dashboard is available for the bundled FinVault scenarios.

| Tab | What you can do |
|---|---|
| Project Input | Choose a FinVault scenario or upload a Python ZIP and a specification on `streamlit-demo`. |
| Knowledge Graphs | Inspect the specification and Python code graphs. Highlight audit-cited code and expand other retrieval candidates and match details as needed. |
| Drift & Remediation | Review expected and observed behaviour, drift findings, and checked and skipped rules. Download the verified diff when demo verification succeeds. |
| Compare with requirements | Compare a written requirement with the selected FinVault scenario's implementation and audit result. |
| Benchmark | Browse saved metrics and outcomes for all 15 FinVault scenarios. |

The Knowledge Graph **Score** ranks retrieval candidates by relevance. The **Drift score** is 100 times the drifted rule weight divided by the total checked rule weight, rounded to two decimals. Rules with insufficient evidence and no finding are skipped. Read that score alongside the checked and skipped counts.

## Deploy your own copy

In Streamlit Community Cloud, choose the repository and select `streamlit-demo` as the branch and `app.py` as the entry point. The hosted dashboard uses the offline model, so the Secrets field can be left blank. Keep `benchmark/sample_app/` for the bundled demos and `benchmark/results.json` for the Benchmark tab.

## License

SpecGuard is licensed under the [MIT License](LICENSE).
