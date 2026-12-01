# SpecGuard

**A self-healing Cross-Modal Graph-RAG framework for detecting and repairing software specification drift**

SpecGuard compares natural-language requirements with the Python code that implements them. For example, it can flag a daily withdrawal limit of ₹75,000 in code when the specification allows only ₹50,000.

The framework builds knowledge graphs from the specification and source code, retrieves implementation evidence, and audits it for drift. When it finds a discrepancy, SpecGuard can propose a patch, run regression tests in a temporary project copy, and re-audit the patched code before returning a verified diff.

> **Status: Phases 1–6 completed. Phase 7 is next.**

## Roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Shared models, configuration, and multi-provider LLM client | Complete |
| 2 | Specification Knowledge Graph | Complete |
| 3 | Python Code Knowledge Graph | Complete |
| 4 | Cross-Modal Graph-RAG and flat-vector retrieval baseline | Complete |
| 5 | LangGraph auditing, patch generation, and sandbox verification | Complete |
| 6 | FinVault sample application and 15-scenario drift benchmark | Complete |
| 7 | Streamlit dashboard and interactive graph visualisation | Planned |

## How It Works

1. **Parse the specification.** Extract rules, numeric constraints, and relationships from Markdown, text, or PDF. Resolve effective rules while accounting for overrides.
2. **Analyse the implementation.** Use Tree-sitter to identify Python symbols, comparisons, constants, and call relationships. Track reachability to distinguish live code from dead code.
3. **Retrieve implementation evidence.** Cross-Modal Graph-RAG combines vector retrieval with structural relationships and numeric anchors.
4. **Audit for drift.** The auditor compares effective rules with retrieved code and records findings and a drift score from 0 to 100.
5. **Propose and verify a patch.** Apply the candidate diff in a temporary project copy, protect test files, and run pytest with a configurable timeout.
6. **Re-audit the candidate.** Return a verified diff after pytest and a fresh audit confirm compliance. If verification fails, use the feedback for the next attempt. If compliance remains unresolved, return `MANUAL_REVIEW_REQUIRED`.

The sandbox runs Python with the current user's operating-system permissions. Use it with trusted repositories and candidate patches.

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

Both methods achieved the same detection and repair results on this synthetic benchmark. See [benchmark/results.md](benchmark/results.md) for the full comparison and [benchmark/results.json](benchmark/results.json) for scenario-level metrics.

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

## Phase 7 — Interactive Dashboard

The planned Streamlit dashboard will use PyVis to visualise the specification and code graphs and display drift findings, proposed patches, verification attempts, and benchmark results.

## License

SpecGuard is licensed under the [MIT License](LICENSE).