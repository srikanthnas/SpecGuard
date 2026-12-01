# SpecGuard

**A Self-Healing Cross-Modal Graph-RAG Framework for Automated Detection and Remediation of Software Specification Drift**

SpecGuard compares a natural-language software specification with the Python code that implements it. It identifies potential specification drift, such as a withdrawal policy that says the daily limit is ₹50,000 while the implementation allows ₹100,000.

The framework builds a Specification Knowledge Graph (SpecKG) and a Code Knowledge Graph (CodeKG). Cross-Modal Graph-RAG retrieves relevant implementation evidence for each rule. The Phase 5 workflow audits that evidence, proposes fixes, and verifies candidate patches through regression tests and a fresh specification audit.

> **Status: Phases 1–5 completed. Phase 6 is next.**

## Roadmap

| Phase | Module | Status |
|---|---|---|
| 1 | `core/schemas.py`, `core/llm_client.py`, `config.py` — shared models, LLM providers, and configuration | Complete |
| 2 | `core/spec_graph.py` — Specification Knowledge Graph | Complete |
| 3 | `core/code_graph.py` — Python Code Knowledge Graph | Complete |
| 4 | `core/cross_rag.py` — Cross-Modal Graph-RAG and flat vector baseline | Complete |
| 5 | `core/agents.py`, `core/sandbox.py` — automated auditing, patch generation, and verification | Complete |
| 6 | `benchmark/` — FinVault sample application and drift benchmark | Planned |
| 7 | `app.py` — Streamlit dashboard, graph visualisation, and final documentation | Planned |

## What Works Today

### Phase 1 — Foundation and LLM Layer

- Pydantic v2 models validate shared project data.
- The LLM client supports Groq, Gemini, and Ollama.
- A deterministic `MockLLM` supports offline testing without API calls.
- Environment variables control provider selection and runtime settings.
- Heuristic detection, fenced untrusted text, and token budgets help protect model prompts.

### Phase 2 — Specification Knowledge Graph

- Parses requirements from Markdown, text, and PDF files.
- Extracts numeric constraints, comparison operators, units, currencies, and entities.
- Represents relationships between rules, including overrides, dependencies, references, and shared entities.
- Resolves effective rules while accounting for overrides and handling override cycles.

### Phase 3 — Code Knowledge Graph

- Uses Tree-sitter to parse Python modules, classes, functions, methods, and constants.
- Builds a multi-file call graph with support for imports, aliases, decorators, inheritance, and `self` and `super()` calls.
- Tracks numeric literals, comparisons, and constant references as evidence for drift detection.
- Uses scope-aware resolution and reachability analysis to distinguish live code from dead code.
- Handles recursive call graphs, records skipped files, and hashes source files for stale-index detection.

### Phase 4 — Cross-Modal Graph-RAG

- Aligns specification rules with relevant Python symbols and source evidence.
- Combines vector retrieval with code-graph relationships and numeric anchors.
- Builds token-budgeted, fenced context for auditing.
- Includes a flat vector retrieval baseline for comparison.

### Phase 5 — Automated Auditing and Self-Healing

- The LangGraph auditor uses retrieved evidence from reachable code and effective specification rules to produce findings and a drift score from 0 to 100.
- Offline detection covers numeric threshold mismatches, off-by-one comparisons, inverted boolean checks, simple missing checks, and incorrect constants where the code graph provides sufficient evidence.
- The patcher proposes a unified diff. The sandbox validates multi-file patches, rejects test-file edits and unsafe paths, and runs pytest in a temporary project copy with a configurable timeout.
- If pytest passes, the workflow rebuilds the code graph for the patched copy and re-audits it. A verified diff requires both passing tests and a compliant post-patch audit.
- Failed verification informs the next attempt, which starts from the original source. When the workflow cannot verify a fix, it returns `MANUAL_REVIEW_REQUIRED`.
- The sandbox runs Python with the current user's operating-system permissions. Use it with trusted projects and candidate patches.

## Core Architecture

```mermaid
flowchart TD
    Spec["Specification graph"] --> Retrieval["Cross-Modal Graph-RAG"]
    Code["Code graph"] --> Retrieval
    Retrieval --> Audit["Audit effective rules"]
    Audit -->|Compliant| Compliant["COMPLIANT"]
    Audit -->|Drift found| Patch["Propose a patch"]
    Audit -->|Insufficient evidence| Review["MANUAL_REVIEW_REQUIRED"]
    Patch --> Sandbox["Run pytest in a temporary copy"]
    Sandbox -->|Tests pass| Reaudit["Rebuild code graph and re-audit"]
    Sandbox -->|Verification fails| Retry{"Attempts remaining?"}
    Reaudit -->|Compliant| Verified["PATCHED — verified diff"]
    Reaudit -->|Compliance unresolved| Retry
    Retry -->|Yes| Patch
    Retry -->|No| Review
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11+ |
| Data validation and settings | Pydantic v2, pydantic-settings |
| Python parsing | Tree-sitter |
| Knowledge graphs | NetworkX |
| Vector retrieval | ChromaDB, Sentence Transformers, and an offline hashing embedder |
| LLM providers | Groq, Gemini, Ollama |
| Offline LLM | Deterministic `MockLLM` |
| Agent orchestration | LangGraph |
| Testing | pytest |
| Dashboard (planned) | Streamlit and PyVis |

## Setup

Open a terminal in the `SpecGuard` project root. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

For custom settings or a live LLM provider, copy `.env.example` to `.env`.

```powershell
Copy-Item .env.example .env
```

On macOS or Linux:

```bash
cp .env.example .env
```

Keep API keys in `.env`, which is excluded from version control.

## Configuration

| Setting | Behaviour |
|---|---|
| `SPECGUARD_MOCK_LLM=true` | Always use the deterministic offline model |
| `SPECGUARD_MOCK_LLM=false` | Prefer a configured live provider, with mock fallback |
| `SPECGUARD_MOCK_LLM` unset | Use mock under pytest, or when no live provider is configured |
| `MAX_PATCH_ATTEMPTS` | Maximum patch attempts, defaults to `3` |
| `SANDBOX_TIMEOUT_S` | Pytest timeout per candidate, defaults to `20` seconds |
| `MAX_CONTEXT_TOKENS` | Audit and patch context budget, defaults to `3000` |

Live provider configuration uses `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OLLAMA_BASE_URL`. Provider preference is Groq, Gemini, then Ollama.

## Run the Tests

Run these commands from the project root.

| Scope | Command |
|---|---|
| Specification Knowledge Graph | `python -m pytest tests/test_spec_graph.py -v` |
| Code Knowledge Graph | `python -m pytest tests/test_code_graph.py -v` |
| Phase 4 — Cross-Modal Graph-RAG | `python -m pytest tests/test_cross_rag.py -v` |
| Phase 5 — Sandbox and self-healing agents | `python -m pytest tests/test_sandbox_and_agents.py -v` |
| Full suite | `python -m pytest -q` |

The Phase 5 verification run passed **124 tests**, including **21 Phase 5 tests**. Phase 5 coverage includes the compliant fast path, single-pass fixes, retry feedback, retry exhaustion, post-patch drift scoring, timeout handling, atomic multi-file patches, malformed diffs, path traversal, and test-file protection.

## Quick Examples

### Build a Specification Knowledge Graph

```python
from core.spec_graph import SpecKGBuilder

spec = SpecKGBuilder().build_from_text(
    "- RULE-001: Amount MUST be <= 10.\n",
    "demo.md",
)

print(spec.stats())
print([rule.id for rule in spec.effective_rules()])
```

### Build a Code Knowledge Graph

```python
from core.code_graph import CodeKGBuilder

code = CodeKGBuilder().build_from_sources({
    "limits.py": (
        "def allowed(amount):\n"
        "    return amount <= 12\n"
    ),
})

print(code.stats())
print(code.get("limits.py::allowed").comparisons)
```

### Audit and Verify a Patch Offline

Point `project_root` to a trusted Python project containing the implementation and its pytest suite. In this example, the specification requires the project’s amount check to accept values up to and including `10`.

```python
from pathlib import Path

from config import Settings
from core.agents import HealingPipeline
from core.code_graph import CodeKGBuilder
from core.cross_rag import CrossModalAligner, HashingEmbedder
from core.llm_client import MockLLM
from core.spec_graph import SpecKGBuilder

project_root = Path("path/to/target_project").resolve()

spec = SpecKGBuilder().build_from_text(
    "- RULE-001: Amount MUST be <= 10.\n",
    "demo.md",
)
code = CodeKGBuilder().build(project_root)

aligner = CrossModalAligner(
    spec,
    code,
    backend="memory",
    embedder=HashingEmbedder(),
)

try:
    outcome = HealingPipeline(
        aligner,
        project_root,
        llm=MockLLM(),
        settings=Settings(specguard_mock_llm=True),
    ).run()
finally:
    aligner.close()

print(outcome.status.value)
print(f"Initial drift score: {outcome.initial_report.score}")

if outcome.final_report is not None:
    print(f"Post-patch drift score: {outcome.final_report.score}")

if outcome.final_diff:
    print(outcome.final_diff)
```

`HealingPipeline.run()` returns an outcome with findings, patch attempts, and verification results. A successful run returns the verified diff for review while preserving the target project files.

## Project Layout

```text
SpecGuard/
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── LICENSE
├── core/
│   ├── __init__.py
│   ├── schemas.py
│   ├── llm_client.py
│   ├── spec_graph.py
│   ├── code_graph.py
│   ├── cross_rag.py
│   ├── sandbox.py
│   └── agents.py
└── tests/
    ├── __init__.py
    ├── test_spec_graph.py
    ├── test_code_graph.py
    ├── test_cross_rag.py
    └── test_sandbox_and_agents.py
```

## Key Research Contributions

- Dual knowledge graph representation of software specifications and source code.
- Cross-modal retrieval linking requirements to implementation evidence.
- Comparison of graph-aware retrieval with a flat vector baseline.
- Reachability-aware auditing and support for specification overrides.
- Reproducible offline evaluation with deterministic model responses.
- Patch verification through regression tests and a fresh specification audit.

## Upcoming Development

### Phase 6 — Benchmark and Evaluation

- Build the FinVault sample banking application.
- Create 15 specification-drift benchmark scenarios.
- Compare Graph-RAG with the flat vector retrieval baseline.
- Evaluate drift detection and remediation effectiveness.

### Phase 7 — Interactive Dashboard

- Build a Streamlit interface with interactive PyVis graphs.
- Display drift reports, candidate patches, and test results.
- Publish the final architecture documentation and benchmark results.

## License

SpecGuard is licensed under the MIT License. See [LICENSE](LICENSE).