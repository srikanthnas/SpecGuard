# SpecGuard

**A Self-Healing Cross-Modal Graph-RAG Framework for Automated Detection and Remediation of Software Specification Drift.**

SpecGuard reads a natural-language specification (PRD), analyses the source code that is supposed to implement it, and identifies potential inconsistencies where the code has silently drifted from the specification.

For example, the PRD states that daily withdrawals must not exceed ₹50,000, but the implementation allows ₹100,000.

The framework combines Specification Knowledge Graphs (SpecKG), Code Knowledge Graphs (CodeKG), and Cross-Modal Graph-RAG retrieval to connect software requirements with their corresponding implementations.

The planned self-healing pipeline will propose corrective patches, verify them in an isolated pytest sandbox, and output only fixes that pass regression testing.

> **Status: Work in progress — Phases 1–4 completed. Phase 5 is next.**

## Roadmap

| Phase | Module | Status |
|---|---|---|
| 1 | `core/schemas.py`, `core/llm_client.py`, `config.py`: Pydantic models, multi-provider LLM client, deterministic MockLLM | ✅ Done |
| 2 | `core/spec_graph.py`: Specification Knowledge Graph from MD / TXT / PDF | ✅ Done |
| 3 | `core/code_graph.py`: Tree-sitter Code Knowledge Graph (AST symbols, multi-file call graph, reachability) | ✅ Done |
| 4 | `core/cross_rag.py`: Cross-modal Graph-RAG retrieval vs flat vector baseline | ✅ Done |
| 5 | `core/sandbox.py`, `core/agents.py`: LangGraph auditor, patcher, self-healing loop | ⏳ Next |
| 6 | `benchmark/`: FinVault sample app and 15-scenario drift benchmark | ⏳ Pending |
| 7 | `app.py`: Streamlit + PyVis dashboard, final documentation | ⏳ Pending |

## What works today (Phases 1–4)

### Phase 1 — Foundation and LLM Layer

- Pydantic v2 models for structured data representation and validation.
- Multi-provider LLM integration supporting Groq, Gemini and Ollama.
- Deterministic offline `MockLLM` used automatically under pytest.
- Reproducible offline testing without API costs.
- Prompt-injection defences through heuristic detection, fenced untrusted text and token truncation.
- Centralised configuration and environment-based provider selection.

### Phase 2 — Specification Knowledge Graph (SpecKG)

- Parses `.md`, `.txt` and `.pdf` files into a graph of rules, sections, entities and relations.
- Extracts constraints (`>=`, `<=`, `<`, `>`, `==`, `!=`) with units and currencies, including Unicode symbols such as `₹`, `$`, `≤` and `≠`.
- Tracks relationships between specification rules.
- Supports `OVERRIDES`, `DEPENDS_ON`, references and shared entities.
- Implements override-cycle protection.
- Identifies effective rules while accounting for specification overrides.

### Phase 3 — Code Knowledge Graph (CodeKG)

- Tree-sitter parsing of Python into modules, classes, functions, methods and constants.
- Multi-file call graph that follows import aliases, relative imports, `self` / `super()` calls, typed local variables, nested scopes, decorators and class inheritance.
- Scope-aware resolution: a parameter that shadows a function name does not create a false link.
- Extracts numeric literals and comparisons, such as `amount > 50000`, where specification drift can occur.
- Dead-code detection, so unreachable compliant code cannot mask a live, drifted function.
- Cycle-safe traversal for recursive and mutually recursive calls.
- Graceful skipping of empty, comment-only, binary and syntax-error files, with the reason recorded.
- File hashing for stale-index detection.
- Detection of docstrings or comments that resemble prompt injection.

### Phase 4 — Cross-Modal Graph-RAG Engine

- Connects the Specification Knowledge Graph with the Code Knowledge Graph.
- Retrieves relevant source-code evidence for natural-language specification rules.
- Bridges the gap between documented software requirements and their implementations.
- Uses graph-based retrieval to incorporate structural relationships rather than relying exclusively on text similarity.
- Provides a flat vector retrieval baseline for comparison with Graph-RAG.
- Establishes the retrieval foundation for automated specification-drift auditing.
- Includes dedicated unit tests in `tests/test_cross_rag.py`.

## Core Architecture

```text
 Natural-Language Specification       Python Source Code
         (MD / TXT / PDF)                    |
                |                            |
                v                            v
       Specification Parser          Tree-sitter Parser
                |                            |
                v                            v
       Specification KG                  Code KG
                |                            |
                +-------------+--------------+
                              |
                              v
                  Cross-Modal Graph-RAG
                         (Phase 4)
                              |
                              v
                    Retrieved Evidence
                              |
               ----- Planned Pipeline -----
                              |
                              v
                     LangGraph Auditor
                              |
                              v
                       Patch Generator
                              |
                              v
                       Pytest Sandbox
                              |
                    +---------+---------+
                    |                   |
                  PASS                 FAIL
                    |                   |
                    v                   v
              Verified Patch      Self-Healing Loop
```

The specification parsing, code parsing and Cross-Modal Graph-RAG components are implemented. Automated auditing, patch generation and sandbox-based remediation are planned for Phase 5.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11+ |
| Data Validation | Pydantic v2 |
| Code Parsing | Tree-sitter |
| Knowledge Representation | Specification and Code Knowledge Graphs |
| Retrieval | Cross-Modal Graph-RAG |
| Retrieval Baseline | Flat Vector Retrieval |
| LLM Providers | Groq, Gemini, Ollama |
| Offline Testing | Deterministic MockLLM |
| Unit Testing | pytest |
| Agent Orchestration (Planned) | LangGraph |
| Dashboard (Planned) | Streamlit, PyVis |
| Version Control | Git and GitHub |

## Setup

Requires Python 3.11 or higher.

Clone the repository:

```bash
git clone https://github.com/srikanthnas/SpecGuard.git
cd SpecGuard
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\activate
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the environment configuration file.

Windows:

```powershell
copy .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

`.env` is git-ignored. Keep API keys there and never commit them.

## LLM Modes

| `SPECGUARD_MOCK_LLM` | Behaviour |
|---|---|
| `true` | Always use the offline MockLLM |
| `false` | Use a live provider if configured (priority: Groq, then Gemini, then Ollama), otherwise fall back to mock |
| unset | Automatically use mock under pytest or when no key is configured |

Live providers are configured through:

- `GROQ_API_KEY`
- `GEMINI_API_KEY`
- `OLLAMA_BASE_URL`

## Run the Tests

### Specification Knowledge Graph

```bash
python -m pytest tests/test_spec_graph.py -v
```

### Code Knowledge Graph

```bash
python -m pytest tests/test_code_graph.py -v
```

### Cross-Modal Graph-RAG

```bash
python -m pytest tests/test_cross_rag.py -v
```

### Run the Complete Test Suite

```bash
python -m pytest -v
```

### Display the Overall Test Summary

```bash
python -m pytest -q
```

### Testing Progress

| Phase | Testing Status |
|---|---|
| Phases 1–2 | 49 previously passing tests |
| Phase 3 | 29 previously passing tests |
| Phase 4 | Dedicated Cross-RAG unit tests implemented |
| Phases 1–4 | Run the complete test suite for the latest results |

The deterministic MockLLM enables offline testing without requiring paid LLM API calls.

## Quick Examples

### Build a Specification Knowledge Graph

```python
from core.spec_graph import SpecKGBuilder

text = """# Demo PRD
- RULE-001: Users MUST be locked out after 5 failed login attempts.
- RULE-002: Daily withdrawal MUST NOT exceed ₹50,000.
- RULE-003 (OVERRIDES RULE-002): VIP users MAY withdraw up to ₹100,000 per day.
"""

kg = SpecKGBuilder().build_from_text(text, "demo.md")

print(kg.stats())
print("Effective rules:", [r.id for r in kg.effective_rules()])
```

### Build a Code Knowledge Graph

```python
from core.code_graph import CodeKGBuilder

kg = CodeKGBuilder().build_from_sources({
    "wallet.py": (
        "LIMIT = 50000\n\n"
        "def check(a):\n"
        "    return a <= LIMIT\n\n"
        "def withdraw(a):\n"
        "    return check(a)\n"
    ),
})

print(kg.stats())
print(kg.callees("wallet.py::withdraw", hops=2))
print(kg.get("wallet.py::check").comparisons)
```

You can also point the builder at a real project directory:

```python
kg = CodeKGBuilder().build("path/to/project")
```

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
│   ├── schemas.py
│   ├── llm_client.py
│   ├── spec_graph.py
│   ├── code_graph.py
│   └── cross_rag.py
└── tests/
    ├── test_spec_graph.py
    ├── test_code_graph.py
    └── test_cross_rag.py
```

## Key Research Contributions

SpecGuard explores the following approaches to automated software specification-drift detection and remediation:

- Dual knowledge graph representation of natural-language specifications and source code.
- Cross-modal retrieval connecting software requirements with implementation evidence.
- Graph-aware retrieval compared against a conventional flat vector retrieval baseline.
- Reachability-aware code analysis to distinguish executable logic from dead code.
- Specification override handling to account for conflicting rules and exceptions.
- Deterministic offline evaluation for reproducible testing.
- Planned agent-driven self-healing with sandbox-based regression verification.

## Upcoming Development

### Phase 5 — Automated Auditing and Self-Healing

- LangGraph-based agent orchestration.
- Automated specification-drift detection using retrieved evidence.
- LLM-powered corrective patch generation.
- Isolated pytest sandbox execution.
- Iterative patch refinement based on test failures.
- Regression-tested remediation.

### Phase 6 — Benchmark and Evaluation

- FinVault sample banking application.
- 15 specification-drift benchmark scenarios.
- Graph-RAG vs flat vector retrieval comparison.
- Evaluation of drift detection and remediation effectiveness.

### Phase 7 — Interactive Dashboard

- Streamlit-based user interface.
- Interactive knowledge graph visualisation using PyVis.
- Specification-drift reports.
- Patch and test-result visualisation.
- Final architecture documentation and benchmark results.

## License

MIT. See the `LICENSE` file.