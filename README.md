# SpecGuard

**A Self-Healing Cross-Modal Graph-RAG Framework for Automated Detection and Remediation of Software Specification Drift.**

SpecGuard reads a natural-language specification (PRD), reads the code that is supposed to implement it, and finds places where the code has silently drifted from the spec. For example, the PRD says withdrawals must not exceed ₹50,000, but the code allows 100,000. It then proposes a patch, verifies it in an isolated `pytest` sandbox, and outputs only regression-free fixes.

> **Status: work in progress, built phase by phase.**

## Roadmap

| Phase | Module | Status |
|---|---|---|
| 1 | `core/schemas.py`, `core/llm_client.py`, `config.py`: Pydantic models, multi-provider LLM client, deterministic MockLLM | ✅ Done |
| 2 | `core/spec_graph.py`: Specification Knowledge Graph from MD / TXT / PDF | ✅ Done |
| 3 | `core/code_graph.py`: Tree-sitter Code Knowledge Graph (AST symbols, multi-file call graph, reachability) | ✅ Done |
| 4 | `core/cross_rag.py`: Cross-modal Graph-RAG retrieval vs flat vector baseline | ⏳ Next |
| 5 | `core/sandbox.py`, `core/agents.py`: LangGraph auditor, patcher, self-healing loop | ⏳ |
| 6 | `benchmark/`: FinVault sample app and 15-scenario drift benchmark | ⏳ |
| 7 | `app.py`: Streamlit + PyVis dashboard, final docs | ⏳ |

## What works today (Phases 1-3)

**Reading the spec (SpecKG)**
- Parses `.md`, `.txt` and `.pdf` files into a graph of rules, sections, entities and relations.
- Extracts constraints (`>=`, `<=`, `<`, `>`, `==`, `!=`) with units and currencies, including Unicode symbols such as `₹`, `$`, `≤`, `≠`.
- Tracks rule relations (`OVERRIDES`, `DEPENDS_ON`, references, shared entities) with override-cycle protection.

**Reading the code (CodeKG)**
- Tree-sitter parsing of Python into modules, classes, functions, methods and constants.
- Multi-file call graph that follows import aliases, relative imports, `self` / `super()` calls, typed local variables, nested scopes, decorators and class inheritance.
- Scope-aware resolution: a parameter that shadows a function name does not create a false link.
- Extracts numeric literals and comparisons (the `amount > 50000` details where drift hides).
- Dead-code detection, so unreachable "compliant" code cannot mask a live, drifted function.
- Cycle-safe traversal for recursive and mutually recursive calls.
- Graceful skipping of empty, comment-only, binary and syntax-error files, with the reason recorded.
- File hashing for stale-index detection, and flagging of docstrings or comments that look like prompt injection.

**LLM layer**
- Live Groq, Gemini or Ollama, or a deterministic offline `MockLLM` that is used automatically under pytest, so tests run at $0 and are 100% reproducible.
- Prompt-injection defences: heuristic detection, fenced untrusted text, and token truncation.

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/srikanthnas/SpecGuard.git
cd SpecGuard
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
```

`.env` is git-ignored. Keep API keys there and never commit them.

## LLM modes

| `SPECGUARD_MOCK_LLM` | Behaviour |
|---|---|
| `true` | Always use the offline MockLLM |
| `false` | Use a live provider if configured (priority: Groq, then Gemini, then Ollama), else fall back to mock |
| unset | Auto: mock under pytest or when no key is configured |

Live providers are configured through `GROQ_API_KEY`, `GEMINI_API_KEY` and `OLLAMA_BASE_URL`.

## Run the tests

```bash
python -m pytest -q
```

Expected: `78 passed` (49 for Phases 1-2, 29 for Phase 3).

## Quick examples

Spec side:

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

Code side:

```python
from core.code_graph import CodeKGBuilder

kg = CodeKGBuilder().build_from_sources({
    "wallet.py": "LIMIT = 50000\n\ndef check(a):\n    return a <= LIMIT\n\ndef withdraw(a):\n    return check(a)\n",
})
print(kg.stats())
print(kg.callees("wallet.py::withdraw", hops=2))
print(kg.get("wallet.py::check").comparisons)
```

You can also point the builder at a real folder: `CodeKGBuilder().build("path/to/project")`.

## Project layout

```
SpecGuard/
├── config.py
├── requirements.txt
├── .env.example
├── core/
│   ├── schemas.py       # Pydantic v2 models
│   ├── llm_client.py    # Multi-provider LLM + deterministic MockLLM
│   ├── spec_graph.py    # SpecKG builder (MD, TXT, PDF)
│   └── code_graph.py    # CodeKG builder (Tree-sitter)
└── tests/
    ├── test_spec_graph.py
    └── test_code_graph.py
```

The full architecture diagram and benchmark results will be added in Phase 7.

## License

MIT. See the `LICENSE` file.