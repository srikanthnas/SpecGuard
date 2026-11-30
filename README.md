# SpecGuard

**A Self-Healing Cross-Modal Graph-RAG Framework for Automated Detection and Remediation of Software Specification Drift.**

SpecGuard reads a natural-language specification (PRD), reads the code that is supposed to implement it, and finds places where the code has silently drifted from the spec. For example, the PRD says withdrawals must not exceed ₹50,000, but the code allows 100,000. It then proposes a patch, verifies it in an isolated `pytest` sandbox, and outputs only regression-free fixes.

> **Status: work in progress, built phase by phase.**

## Roadmap

| Phase | Module | Status |
|---|---|---|
| 1 | `core/schemas.py`, `core/llm_client.py`, `config.py`: Pydantic models, multi-provider LLM client, deterministic MockLLM | ✅ Done |
| 2 | `core/spec_graph.py`: Specification Knowledge Graph from MD / TXT / PDF | ✅ Done |
| 3 | `core/code_graph.py`: Tree-sitter Code AST and call graph | ⏳ Next |
| 4 | `core/cross_rag.py`: Cross-modal Graph-RAG retrieval vs flat vector baseline | ⏳ |
| 5 | `core/sandbox.py`, `core/agents.py`: LangGraph auditor, patcher, self-healing loop | ⏳ |
| 6 | `benchmark/`: FinVault sample app and 15-scenario drift benchmark | ⏳ |
| 7 | `app.py`: Streamlit + PyVis dashboard, final docs | ⏳ |

## What works today (Phases 1-2)

- **Spec parsing** of `.md`, `.txt` and `.pdf` files into a graph of rules, sections, entities and relations.
- **Constraint extraction** (`>=`, `<=`, `<`, `>`, `==`, `!=`) with units and currencies, including Unicode symbols such as `₹`, `$`, `≤`, `≠`.
- **Rule relations**: `OVERRIDES`, `DEPENDS_ON`, references, shared-entity links, with override-cycle protection.
- **Dual-mode LLM layer**: live Groq, Gemini or Ollama, or a deterministic offline `MockLLM` that is used automatically under pytest, so tests run at $0 and are 100% reproducible.
- **Prompt-injection defences**: heuristic detection, fenced untrusted text, and token truncation.

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/<your-username>/SpecGuard.git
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
python -m pytest tests/test_spec_graph.py -v
```

Expected: `49 passed`.

## Quick example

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

## Project layout

```
SpecGuard/
├── config.py
├── requirements.txt
├── .env.example
├── core/
│   ├── schemas.py       # Pydantic v2 models
│   ├── llm_client.py    # Multi-provider LLM + deterministic MockLLM
│   └── spec_graph.py    # SpecKG builder (MD, TXT, PDF)
└── tests/
    └── test_spec_graph.py
```

The full architecture diagram and benchmark results will be added in Phase 7.