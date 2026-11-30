"""SpecGuard test package. Forces deterministic offline mode before any test imports core modules."""
import os

os.environ.setdefault("SPECGUARD_MOCK_LLM", "true")
