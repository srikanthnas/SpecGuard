"""Central runtime configuration for SpecGuard (pydantic-settings, env / .env driven)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """All tunables. Environment variables are case-insensitive field names."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        case_sensitive=False,
    )

    # LLM mode: True = force mock, False = prefer live, None = auto.
    specguard_mock_llm: bool | None = None

    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    ollama_base_url: str | None = None

    groq_model: str = "llama-3.3-70b-versatile"
    gemini_model: str = "gemini-2.0-flash"
    ollama_model: str = "llama3.1"

    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=3, ge=1, le=10)
    llm_timeout_s: int = Field(default=60, ge=1)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = ".specguard/chroma"

    max_patch_attempts: int = Field(default=3, ge=1, le=10)
    sandbox_timeout_s: int = Field(default=20, ge=1)
    max_context_tokens: int = Field(default=3000, ge=200)

    log_level: str = "INFO"

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_ollama(self) -> bool:
        return bool(self.ollama_base_url)

    @property
    def has_any_live_provider(self) -> bool:
        return self.has_groq or self.has_gemini or self.has_ollama


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor (call ``get_settings.cache_clear()`` after changing env vars)."""
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
