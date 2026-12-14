"""Configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _parse_csv(val: str) -> list[str]:
    return [item.strip() for item in val.split(",") if item.strip()]


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai").strip().lower())
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "").strip())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434").strip())

    llm_timeout_sec: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SEC", "14.0")))
    max_actions_per_tick: int = field(default_factory=lambda: int(os.getenv("MAX_ACTIONS_PER_TICK", "20")))
    tick_concurrency: int = field(default_factory=lambda: int(os.getenv("TICK_CONCURRENCY", "6")))

    team_name: str = field(default_factory=lambda: os.getenv("BOT_TEAM_NAME", "MagicPin Vera Builders"))
    team_members: list[str] = field(default_factory=lambda: _parse_csv(os.getenv("BOT_TEAM_MEMBERS", "Prince Rajput")))
    contact_email: str = field(default_factory=lambda: os.getenv("BOT_CONTACT_EMAIL", "team@example.com"))
    version: str = field(default_factory=lambda: os.getenv("BOT_VERSION", "1.0.0"))
    approach: str = field(
        default_factory=lambda: os.getenv(
            "BOT_APPROACH",
            "4-context grounding synthesis + trigger-routed LLM composer + deterministic fact/taboo/URL validator + hybrid multi-turn state machine",
        )
    )
    submitted_at: str = field(default_factory=lambda: os.getenv("BOT_SUBMITTED_AT", "2026-12-15T00:00:00Z"))

    def effective_model_name(self) -> str:
        if self.llm_model:
            return self.llm_model
        defaults = {
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-sonnet-20241022",
            "gemini": "gemini-3.8-flash",
            "deepseek": "deepseek-chat",
            "groq": "llama-3.3-70b-versatile",
            "openrouter": "openai/gpt-4o-mini",
            "ollama": "llama3",
            "deterministic": "grounded-rule-composer-v1",
        }
        return defaults.get(self.llm_provider, "gpt-4o-mini")


def get_settings() -> Settings:
    return Settings()
