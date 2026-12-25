"""Settings, read from environment variables or a .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = None
    tavily_api_key: str | None = None
    model: str = "openai/gpt-oss-120b"
    tokens_per_minute: int = 8000
    requests_per_minute: int = 10
    price_input_per_mtok: float = 0.33
    price_output_per_mtok: float = 0.71
    max_pages: int = 8
    max_agent_steps: int = 3
    nav_timeout_seconds: float = 20.0

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings. Raises ValueError if a number is malformed."""
        load_dotenv()

        def number(name: str, default: float, minimum: float = 0) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"{name} must be a number, got {raw!r}") from None
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum:g}, got {raw!r}")
            return value

        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip() or None,
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip() or None,
            model=os.getenv("GROQ_MODEL", "").strip() or cls.model,
            tokens_per_minute=int(number("GROQ_TOKENS_PER_MINUTE", cls.tokens_per_minute, 4000)),
            requests_per_minute=int(number("GROQ_REQUESTS_PER_MINUTE", cls.requests_per_minute, 1)),
            price_input_per_mtok=number("PRICE_INPUT_PER_MTOK", cls.price_input_per_mtok),
            price_output_per_mtok=number("PRICE_OUTPUT_PER_MTOK", cls.price_output_per_mtok),
            max_pages=int(number("MAX_PAGES", cls.max_pages, 1)),
            max_agent_steps=int(number("MAX_AGENT_STEPS", cls.max_agent_steps, 0)),
            nav_timeout_seconds=number("NAV_TIMEOUT_SECONDS", cls.nav_timeout_seconds, 1),
        )
