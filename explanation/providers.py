"""
Per-request LLM configuration for chesslens-core.

Providers are defined in config/llm_models.py. When a request doesn't name one,
it is inferred from the model: claude-* → Anthropic, all else → OpenAI.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.llm_models import DEFAULT_PROVIDER, PROVIDERS, supports_effort

DEFAULT_ANTHROPIC_MODEL = PROVIDERS["anthropic"].default_model
DEFAULT_OPENAI_REASONING_EFFORT = "low"


@dataclass
class LLMConfig:
    """Provider-agnostic LLM configuration for a single request."""

    model: str = DEFAULT_ANTHROPIC_MODEL
    api_key: str | None = None
    # Ignored by models without effort support; None means the provider default.
    reasoning_effort: str | None = None
    # A PROVIDERS id; inferred from the model name when omitted.
    provider: str | None = None

    def __post_init__(self):
        if self.provider is None:
            self.provider = "anthropic" if self.model.startswith("claude-") else "openai"

    @property
    def api(self) -> str:
        """Wire format: "anthropic", "openai-responses" or "openai-chat"."""
        return PROVIDERS[self.provider].api

    @property
    def supports_effort(self) -> bool:
        """Whether this provider and model accept the reasoning-effort setting."""
        return PROVIDERS[self.provider].supports_effort and supports_effort(self.model)


def make_llm_config(
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
) -> LLMConfig:
    """Build an LLMConfig from request parameters, applying sensible defaults.

    Rules:
    - If no model is given, use the provider's default (Anthropic if neither given)
    - For OpenAI reasoning models without an explicit effort → "low"
    - Effort is dropped for models that don't support it
    """
    if model is None:
        provider = provider or DEFAULT_PROVIDER
        model = PROVIDERS[provider].default_model

    config = LLMConfig(
        model=model, api_key=api_key, reasoning_effort=reasoning_effort, provider=provider,
    )
    if not config.supports_effort:
        config.reasoning_effort = None
    elif reasoning_effort is None and config.api == "openai-responses":
        config.reasoning_effort = DEFAULT_OPENAI_REASONING_EFFORT
    return config
