"""
LLM providers and model discovery — the single place to add a provider.

``PROVIDERS`` drives the backend clients, API validation, key headers and the
home-page picker. To add a service that speaks the OpenAI Chat Completions or
Anthropic Messages API, add an entry there (see "Adding an AI provider" in the
README). Model lists are fetched live from each provider, so new releases appear
without a code change.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from django.conf import settings


@dataclass(frozen=True)
class Provider:
    label: str
    # Wire format: "openai-chat" (Chat Completions), "anthropic" (Messages), or
    # "openai-responses" (OpenAI's own Responses API).
    api: str
    # Environment variable holding the server's API key.
    key_env: str
    # Used when a request names no model, and preselected in the picker unless
    # preferred_tier matches something.
    default_model: str
    # None means the SDK's own default host.
    base_url: str | None = None
    key_placeholder: str = ""
    # Regex a model id must fully match to be offered; None offers everything.
    model_pattern: str | None = None
    # Preselect the newest model with this word in its id.
    preferred_tier: str | None = None
    # Set False if the API rejects an effort setting.
    supports_effort: bool = True


# Keys are ids used in headers (X-<id>-Key) and URLs: lowercase, digits, hyphens.
PROVIDERS: dict[str, Provider] = {
    # Mid-tier models are preselected on purpose: a game review makes one LLM
    # call per key move, so they are the cost/quality sweet spot.
    "anthropic": Provider(
        label="Anthropic",
        api="anthropic",
        key_env="ANTHROPIC_API_KEY",
        key_placeholder="sk-ant-api03-…",
        default_model="claude-sonnet-5-6",
        preferred_tier="sonnet",
    ),
    "openai": Provider(
        label="OpenAI",
        api="openai-responses",
        key_env="OPENAI_API_KEY",
        key_placeholder="sk-proj-…",
        default_model="gpt-6.2-sol",
        preferred_tier="sol",
        # OpenAI lists every model type with no capability data, so general text
        # models have to be recognised by name: gpt-<version>[-<tier>].
        # ponytail: name heuristic, use capabilities if OpenAI ever exposes them.
        # Pro is excluded for its price and because it rejects low effort.
        model_pattern=(
            r"gpt-\d+(\.\d+)?(-(?!(?:audio|codex|cyber|image|instruct|live|oss|pro"
            r"|realtime|search|transcribe|tts)$)[a-z]+)?"
        ),
    ),
}
DEFAULT_PROVIDER = "anthropic"

RECENT_WINDOW = timedelta(days=183)

# The effort subset both providers accept.
REASONING_EFFORTS: list[str] = ["low", "medium", "high"]
DEFAULT_REASONING_EFFORT = "medium"

# Models that reject an effort setting. All are old releases, so this needs no
# upkeep: anything unrecognised is assumed to support effort.
_NO_EFFORT = re.compile(
    r"claude-(\d|instant|haiku-4|sonnet-4[-.](0|5|20)|opus-4[-.](0|1|20))"
    r"|gpt-[34]|chatgpt-4"
)

_UNDATED = datetime.min.replace(tzinfo=timezone.utc)


def supports_effort(model: str) -> bool:
    """Whether the model reasons and accepts the low/medium/high setting."""
    # Aggregators prefix ids with the vendor, e.g. "openai/gpt-4o".
    return not _NO_EFFORT.match(model.rsplit("/", 1)[-1])


def server_key(provider: str) -> str:
    """The server's own API key for a provider, or ""."""
    env = PROVIDERS[provider].key_env
    return getattr(settings, env, os.environ.get(env, ""))


def _created(model) -> datetime:
    """Release date; _UNDATED for providers that don't report one."""
    if isinstance(created := getattr(model, "created_at", None), datetime):
        return created
    if created := getattr(model, "created", None):
        return datetime.fromtimestamp(created, timezone.utc)
    return _UNDATED


async def list_recent_models(provider: str, client) -> list[dict]:
    """Fetch the provider's recent text models, newest first."""
    spec = PROVIDERS[provider]
    found = []  # (created, slug, label)
    async for m in client.models.list():
        slug = m.id.removeprefix("models/")  # Gemini's resource-name form
        if spec.model_pattern and not re.fullmatch(spec.model_pattern, slug):
            continue
        if getattr(m, "shutdown_date", None):
            continue
        label = getattr(m, "display_name", None) or getattr(m, "name", None) or slug
        found.append((_created(m), slug, label))
    found.sort(reverse=True)

    # Undated models can't be judged by age, so they stay. If the account has
    # nothing recent, offer what it does have.
    cutoff = datetime.now(timezone.utc) - RECENT_WINDOW
    recent = [f for f in found if f[0] >= cutoff or f[0] == _UNDATED] or found
    return [
        {
            "slug": slug,
            "label": label,
            "supports_effort": spec.supports_effort and supports_effort(slug),
        }
        for _, slug, label in recent
    ]


def pick_default(provider: str, models: list[dict]) -> str:
    """Newest of the preferred tier, else the default model, else the newest."""
    spec = PROVIDERS[provider]
    slugs = [m["slug"] for m in models]
    if spec.preferred_tier:
        for slug in slugs:
            if spec.preferred_tier in slug.split("-"):
                return slug
    if spec.default_model in slugs:
        return spec.default_model
    return slugs[0] if slugs else ""


def get_ui_config() -> dict:
    """JSON-serialisable config consumed by the home-page model picker."""
    return {
        "default_provider": DEFAULT_PROVIDER,
        "providers": {
            id: {
                "label": p.label,
                "key_placeholder": p.key_placeholder,
                "has_server_key": bool(server_key(id)),
            }
            for id, p in PROVIDERS.items()
        },
        "efforts": REASONING_EFFORTS,
        "default_effort": DEFAULT_REASONING_EFFORT,
    }
