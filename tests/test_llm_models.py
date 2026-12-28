"""Tests for live model discovery (config/llm_models.py). No network."""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import openai
import pytest
from django.test import AsyncClient

from config.llm_models import (
    PROVIDERS,
    Provider,
    list_recent_models,
    pick_default,
    supports_effort,
)
from explanation.chat import ChatAgent
from explanation.generator import MIN_REASONING_MAX_TOKENS, ExplanationGenerator
from explanation.providers import make_llm_config

NOW = datetime.now(timezone.utc)


def _client(models):
    async def pages():
        for m in models:
            yield m
    return SimpleNamespace(models=SimpleNamespace(list=pages))


def _openai(slug, days_old, **extra):
    created = int((NOW - timedelta(days=days_old)).timestamp())
    return SimpleNamespace(id=slug, created=created, **extra)


async def test_openai_keeps_only_recent_text_models():
    models = await list_recent_models("openai", _client([
        _openai("gpt-6-luna", 90),
        _openai("gpt-6.2-sol", 20),
        _openai("gpt-6.3-astra", 5),
        _openai("gpt-6.2-sol-2026-12-01", 20),
        _openai("gpt-6-cyber", 10),
        _openai("gpt-5.5-pro", 10),
        _openai("gpt-image-2.6-flare", 1),
        _openai("gpt-live-1.2", 1),
        _openai("text-embedding-3-large", 1),
        _openai("gpt-6-old", 10, shutdown_date="2027-01-01"),
        _openai("gpt-4o", 900),
    ]))
    assert [m["slug"] for m in models] == ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna"]
    assert pick_default("openai", models) == "gpt-6.2-sol"


async def test_anthropic_falls_back_to_old_models_when_none_are_recent():
    old = SimpleNamespace(
        id="claude-haiku-4-5-20251001", display_name="Claude Haiku 4.5",
        created_at=NOW - timedelta(days=400),
    )
    models = await list_recent_models("anthropic", _client([old]))
    assert models == [{
        "slug": "claude-haiku-4-5-20251001", "label": "Claude Haiku 4.5",
        "supports_effort": False,
    }]
    assert pick_default("anthropic", models) == "claude-haiku-4-5-20251001"


@pytest.mark.parametrize("slug,expected", [
    ("claude-sonnet-5-6", True), ("claude-haiku-5-5", True),
    ("claude-opus-4-5-20251101", True), ("claude-sonnet-4-6", True),
    ("claude-haiku-4-5", False), ("claude-sonnet-4-5", False),
    ("claude-3-7-sonnet-latest", False), ("claude-opus-4-20250514", False),
    ("gpt-6.2-sol", True), ("gpt-5.5", True), ("gpt-4.1", False), ("gpt-4o", False),
])
def test_supports_effort(slug, expected):
    assert supports_effort(slug) is expected


def test_effort_dropped_for_unsupported_model():
    assert make_llm_config(model="gpt-4.1", reasoning_effort="high").reasoning_effort is None


async def test_reasoning_models_get_room_to_think():
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")])

    gen = ExplanationGenerator(SimpleNamespace(messages=SimpleNamespace(create=create)))
    for model in ("claude-sonnet-5-6", "claude-haiku-4-5"):
        await gen._call_llm([], llm_config=make_llm_config(model=model), max_tokens=256)
    assert [c["max_tokens"] for c in calls] == [MIN_REASONING_MAX_TOKENS, 256]


async def test_endpoint_reports_unusable_requests(settings, monkeypatch):
    settings.OPENAI_API_KEY = ""
    http = AsyncClient()
    assert (await http.get("/api/models/?provider=nope")).status_code == 400
    missing = await http.get("/api/models/?provider=openai")
    assert missing.status_code == 400 and "API key" in missing.json()["error"]

    async def rejected(provider, client):
        response = httpx.Response(401, request=httpx.Request("GET", "https://example.test"))
        raise anthropic.AuthenticationError("bad key", response=response, body=None)

    monkeypatch.setattr("api.views.list_recent_models", rejected)
    resp = await http.get("/api/models/?provider=anthropic", headers={"X-Anthropic-Key": "bad"})
    assert resp.status_code == 401


# --- Adding a provider: exercises the README's own examples ---

README = (Path(__file__).parent.parent / "README.md").read_text()
README_PROVIDERS = eval(  # noqa: S307 - our own docs
    "{" + "".join(re.findall(r"```python\n(    \"[a-z]+\": Provider\(.*?)```", README, re.S)) + "}",
    {"Provider": Provider},
)


@pytest.fixture
def readme_providers(monkeypatch):
    for id, spec in README_PROVIDERS.items():
        monkeypatch.setitem(PROVIDERS, id, spec)


def _mocked_client(provider, replies, requests):
    """Real OpenAI SDK client for a provider, with canned HTTP replies."""
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=replies.pop(0))
    return openai.AsyncOpenAI(
        api_key="k", base_url=PROVIDERS[provider].base_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


async def test_readme_examples_list_models(readme_providers):
    now = int(NOW.timestamp())
    client = _mocked_client("openrouter", [{"object": "list", "data": [
        {"id": "google/gemini-helium", "name": "Google: Gemini Helium", "created": now},
        {"id": "anthropic/claude-sonnet-5.6", "name": "Anthropic: Claude Sonnet 5.6", "created": now - 9},
        {"id": "anthropic/claude-sonnet-5.6:batch", "name": "batch", "created": now},
        {"id": "openai/gpt-4o", "name": "OpenAI: GPT-4o", "created": 1},
    ]}], [])
    models = await list_recent_models("openrouter", client)
    assert [m["label"] for m in models] == ["Google: Gemini Helium", "Anthropic: Claude Sonnet 5.6"]
    assert pick_default("openrouter", models) == "anthropic/claude-sonnet-5.6"

    # Gemini: resource-name ids, and no guarantee of a release date.
    client = _mocked_client("gemini", [{"object": "list", "data": [
        {"id": f"models/{id}"} for id in (
            "gemini-4-carbon", "gemini-helium", "gemini-3.8-flash", "gemini-2.5-pro",
            "gemini-nano-banana-3", "gemini-4-tts", "gemini-embedding-001", "veo-4",
        )
    ]}], [])
    models = await list_recent_models("gemini", client)
    assert {m["slug"] for m in models} == {"gemini-4-carbon", "gemini-helium", "gemini-3.8-flash"}
    assert pick_default("gemini", models) == "gemini-helium"


async def test_chat_completions_narration(readme_providers):
    requests = []
    gen = ExplanationGenerator()
    gen._clients["openrouter", "k"] = _mocked_client("openrouter", [
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": " ok "}}]},
        {"error": {"code": 502, "message": "upstream down"}},
    ], requests)
    cfg = make_llm_config("openrouter", api_key="k", reasoning_effort="high")
    messages = [{"role": "user", "content": "hi"}]
    assert await gen._call_llm(messages, llm_config=cfg, max_tokens=256, system="s") == "ok"
    # A failure sent as HTTP 200 skips the explanation instead of crashing.
    assert await gen._call_llm(messages, llm_config=cfg, max_tokens=256) == ""

    assert str(requests[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == "anthropic/claude-sonnet-5.6"
    assert body["reasoning_effort"] == "high"
    assert body["max_tokens"] == MIN_REASONING_MAX_TOKENS
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


async def test_chat_completions_tool_loop_echoes_provider_fields(readme_providers):
    signature = {"google": {"thought_signature": "sig"}}
    requests = []
    client = _mocked_client("gemini", [
        {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function", "extra_content": signature,
                "function": {"name": "analyze_position", "arguments": '{"fen": "F"}'},
            }],
        }}]},
        {"choices": [{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": "Winning."}}]},
    ], requests)
    agent = ChatAgent(None, None, SimpleNamespace(get_client=lambda provider, key: client))

    async def execute(name, args, defaults):
        return "ENGINE OUTPUT"
    agent._execute_tool = execute

    result = await agent.run(
        [{"role": "user", "content": "?"}], system="s",
        llm_config=make_llm_config("gemini"), engine_defaults={},
    )
    assert result.reply == "Winning."
    assert result.tool_calls == [{"tool": "analyze_position", "fen": "F"}]
    echoed, tool_result = json.loads(requests[1].content)["messages"][-2:]
    assert echoed["tool_calls"][0]["extra_content"] == signature
    assert tool_result == {"role": "tool", "tool_call_id": "c1", "content": "ENGINE OUTPUT"}


async def test_anthropic_compatible_provider_gets_its_own_host_and_key(monkeypatch):
    monkeypatch.setitem(PROVIDERS, "other", Provider(
        label="Other", api="anthropic", key_env="OTHER_KEY",
        default_model="m", base_url="https://other.test",
    ))
    monkeypatch.setenv("OTHER_KEY", "other-secret")
    client = ExplanationGenerator().get_client("other")
    assert isinstance(client, anthropic.AsyncAnthropic)
    assert str(client.base_url).startswith("https://other.test")
    assert client.api_key == "other-secret"


async def test_key_header_reaches_only_its_provider(readme_providers, monkeypatch):
    from api.views import _build_llm_config
    from ui.middleware import LLMMiddleware

    def config(**headers):
        request = SimpleNamespace(headers=httpx.Headers(headers))
        LLMMiddleware(None)._attach(request)
        return _build_llm_config(request, {})

    keys = {"X-OpenRouter-Key": "or", "X-OpenAI-Key": "oa"}
    cfg = config(**keys, **{"X-LLM-Provider": "openrouter", "X-LLM-Model": "openai/gpt-6.2-sol"})
    assert (cfg.provider, cfg.api_key) == ("openrouter", "or")
    # A provider removed from the registry falls back to the default.
    cfg = config(**keys, **{"X-LLM-Provider": "gone", "X-LLM-Model": "gone-1"})
    assert (cfg.provider, cfg.model, cfg.api_key) == ("anthropic", "claude-sonnet-5-6", None)
