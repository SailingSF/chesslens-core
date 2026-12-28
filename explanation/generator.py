"""
ExplanationGenerator — calls the LLM to narrate a chess position.

Accepts AssembledContext + PriorityResult + skill level.
Returns a 2-3 sentence explanation string.

The LLM never calculates — it only narrates. All chess facts in the prompt
come from the engine and context assembly layers.

Speaks three wire formats, chosen by the provider's entry in config/llm_models.py:
Anthropic Messages, OpenAI Responses, and OpenAI Chat Completions.

Uses async clients throughout to avoid blocking the event loop.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

import anthropic
import openai
from anthropic._exceptions import OverloadedError
from django.conf import settings

from analysis.context import AssembledContext
from analysis.priority import PriorityResult, PriorityTier
from config.llm_models import PROVIDERS, server_key, supports_effort
from explanation.providers import (
    DEFAULT_ANTHROPIC_MODEL,
    LLMConfig,
)
from explanation.retry import retry_overloaded
from explanation.templates.game_review import (
    build_game_review_prompt,
    build_game_review_system_prompt,
    build_game_summary_request,
    build_move_user_message,
)

logger = logging.getLogger(__name__)

# Reasoning models spend the token budget on thinking before any text, so the
# small per-explanation caps would truncate or blank the answer. Length is set by
# the prompt; this only leaves room to think.
MIN_REASONING_MAX_TOKENS = 8192

SkillLevel = Literal["beginner", "intermediate", "advanced"]


class ExplanationGenerator:
    def __init__(
        self,
        anthropic_client: anthropic.AsyncAnthropic | None = None,
    ):
        self._anthropic_default = anthropic_client or anthropic.AsyncAnthropic(
            api_key=settings.ANTHROPIC_API_KEY,
        )
        # Client cache, keyed by (provider, api_key)
        self._clients: dict[tuple[str, str], anthropic.AsyncAnthropic | openai.AsyncOpenAI] = {}

    def get_client(
        self, provider: str, api_key: str | None = None
    ) -> anthropic.AsyncAnthropic | openai.AsyncOpenAI:
        """SDK client for a provider, using the server's key unless one is given.
        Shared with other modules (e.g. the chat agent)."""
        if provider == "anthropic" and not api_key:
            return self._anthropic_default
        key = api_key or server_key(provider)
        if (provider, key) not in self._clients:
            spec = PROVIDERS[provider]
            sdk = anthropic.AsyncAnthropic if spec.api == "anthropic" else openai.AsyncOpenAI
            self._clients[provider, key] = sdk(api_key=key, base_url=spec.base_url)
        return self._clients[provider, key]

    # ------------------------------------------------------------------
    # Low-level call helpers
    # ------------------------------------------------------------------

    async def _call_anthropic(
        self,
        messages: list[dict],
        *,
        client: anthropic.AsyncAnthropic,
        model: str,
        max_tokens: int,
        system: str | None = None,
        effort: str | None = None,
    ) -> str:
        kwargs: dict = dict(model=model, max_tokens=max_tokens, messages=messages)
        if system:
            kwargs["system"] = system
        if effort:
            kwargs["output_config"] = {"effort": effort}
        try:
            message = await retry_overloaded(lambda: client.messages.create(**kwargs))
            # Guard against a response with no text block (e.g. a refusal).
            return next((b.text for b in message.content if b.type == "text"), "").strip()
        except OverloadedError:
            logger.warning("Anthropic API overloaded after all retries, skipping explanation")
            return ""

    async def _call_openai(
        self,
        messages: list[dict],
        *,
        client: openai.AsyncOpenAI,
        chat: bool,
        model: str,
        max_tokens: int,
        system: str | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        """Call the Responses API, or Chat Completions when `chat` is set."""
        # Prepend system message if provided
        input_messages: list[dict] = []
        if system:
            input_messages.append({"role": "system", "content": system})
        input_messages.extend(messages)

        try:
            if chat:
                kwargs: dict = dict(model=model, messages=input_messages, max_tokens=max_tokens)
                if reasoning_effort:
                    kwargs["reasoning_effort"] = reasoning_effort
                completion = await client.chat.completions.create(**kwargs)
                # Some providers report a failure as HTTP 200 with no choices.
                if not completion.choices:
                    logger.warning(
                        "%s returned no choices (%s), skipping explanation",
                        model, getattr(completion, "error", None),
                    )
                    return ""
                return (completion.choices[0].message.content or "").strip()

            kwargs = dict(model=model, input=input_messages, max_output_tokens=max_tokens)
            if reasoning_effort:
                kwargs["reasoning"] = {"effort": reasoning_effort}
            response = await client.responses.create(**kwargs)
            return response.output_text.strip()
        except openai.RateLimitError:
            logger.warning("OpenAI rate limit hit, skipping explanation")
            return ""
        except openai.APIStatusError as exc:
            logger.warning("OpenAI API error %s, skipping explanation", exc.status_code)
            return ""

    async def _call_llm(
        self,
        messages: list[dict],
        *,
        llm_config: LLMConfig,
        max_tokens: int,
        system: str | None = None,
    ) -> str:
        client = self.get_client(llm_config.provider, llm_config.api_key)
        if supports_effort(llm_config.model):
            max_tokens = max(max_tokens, MIN_REASONING_MAX_TOKENS)
        if llm_config.api != "anthropic":
            return await self._call_openai(
                messages,
                client=client,
                chat=llm_config.api == "openai-chat",
                model=llm_config.model,
                max_tokens=max_tokens,
                system=system,
                reasoning_effort=llm_config.reasoning_effort if llm_config.supports_effort else None,
            )
        return await self._call_anthropic(
            messages,
            client=client,
            model=llm_config.model,
            max_tokens=max_tokens,
            system=system,
            effort=llm_config.reasoning_effort if llm_config.supports_effort else None,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(
        self,
        context: AssembledContext,
        priority: PriorityResult,
        skill_level: SkillLevel = "intermediate",
        *,
        player_color: str | None = None,
        llm_config: LLMConfig | None = None,
        # Legacy params — used when llm_config is not provided
        model: str = DEFAULT_ANTHROPIC_MODEL,
        max_tokens: int = 256,
        api_key: str | None = None,
    ) -> str:
        """Standalone (stateless) explanation for a single position."""
        cfg = llm_config or LLMConfig(model=model, api_key=api_key)
        prompt = build_game_review_prompt(context, priority, skill_level, player_color)
        return await self._call_llm(
            [{"role": "user", "content": prompt}],
            llm_config=cfg,
            max_tokens=max_tokens,
        )

    async def generate_narrative(
        self,
        context: AssembledContext,
        priority: PriorityResult,
        move_number: int,
        color: str,
        conversation: list[dict],
        system_prompt: str,
        *,
        player_color: str = "white",
        llm_config: LLMConfig | None = None,
        # Legacy params
        model: str = DEFAULT_ANTHROPIC_MODEL,
        max_tokens: int = 256,
        api_key: str | None = None,
    ) -> str:
        """Generate commentary for one move within a narrative conversation.

        Appends user and assistant messages to *conversation* in-place so
        subsequent calls see the full history.
        """
        cfg = llm_config or LLMConfig(model=model, api_key=api_key)
        user_msg = build_move_user_message(context, priority, move_number, color, player_color)
        conversation.append({"role": "user", "content": user_msg})

        text = await self._call_llm(
            conversation,
            llm_config=cfg,
            max_tokens=max_tokens,
            system=system_prompt,
        )

        conversation.append({
            "role": "assistant",
            "content": text or "[Analysis unavailable]",
        })
        return text

    async def generate_game_summary(
        self,
        conversation: list[dict],
        system_prompt: str,
        *,
        llm_config: LLMConfig | None = None,
        # Legacy params
        model: str = DEFAULT_ANTHROPIC_MODEL,
        max_tokens: int = 512,
        api_key: str | None = None,
    ) -> str:
        """Generate a 4-5 sentence game summary at the end of the conversation."""
        cfg = llm_config or LLMConfig(model=model, api_key=api_key)
        summary_msg = build_game_summary_request()
        conversation.append({"role": "user", "content": summary_msg})
        return await self._call_llm(
            conversation,
            llm_config=cfg,
            max_tokens=max_tokens,
            system=system_prompt,
        )


# Singleton factory
_explainer: Optional[ExplanationGenerator] = None


def get_explainer() -> ExplanationGenerator:
    global _explainer
    if _explainer is None:
        _explainer = ExplanationGenerator()
    return _explainer
