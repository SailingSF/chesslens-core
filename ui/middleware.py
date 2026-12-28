"""
Middleware to allow per-request LLM provider configuration.

Open-source users paste their own API key in the UI. Headers supported:

  X-<provider>-Key    — API key override, e.g. X-Anthropic-Key, X-OpenAI-Key
  X-LLM-Provider      — a provider id from config.llm_models.PROVIDERS
  X-LLM-Model         — model name (e.g. "gpt-6.2-sol", "claude-sonnet-5-6")
  X-LLM-Reasoning     — reasoning effort, for models that support it:
                         "low" | "medium" | "high"

The middleware attaches these to the request object so that API views can
build an LLMConfig without re-parsing headers.
"""

from config.llm_models import PROVIDERS


class LLMMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def _attach(self, request):
        h = request.headers
        for id in PROVIDERS:
            if key := h.get(f"X-{id}-Key", ""):
                setattr(request, f"{id}_api_key", key)
        if provider := h.get("X-LLM-Provider", ""):
            if provider not in PROVIDERS:
                # A browser can still have a since-removed provider saved; its
                # model means nothing elsewhere, so use the defaults.
                return
            request.llm_provider = provider
        if model := h.get("X-LLM-Model", ""):
            request.llm_model = model
        if effort := h.get("X-LLM-Reasoning", ""):
            request.llm_reasoning_effort = effort

    def __call__(self, request):
        self._attach(request)
        return self.get_response(request)

    async def __acall__(self, request):
        self._attach(request)
        return await self.get_response(request)


# Keep the old name as an alias so existing settings that reference
# ui.middleware.AnthropicKeyMiddleware continue to work.
AnthropicKeyMiddleware = LLMMiddleware
