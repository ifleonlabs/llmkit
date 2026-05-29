"""The high-level ``LLM`` client most callers use."""

from __future__ import annotations

import os
from typing import Iterator, Optional

from . import cache as cache_mod
from .models import DEFAULT_MODEL, resolve_model
from .prompts import PromptTemplate
from .providers.base import Provider
from .types import ChatResult, Message, user


class LLM:
    """A thin, ergonomic wrapper over a :class:`Provider`.

    Holds defaults (model, system prompt, token limit, thinking, prompt
    caching) and an optional client-side response cache.
    """

    def __init__(
        self,
        provider: Provider,
        *,
        model: str = DEFAULT_MODEL,
        system: Optional[str] = None,
        max_tokens: int = 1024,
        thinking: str = "off",
        cache_system: bool = False,
        response_cache: Optional[cache_mod.ResponseCache] = None,
    ) -> None:
        self.provider = provider
        self.model = resolve_model(model)
        self.system = system
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.cache_system = cache_system
        self.response_cache = response_cache

    # --- constructors ------------------------------------------------------
    @classmethod
    def mock(cls, responses: Optional[list[str]] = None, *, responder=None, **kwargs) -> "LLM":
        from .providers.mock import MockProvider

        return cls(MockProvider(responses, responder=responder), **kwargs)

    @classmethod
    def anthropic(cls, *, api_key: Optional[str] = None, **kwargs) -> "LLM":
        from .providers.anthropic_provider import AnthropicProvider

        return cls(AnthropicProvider(api_key=api_key), **kwargs)

    @classmethod
    def from_env(cls, **kwargs) -> "LLM":
        """Use Anthropic if ``ANTHROPIC_API_KEY`` is set, else the mock provider."""
        if os.environ.get("ANTHROPIC_API_KEY"):
            return cls.anthropic(**kwargs)
        return cls.mock(**kwargs)

    # --- helpers -----------------------------------------------------------
    def _opts(self, system: Optional[str]) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system if system is not None else self.system,
            "thinking": self.thinking,
            "cache_system": self.cache_system,
        }

    def _cache_key(self, messages: list[Message], opts: dict) -> str:
        return cache_mod.make_key({
            "messages": [m.to_dict() for m in messages],
            "model": opts["model"],
            "system": opts["system"],
            "max_tokens": opts["max_tokens"],
            "thinking": opts["thinking"],
        })

    # --- API ---------------------------------------------------------------
    def chat(self, messages: list[Message], *, system: Optional[str] = None) -> ChatResult:
        opts = self._opts(system)
        if self.response_cache is not None:
            key = self._cache_key(messages, opts)
            hit = self.response_cache.get(key)
            if hit is not None:
                return ChatResult(text=hit, model=opts["model"], stop_reason="cache")
            result = self.provider.complete(messages, **opts)
            self.response_cache.set(key, result.text)
            return result
        return self.provider.complete(messages, **opts)

    def ask(self, prompt: str | PromptTemplate, *, system: Optional[str] = None, **vars) -> str:
        """Send a single user prompt and return the text.

        ``prompt`` may be a string or a :class:`PromptTemplate` rendered with
        the keyword ``vars``.
        """
        text = prompt.render(**vars) if isinstance(prompt, PromptTemplate) else prompt
        return self.chat([user(text)], system=system).text

    def stream(self, prompt: str | PromptTemplate, *, system: Optional[str] = None, **vars) -> Iterator[str]:
        """Stream a single user prompt as text chunks."""
        text = prompt.render(**vars) if isinstance(prompt, PromptTemplate) else prompt
        return self.provider.stream([user(text)], **self._opts(system))
