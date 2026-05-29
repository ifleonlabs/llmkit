"""The Anthropic-backed provider, built on the official `anthropic` SDK.

Follows current best practices: defaults to Claude Opus 4.8, relies on the
SDK's built-in retry/backoff (`max_retries`), supports adaptive thinking and
prompt caching, and streams long outputs.
"""

from __future__ import annotations

from typing import Any, Iterator

from ..models import DEFAULT_MODEL
from ..types import ChatResult, Message, Usage


class AnthropicProvider:
    def __init__(
        self,
        *,
        client: Any = None,
        api_key: str | None = None,
        max_retries: int = 2,
        timeout: float = 600.0,
    ) -> None:
        """Wrap an Anthropic client.

        Pass ``client`` to inject one (handy for tests); otherwise a real
        ``anthropic.Anthropic`` is constructed lazily so importing this module
        never requires a configured API key.
        """
        if client is not None:
            self._client = client
        else:
            import anthropic  # lazy: only needed for the real backend

            self._client = anthropic.Anthropic(
                api_key=api_key, max_retries=max_retries, timeout=timeout
            )

    # --- request construction ---------------------------------------------
    def _build_kwargs(self, messages, model, max_tokens, system, thinking, cache_system) -> dict:
        kwargs: dict[str, Any] = {
            "model": model or DEFAULT_MODEL,
            "max_tokens": max_tokens,
            "messages": [m.to_dict() for m in messages],
        }
        if system:
            if cache_system:
                # Mark the (stable) system prompt for prompt caching.
                kwargs["system"] = [
                    {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                ]
            else:
                kwargs["system"] = system
        if thinking == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}
        return kwargs

    @staticmethod
    def _usage(raw) -> Usage:
        u = getattr(raw, "usage", None)
        if u is None:
            return Usage()
        return Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )

    @staticmethod
    def _text(raw) -> str:
        return "".join(b.text for b in raw.content if getattr(b, "type", None) == "text")

    # --- API ---------------------------------------------------------------
    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        system: str | None = None,
        thinking: str = "off",
        cache_system: bool = False,
    ) -> ChatResult:
        kwargs = self._build_kwargs(messages, model, max_tokens, system, thinking, cache_system)
        raw = self._client.messages.create(**kwargs)
        return ChatResult(
            text=self._text(raw),
            model=getattr(raw, "model", kwargs["model"]),
            usage=self._usage(raw),
            stop_reason=getattr(raw, "stop_reason", None),
            raw=raw,
        )

    def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        system: str | None = None,
        thinking: str = "off",
        cache_system: bool = False,
    ) -> Iterator[str]:
        kwargs = self._build_kwargs(messages, model, max_tokens, system, thinking, cache_system)
        with self._client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield text
