"""The provider interface every backend implements."""

from __future__ import annotations

from typing import Iterator, Protocol, runtime_checkable

from ..types import ChatResult, Message


@runtime_checkable
class Provider(Protocol):
    """A chat completion backend.

    Implementations must be usable interchangeably by the high-level ``LLM``
    client. ``system`` is the optional system prompt; ``cache_system`` asks the
    provider to mark it for prompt caching where supported.
    """

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        system: str | None = None,
        thinking: str = "off",
        cache_system: bool = False,
    ) -> ChatResult: ...

    def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        system: str | None = None,
        thinking: str = "off",
        cache_system: bool = False,
    ) -> Iterator[str]: ...
