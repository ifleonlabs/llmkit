"""An offline provider for tests and local development — no API key, no network.

Either script exact replies, supply a callable, or rely on the default echo. It
records every call it receives so tests can assert on what was sent.
"""

from __future__ import annotations

from typing import Callable, Iterator, Optional

from ..types import ChatResult, Message, Usage

Responder = Callable[[list[Message]], str]


class MockProvider:
    def __init__(
        self,
        responses: Optional[list[str]] = None,
        *,
        responder: Optional[Responder] = None,
    ) -> None:
        # A queue of canned replies (consumed in order), or a responder callable.
        self._responses = list(responses) if responses else []
        self._responder = responder
        self.calls: list[dict] = []  # every complete()/stream() call, for assertions

    def _next_text(self, messages: list[Message]) -> str:
        if self._responder is not None:
            return self._responder(messages)
        if self._responses:
            return self._responses.pop(0)
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        return f"[mock] You said: {last_user}"

    def _record(self, kind: str, messages, model, system, thinking, cache_system) -> None:
        self.calls.append({
            "kind": kind,
            "messages": [m.to_dict() for m in messages],
            "model": model,
            "system": system,
            "thinking": thinking,
            "cache_system": cache_system,
        })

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
        self._record("complete", messages, model, system, thinking, cache_system)
        text = self._next_text(messages)
        usage = Usage(
            input_tokens=sum(len(m.content.split()) for m in messages),
            output_tokens=len(text.split()),
        )
        return ChatResult(text=text, model=model, usage=usage, stop_reason="end_turn")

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
        self._record("stream", messages, model, system, thinking, cache_system)
        text = self._next_text(messages)
        for word in text.split(" "):
            yield word + " "
