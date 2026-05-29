"""LLM providers: a common interface plus a real Anthropic and an offline Mock."""

from .base import Provider
from .mock import MockProvider

__all__ = ["Provider", "MockProvider", "AnthropicProvider"]


def __getattr__(name: str):
    # Lazily expose AnthropicProvider so importing the package doesn't require
    # the `anthropic` SDK to be importable until you actually use it.
    if name == "AnthropicProvider":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider
    raise AttributeError(name)
