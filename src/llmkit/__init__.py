"""llmkit — a small, typed toolkit for building on the Claude API.

Quick start::

    from llmkit import LLM
    llm = LLM.from_env()          # Anthropic if ANTHROPIC_API_KEY is set, else mock
    print(llm.ask("Say hi in one word."))
"""

from .cache import ResponseCache
from .client import LLM
from .models import DEFAULT_MODEL, HAIKU, OPUS, SONNET
from .prompts import PromptTemplate
from .providers import MockProvider, Provider
from .types import ChatResult, Message, Usage, assistant, user

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "Provider",
    "MockProvider",
    "PromptTemplate",
    "ResponseCache",
    "Message",
    "Usage",
    "ChatResult",
    "user",
    "assistant",
    "OPUS",
    "SONNET",
    "HAIKU",
    "DEFAULT_MODEL",
    "__version__",
]
