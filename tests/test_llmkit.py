"""Offline tests for llmkit — no API key, no network.

The Anthropic provider is exercised with an injected fake client that records
the kwargs it receives, so we verify request construction (model, system,
prompt caching, thinking) without ever hitting the network.
"""

from __future__ import annotations

import pytest

from llmkit import (
    LLM,
    OPUS,
    MockProvider,
    PromptTemplate,
    ResponseCache,
    user,
)
from llmkit.models import resolve_model
from llmkit.prompts import MissingVariableError
from llmkit.providers.anthropic_provider import AnthropicProvider


# --- models ----------------------------------------------------------------
def test_resolve_model_aliases_and_passthrough():
    assert resolve_model("opus") == "claude-opus-4-8"
    assert resolve_model("sonnet") == "claude-sonnet-4-6"
    assert resolve_model("claude-haiku-4-5") == "claude-haiku-4-5"


# --- prompts ----------------------------------------------------------------
def test_prompt_template_render_and_required():
    t = PromptTemplate("Summarize {text} in {n} words.")
    assert t.required_variables == ["n", "text"]
    assert t.render(text="X", n=5) == "Summarize X in 5 words."


def test_prompt_template_missing_variable():
    with pytest.raises(MissingVariableError):
        PromptTemplate("Hello {name}").render()


def test_prompt_template_partial():
    t = PromptTemplate("{greeting}, {name}!").partial(greeting="Hi")
    assert t.required_variables == ["name"]
    assert t.render(name="Sam") == "Hi, Sam!"


# --- response cache ---------------------------------------------------------
def test_response_cache_memory_and_disk(tmp_path):
    c = ResponseCache(directory=tmp_path)
    assert c.get("k") is None
    c.set("k", "value")
    assert c.get("k") == "value"
    # A fresh cache reads it back from disk.
    assert ResponseCache(directory=tmp_path).get("k") == "value"


# --- mock provider ----------------------------------------------------------
def test_mock_default_echo_and_records_calls():
    llm = LLM.mock()
    out = llm.ask("hello there")
    assert "hello there" in out
    assert llm.provider.calls[-1]["kind"] == "complete"


def test_mock_scripted_responses():
    llm = LLM.mock(["first", "second"])
    assert llm.ask("a") == "first"
    assert llm.ask("b") == "second"


def test_mock_stream_yields_chunks():
    llm = LLM.mock(["one two three"])
    chunks = list(llm.stream("go"))
    assert "".join(chunks).strip() == "one two three"


def test_chat_returns_usage():
    result = LLM.mock(["hi"]).chat([user("count my words please")])
    assert result.model == OPUS
    assert result.usage.input_tokens == 4
    assert result.usage.output_tokens == 1


def test_template_passed_to_ask():
    llm = LLM.mock(responder=lambda msgs: msgs[-1].content)
    t = PromptTemplate("Translate {word}")
    assert llm.ask(t, word="cat") == "Translate cat"


# --- response caching at the client level -----------------------------------
def test_llm_response_cache_avoids_second_call():
    calls = {"n": 0}

    class Counting(MockProvider):
        def complete(self, *a, **k):
            calls["n"] += 1
            return super().complete(*a, **k)

    llm = LLM(Counting(["cached answer"]), response_cache=ResponseCache())
    assert llm.ask("same question") == "cached answer"
    second = llm.ask("same question")
    assert second == "cached answer"
    assert calls["n"] == 1  # provider hit once; second served from cache


# --- anthropic provider (fake client, no network) ---------------------------
class _FakeUsage:
    input_tokens = 11
    output_tokens = 7
    cache_read_input_tokens = 5
    cache_creation_input_tokens = 0


class _FakeBlock:
    type = "text"
    text = "hi from claude"


class _FakeResponse:
    content = [_FakeBlock()]
    usage = _FakeUsage()
    model = "claude-opus-4-8"
    stop_reason = "end_turn"


class _FakeMessages:
    def __init__(self):
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return _FakeResponse()


class _FakeClient:
    def __init__(self):
        self.messages = _FakeMessages()


def test_anthropic_provider_builds_request_and_maps_usage():
    fake = _FakeClient()
    provider = AnthropicProvider(client=fake)
    llm = LLM(provider, system="be terse", cache_system=True, thinking="adaptive")

    result = llm.chat([user("hello")])

    kw = fake.messages.last_kwargs
    assert kw["model"] == "claude-opus-4-8"
    assert kw["messages"] == [{"role": "user", "content": "hello"}]
    # cache_system=True -> system becomes a cached text block
    assert kw["system"] == [{"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral"}}]
    assert kw["thinking"] == {"type": "adaptive"}

    assert result.text == "hi from claude"
    assert result.usage.cache_read_input_tokens == 5
    assert result.usage.total_tokens == 23


def test_anthropic_provider_plain_system_without_caching():
    fake = _FakeClient()
    LLM(AnthropicProvider(client=fake), system="plain").ask("q")
    assert fake.messages.last_kwargs["system"] == "plain"
    assert "thinking" not in fake.messages.last_kwargs
