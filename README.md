# llmkit

A small, typed Python toolkit for building on the **Claude API** — a clean client over the official [`anthropic`](https://github.com/anthropics/anthropic-sdk-python) SDK with prompt templating, a client-side response cache, prompt-caching + adaptive-thinking support, and a **mock provider so the whole thing is testable offline with no API key**.

This is **project #8** in a series, and the **foundation of an AI ecosystem** — later projects (a RAG store, an agent loop, an assistant app) build on it.

## Why

Most apps re-implement the same glue around the LLM SDK: model defaults, retries, prompt templating, caching, and a way to test without burning tokens or needing a key in CI. `llmkit` packages that once, behind a provider-agnostic interface.

## Install

```bash
git clone https://github.com/ifleonlabs/llmkit.git
cd llmkit
uv sync
```

## Use it

```python
from llmkit import LLM, PromptTemplate, ResponseCache

# Uses Anthropic if ANTHROPIC_API_KEY is set, otherwise the offline mock.
llm = LLM.from_env(model="opus", system="You are concise.")

print(llm.ask("Capital of France?"))           # -> "Paris."

# Streaming
for chunk in llm.stream("Write a haiku about the sea"):
    print(chunk, end="")

# Prompt templates
summarize = PromptTemplate("Summarize the following in {n} words:\n\n{text}")
print(llm.ask(summarize, n=20, text=long_article))

# Client-side response cache (skip repeat calls)
cached = LLM.from_env(response_cache=ResponseCache(directory="~/.llmkit-cache"))
```

### Explicit providers

```python
from llmkit import LLM

llm = LLM.anthropic(model="sonnet", max_tokens=2000)   # real API (needs a key)
llm = LLM.mock(["canned reply"])                        # offline, deterministic
```

## Features

- **Provider-agnostic** — `LLM` works the same over the real `AnthropicProvider` or the offline `MockProvider`.
- **Current best practices (via the claude-api guidance):** defaults to **`claude-opus-4-8`**, uses the SDK's built-in **retry/backoff** (`max_retries`), streams long outputs, and exposes **adaptive thinking** (`thinking="adaptive"`).
- **Prompt caching** — `cache_system=True` marks the system prompt with `cache_control: ephemeral`; cache hits show up in `result.usage.cache_read_input_tokens`.
- **Response caching** — `ResponseCache` skips the provider entirely on identical requests (in-memory + optional disk).
- **Prompt templates** — `{variable}` placeholders with `.render()`, `.partial()`, and `.required_variables`.
- **Token usage** — every `ChatResult` carries a `Usage` (input/output/cache tokens, `total_tokens`).
- **Testable offline** — the mock provider records every call, so you can assert on what was sent with no key and no network.

## CLI

```bash
llmkit ask "Explain WebSockets in one sentence"      # uses mock if no API key
llmkit ask "Summarize this" --model sonnet --stream
llmkit ask "Reason about X" --thinking adaptive --max-tokens 4000
llmkit models                                        # list opus/sonnet/haiku IDs
```

Set `ANTHROPIC_API_KEY` to talk to the real API; otherwise the CLI transparently uses the mock provider and says so.

## Development

```bash
uv sync
uv run pytest        # 13 tests, fully offline (no API key needed)
```

The Anthropic provider is even tested offline — by injecting a fake client that records the request kwargs, the suite verifies model selection, system prompt-caching blocks, thinking config, and usage mapping without any network call.

## Project layout

```
llmkit/
├── pyproject.toml
├── main.py
├── src/llmkit/
│   ├── models.py            # model IDs + alias resolution
│   ├── types.py             # Message / Usage / ChatResult
│   ├── prompts.py           # PromptTemplate
│   ├── cache.py             # ResponseCache
│   ├── client.py            # the high-level LLM client
│   ├── cli.py               # Typer CLI
│   └── providers/
│       ├── base.py          # Provider protocol
│       ├── mock.py          # offline MockProvider
│       └── anthropic_provider.py  # real SDK-backed provider
└── tests/
```

## License

MIT
