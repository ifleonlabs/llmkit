"""Command-line interface for llmkit."""

from __future__ import annotations

import os
import sys
from typing import Optional

import typer
from rich.console import Console

from .client import LLM
from .models import KNOWN_MODELS, resolve_model

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

app = typer.Typer(
    help="A small toolkit for the Claude API. Uses a mock provider when no API key is set.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command()
def ask(
    prompt: str = typer.Argument(..., help="Your prompt."),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt."),
    model: str = typer.Option("opus", "--model", "-m", help="opus, sonnet, haiku, or a full model ID."),
    max_tokens: int = typer.Option(1024, "--max-tokens", help="Max output tokens."),
    thinking: str = typer.Option("off", "--thinking", help="off or adaptive."),
    stream: bool = typer.Option(False, "--stream", help="Stream the response."),
    mock: bool = typer.Option(False, "--mock", help="Force the offline mock provider."),
) -> None:
    """Ask Claude a question."""
    have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    use_mock = mock or not have_key
    if use_mock and not mock:
        console.print("[yellow]No ANTHROPIC_API_KEY set — using the offline mock provider.[/yellow]")

    llm = (LLM.mock if use_mock else LLM.anthropic)(
        model=model, system=system, max_tokens=max_tokens, thinking=thinking,
    )

    if stream:
        for chunk in llm.stream(prompt):
            console.print(chunk, end="")
        console.print()
    else:
        console.print(llm.ask(prompt, system=system))


@app.command()
def models() -> None:
    """List the known model aliases and their IDs."""
    for alias, mid in KNOWN_MODELS.items():
        console.print(f"[cyan]{alias}[/cyan] → {mid}")


@app.command()
def model(name: str = typer.Argument(..., help="Alias or ID to resolve.")) -> None:
    """Resolve a model alias to its full ID."""
    console.print(resolve_model(name))


if __name__ == "__main__":
    app()
