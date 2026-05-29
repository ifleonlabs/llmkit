"""Known Claude model IDs (use the exact strings — no date suffixes)."""

from __future__ import annotations

OPUS = "claude-opus-4-8"
SONNET = "claude-sonnet-4-6"
HAIKU = "claude-haiku-4-5"

# Default to the most capable model unless the caller overrides it.
DEFAULT_MODEL = OPUS

KNOWN_MODELS = {
    "opus": OPUS,
    "sonnet": SONNET,
    "haiku": HAIKU,
}


def resolve_model(name: str) -> str:
    """Resolve a friendly alias (opus/sonnet/haiku) or pass through a full ID."""
    return KNOWN_MODELS.get(name.lower(), name)
