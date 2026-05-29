"""A small client-side response cache.

This caches *whole responses* keyed by the request, so repeated identical calls
skip the provider entirely. (Distinct from Anthropic's server-side *prompt*
caching, which discounts repeated input tokens — both can be used together.)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional


def make_key(payload: dict) -> str:
    """A stable hash of a request payload (order-insensitive)."""
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """In-memory cache, optionally persisted to a directory as JSON files."""

    def __init__(self, directory: Optional[str | Path] = None) -> None:
        self._mem: dict[str, str] = {}
        self.directory = Path(directory) if directory else None

    def _path(self, key: str) -> Optional[Path]:
        return self.directory / f"{key}.json" if self.directory else None

    def get(self, key: str) -> Optional[str]:
        if key in self._mem:
            return self._mem[key]
        path = self._path(key)
        if path and path.exists():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))["text"]
            except (json.JSONDecodeError, OSError, KeyError):
                return None
            self._mem[key] = value
            return value
        return None

    def set(self, key: str, value: str) -> None:
        self._mem[key] = value
        path = self._path(key)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": value}), encoding="utf-8")

    def clear(self) -> None:
        self._mem.clear()
