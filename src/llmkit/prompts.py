"""Lightweight prompt templating with ``{variable}`` placeholders."""

from __future__ import annotations

import re
import string

_FIELD_RE = re.compile(r"{([a-zA-Z_][a-zA-Z0-9_]*)}")


class MissingVariableError(KeyError):
    """Raised when rendering a template without all required variables."""


class PromptTemplate:
    """A reusable prompt with named placeholders.

    >>> t = PromptTemplate("Summarize {text} in {n} words.")
    >>> t.required_variables
    ['n', 'text']
    >>> t.render(text="...", n=20)
    'Summarize ... in 20 words.'
    """

    def __init__(self, template: str) -> None:
        self.template = template

    @property
    def required_variables(self) -> list[str]:
        return sorted(set(_FIELD_RE.findall(self.template)))

    def partial(self, **values: object) -> "PromptTemplate":
        """Fill some variables now, returning a new template with the rest."""
        # Use a formatter that leaves unknown fields untouched.
        filled = _SafeFormatter().vformat(self.template, (), _Defaulting(values))
        return PromptTemplate(filled)

    def render(self, **values: object) -> str:
        """Fill every variable. Raises MissingVariableError if any are absent."""
        missing = [v for v in self.required_variables if v not in values]
        if missing:
            raise MissingVariableError(", ".join(missing))
        return self.template.format(**values)


class _Defaulting(dict):
    """dict that returns ``{key}`` for missing keys (keeps placeholders)."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class _SafeFormatter(string.Formatter):
    def get_value(self, key, args, kwargs):  # type: ignore[override]
        if isinstance(key, str):
            return kwargs[key]
        return super().get_value(key, args, kwargs)
