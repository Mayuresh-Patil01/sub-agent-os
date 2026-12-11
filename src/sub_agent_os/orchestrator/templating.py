"""Sandboxed Jinja2 templating for recipes.

Templates see exactly two variables - ``inputs`` and ``steps`` - and run in
Jinja's ``SandboxedEnvironment`` with ``StrictUndefined`` (typos fail loudly).
Static analysis (:meth:`TemplateEngine.references`) lets recipe validation
prove that a step only reads outputs of steps it (transitively) depends on.

Values are never re-rendered: text produced by a model or a web page that
happens to contain ``{{ ... }}`` is inert data, not template code.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from jinja2 import StrictUndefined, TemplateError, meta, nodes
from jinja2.sandbox import SandboxedEnvironment

from sub_agent_os.browser_agent.sanitize import PromptInjectionSanitizer
from sub_agent_os.core.errors import RecipeError

ALLOWED_ROOTS = frozenset({"inputs", "steps"})


def _tojson(value: Any, indent: int | None = None) -> str:
    return json.dumps(value, indent=indent, default=str, ensure_ascii=False)


def _untrusted(value: Any, source: str = "recipe") -> str:
    return PromptInjectionSanitizer.wrap_untrusted(str(value), source=source, kind="content")


def _truncate_chars(value: Any, limit: int = 2000) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class TemplateEngine:
    def __init__(self) -> None:
        self._env = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True)
        self._env.filters.update({"tojson": _tojson, "untrusted": _untrusted, "truncate_chars": _truncate_chars})

    def render(self, template: str, context: Mapping[str, Any]) -> str:
        try:
            return self._env.from_string(template).render(**context)
        except TemplateError as exc:
            raise RecipeError(f"template error in {template[:60]!r}: {exc}") from exc

    def render_value(self, value: Any, context: Mapping[str, Any]) -> Any:
        if isinstance(value, str):
            return self.render(value, context)
        if isinstance(value, list):
            return [self.render_value(v, context) for v in value]
        if isinstance(value, dict):
            return {k: self.render_value(v, context) for k, v in value.items()}
        return value

    def evaluate(self, expression: str, context: Mapping[str, Any]) -> Any:
        try:
            return self._env.compile_expression(expression, undefined_to_none=False)(**context)
        except TemplateError as exc:
            raise RecipeError(f"expression error in {expression!r}: {exc}") from exc

    def _parse(self, template: str) -> nodes.Template:
        try:
            return self._env.parse(template)
        except TemplateError as exc:
            raise RecipeError(f"template syntax error in {template[:60]!r}: {exc}") from exc

    def variables(self, template: str) -> set[str]:
        """Top-level variables a template reads."""
        return set(meta.find_undeclared_variables(self._parse(template)))

    def references(self, template: str) -> set[tuple[str, str]]:
        """``("steps", id)`` / ``("inputs", name)`` pairs a template reads."""
        return self._references(self._parse(template))

    def expression_references(self, expression: str) -> set[tuple[str, str]]:
        return self._references(self._parse("{{ " + expression + " }}"))

    def expression_variables(self, expression: str) -> set[str]:
        return self.variables("{{ " + expression + " }}")

    @staticmethod
    def _references(tree: nodes.Template) -> set[tuple[str, str]]:
        found: set[tuple[str, str]] = set()
        for node in tree.find_all((nodes.Getattr, nodes.Getitem)):
            if isinstance(node, nodes.Getattr):
                target = node.node
                if isinstance(target, nodes.Name) and target.name in ALLOWED_ROOTS:
                    found.add((target.name, node.attr))
            elif isinstance(node, nodes.Getitem):
                target = node.node
                key = node.arg
                if (
                    isinstance(target, nodes.Name)
                    and target.name in ALLOWED_ROOTS
                    and isinstance(key, nodes.Const)
                    and isinstance(key.value, str)
                ):
                    found.add((target.name, key.value))
        return found
