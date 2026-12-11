"""``{{name}}`` placeholders shared by recipes, recorded workflows and secret filling."""

from __future__ import annotations

import re
from collections.abc import Mapping

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def fill_placeholders(template: str, values: Mapping[str, str]) -> str:
    """Replace ``{{name}}`` for known names only; unknown placeholders stay literal."""
    return PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def placeholders(template: str) -> set[str]:
    return set(PLACEHOLDER.findall(template))
