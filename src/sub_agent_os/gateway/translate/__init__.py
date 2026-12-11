"""Wire-format translators between OpenAI / Anthropic payloads and canonical models."""

from __future__ import annotations

import base64
import binascii
import json
import re
from typing import Any

from sub_agent_os.core.errors import TranslationError

_DATA_URL = re.compile(r"^data:(?P<media>[\w.+-]+/[\w.+-]+)?(?:;[\w-]+=[\w.-]+)*;base64,(?P<data>.*)$", re.S)


def parse_data_url(url: str) -> tuple[str, str] | None:
    """Split ``data:<media>;base64,<payload>`` into (media_type, base64). ``None`` if not a data URL."""
    match = _DATA_URL.match(url)
    if match is None:
        return None
    data = match.group("data")
    try:
        base64.b64decode(data[:4096] + "=" * (-len(data[:4096]) % 4), validate=False)
    except (binascii.Error, ValueError) as exc:
        raise TranslationError("invalid base64 payload in data URL") from exc
    return match.group("media") or "application/octet-stream", data


def chunk_text(text: str, size: int = 48) -> list[str]:
    """Split text into stream-sized pieces (never empty unless the text is)."""
    if not text:
        return []
    return [text[i : i + size] for i in range(0, len(text), size)]


def sse(data: Any, *, event: str | None = None) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {payload}\n\n"


def require_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise TranslationError(f"{where} must be an array")
    return value


def require_dict(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TranslationError(f"{where} must be an object")
    return value


def loads_arguments(raw: Any) -> dict[str, Any]:
    """Tool-call arguments arrive as JSON strings (OpenAI) or objects (Anthropic)."""
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    raise TranslationError("tool call arguments must be a JSON object or string")
