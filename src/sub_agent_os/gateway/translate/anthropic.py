"""Anthropic Messages API <-> canonical models.

The proxy speaks enough of the Messages API (including SSE streaming and
``count_tokens``) for Anthropic SDKs and Claude Code to use it as
``ANTHROPIC_BASE_URL``; the ``anthropic_api`` adapter uses the same functions
to call the real API.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from sub_agent_os.core.errors import ProviderResponseError, TranslationError
from sub_agent_os.core.models import (
    ChatRequest,
    ChatResponse,
    ContentPart,
    DocumentPart,
    FinishReason,
    ImagePart,
    Message,
    OutputPart,
    Role,
    TextPart,
    ToolCallPart,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
    Usage,
)
from sub_agent_os.gateway.translate import chunk_text, loads_arguments, require_dict, require_list, sse
from sub_agent_os.gateway.translate.openai import parse_task_hint

_STOP_OUT: dict[FinishReason, str] = {
    FinishReason.STOP: "end_turn",
    FinishReason.LENGTH: "max_tokens",
    FinishReason.TOOL_CALLS: "tool_use",
    FinishReason.CONTENT_FILTER: "refusal",
}
_STOP_IN: dict[str, FinishReason] = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "pause_turn": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "tool_use": FinishReason.TOOL_CALLS,
    "refusal": FinishReason.CONTENT_FILTER,
}
_SKIPPED_BLOCKS = frozenset(
    {"thinking", "redacted_thinking", "server_tool_use", "web_search_tool_result", "search_result"}
)


@dataclass(frozen=True, slots=True)
class ParsedRequest:
    request: ChatRequest
    stream: bool


# --------------------------------------------------------------------------- parse (proxy inbound)


def _system_text(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw or None
    texts = []
    for index, block in enumerate(require_list(raw, "system")):
        item = require_dict(block, f"system[{index}]")
        if item.get("type") != "text":
            raise TranslationError(f"system[{index}] must be a text block")
        texts.append(str(item.get("text", "")))
    return "\n\n".join(t for t in texts if t) or None


def _media_source(source: dict[str, Any], where: str) -> tuple[str | None, str | None, str | None, str]:
    """Return (data, url, text, media_type) for an image/document source."""
    kind = source.get("type")
    media_type = str(source.get("media_type") or "application/octet-stream")
    if kind == "base64":
        return str(source.get("data", "")), None, None, media_type
    if kind == "url":
        return None, str(source.get("url", "")), None, media_type
    if kind == "text":
        return None, None, str(source.get("data", "")), str(source.get("media_type") or "text/plain")
    raise TranslationError(f"{where}.source.type {kind!r} is not supported")


def _tool_result_text(raw: Any, where: str) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    texts = []
    for index, block in enumerate(require_list(raw, where)):
        item = require_dict(block, f"{where}[{index}]")
        if item.get("type") == "text":
            texts.append(str(item.get("text", "")))
        elif item.get("type") == "image":
            texts.append("[image omitted]")
    return "\n".join(texts)


def _parse_blocks(raw: Any, role: Role, where: str) -> list[ContentPart]:
    if isinstance(raw, str):
        return [TextPart(text=raw)]
    parts: list[ContentPart] = []
    for index, block in enumerate(require_list(raw, where)):
        at = f"{where}[{index}]"
        item = require_dict(block, at)
        kind = item.get("type")
        if kind == "text":
            parts.append(TextPart(text=str(item.get("text", ""))))
        elif kind == "image":
            data, url, _, media_type = _media_source(require_dict(item.get("source"), f"{at}.source"), at)
            parts.append(ImagePart(media_type=media_type if data else "image/png", data=data, url=url))
        elif kind == "document":
            data, url, text, media_type = _media_source(
                require_dict(item.get("source"), f"{at}.source"), at
            )
            title = item.get("title")
            parts.append(
                DocumentPart(
                    media_type=media_type,
                    data=data,
                    url=url,
                    text=text,
                    name=str(title) if title else None,
                )
            )
        elif kind == "tool_use":
            if role is not Role.ASSISTANT:
                raise TranslationError(f"{at}: tool_use blocks are only valid in assistant turns")
            parts.append(
                ToolCallPart(
                    id=str(item.get("id", f"toolu_{index}")),
                    name=str(item.get("name", "")),
                    arguments=loads_arguments(item.get("input")),
                )
            )
        elif kind == "tool_result":
            parts.append(
                ToolResultPart(
                    tool_call_id=str(item.get("tool_use_id", "")),
                    content=_tool_result_text(item.get("content"), f"{at}.content"),
                    is_error=bool(item.get("is_error", False)),
                )
            )
        elif kind in _SKIPPED_BLOCKS:
            continue
        else:
            raise TranslationError(f"unsupported content block type {kind!r} at {at}")
    return parts


def _parse_tool_choice(raw: Any) -> ToolChoice | None:
    if raw is None:
        return None
    choice = require_dict(raw, "tool_choice")
    kind = choice.get("type")
    if kind == "auto":
        return ToolChoice(mode="auto")
    if kind == "any":
        return ToolChoice(mode="required")
    if kind == "none":
        return ToolChoice(mode="none")
    if kind == "tool":
        return ToolChoice(mode="tool", name=str(choice.get("name", "")))
    raise TranslationError(f"unsupported tool_choice type {kind!r}")


def parse_request(body: Any, *, task_header: str | None = None) -> ParsedRequest:
    payload = require_dict(body, "request body")
    raw_messages = require_list(payload.get("messages"), "messages")
    if not raw_messages:
        raise TranslationError("messages must not be empty")
    messages: list[Message] = []
    for index, raw in enumerate(raw_messages):
        entry = require_dict(raw, f"messages[{index}]")
        role_name = entry.get("role")
        if role_name not in ("user", "assistant"):
            raise TranslationError(f"messages[{index}].role must be 'user' or 'assistant'")
        role = Role(role_name)
        messages.append(
            Message(role=role, content=_parse_blocks(entry.get("content"), role, f"messages[{index}].content"))
        )
    tools: list[ToolSpec] = []
    for index, raw in enumerate(require_list(payload.get("tools") or [], "tools")):
        tool = require_dict(raw, f"tools[{index}]")
        if "input_schema" not in tool:  # server tools (web search, code execution...) run upstream only
            continue
        tools.append(
            ToolSpec(
                name=str(tool.get("name", "")),
                description=str(tool.get("description") or ""),
                parameters=require_dict(tool["input_schema"], f"tools[{index}].input_schema"),
            )
        )
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    assert isinstance(metadata, dict)
    try:
        request = ChatRequest(
            messages=messages,
            system=_system_text(payload.get("system")),
            tools=tools,
            tool_choice=_parse_tool_choice(payload.get("tool_choice")),
            max_tokens=int(payload["max_tokens"]) if payload.get("max_tokens") is not None else None,
            temperature=float(payload["temperature"]) if payload.get("temperature") is not None else None,
            stop=[str(s) for s in require_list(payload.get("stop_sequences") or [], "stop_sequences")],
            model=str(payload.get("model") or "auto"),
            task_hint=parse_task_hint(task_header or metadata.get("task_kind")),
            metadata={str(k): v for k, v in metadata.items()},
        )
    except (ValidationError, TypeError, ValueError) as exc:
        raise TranslationError(f"invalid request: {exc}") from exc
    return ParsedRequest(request=request, stream=bool(payload.get("stream", False)))


# --------------------------------------------------------------------------- render (proxy outbound)


def _message_id(resp: ChatResponse) -> str:
    return resp.id if resp.id.startswith("msg_") else f"msg_{resp.id}"


def _blocks(resp: ChatResponse) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for part in resp.content:
        if isinstance(part, TextPart):
            if part.text:
                blocks.append({"type": "text", "text": part.text})
        else:
            blocks.append({"type": "tool_use", "id": part.id, "name": part.name, "input": part.arguments})
    return blocks


def render_response(resp: ChatResponse) -> dict[str, Any]:
    return {
        "id": _message_id(resp),
        "type": "message",
        "role": "assistant",
        "model": resp.model,
        "content": _blocks(resp),
        "stop_reason": _STOP_OUT[resp.finish_reason],
        "stop_sequence": None,
        "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
        "x_subagent": resp.route.model_dump(mode="json") if resp.route else None,
    }


def stream_response(resp: ChatResponse, *, chunk_size: int = 48) -> Iterator[str]:
    start = {
        "type": "message_start",
        "message": {
            "id": _message_id(resp),
            "type": "message",
            "role": "assistant",
            "model": resp.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": 0},
        },
    }
    yield sse(start, event="message_start")
    yield sse({"type": "ping"}, event="ping")
    for index, block in enumerate(_blocks(resp)):
        if block["type"] == "text":
            yield sse(
                {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                event="content_block_start",
            )
            for piece in chunk_text(block["text"], chunk_size):
                yield sse(
                    {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": piece}},
                    event="content_block_delta",
                )
        else:
            yield sse(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}},
                },
                event="content_block_start",
            )
            yield sse(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])},
                },
                event="content_block_delta",
            )
        yield sse({"type": "content_block_stop", "index": index}, event="content_block_stop")
    yield sse(
        {
            "type": "message_delta",
            "delta": {"stop_reason": _STOP_OUT[resp.finish_reason], "stop_sequence": None},
            "usage": {"output_tokens": resp.usage.output_tokens},
        },
        event="message_delta",
    )
    yield sse({"type": "message_stop"}, event="message_stop")


def error_body(message: str, *, error_type: str = "invalid_request_error") -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}}


# --------------------------------------------------------------------------- upstream (adapter)


def _part_to_block(part: ContentPart) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, ImagePart):
        if part.data is not None:
            return {"type": "image", "source": {"type": "base64", "media_type": part.media_type, "data": part.data}}
        return {"type": "image", "source": {"type": "url", "url": part.url}}
    if isinstance(part, DocumentPart):
        if part.text is not None:
            source: dict[str, Any] = {"type": "text", "media_type": "text/plain", "data": part.text}
        elif part.data is not None:
            source = {"type": "base64", "media_type": part.media_type, "data": part.data}
        else:
            source = {"type": "url", "url": part.url}
        block: dict[str, Any] = {"type": "document", "source": source}
        if part.name:
            block["title"] = part.name
        return block
    if isinstance(part, ToolCallPart):
        return {"type": "tool_use", "id": part.id, "name": part.name, "input": part.arguments}
    return {
        "type": "tool_result",
        "tool_use_id": part.tool_call_id,
        "content": part.content,
        "is_error": part.is_error,
    }


def to_upstream_body(request: ChatRequest, *, model: str, default_max_tokens: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    system_chunks = [request.system] if request.system else []
    for message in request.messages:
        if message.role is Role.SYSTEM:
            system_chunks.append(message.text())
            continue
        role = "assistant" if message.role is Role.ASSISTANT else "user"
        blocks = [_part_to_block(part) for part in message.content]
        if messages and messages[-1]["role"] == role:  # Anthropic requires alternating roles
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": request.max_tokens or default_max_tokens,
        "messages": messages,
    }
    if system_chunks:
        body["system"] = "\n\n".join(system_chunks)
    if request.tools:
        body["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in request.tools
        ]
    if request.tool_choice is not None:
        mode = request.tool_choice.mode
        body["tool_choice"] = (
            {"type": "tool", "name": request.tool_choice.name}
            if mode == "tool"
            else {"type": {"auto": "auto", "none": "none", "required": "any"}[mode]}
        )
    if request.temperature is not None:
        body["temperature"] = min(1.0, request.temperature)
    if request.stop:
        body["stop_sequences"] = request.stop
    rf = request.response_format
    if rf is not None and rf.wants_json:
        schema_hint = json.dumps(rf.json_schema) if rf.json_schema else "a single JSON object"
        instruction = f"Respond with JSON only, matching: {schema_hint}"
        body["system"] = f"{body['system']}\n\n{instruction}" if "system" in body else instruction
    return body


def from_upstream_body(body: Any, *, provider: str, model: str, latency_ms: float = 0.0) -> ChatResponse:
    if not isinstance(body, dict) or not isinstance(body.get("content"), list):
        raise ProviderResponseError("upstream message has no content array", provider=provider)
    content: list[OutputPart] = []
    for block in body["content"]:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and block.get("text"):
            content.append(TextPart(text=str(block["text"])))
        elif block.get("type") == "tool_use":
            content.append(
                ToolCallPart(
                    id=str(block.get("id", "")),
                    name=str(block.get("name", "")),
                    arguments=loads_arguments(block.get("input")),
                )
            )
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    assert isinstance(usage, dict)
    return ChatResponse(
        provider=provider,
        model=str(body.get("model") or model),
        content=content,
        finish_reason=_STOP_IN.get(str(body.get("stop_reason") or "end_turn"), FinishReason.STOP),
        usage=Usage(
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
        ),
        latency_ms=latency_ms,
    )
