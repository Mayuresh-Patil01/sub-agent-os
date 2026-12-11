"""OpenAI Chat Completions <-> canonical models.

Used in both directions: the local proxy *parses* OpenAI requests and
*renders* OpenAI responses, while the ``openai_api`` adapter *emits* OpenAI
requests to an upstream (OpenAI, Gemini's OpenAI-compatible endpoint, ...) and
*parses* its responses.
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
    ResponseFormat,
    Role,
    TaskKind,
    TextPart,
    ToolCallPart,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
    Usage,
)
from sub_agent_os.gateway.translate import (
    chunk_text,
    loads_arguments,
    parse_data_url,
    require_dict,
    require_list,
    sse,
)

_FINISH_OUT: dict[FinishReason, str] = {
    FinishReason.STOP: "stop",
    FinishReason.LENGTH: "length",
    FinishReason.TOOL_CALLS: "tool_calls",
    FinishReason.CONTENT_FILTER: "content_filter",
}
_FINISH_IN: dict[str, FinishReason] = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALLS,
    "function_call": FinishReason.TOOL_CALLS,
    "content_filter": FinishReason.CONTENT_FILTER,
}


@dataclass(frozen=True, slots=True)
class ParsedRequest:
    request: ChatRequest
    stream: bool
    include_usage: bool = False


def parse_task_hint(value: Any) -> TaskKind | None:
    if value is None or value == "":
        return None
    try:
        return TaskKind(str(value).strip().lower())
    except ValueError:
        valid = ", ".join(t.value for t in TaskKind)
        raise TranslationError(f"unknown task kind {value!r}; expected one of: {valid}") from None


# --------------------------------------------------------------------------- parse (proxy inbound)


def _image_from_url(url: str) -> ImagePart:
    parsed = parse_data_url(url)
    if parsed is not None:
        media_type, data = parsed
        return ImagePart(media_type=media_type, data=data)
    return ImagePart(url=url)


def _user_parts(content: Any, where: str) -> list[ContentPart]:
    if content is None:
        return []
    if isinstance(content, str):
        return [TextPart(text=content)]
    parts: list[ContentPart] = []
    for index, raw in enumerate(require_list(content, where)):
        at = f"{where}[{index}]"
        item = require_dict(raw, at)
        kind = item.get("type")
        if kind in ("text", "input_text"):
            parts.append(TextPart(text=str(item.get("text", ""))))
        elif kind in ("image_url", "input_image"):
            image = item.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url:
                raise TranslationError(f"{at}.image_url.url is required")
            parts.append(_image_from_url(url))
        elif kind == "file":
            file = require_dict(item.get("file"), f"{at}.file")
            file_data = file.get("file_data")
            if not isinstance(file_data, str):
                raise TranslationError(
                    f"{at}.file.file_data must be a base64 data URL (file_id is not supported)"
                )
            parsed = parse_data_url(file_data)
            if parsed is None:
                raise TranslationError(f"{at}.file.file_data must be a base64 data URL")
            media_type, data = parsed
            filename = file.get("filename")
            parts.append(
                DocumentPart(
                    media_type=media_type,
                    data=data,
                    name=str(filename) if filename is not None else None,
                )
            )
        elif kind == "input_audio":
            audio = require_dict(item.get("input_audio"), f"{at}.input_audio")
            parts.append(
                DocumentPart(
                    media_type=f"audio/{audio.get('format', 'wav')}", data=str(audio.get("data", ""))
                )
            )
        else:
            raise TranslationError(f"unsupported content part type {kind!r} at {at}")
    return parts


def _plain_text(content: Any, where: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    texts: list[str] = []
    for index, raw in enumerate(require_list(content, where)):
        item = require_dict(raw, f"{where}[{index}]")
        if item.get("type") in ("text", "input_text", "output_text"):
            texts.append(str(item.get("text", "")))
        elif item.get("type") == "refusal":
            texts.append(str(item.get("refusal", "")))
        else:
            raise TranslationError(f"{where}[{index}] must be a text part")
    return "\n".join(texts)


def _parse_tool_calls(raw_calls: Any, where: str) -> list[ContentPart]:
    calls: list[ContentPart] = []
    for index, raw in enumerate(require_list(raw_calls, where)):
        call = require_dict(raw, f"{where}[{index}]")
        function = require_dict(call.get("function"), f"{where}[{index}].function")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise TranslationError(f"{where}[{index}].function.name is required")
        calls.append(
            ToolCallPart(
                id=str(call.get("id") or f"call_{index}"),
                name=name,
                arguments=loads_arguments(function.get("arguments")),
            )
        )
    return calls


def _parse_messages(raw_messages: Any) -> tuple[list[Message], str | None]:
    messages: list[Message] = []
    system_chunks: list[str] = []
    entries = require_list(raw_messages, "messages")
    if not entries:
        raise TranslationError("messages must not be empty")
    for index, raw in enumerate(entries):
        where = f"messages[{index}]"
        entry = require_dict(raw, where)
        role = entry.get("role")
        content = entry.get("content")
        if role in ("system", "developer"):
            system_chunks.append(_plain_text(content, f"{where}.content"))
        elif role == "user":
            messages.append(Message(role=Role.USER, content=_user_parts(content, f"{where}.content")))
        elif role == "assistant":
            parts: list[ContentPart] = []
            text = _plain_text(content, f"{where}.content")
            if text:
                parts.append(TextPart(text=text))
            if entry.get("tool_calls"):
                parts.extend(_parse_tool_calls(entry["tool_calls"], f"{where}.tool_calls"))
            legacy = entry.get("function_call")
            if isinstance(legacy, dict) and legacy.get("name"):
                parts.append(
                    ToolCallPart(
                        id=f"call_legacy_{index}",
                        name=str(legacy["name"]),
                        arguments=loads_arguments(legacy.get("arguments")),
                    )
                )
            messages.append(Message(role=Role.ASSISTANT, content=parts))
        elif role in ("tool", "function"):
            call_id = entry.get("tool_call_id") or entry.get("name")
            if not call_id:
                raise TranslationError(f"{where}.tool_call_id is required")
            messages.append(
                Message(
                    role=Role.TOOL,
                    content=[
                        ToolResultPart(
                            tool_call_id=str(call_id),
                            content=_plain_text(content, f"{where}.content"),
                        )
                    ],
                )
            )
        else:
            raise TranslationError(f"{where}.role {role!r} is not supported")
    if not messages:
        raise TranslationError("messages must contain at least one non-system message")
    system = "\n\n".join(chunk for chunk in system_chunks if chunk) or None
    return messages, system


def _parse_tools(body: dict[str, Any]) -> list[ToolSpec]:
    tools: list[ToolSpec] = []
    for index, raw in enumerate(require_list(body.get("tools") or [], "tools")):
        tool = require_dict(raw, f"tools[{index}]")
        if tool.get("type", "function") != "function":
            continue
        function = require_dict(tool.get("function"), f"tools[{index}].function")
        tools.append(
            ToolSpec(
                name=str(function.get("name", "")),
                description=str(function.get("description") or ""),
                parameters=function.get("parameters") or {"type": "object", "properties": {}},
            )
        )
    for index, raw in enumerate(require_list(body.get("functions") or [], "functions")):
        function = require_dict(raw, f"functions[{index}]")
        tools.append(
            ToolSpec(
                name=str(function.get("name", "")),
                description=str(function.get("description") or ""),
                parameters=function.get("parameters") or {"type": "object", "properties": {}},
            )
        )
    return tools


def _parse_tool_choice(raw: Any) -> ToolChoice | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw in ("auto", "none", "required"):
            return ToolChoice(mode=raw)  # type: ignore[arg-type]
        raise TranslationError(f"unsupported tool_choice {raw!r}")
    choice = require_dict(raw, "tool_choice")
    function = choice.get("function")
    name = function.get("name") if isinstance(function, dict) else choice.get("name")
    if not isinstance(name, str) or not name:
        raise TranslationError("tool_choice.function.name is required")
    return ToolChoice(mode="tool", name=name)


def _parse_response_format(raw: Any) -> ResponseFormat | None:
    if raw is None:
        return None
    spec = require_dict(raw, "response_format")
    kind = spec.get("type", "text")
    if kind == "text":
        return None
    if kind == "json_object":
        return ResponseFormat(type="json_object")
    if kind == "json_schema":
        schema = require_dict(spec.get("json_schema"), "response_format.json_schema")
        return ResponseFormat(
            type="json_schema",
            name=str(schema.get("name") or "response"),
            json_schema=schema.get("schema") or {},
            strict=bool(schema.get("strict", False)),
        )
    raise TranslationError(f"unsupported response_format type {kind!r}")


def parse_request(body: Any, *, task_header: str | None = None) -> ParsedRequest:
    payload = require_dict(body, "request body")
    messages, system = _parse_messages(payload.get("messages"))
    max_tokens = payload.get("max_completion_tokens") or payload.get("max_tokens")
    stop = payload.get("stop")
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    assert isinstance(metadata, dict)
    hint = parse_task_hint(task_header or metadata.get("task_kind"))
    tool_choice = _parse_tool_choice(payload.get("tool_choice"))
    legacy_choice = payload.get("function_call")
    if tool_choice is None and legacy_choice is not None and legacy_choice != "auto":
        tool_choice = _parse_tool_choice(legacy_choice)
    stream_options = payload.get("stream_options")
    try:
        request = ChatRequest(
            messages=messages,
            system=system,
            tools=_parse_tools(payload),
            tool_choice=tool_choice,
            response_format=_parse_response_format(payload.get("response_format")),
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            temperature=float(payload["temperature"]) if payload.get("temperature") is not None else None,
            stop=[stop] if isinstance(stop, str) else list(stop or []),
            model=str(payload.get("model") or "auto"),
            task_hint=hint,
            metadata={str(k): v for k, v in metadata.items()},
        )
    except (ValidationError, TypeError, ValueError) as exc:
        raise TranslationError(f"invalid request: {exc}") from exc
    return ParsedRequest(
        request=request,
        stream=bool(payload.get("stream", False)),
        include_usage=bool(isinstance(stream_options, dict) and stream_options.get("include_usage")),
    )


# --------------------------------------------------------------------------- render (proxy outbound)


def _usage(resp: ChatResponse) -> dict[str, int]:
    return {
        "prompt_tokens": resp.usage.input_tokens,
        "completion_tokens": resp.usage.output_tokens,
        "total_tokens": resp.usage.total_tokens,
    }


def route_extension(resp: ChatResponse) -> dict[str, Any] | None:
    if resp.route is None:
        return None
    return resp.route.model_dump(mode="json")


def render_response(resp: ChatResponse) -> dict[str, Any]:
    text = resp.text()
    calls = [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
        }
        for call in resp.tool_calls()
    ]
    message: dict[str, Any] = {
        "role": "assistant",
        "content": text if text or not calls else None,
        "refusal": None,
    }
    if calls:
        message["tool_calls"] = calls
    return {
        "id": f"chatcmpl-{resp.id}",
        "object": "chat.completion",
        "created": int(resp.created),
        "model": resp.model,
        "system_fingerprint": f"sub-agent-os/{resp.provider}",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": _FINISH_OUT[resp.finish_reason],
                "logprobs": None,
            }
        ],
        "usage": _usage(resp),
        "x_subagent": route_extension(resp),
    }


def stream_response(
    resp: ChatResponse, *, include_usage: bool = False, chunk_size: int = 48
) -> Iterator[str]:
    base: dict[str, Any] = {
        "id": f"chatcmpl-{resp.id}",
        "object": "chat.completion.chunk",
        "created": int(resp.created),
        "model": resp.model,
        "system_fingerprint": f"sub-agent-os/{resp.provider}",
    }

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}
        return sse({**base, "choices": [choice]})

    yield chunk({"role": "assistant", "content": ""})
    for piece in chunk_text(resp.text(), chunk_size):
        yield chunk({"content": piece})
    for index, call in enumerate(resp.tool_calls()):
        yield chunk(
            {
                "tool_calls": [
                    {
                        "index": index,
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": ""},
                    }
                ]
            }
        )
        yield chunk(
            {"tool_calls": [{"index": index, "function": {"arguments": json.dumps(call.arguments)}}]}
        )
    yield chunk({}, _FINISH_OUT[resp.finish_reason])
    if include_usage:
        yield sse({**base, "choices": [], "usage": _usage(resp)})
    yield sse("[DONE]")


def error_body(message: str, *, error_type: str = "invalid_request_error", code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type, "param": None, "code": code}}


# --------------------------------------------------------------------------- upstream (adapter)


def _part_to_upstream(part: ContentPart) -> dict[str, Any] | None:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, ImagePart):
        url = part.url or f"data:{part.media_type};base64,{part.data}"
        return {"type": "image_url", "image_url": {"url": url}}
    if isinstance(part, DocumentPart):
        label = part.name or "document"
        if part.text is not None:
            return {"type": "text", "text": f"[{label}]\n{part.text}"}
        if part.data is not None:
            return {
                "type": "file",
                "file": {"filename": label, "file_data": f"data:{part.media_type};base64,{part.data}"},
            }
        return {"type": "text", "text": f"[{label}: {part.url}]"}
    return None


def to_upstream_body(request: ChatRequest, *, model: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    for message in request.messages:
        if message.role is Role.SYSTEM:
            messages.append({"role": "system", "content": message.text()})
            continue
        if message.role is Role.ASSISTANT:
            entry: dict[str, Any] = {"role": "assistant", "content": message.text() or None}
            calls = [p for p in message.content if isinstance(p, ToolCallPart)]
            if calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in calls
                ]
            messages.append(entry)
            continue
        regular: list[dict[str, Any]] = []
        for part in message.content:
            if isinstance(part, ToolResultPart):
                messages.append({"role": "tool", "tool_call_id": part.tool_call_id, "content": part.content})
            else:
                converted = _part_to_upstream(part)
                if converted is not None:
                    regular.append(converted)
        if regular:
            only_text = all(item["type"] == "text" for item in regular)
            content: Any = "\n".join(item["text"] for item in regular) if only_text else regular
            messages.append({"role": "user", "content": content})
    body: dict[str, Any] = {"model": model, "messages": messages}
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
            }
            for t in request.tools
        ]
    if request.tool_choice is not None:
        choice = request.tool_choice
        body["tool_choice"] = (
            {"type": "function", "function": {"name": choice.name}} if choice.mode == "tool" else choice.mode
        )
    if request.response_format is not None and request.response_format.wants_json:
        rf = request.response_format
        if rf.type == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": rf.name or "response", "schema": rf.json_schema or {}, "strict": rf.strict},
            }
        else:
            body["response_format"] = {"type": "json_object"}
    if request.max_tokens is not None:
        body["max_tokens"] = request.max_tokens
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.stop:
        body["stop"] = request.stop
    return body


def from_upstream_body(body: Any, *, provider: str, model: str, latency_ms: float = 0.0) -> ChatResponse:
    if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
        raise ProviderResponseError("upstream response has no choices", provider=provider)
    choice = body["choices"][0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict):
        raise ProviderResponseError("upstream choice has no message", provider=provider)
    content: list[OutputPart] = []
    raw_content = message.get("content")
    if isinstance(raw_content, str) and raw_content:
        content.append(TextPart(text=raw_content))
    elif isinstance(raw_content, list):
        text = "".join(str(p.get("text", "")) for p in raw_content if isinstance(p, dict))
        if text:
            content.append(TextPart(text=text))
    for index, raw_call in enumerate(message.get("tool_calls") or []):
        if not isinstance(raw_call, dict) or not isinstance(raw_call.get("function"), dict):
            continue
        function = raw_call["function"]
        content.append(
            ToolCallPart(
                id=str(raw_call.get("id") or f"call_{index}"),
                name=str(function.get("name", "")),
                arguments=loads_arguments(function.get("arguments")),
            )
        )
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    assert isinstance(usage, dict)
    finish = _FINISH_IN.get(str(choice.get("finish_reason") or "stop"), FinishReason.STOP)
    return ChatResponse(
        provider=provider,
        model=str(body.get("model") or model),
        content=content,
        finish_reason=finish,
        usage=Usage(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        ),
        latency_ms=latency_ms,
    )
