"""Helpers for text-only transports (CLIs, chat web UIs).

Those transports accept a single prompt string and return plain text, so tool
calling and structured output are *emulated*: the transcript carries a strict
reply protocol, and the reply is parsed back into tool calls / JSON.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sub_agent_os.core.models import (
    ChatRequest,
    DocumentPart,
    FinishReason,
    ImagePart,
    OutputPart,
    Role,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    new_id,
)

_FENCE = re.compile(r"^```(?:json|JSON)?\s*\n(?P<body>.*?)\n?```\s*$", re.S)

TOOL_PROTOCOL = (
    "You can call tools. To call one, reply with ONLY this JSON object and nothing else:\n"
    '{"tool_call": {"name": "<tool name>", "arguments": {...}}}\n'
    "If no tool is needed, answer normally.\nAvailable tools:"
)


def tools_wanted(request: ChatRequest) -> bool:
    return bool(request.tools) and (request.tool_choice is None or request.tool_choice.mode != "none")


def render_transcript(request: ChatRequest) -> str:
    """Flatten a chat request into one prompt string."""
    sections: list[str] = []
    if request.system:
        sections.append(f"[System]\n{request.system}")
    if tools_wanted(request):
        lines = [TOOL_PROTOCOL]
        for tool in request.tools:
            lines.append(f"- {tool.name}: {tool.description}\n  parameters: {json.dumps(tool.parameters)}")
        if request.tool_choice is not None and request.tool_choice.mode == "tool":
            lines.append(f"You MUST call the tool {request.tool_choice.name!r}.")
        elif request.tool_choice is not None and request.tool_choice.mode == "required":
            lines.append("You MUST call one of the tools.")
        sections.append("[Tools]\n" + "\n".join(lines))
    rf = request.response_format
    if rf is not None and rf.wants_json:
        schema = f" matching this JSON schema:\n{json.dumps(rf.json_schema)}" if rf.json_schema else ""
        sections.append(f"[Output format]\nRespond with a single JSON value only, no prose{schema}")

    simple = (
        not sections
        and len(request.messages) == 1
        and request.messages[0].role is Role.USER
        and all(isinstance(p, TextPart) for p in request.messages[0].content)
    )
    if simple:
        return request.messages[0].text()

    labels = {Role.USER: "User", Role.ASSISTANT: "Assistant", Role.TOOL: "Tool", Role.SYSTEM: "System"}
    for message in request.messages:
        chunks: list[str] = []
        for part in message.content:
            if isinstance(part, TextPart):
                chunks.append(part.text)
            elif isinstance(part, ImagePart):
                chunks.append(f"[image attached: {part.url or part.media_type}]")
            elif isinstance(part, DocumentPart):
                label = part.name or part.media_type
                chunks.append(f"[document {label}]\n{part.text}" if part.text else f"[document attached: {label}]")
            elif isinstance(part, ToolCallPart):
                chunks.append(f"[called tool {part.name} with {json.dumps(part.arguments)}]")
            elif isinstance(part, ToolResultPart):
                status = "error" if part.is_error else "result"
                chunks.append(f"[tool {status} for {part.tool_call_id}]\n{part.content}")
        sections.append(f"[{labels[message.role]}]\n" + "\n".join(chunks))
    sections.append("[Assistant]")
    return "\n\n".join(sections)


def strip_code_fence(text: str) -> str:
    match = _FENCE.match(text.strip())
    return match.group("body") if match else text.strip()


def extract_json(text: str) -> Any | None:
    """Return the first JSON value found in ``text`` (fenced or embedded), else ``None``."""
    candidate = strip_code_fence(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", candidate):
        try:
            value, _ = decoder.raw_decode(candidate[match.start() :])
        except json.JSONDecodeError:
            continue
        return value
    return None


def parse_emulated_output(text: str, request: ChatRequest) -> tuple[list[OutputPart], FinishReason]:
    """Turn a text reply into tool calls / normalised JSON when the request asked for them."""
    if tools_wanted(request):
        value = extract_json(text)
        if isinstance(value, dict) and isinstance(value.get("tool_call"), dict):
            call = value["tool_call"]
            names = {tool.name for tool in request.tools}
            arguments = call.get("arguments")
            if call.get("name") in names:
                return (
                    [
                        ToolCallPart(
                            id=new_id("call"),
                            name=str(call["name"]),
                            arguments=arguments if isinstance(arguments, dict) else {},
                        )
                    ],
                    FinishReason.TOOL_CALLS,
                )
    rf = request.response_format
    if rf is not None and rf.wants_json:
        value = extract_json(text)
        if value is not None:
            return [TextPart(text=json.dumps(value))], FinishReason.STOP
    return [TextPart(text=text.strip())], FinishReason.STOP
