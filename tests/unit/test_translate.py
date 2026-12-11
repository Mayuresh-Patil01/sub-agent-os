from __future__ import annotations

import json
from typing import Any

import pytest

from sub_agent_os.core.errors import ProviderResponseError, TranslationError
from sub_agent_os.core.models import (
    ChatResponse,
    DocumentPart,
    FinishReason,
    ImagePart,
    Role,
    TaskKind,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    Usage,
)
from sub_agent_os.gateway.translate import anthropic, openai, parse_data_url


def sse_payloads(chunks: list[str]) -> list[Any]:
    payloads = []
    for chunk in chunks:
        data = next(line[6:] for line in chunk.splitlines() if line.startswith("data: "))
        payloads.append(data if data == "[DONE]" else json.loads(data))
    return payloads


RESPONSE = ChatResponse(
    id="abc",
    provider="claude_pro",
    model="claude-pro",
    content=[
        TextPart(text="Hello there, this is a fairly long streamed answer!"),
        ToolCallPart(id="call_1", name="lookup", arguments={"q": "x"}),
    ],
    finish_reason=FinishReason.TOOL_CALLS,
    usage=Usage(input_tokens=12, output_tokens=8),
)


def test_openai_request_parsing_covers_roles_media_tools_and_formats() -> None:
    body = {
        "model": "auto:research",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "developer", "content": [{"type": "text", "text": "Cite sources."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {
                        "type": "file",
                        "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBERi0="},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_9", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_9", "content": "result text"},
        ],
        "tools": [
            {"type": "function", "function": {"name": "lookup", "description": "d", "parameters": {"type": "object"}}}
        ],
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": {"type": "object"}, "strict": True},
        },
        "max_completion_tokens": 300,
        "temperature": 0.2,
        "stop": "END",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    parsed = openai.parse_request(body, task_header="coding")
    request = parsed.request
    assert parsed.stream
    assert parsed.include_usage
    assert request.system == "Be terse.\n\nCite sources."
    assert request.task_hint is TaskKind.CODING  # header wins
    user = request.messages[0].content
    assert isinstance(user[1], ImagePart)
    assert user[1].media_type == "image/png"
    assert user[1].data
    assert isinstance(user[2], ImagePart)
    assert user[2].url == "https://example.com/a.png"
    assert isinstance(user[3], DocumentPart)
    assert user[3].name == "a.pdf"
    call = request.messages[1].content[0]
    assert isinstance(call, ToolCallPart)
    assert call.arguments == {"q": "x"}
    result = request.messages[2].content[0]
    assert request.messages[2].role is Role.TOOL
    assert isinstance(result, ToolResultPart)
    assert request.tool_choice is not None
    assert request.tool_choice.name == "lookup"
    assert request.response_format is not None
    assert request.response_format.strict
    assert request.max_tokens == 300
    assert request.stop == ["END"]


@pytest.mark.parametrize(
    "body",
    [
        {"messages": []},
        {"messages": "hi"},
        {"messages": [{"role": "wizard", "content": "x"}]},
        {"messages": [{"role": "user", "content": [{"type": "hologram"}]}]},
        {"messages": [{"role": "user", "content": "x"}], "tool_choice": "sometimes"},
        {"messages": [{"role": "system", "content": "only system"}]},
        {"messages": [{"role": "user", "content": "x"}], "temperature": 9},
    ],
)
def test_openai_request_errors(body: dict[str, Any]) -> None:
    with pytest.raises(TranslationError):
        openai.parse_request(body)


def test_openai_legacy_functions_and_metadata_task_hint() -> None:
    parsed = openai.parse_request(
        {
            "messages": [{"role": "user", "content": "x"}],
            "functions": [{"name": "f", "parameters": {"type": "object"}}],
            "function_call": {"name": "f"},
            "metadata": {"task_kind": "brainstorm"},
        }
    )
    assert parsed.request.tools[0].name == "f"
    assert parsed.request.tool_choice is not None
    assert parsed.request.tool_choice.mode == "tool"
    assert parsed.request.task_hint is TaskKind.BRAINSTORM


def test_openai_render_and_stream() -> None:
    body = openai.render_response(RESPONSE)
    message = body["choices"][0]["message"]
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert message["tool_calls"][0]["function"]["arguments"] == json.dumps({"q": "x"})
    assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}

    payloads = sse_payloads(list(openai.stream_response(RESPONSE, include_usage=True, chunk_size=10)))
    assert payloads[-1] == "[DONE]"
    assert payloads[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(p["choices"][0]["delta"].get("content", "") for p in payloads[:-2] if p["choices"])
    assert text == RESPONSE.text()
    finish = [p for p in payloads[:-1] if p["choices"] and p["choices"][0]["finish_reason"]]
    assert finish[0]["choices"][0]["finish_reason"] == "tool_calls"
    assert payloads[-2]["usage"]["total_tokens"] == 20


def test_anthropic_request_parsing() -> None:
    body = {
        "model": "claude-sonnet",
        "max_tokens": 512,
        "system": [{"type": "text", "text": "You are helpful."}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read this"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}},
                    {
                        "type": "document",
                        "source": {"type": "text", "media_type": "text/plain", "data": "doc body"},
                        "title": "Notes",
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": 1}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "42"}],
                        "is_error": False,
                    }
                ],
            },
        ],
        "tools": [
            {"name": "lookup", "input_schema": {"type": "object"}},
            {"type": "web_search_20250305", "name": "web_search"},
        ],
        "tool_choice": {"type": "any"},
        "stop_sequences": ["###"],
        "stream": True,
    }
    parsed = anthropic.parse_request(body)
    request = parsed.request
    assert parsed.stream
    assert request.system == "You are helpful."
    assert request.max_tokens == 512
    doc = request.messages[0].content[2]
    assert isinstance(doc, DocumentPart)
    assert doc.text == "doc body"
    assert doc.name == "Notes"
    assert len(request.messages[1].content) == 1  # thinking block skipped
    result = request.messages[2].content[0]
    assert isinstance(result, ToolResultPart)
    assert result.content == "42"
    assert [t.name for t in request.tools] == ["lookup"]  # server tool skipped
    assert request.tool_choice is not None
    assert request.tool_choice.mode == "required"


def test_anthropic_rejects_tool_use_in_user_turn() -> None:
    with pytest.raises(TranslationError):
        anthropic.parse_request(
            {"messages": [{"role": "user", "content": [{"type": "tool_use", "id": "x", "name": "y", "input": {}}]}]}
        )


def test_anthropic_render_and_stream_event_order() -> None:
    body = anthropic.render_response(RESPONSE)
    assert body["type"] == "message"
    assert body["stop_reason"] == "tool_use"
    assert [b["type"] for b in body["content"]] == ["text", "tool_use"]

    chunks = list(anthropic.stream_response(RESPONSE, chunk_size=16))
    events = [chunk.splitlines()[0].removeprefix("event: ") for chunk in chunks]
    assert events[0] == "message_start"
    assert events[1] == "ping"
    assert events[-2:] == ["message_delta", "message_stop"]
    assert events.count("content_block_start") == 2 == events.count("content_block_stop")
    payloads = sse_payloads(chunks)
    text = "".join(
        p["delta"]["text"]
        for p in payloads
        if p.get("type") == "content_block_delta" and p["delta"]["type"] == "text_delta"
    )
    assert text == RESPONSE.text()
    tool_json = next(
        p["delta"]["partial_json"]
        for p in payloads
        if p.get("type") == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
    )
    assert json.loads(tool_json) == {"q": "x"}


def test_upstream_round_trips() -> None:
    request = openai.parse_request(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "done"},
            ],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "response_format": {"type": "json_object"},
        }
    ).request
    upstream = openai.to_upstream_body(request, model="gpt-x")
    assert [m["role"] for m in upstream["messages"]] == ["system", "user", "assistant", "tool"]
    assert upstream["response_format"] == {"type": "json_object"}

    anthropic_body = anthropic.to_upstream_body(request, model="claude-x", default_max_tokens=99)
    assert anthropic_body["max_tokens"] == 99
    assert [m["role"] for m in anthropic_body["messages"]] == ["user", "assistant", "user"]
    assert "JSON" in anthropic_body["system"]

    parsed = openai.from_upstream_body(
        {
            "model": "m",
            "choices": [
                {
                    "message": {
                        "content": "ok",
                        "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"a":1}'}}],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        },
        provider="p",
        model="m",
    )
    assert parsed.text() == "ok"
    assert parsed.tool_calls()[0].arguments == {"a": 1}
    assert parsed.usage.total_tokens == 5
    parsed_a = anthropic.from_upstream_body(
        {
            "content": [{"type": "text", "text": "hey"}],
            "stop_reason": "max_tokens",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        provider="p",
        model="m",
    )
    assert parsed_a.finish_reason is FinishReason.LENGTH
    with pytest.raises(ProviderResponseError):
        openai.from_upstream_body({"choices": []}, provider="p", model="m")
    with pytest.raises(ProviderResponseError):
        anthropic.from_upstream_body({"nope": 1}, provider="p", model="m")


def test_data_url_parsing() -> None:
    assert parse_data_url("data:image/png;base64,AAAA") == ("image/png", "AAAA")
    assert parse_data_url("https://example.com") is None


def test_error_bodies() -> None:
    assert openai.error_body("bad", error_type="rate_limit_error")["error"]["type"] == "rate_limit_error"
    assert anthropic.error_body("bad")["type"] == "error"
