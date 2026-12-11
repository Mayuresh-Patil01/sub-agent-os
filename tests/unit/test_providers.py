from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from sub_agent_os.core.clock import FakeClock
from sub_agent_os.core.config import ProviderConfig
from sub_agent_os.core.errors import (
    InvalidRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuotaExhaustedError,
    RateLimitedError,
)
from sub_agent_os.core.models import ChatRequest, FinishReason, Message, ResponseFormat, ToolChoice, ToolSpec
from sub_agent_os.gateway.providers.cli import CliProvider, dig
from sub_agent_os.gateway.providers.http_api import AnthropicApiProvider, OpenAIApiProvider
from sub_agent_os.gateway.providers.limits import limit_error, parse_reset_hint
from sub_agent_os.gateway.providers.mock import MockProvider, example_from_schema
from sub_agent_os.gateway.providers.prompting import extract_json, parse_emulated_output, render_transcript
from sub_agent_os.gateway.providers.web_ui import WebUIProvider

FAKE_CLI = str(Path(__file__).parents[1] / "fixtures" / "fake_cli.py")


def config(adapter: dict[str, Any]) -> ProviderConfig:
    return ProviderConfig.model_validate({"display_name": "T", "adapter": adapter})


def request(text: str = "hello", **kwargs: Any) -> ChatRequest:
    return ChatRequest.model_validate({"messages": [Message.user(text)], **kwargs})


# --------------------------------------------------------------------------- mock


async def test_mock_personas_and_usage() -> None:
    claude = MockProvider("claude_pro", config({"kind": "mock", "persona": "claude"}))
    gemini = MockProvider("gemini_pro", config({"kind": "mock", "persona": "gemini"}))
    code = await claude.complete(request("write a sort function"))
    assert "```python" in code.text()
    assert code.usage.output_tokens > 0
    assert "Sources:" in (await gemini.complete(request("research batteries"))).text()


async def test_mock_tool_calls_and_json_follow_schemas() -> None:
    provider = MockProvider("m", config({"kind": "mock"}))
    tool = ToolSpec(
        name="get_weather",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1}},
            "required": ["city"],
        },
    )
    call = await provider.complete(request("use get_weather for Paris", tools=[tool]))
    assert call.finish_reason is FinishReason.TOOL_CALLS
    assert call.tool_calls()[0].arguments == {"city": "example city", "days": 1}
    forced = await provider.complete(request("hi", tools=[tool], tool_choice=ToolChoice(mode="required")))
    assert forced.tool_calls()[0].name == "get_weather"
    schema = {
        "type": "object",
        "properties": {
            "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "minItems": 2},
            "ok": {"type": "boolean"},
        },
    }
    data = json.loads(
        (
            await provider.complete(
                request("x", response_format=ResponseFormat(type="json_schema", json_schema=schema))
            )
        ).text()
    )
    assert data == {"tags": ["a", "a"], "ok": True}


async def test_mock_scripting_failure_injection_and_hard_cap() -> None:
    clock = FakeClock()
    provider = MockProvider("claude_pro", config({"kind": "mock", "persona": "claude"}), clock=clock)
    provider.enqueue("first", {"k": 1}, lambda r: f"echo {r.last_user_text()}")
    assert (await provider.complete(request())).text() == "first"
    assert json.loads((await provider.complete(request())).text()) == {"k": 1}
    assert (await provider.complete(request("ping"))).text() == "echo ping"
    provider.fail_next(RateLimitedError("busy"))
    with pytest.raises(RateLimitedError):
        await provider.complete(request())
    provider.set_hard_limit(1, reset_in_s=60)
    await provider.complete(request())
    with pytest.raises(QuotaExhaustedError) as caught:
        await provider.complete(request())
    assert "usage limit reached" in str(caught.value)
    assert caught.value.reset_at == clock.now() + 60


def test_example_from_schema_handles_combinators_and_formats() -> None:
    assert (
        example_from_schema({"anyOf": [{"type": "null"}, {"type": "string", "format": "email"}]}) == "user@example.com"
    )
    assert example_from_schema({"type": ["null", "number"], "minimum": 2}) == 2.0
    assert example_from_schema({"const": 7}) == 7
    assert example_from_schema(None) == {}


# --------------------------------------------------------------------------- prompting / limits


def test_transcript_and_emulated_tool_parsing() -> None:
    tool = ToolSpec(name="lookup", description="find things")
    req = request("find cats", tools=[tool], system="be brief")
    transcript = render_transcript(req)
    assert "[System]" in transcript
    assert '"tool_call"' in transcript
    assert "lookup" in transcript
    assert render_transcript(request("just this")) == "just this"
    parts, finish = parse_emulated_output(
        '```json\n{"tool_call": {"name": "lookup", "arguments": {"q": "cats"}}}\n```', req
    )
    assert finish is FinishReason.TOOL_CALLS
    assert parts[0].type == "tool_call"
    parts, finish = parse_emulated_output('{"tool_call": {"name": "unknown_tool"}}', req)
    assert finish is FinishReason.STOP  # unknown tools are not invented
    json_req = request("x", response_format=ResponseFormat(type="json_object"))
    parts, _ = parse_emulated_output('Sure! Here it is: {"a": [1, 2]} hope that helps', json_req)
    assert extract_json(parts[0].text) == {"a": [1, 2]}  # type: ignore[union-attr]


def test_reset_hint_parsing() -> None:
    now = datetime(2026, 5, 1, 10, 0).astimezone().timestamp()
    assert parse_reset_hint("usage limit reached|1893456000", now=now) == 1893456000
    assert parse_reset_hint("Try again in 2 hours", now=now) == now + 7200
    assert parse_reset_hint("resets in 45 minutes", now=now) == now + 2700
    three_pm = parse_reset_hint("You've reached your limit. Try again after 3:00 PM.", now=now)
    assert three_pm is not None
    assert datetime.fromtimestamp(three_pm).hour == 15
    nine_am = parse_reset_hint("limit resets at 9am", now=now)
    assert nine_am is not None
    assert nine_am > now
    assert datetime.fromtimestamp(nine_am).hour == 9
    assert parse_reset_hint("no time here", now=now) is None


def test_limit_error_classification() -> None:
    quota = limit_error("Quota exceeded (RESOURCE_EXHAUSTED)", provider="g", now=0)
    throttle = limit_error("429 Too Many Requests, try again in 30 seconds", provider="g", now=0)
    assert isinstance(quota, QuotaExhaustedError)
    assert isinstance(throttle, RateLimitedError)
    assert throttle.retry_after == 30
    assert limit_error("all good", provider="g", now=0) is None


# --------------------------------------------------------------------------- CLI


def cli(mode: str, *, output: dict[str, Any] | None = None, arg: bool = False, timeout: float = 20) -> CliProvider:
    command = [sys.executable, FAKE_CLI]
    if arg:
        command.append("{prompt}")
    return CliProvider(
        "cli_test",
        config(
            {
                "kind": "cli",
                "command": command,
                "prompt_mode": "arg" if arg else "stdin",
                "output": output or {"format": "text"},
                "timeout_s": timeout,
                "env": {"FAKE_CLI_MODE": mode, "FAKE_CLI_ARG": "1" if arg else "0"},
            }
        ),
    )


CLAUDE_OUT = {
    "format": "json",
    "text_path": "result",
    "error_flag_path": "is_error",
    "input_tokens_path": "usage.input_tokens",
    "output_tokens_path": "usage.output_tokens",
}


async def test_cli_claude_style_json() -> None:
    response = await cli("claude_ok", output=CLAUDE_OUT).complete(request("summarise the plan"))
    assert response.text().startswith("claude says:")
    assert "summarise the plan" in response.text()
    assert response.usage.input_tokens == 11
    assert response.usage.output_tokens == 7


async def test_cli_usage_limit_becomes_quota_error_with_reset() -> None:
    with pytest.raises(QuotaExhaustedError) as caught:
        await cli("claude_limit", output=CLAUDE_OUT).complete(request())
    assert caught.value.reset_at == 1893456000


async def test_cli_gemini_json_and_arg_mode() -> None:
    provider = cli(
        "gemini_ok", output={"format": "json", "text_path": "response", "error_message_path": "error.message"}, arg=True
    )
    assert "gemini says" in (await provider.complete(request("hi gemini"))).text()
    quota = cli(
        "gemini_quota", output={"format": "json", "text_path": "response", "error_message_path": "error.message"}
    )
    with pytest.raises(QuotaExhaustedError):
        await quota.complete(request())


async def test_cli_jsonl_text_and_emulated_tools() -> None:
    jsonl = cli("jsonl", output={"format": "jsonl", "text_path": "item.text"})
    assert (await jsonl.complete(request())).text() == "final answer"
    tools = await cli("tool_json").complete(request("weather?", tools=[ToolSpec(name="get_weather")]))
    assert tools.tool_calls()[0].arguments == {"city": "Paris"}


@pytest.mark.parametrize(
    ("mode", "output", "error"),
    [
        ("exit_error", None, ProviderUnavailableError),
        ("rate_limited", None, RateLimitedError),
        ("not_json", CLAUDE_OUT, ProviderResponseError),
        ("claude_error_flag", CLAUDE_OUT, ProviderUnavailableError),
    ],
)
async def test_cli_failures(mode: str, output: dict[str, Any] | None, error: type[Exception]) -> None:
    with pytest.raises(error):
        await cli(mode, output=output).complete(request())


async def test_cli_timeout_and_missing_binary() -> None:
    with pytest.raises(ProviderTimeoutError):
        await cli("sleep", timeout=0.5).complete(request())
    missing = CliProvider("x", config({"kind": "cli", "command": ["definitely-not-a-real-cli-binary"]}))
    with pytest.raises(ProviderUnavailableError, match="not found"):
        await missing.complete(request())


def test_dig() -> None:
    assert dig({"a": {"b": [1, {"c": 3}]}}, "a.b.1.c") == 3
    assert dig({"a": 1}, "a.b") is None


# --------------------------------------------------------------------------- HTTP APIs


def transport(
    status: int, body: Any, headers: dict[str, str] | None = None, seen: list[httpx.Request] | None = None
) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(req)
        return httpx.Response(status, json=body, headers=headers)

    return httpx.MockTransport(handler)


async def test_anthropic_api_adapter_sends_proper_request() -> None:
    seen: list[httpx.Request] = []
    body = {
        "model": "claude-x",
        "content": [{"type": "text", "text": "hi!"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }
    client = httpx.AsyncClient(transport=transport(200, body, seen=seen))
    provider = AnthropicApiProvider(
        "claude_api",
        config({"kind": "anthropic_api", "model": "claude-x"}),
        client=client,
        environ={"ANTHROPIC_API_KEY": "sk-test"},
    )
    response = await provider.complete(request("hello", system="sys"))
    assert response.text() == "hi!"
    assert response.usage.total_tokens == 6
    sent = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/messages"
    assert seen[0].headers["x-api-key"] == "sk-test"
    assert sent["system"] == "sys"
    assert sent["model"] == "claude-x"
    await client.aclose()


async def test_openai_compatible_adapter_and_error_mapping() -> None:
    ok = {"model": "gemini-2.5-pro", "choices": [{"message": {"content": "from gemini"}, "finish_reason": "stop"}]}
    seen: list[httpx.Request] = []
    cfg = config(
        {
            "kind": "openai_api",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "model": "gemini-2.5-pro",
            "api_key_env": "GEMINI_API_KEY",
        }
    )
    client = httpx.AsyncClient(transport=transport(200, ok, seen=seen))
    provider = OpenAIApiProvider("gemini_api", cfg, client=client, environ={"GEMINI_API_KEY": "g-key"})
    assert (await provider.complete(request())).text() == "from gemini"
    assert seen[0].url.path.endswith("/chat/completions")
    assert seen[0].headers["authorization"] == "Bearer g-key"

    cases = [
        (429, {"error": {"message": "slow down"}}, {"retry-after": "7"}, RateLimitedError),
        (429, {"error": {"message": "You exceeded your current quota"}}, None, QuotaExhaustedError),
        (401, {"error": {"message": "bad key"}}, None, ProviderUnavailableError),
        (400, {"error": {"message": "context too long"}}, None, InvalidRequestError),
        (503, {"error": {"message": "overloaded"}}, None, ProviderUnavailableError),
    ]
    for status, payload, headers, error in cases:
        failing = OpenAIApiProvider(
            "g",
            cfg,
            client=httpx.AsyncClient(transport=transport(status, payload, headers)),
            environ={"GEMINI_API_KEY": "k"},
        )
        with pytest.raises(error) as caught:
            await failing.complete(request())
        if isinstance(caught.value, RateLimitedError):
            assert caught.value.retry_after == 7.0


async def test_http_adapter_without_api_key_is_unavailable() -> None:
    provider = OpenAIApiProvider("x", config({"kind": "openai_api", "model": "m"}), environ={})
    with pytest.raises(ProviderUnavailableError, match="OPENAI_API_KEY"):
        await provider.complete(request())


# --------------------------------------------------------------------------- web UI (driver contract)


class FakeDriver:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def send(self, prompt: str, *, timeout_s: float) -> str:
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    async def close(self) -> None:
        return None


async def test_web_ui_provider_uses_driver_and_emulates_tools() -> None:
    cfg = config({"kind": "web_ui", "url": "https://chat.example"})
    driver = FakeDriver('{"tool_call": {"name": "lookup", "arguments": {"q": "x"}}}')
    provider = WebUIProvider("chatgpt_free", cfg, driver=driver)
    response = await provider.complete(request("find x", tools=[ToolSpec(name="lookup")]))
    assert response.tool_calls()[0].name == "lookup"
    assert "lookup" in driver.prompts[0]
    limited = WebUIProvider("chatgpt_free", cfg, driver=FakeDriver(QuotaExhaustedError("limit", reset_at=5)))
    with pytest.raises(QuotaExhaustedError):
        await limited.complete(request())
    with pytest.raises(ProviderUnavailableError, match="no browser session"):
        await WebUIProvider("chatgpt_free", cfg).complete(request())
