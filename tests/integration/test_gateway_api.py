"""End-to-end HTTP tests of the OpenAI/Anthropic-compatible proxy (mock providers)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from sub_agent_os.app import create_app
from sub_agent_os.core.clock import FakeClock
from sub_agent_os.runtime import Runtime
from tests.conftest import RuntimeFactory, mock

CODE = {"model": "auto", "messages": [{"role": "user", "content": "Refactor this Python module and add tests"}]}


@pytest.fixture
async def client_for(runtime_factory: RuntimeFactory) -> AsyncIterator[Any]:
    clients: list[httpx.AsyncClient] = []

    def make(runtime: Runtime | None = None, **headers: str) -> tuple[httpx.AsyncClient, Runtime]:
        rt = runtime or runtime_factory()
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(rt)), base_url="http://127.0.0.1:8787", headers=headers
        )
        clients.append(client)
        return client, rt

    yield make
    for client in clients:
        await client.aclose()


def sse(text: str) -> list[Any]:
    out = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


async def test_openai_chat_completion(client_for: Any) -> None:
    client, _ = client_for()
    response = await client.post("/v1/chat/completions", json=CODE)
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"].startswith("Here is a focused implementation")
    assert response.headers["x-subagent-provider"] == "claude_pro"
    assert response.headers["x-subagent-task"] == "coding"
    assert body["x_subagent"]["provider"] == "claude_pro"


async def test_openai_streaming(client_for: Any) -> None:
    client, _ = client_for()
    response = await client.post(
        "/v1/chat/completions", json={**CODE, "stream": True, "stream_options": {"include_usage": True}}
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse(response.text)
    assert events[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1] if e["choices"])
    assert text.startswith("Here is a focused implementation")
    assert events[-2]["usage"]["total_tokens"] > 0


async def test_openai_tool_calling_round_trip(client_for: Any) -> None:
    client, _ = client_for()
    body = {
        "model": "auto",
        "messages": [{"role": "user", "content": "Use get_weather for Paris"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ],
    }
    response = await client.post("/v1/chat/completions", json=body)
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "example city"}
    assert response.headers["x-subagent-task"] == "tool_calling"


async def test_anthropic_messages_and_streaming(client_for: Any) -> None:
    client, _ = client_for(**{"anthropic-version": "2023-06-01"})
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 200,
        "system": "Be brief.",
        "messages": [{"role": "user", "content": "Research the history of the transistor with sources"}],
    }
    response = await client.post("/v1/messages", json=body)
    data = response.json()
    assert data["type"] == "message"
    assert data["content"][0]["type"] == "text"
    assert response.headers["x-subagent-provider"] == "gemini_pro"  # vendor model id is auto-routed
    streamed = await client.post("/v1/messages", json={**body, "stream": True})
    types = [e["type"] for e in sse(streamed.text)]
    assert types[0] == "message_start"
    assert types[-1] == "message_stop"
    assert "content_block_delta" in types
    tokens = await client.post("/v1/messages/count_tokens", json=body)
    assert tokens.json()["input_tokens"] > 0


async def test_models_listing_and_dry_run(client_for: Any) -> None:
    client, _ = client_for()
    ids = [m["id"] for m in (await client.get("/v1/models")).json()["data"]]
    assert {"auto", "auto:coding", "claude-pro", "gemini-pro", "chatgpt-free"} <= set(ids)
    anthropic_style = await client.get("/v1/models", headers={"anthropic-version": "2023-06-01"})
    assert anthropic_style.json()["data"][0]["type"] == "model"
    decision = (
        await client.post("/v1/route", json={"messages": [{"role": "user", "content": "brainstorm names"}]})
    ).json()
    assert decision["task"] == "brainstorm"
    assert decision["candidates"][0] == "chatgpt_free"


async def test_spillover_is_visible_over_http(client_for: Any) -> None:
    client, runtime = client_for()
    mock(runtime, "claude_pro").set_hard_limit(1)
    first = await client.post("/v1/chat/completions", json=CODE)
    second = await client.post("/v1/chat/completions", json=CODE)
    assert first.headers["x-subagent-provider"] == "claude_pro"
    assert second.headers["x-subagent-provider"] == "gemini_pro"
    assert second.headers["x-subagent-spillover"] == "true"
    assert "spillover" in second.headers["x-subagent-route-reason"]
    quotas = (await client.get("/v1/quotas")).json()
    assert quotas["claude_pro"]["state"] == "cooldown"


async def test_all_plans_exhausted_returns_429_with_retry_after(
    client_for: Any, runtime_factory: RuntimeFactory
) -> None:
    clock = FakeClock()
    runtime = runtime_factory(clock=clock)
    for name in runtime.providers:
        runtime.quota.mark_exhausted(name, until=clock.now() + 120, reason="limit")
    client, _ = client_for(runtime)
    openai_style = await client.post("/v1/chat/completions", json=CODE)
    assert openai_style.status_code == 429
    assert openai_style.headers["retry-after"] == "120"
    assert openai_style.json()["error"]["type"] == "rate_limit_error"
    anthropic_style = await client.post(
        "/v1/messages", json={"max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
    )
    assert anthropic_style.status_code == 429
    assert anthropic_style.json()["error"]["type"] == "rate_limit_error"


async def test_bad_requests_and_upstream_failures(client_for: Any) -> None:
    client, runtime = client_for()
    invalid_json = await client.post(
        "/v1/chat/completions", content=b"{nope", headers={"content-type": "application/json"}
    )
    assert invalid_json.status_code == 400
    assert "not valid JSON" in invalid_json.json()["error"]["message"]
    bad_shape = await client.post("/v1/messages", json={"messages": [{"role": "system", "content": "x"}]})
    assert bad_shape.status_code == 400
    assert bad_shape.json()["type"] == "error"
    bad_task = await client.post("/v1/chat/completions", json=CODE, headers={"x-subagent-task": "juggling"})
    assert bad_task.status_code == 400
    from sub_agent_os.core.errors import ProviderUnavailableError

    for name in runtime.providers:
        mock(runtime, name).fail_next(ProviderUnavailableError("down", retryable=False))
    failed = await client.post("/v1/chat/completions", json=CODE)
    assert failed.status_code == 502


async def test_proxy_token_is_enforced(
    client_for: Any, runtime_factory: RuntimeFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUBAGENT_PROXY_TOKEN", "s3cret")
    client, _ = client_for(runtime_factory())
    assert (await client.post("/v1/chat/completions", json=CODE)).status_code == 401
    bearer = await client.post("/v1/chat/completions", json=CODE, headers={"authorization": "Bearer s3cret"})
    assert bearer.status_code == 200
    api_key = await client.post(
        "/v1/messages",
        json={"max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]},
        headers={"x-api-key": "s3cret"},
    )
    assert api_key.status_code == 200
    assert (await client.get("/api/state")).status_code == 401
    assert (await client.get("/api/state?token=s3cret")).status_code == 200
    assert (await client.get("/healthz")).status_code == 200  # liveness stays open


async def test_dns_rebinding_and_cross_origin_requests_are_blocked(client_for: Any) -> None:
    client, _ = client_for()
    rebinding = await client.post("/v1/chat/completions", json=CODE, headers={"host": "attacker.example:8787"})
    assert rebinding.status_code == 403
    assert "host" in rebinding.json()["error"]["message"]
    cross_site = await client.post("/api/demo", headers={"origin": "https://evil.example"})
    assert cross_site.status_code == 403
    same_origin = await client.get("/api/state", headers={"origin": "http://127.0.0.1:8787"})
    assert same_origin.status_code == 200
    opaque = await client.post("/v1/chat/completions", json=CODE, headers={"origin": "null"})
    assert opaque.status_code == 403
