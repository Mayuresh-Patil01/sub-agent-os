"""JSON-RPC behaviour of the MCP server (transport-free)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.core.config import GuardrailConfig
from sub_agent_os.desktop_mcp import build_desktop_toolkit
from sub_agent_os.desktop_mcp.guardrails import GuardrailEngine
from sub_agent_os.desktop_mcp.mcp_server import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    LATEST_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    McpServer,
)


@pytest.fixture
def server(tmp_path: Path) -> McpServer:
    engine = GuardrailEngine()
    toolkit = build_desktop_toolkit(GuardrailConfig(workspace_dir=str(tmp_path / "ws")), guardrails=engine)
    mcp = McpServer(toolkit.registry)
    engine.set_hook(mcp.elicitation_hook())
    return mcp


def rpc(method: str, params: dict[str, Any] | None = None, msg_id: int | None = 1) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    if msg_id is not None:
        message["id"] = msg_id
    return message


async def test_initialize_negotiates_protocol_version(server: McpServer) -> None:
    reply = await server.handle_message(
        rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t"}})
    )
    assert isinstance(reply, dict)
    assert reply["result"]["protocolVersion"] == "2025-03-26"
    assert reply["result"]["capabilities"] == {"tools": {"listChanged": False}}
    unknown = await server.handle_message(rpc("initialize", {"protocolVersion": "1999-01-01"}))
    assert isinstance(unknown, dict)
    assert unknown["result"]["protocolVersion"] == LATEST_PROTOCOL_VERSION


async def test_tools_list_and_call(server: McpServer) -> None:
    listed = await server.handle_message(rpc("tools/list"))
    assert isinstance(listed, dict)
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert {"fs_write", "shell_run"} <= names
    written = await server.handle_message(
        rpc("tools/call", {"name": "fs_write", "arguments": {"path": "a.md", "content": "# hi"}})
    )
    assert isinstance(written, dict)
    assert written["result"]["isError"] is False
    assert written["result"]["structuredContent"]["bytes"] == 4


async def test_protocol_errors(server: McpServer) -> None:
    unknown_tool = await server.handle_message(rpc("tools/call", {"name": "nope", "arguments": {}}))
    assert isinstance(unknown_tool, dict)
    assert unknown_tool["error"]["code"] == INVALID_PARAMS
    bad_args = await server.handle_message(rpc("tools/call", {"name": "fs_read", "arguments": {}}))
    assert isinstance(bad_args, dict)
    assert bad_args["error"]["code"] == INVALID_PARAMS
    missing = await server.handle_message(rpc("resources/subscribe", {}))
    assert isinstance(missing, dict)
    assert missing["error"]["code"] == METHOD_NOT_FOUND
    invalid = await server.handle_message({"jsonrpc": "1.0", "id": 3, "method": "ping"})
    assert isinstance(invalid, dict)
    assert invalid["error"]["code"] == INVALID_REQUEST
    assert await server.handle_message(rpc("notifications/initialized", msg_id=None)) is None
    assert await server.handle_message(rpc("ping")) == {"jsonrpc": "2.0", "id": 1, "result": {}}


async def test_batches(server: McpServer) -> None:
    replies = await server.handle_message(
        [rpc("ping", msg_id=1), rpc("notifications/initialized", msg_id=None), rpc("ping", msg_id=2)]
    )
    assert isinstance(replies, list)
    assert [r["id"] for r in replies] == [1, 2]


async def test_external_action_without_elicitation_support_is_denied(server: McpServer) -> None:
    await server.handle_message(rpc("initialize", {"capabilities": {}}))
    reply = await server.handle_message(
        rpc("tools/call", {"name": "shell_run", "arguments": {"command": "curl https://example.com"}})
    )
    assert isinstance(reply, dict)
    assert reply["result"]["isError"] is True
    assert "elicitation" in reply["result"]["content"][0]["text"]


async def test_stdio_transport_with_elicitation_round_trip(server: McpServer) -> None:
    reader = asyncio.StreamReader()
    written: list[dict[str, Any]] = []

    async def write(data: bytes) -> None:
        message = json.loads(data)
        written.append(message)
        if message.get("method") == "elicitation/create":  # play the client: approve
            reply = {
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {"action": "accept", "content": {"approve": True}},
            }
            reader.feed_data(json.dumps(reply).encode() + b"\n")

    serving = asyncio.create_task(server.serve(reader, write))
    reader.feed_data(json.dumps(rpc("initialize", {"capabilities": {"elicitation": {}}}, msg_id=1)).encode() + b"\n")
    reader.feed_data(b"not json\n")
    call = rpc("tools/call", {"name": "app_launch", "arguments": {"app": "nothing"}}, msg_id=2)
    reader.feed_data(json.dumps(call).encode() + b"\n")
    external = rpc("tools/call", {"name": "shell_run", "arguments": {"command": "git push"}}, msg_id=3)
    reader.feed_data(json.dumps(external).encode() + b"\n")
    for _ in range(200):
        if any(m.get("id") == 3 and "result" in m for m in written):
            break
        await asyncio.sleep(0.01)
    reader.feed_eof()
    await asyncio.wait_for(serving, 5)
    by_id = {m.get("id"): m for m in written if "result" in m or "error" in m}
    assert by_id[None]["error"]["code"] == PARSE_ERROR
    assert by_id[2]["result"]["isError"] is True  # unknown app -> tool error, not crash
    assert any(m.get("method") == "elicitation/create" for m in written)
    # approved by the "client": the command then runs (git push fails, but it ran)
    assert "denied" not in by_id[3]["result"]["content"][0]["text"]
