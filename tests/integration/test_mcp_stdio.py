"""Real stdio MCP server subprocess <-> real MCP client."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.core.config import GuardrailConfig
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp import build_desktop_toolkit
from sub_agent_os.desktop_mcp.guardrails import GuardrailEngine, deny_all
from sub_agent_os.desktop_mcp.mcp_client import McpClientError, McpStdioClient, import_remote_tools


def server_command(workspace: Path, config: Path) -> list[str]:
    return [sys.executable, "-m", "sub_agent_os.desktop_mcp", "--workspace", str(workspace), "--config", str(config)]


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(f"storage: {{data_dir: {tmp_path / 'data'}}}\n")
    return path


async def test_client_server_round_trip_with_elicitation(tmp_path: Path, config_file: Path) -> None:
    prompts: list[dict[str, Any]] = []

    async def approve(params: dict[str, Any]) -> dict[str, Any]:
        prompts.append(params)
        return {"action": "accept", "content": {"approve": True}}

    workspace = tmp_path / "ws"
    async with McpStdioClient(server_command(workspace, config_file), elicitation_handler=approve) as client:
        assert client.server_info["serverInfo"]["name"] == "sub-agent-os"
        names = {tool["name"] for tool in await client.list_tools()}
        assert {"fs_read", "fs_write", "shell_run", "app_launch"} <= names
        written = await client.call_tool("fs_write", {"path": "hello.txt", "content": "hi from mcp"})
        assert written["isError"] is False
        read = await client.call_tool("fs_read", {"path": "hello.txt"})
        assert read["structuredContent"]["content"] == "hi from mcp"
        external = await client.call_tool("shell_run", {"command": "git push"})  # EXTERNAL_ACTION
        assert prompts
        assert "git push" in prompts[0]["message"]
        assert "denied" not in external["content"][0]["text"]
        escape = await client.call_tool("fs_read", {"path": "../../etc/passwd"})
        assert escape["isError"] is True
        with pytest.raises(McpClientError, match="Unknown tool"):
            await client.call_tool("nope", {})
        await client.ping()
    assert (workspace / "hello.txt").read_text() == "hi from mcp"


async def test_declined_elicitation_denies_external_action(tmp_path: Path, config_file: Path) -> None:
    async def decline(params: dict[str, Any]) -> dict[str, Any]:
        return {"action": "decline"}

    async with McpStdioClient(server_command(tmp_path / "ws", config_file), elicitation_handler=decline) as client:
        result = await client.call_tool("shell_run", {"command": "curl https://example.com"})
        assert result["isError"] is True
        assert "denied" in result["content"][0]["text"]


async def test_client_without_elicitation_cannot_run_external_actions(tmp_path: Path, config_file: Path) -> None:
    async with McpStdioClient(server_command(tmp_path / "ws", config_file)) as client:
        result = await client.call_tool("shell_run", {"command": "pip install requests"})
        assert result["isError"] is True
        assert "elicitation" in result["content"][0]["text"]


async def test_import_remote_tools_into_local_registry(tmp_path: Path, config_file: Path) -> None:
    local = build_desktop_toolkit(
        GuardrailConfig(workspace_dir=str(tmp_path / "local")), guardrails=GuardrailEngine(hook=deny_all)
    )
    async with McpStdioClient(server_command(tmp_path / "remote", config_file)) as client:
        imported = await import_remote_tools(
            local.registry,
            client,
            prefix="remote_",
            levels={"fs_read": ActionLevel.READ_ONLY, "fs_write": ActionLevel.LOCAL_WRITE},
        )
        assert "remote_fs_write" in imported
        assert "remote_shell_run" in imported
        written = await local.registry.call("remote_fs_write", {"path": "x.txt", "content": "via proxy"})
        assert not written.is_error
        read = await local.registry.call("remote_fs_read", {"path": "x.txt"})
        assert read.structured is not None
        assert read.structured["content"] == "via proxy"
        # unlisted remote tools default to EXTERNAL_ACTION, so the local deny hook blocks them
        blocked = await local.registry.call("remote_app_list", {})
        assert blocked.is_error
        assert "EXTERNAL_ACTION" in blocked.text()
