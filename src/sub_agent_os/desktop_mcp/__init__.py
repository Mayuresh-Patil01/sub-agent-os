"""Desktop & MCP action bridge: guardrails, tool registry, sandboxed OS tools, MCP server/client."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sub_agent_os.core.config import GuardrailConfig
from sub_agent_os.core.events import EventBus
from sub_agent_os.desktop_mcp.apps import AppLauncher
from sub_agent_os.desktop_mcp.fs_tools import FileTools, Workspace
from sub_agent_os.desktop_mcp.guardrails import (
    ActionRequest,
    ConfirmationDecision,
    ConsoleConfirmationHook,
    GuardrailEngine,
    GuardrailPolicy,
    PendingConfirmations,
    approve_all,
    deny_all,
)
from sub_agent_os.desktop_mcp.registry import ToolDefinition, ToolRegistry, ToolResult, model_tool
from sub_agent_os.desktop_mcp.shell import SandboxedShell


@dataclass
class DesktopToolkit:
    workspace: Workspace
    files: FileTools
    shell: SandboxedShell
    apps: AppLauncher
    registry: ToolRegistry


def build_desktop_toolkit(
    config: GuardrailConfig,
    *,
    guardrails: GuardrailEngine,
    bus: EventBus | None = None,
    workspace_dir: str | Path | None = None,
) -> DesktopToolkit:
    """Create the workspace, the file/shell/app tools and a registry holding them."""
    workspace = Workspace(
        workspace_dir or config.workspace_dir,
        max_read_bytes=config.max_read_bytes,
        max_write_bytes=config.max_write_bytes,
    )
    registry = ToolRegistry(guardrails, bus=bus)
    files = FileTools(workspace)
    shell = SandboxedShell(workspace, config.shell)
    apps = AppLauncher(config.apps, workspace)
    files.register(registry)
    shell.register(registry)
    apps.register(registry)
    return DesktopToolkit(workspace=workspace, files=files, shell=shell, apps=apps, registry=registry)


__all__ = [
    "ActionRequest",
    "AppLauncher",
    "ConfirmationDecision",
    "ConsoleConfirmationHook",
    "DesktopToolkit",
    "FileTools",
    "GuardrailEngine",
    "GuardrailPolicy",
    "PendingConfirmations",
    "SandboxedShell",
    "ToolDefinition",
    "ToolRegistry",
    "ToolResult",
    "Workspace",
    "approve_all",
    "build_desktop_toolkit",
    "deny_all",
    "model_tool",
]
