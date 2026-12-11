"""Run a desktop tool outside the server: used by compiled workflow scripts."""

from __future__ import annotations

from typing import Any

from sub_agent_os.core.config import load_settings
from sub_agent_os.core.errors import ToolError
from sub_agent_os.desktop_mcp import build_desktop_toolkit
from sub_agent_os.desktop_mcp.guardrails import (
    ConsoleConfirmationHook,
    GuardrailEngine,
    GuardrailPolicy,
    approve_all,
)


async def call_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    config_path: str | None = None,
    workspace_dir: str | None = None,
    assume_yes: bool = False,
) -> dict[str, Any]:
    """Call one registry tool under the configured guardrails; raises ``ToolError`` on failure."""
    settings = load_settings(config_path)
    hook = approve_all if assume_yes else ConsoleConfirmationHook()
    engine = GuardrailEngine(GuardrailPolicy.from_config(settings.guardrails), hook=hook)
    toolkit = build_desktop_toolkit(settings.guardrails, guardrails=engine, workspace_dir=workspace_dir)
    result = await toolkit.registry.call(name, arguments, source="workflow")
    if result.is_error:
        raise ToolError(result.text())
    return result.structured or {"text": result.text()}
