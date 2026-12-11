"""Expose the browser agent as MCP tools (``browser_snapshot``, ``browser_click``, ...).

The registry performs the guardrail check (using the same classification as
the agent, including sensitive-control escalation), so the agent is invoked
with ``skip_guardrails=True`` to avoid asking twice.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel

from sub_agent_os.browser_agent.actions import (
    BrowserAction,
    ClickAction,
    ExtractAction,
    NavigateAction,
    PressAction,
    ScrollAction,
    SelectAction,
    TypeAction,
    UploadAction,
    WaitAction,
    action_ref,
    classify_action,
    describe_action,
)
from sub_agent_os.browser_agent.agent import BrowserAgent
from sub_agent_os.core.errors import ToolError
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp.registry import ToolDefinition, ToolOutput, ToolRegistry

AgentGetter = Callable[[], Awaitable[BrowserAgent]]
AgentPeek = Callable[[], BrowserAgent | None]

_TOOLS: tuple[tuple[str, type[BaseModel], str], ...] = (
    ("browser_navigate", NavigateAction, "Open a URL in the automation browser."),
    ("browser_click", ClickAction, "Click the element with the given snapshot ref."),
    ("browser_type", TypeAction, "Type text into an input (optionally submit)."),
    ("browser_select", SelectAction, "Select option(s) in a select/listbox."),
    ("browser_press", PressAction, "Press a keyboard key, optionally focused on an element."),
    ("browser_scroll", ScrollAction, "Scroll the page or scroll an element into view."),
    ("browser_extract", ExtractAction, "Read text (or an attribute) of an element or the page."),
    ("browser_upload", UploadAction, "Upload local file(s) through a file input."),
    ("browser_wait", WaitAction, "Wait for some seconds or for text to appear."),
)


class SnapshotArgs(BaseModel):
    pass


def _schema_without_type(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema.pop("title", None)
    properties = dict(schema.get("properties", {}))
    properties.pop("type", None)
    schema["properties"] = properties
    schema["required"] = [r for r in schema.get("required", []) if r != "type"]
    return schema


def register_browser_tools(registry: ToolRegistry, get_agent: AgentGetter, peek_agent: AgentPeek) -> list[str]:
    names: list[str] = []

    async def snapshot(_: SnapshotArgs) -> ToolOutput:
        agent = await get_agent()
        snap = await agent.snapshot()
        return {
            "url": snap.url,
            "title": snap.title,
            "risk": snap.report.risk_score,
            "snapshot": agent.sanitizer.wrap_untrusted(snap.text, source=snap.url),
        }

    registry.register(
        ToolDefinition(
            name="browser_snapshot",
            description="Compact accessibility snapshot of the current page with element refs (untrusted data).",
            input_schema={"type": "object", "properties": {}},
            parse=SnapshotArgs.model_validate,
            handler=snapshot,
            level=ActionLevel.READ_ONLY,
            summarize=lambda _: "snapshot the current page",
        )
    )
    names.append("browser_snapshot")

    for name, model, description in _TOOLS:
        literal = model.model_fields["type"].default

        def parse(raw: dict[str, Any], _model: type[BaseModel] = model, _type: Any = literal) -> BrowserAction:
            action = _model.model_validate({**raw, "type": _type})
            assert isinstance(
                action,
                (
                    NavigateAction,
                    ClickAction,
                    TypeAction,
                    SelectAction,
                    PressAction,
                    ScrollAction,
                    ExtractAction,
                    UploadAction,
                    WaitAction,
                ),
            )
            return action

        def level(action: BrowserAction) -> ActionLevel:
            agent = peek_agent()
            ref = action_ref(action)
            element = agent.element(ref) if agent is not None and ref else None
            return classify_action(action, element)

        def summarize(action: BrowserAction) -> str:
            agent = peek_agent()
            ref = action_ref(action)
            return describe_action(action, agent.element(ref) if agent is not None and ref else None)

        async def handler(action: BrowserAction) -> ToolOutput:
            agent = await get_agent()
            result = await agent.execute(action, skip_guardrails=True)
            if not result.ok:
                raise ToolError(result.error or "browser action failed")
            payload: dict[str, Any] = {"ok": True, "url": result.url_after, "healed": result.healed}
            if result.output is not None:
                payload["output"] = agent.sanitizer.wrap_untrusted(result.output, source=result.url_after)
            return payload

        registry.register(
            ToolDefinition(
                name=name,
                description=description,
                input_schema=_schema_without_type(model),
                parse=parse,
                handler=handler,
                level=level,
                summarize=summarize,
            )
        )
        names.append(name)
    return names
