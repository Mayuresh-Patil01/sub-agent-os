"""MCP-style tool registry with guardrail enforcement.

Tools are schema-first: each has a JSON input schema (generated from a
Pydantic model for local tools, or taken verbatim from a remote MCP server), a
parser, an async handler and a guardrail level (static or computed from the
parsed arguments). ``call`` validates, authorizes, executes and converts the
output into MCP ``CallToolResult`` content.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from sub_agent_os.core.errors import SubAgentError, ToolNotFoundError, ToolValidationError
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp.guardrails import ActionRequest, GuardrailEngine, redact

ToolOutput = str | dict[str, Any] | list[Any] | None
ArgsT = TypeVar("ArgsT")
ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass(frozen=True)
class ToolDefinition(Generic[ArgsT]):
    name: str
    description: str
    input_schema: dict[str, Any]
    parse: Callable[[dict[str, Any]], ArgsT]
    handler: Callable[[ArgsT], Awaitable[ToolOutput]]
    level: ActionLevel | Callable[[ArgsT], ActionLevel]
    summarize: Callable[[ArgsT], str] | None = None
    title: str | None = None
    annotations: dict[str, Any] = field(default_factory=dict)

    def resolve_level(self, args: ArgsT) -> ActionLevel:
        return self.level if isinstance(self.level, ActionLevel) else self.level(args)

    def describe(self, args: ArgsT) -> str:
        if self.summarize is not None:
            return self.summarize(args)
        return f"{self.name}({args})"[:300]

    def to_mcp(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }
        if self.title:
            entry["title"] = self.title
        if self.annotations:
            entry["annotations"] = self.annotations
        return entry


def _schema_for(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema.pop("title", None)
    schema.setdefault("type", "object")
    return schema


def model_tool(
    name: str,
    description: str,
    model: type[ModelT],
    handler: Callable[[ModelT], Awaitable[ToolOutput]],
    *,
    level: ActionLevel | Callable[[ModelT], ActionLevel],
    summarize: Callable[[ModelT], str] | None = None,
    title: str | None = None,
) -> ToolDefinition[ModelT]:
    annotations: dict[str, Any] = {}
    if isinstance(level, ActionLevel):
        annotations = {
            "readOnlyHint": level is ActionLevel.READ_ONLY,
            "openWorldHint": level is ActionLevel.EXTERNAL_ACTION,
        }
    return ToolDefinition(
        name=name,
        description=description,
        input_schema=_schema_for(model),
        parse=model.model_validate,
        handler=handler,
        level=level,
        summarize=summarize,
        title=title,
        annotations=annotations,
    )


class ToolResult(BaseModel):
    content: list[dict[str, Any]]
    is_error: bool = False
    structured: dict[str, Any] | None = None

    @classmethod
    def from_output(cls, output: ToolOutput) -> ToolResult:
        if output is None:
            return cls(content=[{"type": "text", "text": "ok"}])
        if isinstance(output, str):
            return cls(content=[{"type": "text", "text": output}])
        structured = output if isinstance(output, dict) else {"items": output}
        return cls(
            content=[{"type": "text", "text": json.dumps(output, indent=2, default=str)}],
            structured=structured,
        )

    @classmethod
    def error(cls, message: str) -> ToolResult:
        return cls(content=[{"type": "text", "text": message}], is_error=True)

    def text(self) -> str:
        return "\n".join(str(item.get("text", "")) for item in self.content if item.get("type") == "text")

    def to_mcp(self) -> dict[str, Any]:
        result: dict[str, Any] = {"content": self.content, "isError": self.is_error}
        if self.structured is not None:
            result["structuredContent"] = self.structured
        return result


ToolListener = Callable[[str, dict[str, Any], ToolResult, ActionLevel], None]


class ToolRegistry:
    def __init__(self, guardrails: GuardrailEngine, *, bus: EventBus | None = None) -> None:
        self.guardrails = guardrails
        self._bus = bus
        self._tools: dict[str, ToolDefinition[Any]] = {}
        self._listeners: list[ToolListener] = []

    def register(self, tool: ToolDefinition[Any], *, replace: bool = False) -> None:
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> ToolDefinition[Any]:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"unknown tool {name!r}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def list_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_mcp() for name in self.names()]

    def add_listener(self, listener: ToolListener) -> None:
        self._listeners.append(listener)

    def remove_listener(self, listener: ToolListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    async def call(
        self, name: str, arguments: Mapping[str, Any] | None = None, *, source: str = "mcp"
    ) -> ToolResult:
        """Validate, authorize and run a tool.

        Raises ``ToolNotFoundError`` / ``ToolValidationError`` (protocol errors);
        denials and execution failures come back as ``is_error`` results so a
        model can read them and adapt.
        """
        tool = self.get(name)
        raw = dict(arguments or {})
        try:
            args = tool.parse(raw)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in exc.errors()
            )
            raise ToolValidationError(f"invalid arguments for {name}: {details}") from exc
        try:
            level = tool.resolve_level(args)
        except SubAgentError as exc:
            self._publish("tool.rejected", tool=name, error=str(exc))
            return ToolResult.error(f"Not allowed: {exc}")
        request = ActionRequest(
            tool=name, level=level, summary=tool.describe(args), arguments=redact(raw), source=source
        )
        decision = await self.guardrails.evaluate(request)
        if not decision.approved:
            self._publish("tool.denied", tool=name, level=level.name, reason=decision.reason)
            return ToolResult.error(f"Action denied ({level.name}): {decision.reason}")
        started = time.perf_counter()
        try:
            result = ToolResult.from_output(await tool.handler(args))
        except (SubAgentError, OSError, ValueError) as exc:
            result = ToolResult.error(f"{type(exc).__name__}: {exc}")
        duration_ms = (time.perf_counter() - started) * 1000
        self._publish(
            "tool.completed",
            tool=name,
            level=level.name,
            ok=not result.is_error,
            duration_ms=round(duration_ms, 1),
            summary=request.summary,
        )
        for listener in list(self._listeners):
            listener(name, raw, result, level)
        return result

    def _publish(self, name: str, /, **data: Any) -> None:
        if self._bus is not None:
            self._bus.publish(EventKind.TOOL, name, **data)
