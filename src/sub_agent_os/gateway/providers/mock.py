"""Realistic offline providers.

Mocks mirror the real surfaces closely enough to exercise routing end to end:

* persona-flavoured, deterministic replies (Claude writes code, Gemini writes
  sourced research summaries, ChatGPT writes short idea lists);
* tool calls whose arguments validate against the offered JSON schema;
* JSON output that conforms to the requested ``response_format`` schema;
* token usage accounting;
* scripted responses and failure injection (``enqueue``, ``fail_next``);
* a provider-side hard cap (``set_hard_limit``) that fails with the same kind
  of message each real surface uses, including a reset time.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any, TypeAlias

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import MockAdapterConfig, ProviderConfig
from sub_agent_os.core.errors import QuotaExhaustedError
from sub_agent_os.core.models import (
    ChatRequest,
    ChatResponse,
    FinishReason,
    OutputPart,
    TextPart,
    ToolCallPart,
    ToolSpec,
    Usage,
    new_id,
)
from sub_agent_os.core.tokens import estimate_request_tokens, estimate_text_tokens
from sub_agent_os.gateway.providers.base import BaseProvider
from sub_agent_os.gateway.providers.prompting import tools_wanted

ScriptItem: TypeAlias = (
    str | dict[str, Any] | ChatResponse | BaseException | Callable[[ChatRequest], ChatResponse | str]
)


def example_from_schema(schema: Mapping[str, Any] | None, *, key: str = "value", depth: int = 0) -> Any:
    """Build a minimal instance that validates against a (simple) JSON schema."""
    if not schema or depth > 8:
        return {} if depth == 0 else f"example {key}"
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    if "default" in schema:
        return schema["default"]
    for combinator in ("anyOf", "oneOf", "allOf"):
        options = schema.get(combinator)
        if isinstance(options, list) and options:
            preferred = next((o for o in options if isinstance(o, dict) and o.get("type") != "null"), options[0])
            return example_from_schema(preferred, key=key, depth=depth + 1)
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "null")
    if kind == "object" or (kind is None and "properties" in schema):
        properties = schema.get("properties") or {}
        return {
            name: example_from_schema(sub, key=name, depth=depth + 1)
            for name, sub in properties.items()
            if isinstance(sub, dict)
        }
    if kind == "array":
        items = schema.get("items") if isinstance(schema.get("items"), dict) else {"type": "string"}
        count = max(1, int(schema.get("minItems", 1)))
        return [example_from_schema(items, key=key, depth=depth + 1) for _ in range(count)]
    if kind == "integer":
        return int(schema.get("minimum", 1))
    if kind == "number":
        return float(schema.get("minimum", 1.0))
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    formats = {
        "date-time": "2026-01-01T00:00:00Z",
        "date": "2026-01-01",
        "email": "user@example.com",
        "uri": "https://example.com",
        "url": "https://example.com",
    }
    value = formats.get(str(schema.get("format")), f"example {key}")
    min_length = int(schema.get("minLength", 0))
    return value.ljust(min_length, "x")


def _topic(text: str, words: int = 9) -> str:
    collapsed = " ".join(text.split())
    parts = collapsed.split(" ")
    topic = " ".join(parts[:words])
    return topic + ("..." if len(parts) > words else "")


class MockProvider(BaseProvider):
    transport = "mock"

    def __init__(
        self,
        name: str,
        config: ProviderConfig,
        *,
        clock: Clock | None = None,
        persona: str | None = None,
        latency_s: float | None = None,
    ) -> None:
        super().__init__(name, config)
        adapter = config.adapter if isinstance(config.adapter, MockAdapterConfig) else MockAdapterConfig()
        self.persona = persona or adapter.persona
        self.latency_s = adapter.latency_s if latency_s is None else latency_s
        self.model_name = adapter.model_name
        self._clock: Clock = clock or SystemClock()
        self._script: deque[ScriptItem] = deque()
        self._hard_limit: int | None = None
        self._hard_limit_reset_s = 3600.0
        self.served = 0
        self.calls: list[ChatRequest] = []

    # -- scripting -----------------------------------------------------------

    def enqueue(self, *items: ScriptItem) -> None:
        """Queue responses (text, JSON dicts, ChatResponses, callables) or exceptions."""
        self._script.extend(items)

    def fail_next(self, error: BaseException, times: int = 1) -> None:
        for _ in range(times):
            self._script.append(error)

    def set_hard_limit(self, requests: int | None, *, reset_in_s: float = 3600.0) -> None:
        """Simulate the plan's real cap: after ``requests`` successes, fail with a limit message."""
        self._hard_limit = requests
        self._hard_limit_reset_s = reset_in_s
        self.served = 0

    def reset(self) -> None:
        self._script.clear()
        self._hard_limit = None
        self.served = 0
        self.calls.clear()

    @property
    def call_count(self) -> int:
        return len(self.calls)

    # -- completion ----------------------------------------------------------

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        started = time.perf_counter()
        if self.latency_s:
            await self._clock.sleep(self.latency_s)
        if self._hard_limit is not None and self.served >= self._hard_limit:
            reset_at = self._clock.now() + self._hard_limit_reset_s
            raise QuotaExhaustedError(self._limit_message(reset_at), provider=self.name, reset_at=reset_at)
        if self._script:
            response = self._scripted(self._script.popleft(), request)
        else:
            content, finish = self._generate(request)
            response = self._response(request, content, finish)
        self.served += 1
        response.latency_ms = (time.perf_counter() - started) * 1000
        return response

    def _limit_message(self, reset_at: float) -> str:
        if self.persona == "claude":
            return f"Claude AI usage limit reached|{int(reset_at)}"
        if self.persona == "gemini":
            return (
                "Quota exceeded for quota metric 'Gemini Pro Requests' and limit 'Requests per day' "
                "(RESOURCE_EXHAUSTED)"
            )
        if self.persona == "chatgpt":
            return "You've reached your message limit. Try again in 5 hours."
        return "usage limit reached"

    def _scripted(self, item: ScriptItem, request: ChatRequest) -> ChatResponse:
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, ChatResponse):
            return item.model_copy(update={"provider": self.name})
        if callable(item):
            produced = item(request)
            if isinstance(produced, ChatResponse):
                return produced
            item = produced
        if isinstance(item, dict):
            return self._response(request, [TextPart(text=json.dumps(item))], FinishReason.STOP)
        return self._response(request, [TextPart(text=item)], FinishReason.STOP)

    def _response(self, request: ChatRequest, content: list[OutputPart], finish: FinishReason) -> ChatResponse:
        output_text = "".join(p.text if isinstance(p, TextPart) else json.dumps(p.arguments) for p in content)
        return ChatResponse(
            provider=self.name,
            model=self.model_name,
            content=content,
            finish_reason=finish,
            usage=Usage(
                input_tokens=estimate_request_tokens(request),
                output_tokens=max(1, estimate_text_tokens(output_text)),
            ),
        )

    def _pick_tool(self, request: ChatRequest) -> ToolSpec | None:
        choice = request.tool_choice
        if choice is not None and choice.mode == "tool":
            return next((t for t in request.tools if t.name == choice.name), None)
        if choice is not None and choice.mode == "required":
            return request.tools[0]
        prompt = request.last_user_text().lower()
        return next((t for t in request.tools if t.name.lower() in prompt), None)

    def _generate(self, request: ChatRequest) -> tuple[list[OutputPart], FinishReason]:
        if tools_wanted(request) and (tool := self._pick_tool(request)) is not None:
            call = ToolCallPart(id=new_id("call"), name=tool.name, arguments=example_from_schema(tool.parameters))
            return [call], FinishReason.TOOL_CALLS
        rf = request.response_format
        if rf is not None and rf.wants_json:
            if rf.name == "subtask_plan":
                payload: Any = self._plan(request.last_user_text())
            elif rf.json_schema:
                payload = example_from_schema(rf.json_schema)
            else:
                payload = {"answer": _topic(request.last_user_text())}
            return [TextPart(text=json.dumps(payload))], FinishReason.STOP
        return [TextPart(text=self._persona_text(request))], FinishReason.STOP

    def _plan(self, goal: str) -> dict[str, Any]:
        topic = _topic(goal, 14)
        return {
            "subtasks": [
                {
                    "id": "research",
                    "task": "research",
                    "prompt": f"Research background, prior art and constraints for: {topic}",
                    "depends_on": [],
                },
                {
                    "id": "ideas",
                    "task": "brainstorm",
                    "prompt": f"Brainstorm alternative approaches for: {topic}",
                    "depends_on": [],
                },
                {
                    "id": "implement",
                    "task": "coding",
                    "prompt": f"Using the research and ideas, implement: {topic}",
                    "depends_on": ["research", "ideas"],
                },
                {
                    "id": "review",
                    "task": "cross_check",
                    "prompt": f"Cross-check the implementation for correctness and risks: {topic}",
                    "depends_on": ["implement"],
                },
            ]
        }

    def _persona_text(self, request: ChatRequest) -> str:
        prompt = request.last_user_text() or request.text_corpus()
        topic = _topic(prompt)
        digest = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
        if self.persona == "claude":
            fn = ["solve", "transform", "normalize", "process"][digest % 4]
            return (
                f'Here is a focused implementation for "{topic}":\n\n'
                "```python\n"
                f"def {fn}(items: list[str]) -> list[str]:\n"
                '    """Deterministic, typed and side-effect free."""\n'
                "    return sorted({item.strip() for item in items if item.strip()})\n"
                "```\n\n"
                "Why this shape:\n- explicit types and edge-case handling\n- pure function, easy to test"
            )
        if self.persona == "gemini":
            return (
                f"## Research summary: {topic}\n\n"
                f"- Finding {digest % 7 + 1}: the dominant approaches trade latency for accuracy.\n"
                "- Long-context synthesis across sources agrees on the core constraints.\n"
                "- Multimodal evidence (figures, tables) supports the same conclusion.\n\n"
                "Sources: [1] https://example.org/survey  [2] https://example.org/benchmark"
            )
        if self.persona == "chatgpt":
            ideas = ["Start small", "Automate the boring part", "Ask the users", "Prototype twice"]
            first = digest % len(ideas)
            ordered = ideas[first:] + ideas[:first]
            return f'Quick take on "{topic}":\n' + "\n".join(f"{i + 1}. {idea}" for i, idea in enumerate(ordered[:3]))
        return f"[{self.name}] {topic}"
