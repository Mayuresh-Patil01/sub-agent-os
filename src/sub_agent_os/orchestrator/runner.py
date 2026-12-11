"""Execute recipes on the DAG executor with tier-aware routing per step."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import BaseModel, Field

from sub_agent_os.compiler.store import CachedRunResult, WorkflowRunResult
from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.errors import StepFailedError, SubAgentError
from sub_agent_os.core.events import EventBus
from sub_agent_os.core.models import ChatRequest, ChatResponse, Message, ResponseFormat, TextPart, new_id
from sub_agent_os.desktop_mcp.registry import ToolRegistry
from sub_agent_os.gateway.providers.prompting import extract_json
from sub_agent_os.gateway.router import TierAwareRouter
from sub_agent_os.orchestrator.dag import DagExecutor, NodeOutcome, NodeResult, NodeSpec, NodeStatus
from sub_agent_os.orchestrator.recipes import (
    BrowserStep,
    CrossCheckStep,
    LLMStep,
    Recipe,
    RecipeStep,
    ToolStep,
    WorkflowRunStep,
    resolve_inputs,
)
from sub_agent_os.orchestrator.templating import TemplateEngine


class BrowserTaskRunner(Protocol):
    async def run_browser_task(
        self,
        *,
        goal: str,
        start_url: str | None,
        params: Mapping[str, str],
        secrets: Mapping[str, str],
        max_steps: int,
        use_cache: bool,
    ) -> CachedRunResult: ...


class WorkflowReplayer(Protocol):
    async def run_workflow(self, name: str, params: Mapping[str, str]) -> WorkflowRunResult: ...


class StepRunResult(BaseModel):
    id: str
    kind: str
    status: NodeStatus
    output: Any = None
    provider: str | None = None
    error: str | None = None
    skip_reason: str | None = None
    duration_ms: float | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class RecipeRunResult(BaseModel):
    run_id: str
    recipe: str
    status: str
    inputs: dict[str, Any]
    steps: dict[str, StepRunResult]
    outputs: dict[str, Any]
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.status == "succeeded"


_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
}


def check_json_shape(value: Any, schema: Mapping[str, Any]) -> list[str]:
    """Shallow JSON-schema check: top-level type, required keys and property types."""
    problems: list[str] = []
    expected = schema.get("type")
    if isinstance(expected, str) and expected in _JSON_TYPES and not isinstance(value, _JSON_TYPES[expected]):
        return [f"expected {expected}, got {type(value).__name__}"]
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                problems.append(f"missing required key {key!r}")
        for key, sub in (schema.get("properties") or {}).items():
            kind = sub.get("type") if isinstance(sub, dict) else None
            if (
                key in value
                and isinstance(kind, str)
                and kind in _JSON_TYPES
                and not isinstance(value[key], _JSON_TYPES[kind])
            ):
                problems.append(f"{key!r} should be {kind}")
    return problems


class RecipeRunner:
    def __init__(
        self,
        *,
        router: TierAwareRouter,
        tools: ToolRegistry | None = None,
        browser: BrowserTaskRunner | None = None,
        workflows: WorkflowReplayer | None = None,
        bus: EventBus | None = None,
        templates: TemplateEngine | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.router = router
        self.tools = tools
        self.browser = browser
        self.workflows = workflows
        self._bus = bus
        self._templates = templates or TemplateEngine()
        self._clock: Clock = clock or SystemClock()

    @staticmethod
    def context(inputs: Mapping[str, Any], results: Mapping[str, NodeResult]) -> dict[str, Any]:
        return {
            "inputs": dict(inputs),
            "steps": {
                node_id: {
                    "output": result.output,
                    "status": result.status.value,
                    "provider": result.provider,
                    "error": result.error,
                }
                for node_id, result in results.items()
            },
        }

    async def run(
        self, recipe: Recipe, inputs: Mapping[str, Any] | None = None, *, run_id: str | None = None
    ) -> RecipeRunResult:
        values = resolve_inputs(recipe, dict(inputs or {}))
        executor = DagExecutor(bus=self._bus, max_concurrency=recipe.max_concurrency)
        specs = [self._spec(step, values) for step in recipe.steps]
        run = await executor.run(
            recipe.name,
            specs,
            fail_fast=recipe.fail_fast,
            run_id=run_id or new_id("recipe"),
            meta={"kind": "recipe", "recipe": recipe.name},
        )
        context = self.context(values, run.nodes)
        outputs: dict[str, Any] = {}
        for name, template in recipe.outputs.items():
            try:
                outputs[name] = self._templates.render(template, context)
            except SubAgentError as exc:
                outputs[name] = None
                run.nodes.setdefault(f"outputs.{name}", NodeResult(id=name, label=name, kind="output", error=str(exc)))
        return RecipeRunResult(
            run_id=run.run_id,
            recipe=recipe.name,
            status=run.status,
            inputs=values,
            steps={
                node_id: StepRunResult(
                    id=node_id,
                    kind=result.kind,
                    status=result.status,
                    output=result.output,
                    provider=result.provider,
                    error=result.error,
                    skip_reason=result.skip_reason,
                    duration_ms=result.duration_ms,
                    detail=result.detail,
                )
                for node_id, result in run.nodes.items()
            },
            outputs=outputs,
            duration_ms=round(run.duration_ms, 1),
        )

    def _spec(self, step: RecipeStep, inputs: Mapping[str, Any]) -> NodeSpec:
        async def run(results: Mapping[str, NodeResult]) -> NodeOutcome:
            context = self.context(inputs, results)
            last_error: Exception | None = None
            for attempt in range(1, step.retry.attempts + 1):
                try:
                    coroutine = self._run_step(step, context, results)
                    if step.timeout_s is not None:
                        outcome = await asyncio.wait_for(coroutine, timeout=step.timeout_s)
                    else:
                        outcome = await coroutine
                    outcome.detail["attempts"] = attempt
                    return outcome
                except (SubAgentError, TimeoutError) as exc:
                    last_error = exc
                    if attempt < step.retry.attempts:
                        await self._clock.sleep(step.retry.backoff_s * 2 ** (attempt - 1))
            raise StepFailedError(f"{type(last_error).__name__}: {last_error}") from last_error

        when = None
        if step.when is not None:
            expression = step.when

            def when(results: Mapping[str, NodeResult]) -> bool:
                return bool(self._templates.evaluate(expression, self.context(inputs, results)))

        meta: dict[str, Any] = {"kind": step.kind}
        if isinstance(step, LLMStep):
            meta.update({"task": step.task.value if step.task else "auto", "requested": step.provider})
        return NodeSpec(
            id=step.id,
            run=run,
            needs=tuple(step.needs),
            label=step.name or step.id,
            kind=step.kind,
            when=when,
            tolerate_failure=step.on_error == "continue",
            meta=meta,
        )

    async def _run_step(
        self, step: RecipeStep, context: dict[str, Any], results: Mapping[str, NodeResult]
    ) -> NodeOutcome:
        if isinstance(step, LLMStep):
            return await self._llm(step, context)
        if isinstance(step, CrossCheckStep):
            return await self._cross_check(step, context, results)
        if isinstance(step, ToolStep):
            return await self._tool(step, context)
        if isinstance(step, BrowserStep):
            return await self._browser(step, context)
        assert isinstance(step, WorkflowRunStep)
        return await self._workflow(step, context)

    @staticmethod
    def _route_detail(response: ChatResponse) -> dict[str, Any]:
        detail: dict[str, Any] = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        if response.route is not None:
            detail.update(
                {
                    "task": response.route.task.value,
                    "spillover": response.route.spillover,
                    "route": response.route.reason,
                }
            )
        return detail

    async def _llm(self, step: LLMStep, context: dict[str, Any]) -> NodeOutcome:
        prompt = self._templates.render(step.prompt, context)
        system = self._templates.render(step.system, context) if step.system else None
        response_format = None
        if step.output == "json":
            response_format = ResponseFormat(
                type="json_schema" if step.json_schema else "json_object",
                name=f"{step.id}_output",
                json_schema=step.json_schema,
            )
        request = ChatRequest(
            messages=[Message.user(prompt)],
            system=system,
            model=step.provider,
            task_hint=step.task,
            response_format=response_format,
            max_tokens=step.max_tokens,
            temperature=step.temperature,
            metadata={"recipe_step": step.id},
        )
        response = await self.router.complete(request)
        output: Any = response.text()
        if step.output == "json":
            value = extract_json(response.text())
            if value is None:
                raise StepFailedError(f"step {step.id} expected JSON output")
            if step.json_schema:
                problems = check_json_shape(value, step.json_schema)
                if problems:
                    raise StepFailedError(f"step {step.id} output does not match its schema: {'; '.join(problems)}")
            output = value
        return NodeOutcome(output=output, provider=response.provider, detail=self._route_detail(response))

    async def _cross_check(
        self, step: CrossCheckStep, context: dict[str, Any], results: Mapping[str, NodeResult]
    ) -> NodeOutcome:
        target = results[step.target]
        if target.status is not NodeStatus.SUCCEEDED:
            raise StepFailedError(f"cannot cross-check {step.target}: it did not succeed")
        question = (
            self._templates.render(step.question, context) if step.question else f"(output of step {step.target})"
        )
        answer_text = target.output if isinstance(target.output, str) else repr(target.output)
        authored = ChatResponse(
            provider=target.provider or "unknown", model="recipe", content=[TextPart(text=answer_text)]
        )
        response = await self.router.cross_check(question, authored, reviewer=step.provider)
        detail = self._route_detail(response) | {"reviewed": step.target, "author": target.provider}
        return NodeOutcome(output=response.text(), provider=response.provider, detail=detail)

    async def _tool(self, step: ToolStep, context: dict[str, Any]) -> NodeOutcome:
        if self.tools is None:
            raise StepFailedError("no tool registry is configured")
        arguments = self._templates.render_value(step.args, context)
        result = await self.tools.call(step.tool, arguments, source="recipe")
        if result.is_error:
            raise StepFailedError(result.text())
        return NodeOutcome(output=result.structured or result.text(), provider="local", detail={"tool": step.tool})

    async def _browser(self, step: BrowserStep, context: dict[str, Any]) -> NodeOutcome:
        if self.browser is None:
            raise StepFailedError("no browser is configured")
        # {{name}} placeholders for this step's params/secrets must survive Jinja rendering.
        local = {name: "{{" + name + "}}" for name in step.local_names()}
        goal = self._templates.render(step.goal, {**context, **local})
        start_url = self._templates.render(step.start_url, context) if step.start_url else None
        started = time.perf_counter()
        result = await self.browser.run_browser_task(
            goal=goal,
            start_url=start_url,
            params={k: str(v) for k, v in self._templates.render_value(step.params, context).items()},
            secrets={k: str(v) for k, v in self._templates.render_value(step.secrets, context).items()},
            max_steps=step.max_steps,
            use_cache=step.use_cache,
        )
        if not result.success:
            raise StepFailedError(result.error or "browser task failed")
        return NodeOutcome(
            output=result.result if result.result is not None else result.outputs,
            provider=f"browser:{result.source}",
            detail={
                "source": result.source,
                "workflow": result.workflow,
                "llm_calls": result.llm_calls,
                "compiled": result.compiled,
                "browser_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )

    async def _workflow(self, step: WorkflowRunStep, context: dict[str, Any]) -> NodeOutcome:
        if self.workflows is None:
            raise StepFailedError("no workflow runner is configured")
        params = {k: str(v) for k, v in self._templates.render_value(step.params, context).items()}
        result = await self.workflows.run_workflow(step.workflow, params)
        if not result.ok:
            raise StepFailedError(result.error or f"workflow {step.workflow} failed")
        return NodeOutcome(output=result.outputs, provider="compiled", detail={"workflow": step.workflow})
