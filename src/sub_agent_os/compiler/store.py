"""Compiled-workflow store, runners and the deterministic task cache.

Layout under ``<data_dir>/workflows``::

    index.json                 metadata + run statistics for every workflow
    <slug>/trace.json          the recorded trace
    <slug>/workflow.py         the generated script

:class:`CachedTaskExecutor` is the quota saver: for a goal it has seen before
it replays the compiled script (zero LLM calls); on a miss - or when a replay
fails because the site changed - it runs the LLM agent with recording on and
(re)compiles the result.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from playwright.async_api import Page
from pydantic import BaseModel, Field, TypeAdapter

from sub_agent_os.browser_agent.agent import BrowserAgent, Planner
from sub_agent_os.compiler.codegen import WorkflowCompiler
from sub_agent_os.compiler.recorder import WorkflowRecorder
from sub_agent_os.compiler.trace import (
    WorkflowParam,
    WorkflowTrace,
    fill_placeholders,
    slugify,
    task_signature,
)
from sub_agent_os.core.errors import WorkflowRunError
from sub_agent_os.core.events import EventBus, EventKind

ToolCaller = Callable[[str, dict[str, Any]], Awaitable[Any]]


class CompiledWorkflow(BaseModel):
    name: str
    slug: str
    signature: str
    goal: str
    start_url: str | None = None
    steps: int
    params: list[WorkflowParam] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    llm_calls_per_run: int = 0
    created_at: float = Field(default_factory=time.time)
    runs: int = 0
    failures: int = 0
    llm_calls_saved: int = 0
    last_run_at: float | None = None
    last_status: str | None = None
    stale: bool = False
    stale_reason: str | None = None
    script_path: str
    trace_path: str


_INDEX = TypeAdapter(list[CompiledWorkflow])


class WorkflowStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"
        self._lock = threading.Lock()

    def _read(self) -> list[CompiledWorkflow]:
        if not self._index_path.exists():
            return []
        try:
            return _INDEX.validate_json(self._index_path.read_bytes())
        except ValueError:
            return []

    def _write(self, entries: list[CompiledWorkflow]) -> None:
        temp = self._index_path.with_suffix(".json.tmp")
        temp.write_bytes(_INDEX.dump_json(entries, indent=2))
        os.replace(temp, self._index_path)

    def save(self, trace: WorkflowTrace, script: str) -> CompiledWorkflow:
        slug = slugify(trace.name)
        folder = self.root / slug
        folder.mkdir(parents=True, exist_ok=True)
        trace_path, script_path = folder / "trace.json", folder / "workflow.py"
        trace_path.write_text(trace.model_dump_json(indent=2), "utf-8")
        script_path.write_text(script, "utf-8")
        script_path.chmod(0o755)
        workflow = CompiledWorkflow(
            name=trace.name,
            slug=slug,
            signature=trace.signature or task_signature(trace.goal, trace.start_url),
            goal=trace.goal,
            start_url=trace.start_url,
            steps=len(trace.steps),
            params=trace.params,
            outputs=trace.outputs,
            llm_calls_per_run=trace.llm_calls,
            script_path=str(script_path),
            trace_path=str(trace_path),
        )
        with self._lock:
            entries = [e for e in self._read() if e.name != trace.name and e.slug != slug]
            entries.append(workflow)
            self._write(entries)
        return workflow

    def list(self) -> list[CompiledWorkflow]:
        with self._lock:
            return sorted(self._read(), key=lambda e: e.created_at, reverse=True)

    def get(self, name: str) -> CompiledWorkflow | None:
        return next((e for e in self.list() if e.name == name or e.slug == name), None)

    def find(self, *, goal: str, start_url: str | None) -> CompiledWorkflow | None:
        signature = task_signature(goal, start_url)
        return next((e for e in self.list() if e.signature == signature and not e.stale), None)

    def load_trace(self, name: str) -> WorkflowTrace:
        workflow = self.get(name)
        if workflow is None:
            raise WorkflowRunError(f"unknown workflow {name!r}")
        return WorkflowTrace.model_validate_json(Path(workflow.trace_path).read_bytes())

    def _update(self, name: str, mutate: Callable[[CompiledWorkflow], None]) -> CompiledWorkflow:
        with self._lock:
            entries = self._read()
            for entry in entries:
                if entry.name == name or entry.slug == name:
                    mutate(entry)
                    self._write(entries)
                    return entry
        raise WorkflowRunError(f"unknown workflow {name!r}")

    def record_run(self, name: str, *, ok: bool) -> CompiledWorkflow:
        def apply(entry: CompiledWorkflow) -> None:
            entry.runs += 1
            entry.last_run_at = time.time()
            entry.last_status = "ok" if ok else "failed"
            if ok:
                entry.llm_calls_saved += entry.llm_calls_per_run
            else:
                entry.failures += 1

        return self._update(name, apply)

    def mark_stale(self, name: str, reason: str) -> CompiledWorkflow:
        def apply(entry: CompiledWorkflow) -> None:
            entry.stale = True
            entry.stale_reason = reason[:300]

        return self._update(name, apply)

    def delete(self, name: str) -> bool:
        with self._lock:
            entries = self._read()
            kept = [e for e in entries if e.name != name and e.slug != name]
            if len(kept) == len(entries):
                return False
            self._write(kept)
            return True


class WorkflowRunResult(BaseModel):
    ok: bool
    workflow: str
    outputs: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
    duration_s: float = 0.0
    returncode: int | None = None
    stderr_tail: str = ""


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


class WorkflowRunner:
    """Replays compiled workflows either as subprocesses or inside an existing page."""

    def __init__(
        self,
        *,
        python: str = sys.executable,
        default_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
        timeout_ms: int = 15_000,
    ) -> None:
        self.python = python
        self.default_args = list(default_args)
        self.env = dict(env or {})
        self.timeout_s = timeout_s
        self.timeout_ms = timeout_ms
        self._modules: dict[tuple[str, float], ModuleType] = {}

    def _split_params(self, workflow: CompiledWorkflow, params: Mapping[str, str]) -> tuple[list[str], dict[str, str]]:
        argv: list[str] = []
        env: dict[str, str] = {}
        for param in workflow.params:
            if param.name not in params:
                continue
            if param.secret:
                env[f"SUBAGENT_SECRET_{param.name.upper()}"] = params[param.name]
            else:
                argv += [_flag(param.name), params[param.name]]
        return argv, env

    async def run_subprocess(
        self,
        workflow: CompiledWorkflow,
        params: Mapping[str, str] | None = None,
        *,
        extra_args: Sequence[str] = (),
        timeout_s: float | None = None,
    ) -> WorkflowRunResult:
        argv, secret_env = self._split_params(workflow, params or {})
        command = [self.python, workflow.script_path, *argv, *self.default_args, *extra_args]
        started = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, **self.env, **secret_env},
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_s or self.timeout_s)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            return WorkflowRunResult(ok=False, workflow=workflow.name, error="workflow timed out", returncode=None)
        duration = time.monotonic() - started
        report: dict[str, Any] = {}
        for line in reversed(stdout.decode("utf-8", errors="replace").splitlines()):
            with contextlib.suppress(json.JSONDecodeError):
                candidate = json.loads(line)
                if isinstance(candidate, dict) and "ok" in candidate:
                    report = candidate
                    break
        outputs = report.get("outputs") if isinstance(report.get("outputs"), dict) else {}
        return WorkflowRunResult(
            ok=bool(report.get("ok")) and process.returncode == 0,
            workflow=workflow.name,
            outputs={str(k): str(v) for k, v in (outputs or {}).items()},
            error=None if report.get("ok") else str(report.get("error") or "workflow produced no result"),
            duration_s=round(duration, 3),
            returncode=process.returncode,
            stderr_tail=stderr.decode("utf-8", errors="replace")[-2000:],
        )

    def load_module(self, workflow: CompiledWorkflow) -> ModuleType:
        path = Path(workflow.script_path)
        key = (str(path), path.stat().st_mtime)
        if key not in self._modules:
            spec = importlib.util.spec_from_file_location(f"subagent_workflow_{workflow.slug.replace('-', '_')}", path)
            if spec is None or spec.loader is None:
                raise WorkflowRunError(f"cannot load {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._modules[key] = module
        return self._modules[key]

    async def run_in_page(
        self,
        workflow: CompiledWorkflow,
        page: Page,
        params: Mapping[str, str] | None = None,
        *,
        call_tool: ToolCaller | None = None,
    ) -> WorkflowRunResult:
        values = dict(params or {})
        missing = [p.name for p in workflow.params if p.name not in values and p.default is None]
        if missing:
            return WorkflowRunResult(ok=False, workflow=workflow.name, error=f"missing parameters: {missing}")
        for param in workflow.params:
            if param.name not in values and param.default is not None:
                values[param.name] = param.default
        started = time.monotonic()
        try:
            module = self.load_module(workflow)
            outputs = await module.run_steps(page, values, timeout_ms=self.timeout_ms, call_tool=call_tool)
        except Exception as exc:
            return WorkflowRunResult(
                ok=False,
                workflow=workflow.name,
                error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:300] if str(exc) else ''}",
                duration_s=round(time.monotonic() - started, 3),
            )
        return WorkflowRunResult(
            ok=True,
            workflow=workflow.name,
            outputs={str(k): str(v) for k, v in dict(outputs).items()},
            duration_s=round(time.monotonic() - started, 3),
        )


class CachedRunResult(BaseModel):
    goal: str
    source: Literal["cache", "agent"]
    success: bool
    result: str | None = None  # last extracted value (identical for agent runs and replays)
    summary: str | None = None  # the planner's own closing text (agent runs only)
    outputs: dict[str, str] = Field(default_factory=dict)
    workflow: str | None = None
    compiled: bool = False
    llm_calls: int = 0
    error: str | None = None
    fallback_reason: str | None = None


AgentFactory = Callable[[], Awaitable[BrowserAgent]]
PlannerFactory = Callable[[], Planner]


class CachedTaskExecutor:
    def __init__(
        self,
        *,
        store: WorkflowStore,
        agent_factory: AgentFactory,
        planner_factory: PlannerFactory,
        compiler: WorkflowCompiler | None = None,
        runner: WorkflowRunner | None = None,
        bus: EventBus | None = None,
        call_tool: ToolCaller | None = None,
    ) -> None:
        self.store = store
        self._agent_factory = agent_factory
        self._planner_factory = planner_factory
        self.compiler = compiler or WorkflowCompiler()
        self.runner = runner or WorkflowRunner()
        self._bus = bus
        self._call_tool = call_tool

    async def run(
        self,
        goal: str,
        *,
        start_url: str | None = None,
        params: Mapping[str, str] | None = None,
        secrets: Mapping[str, str] | None = None,
        name: str | None = None,
        use_cache: bool = True,
        max_steps: int = 20,
    ) -> CachedRunResult:
        values = dict(params or {})
        secret_values = dict(secrets or {})
        fallback: str | None = None
        cached = self.store.find(goal=goal, start_url=start_url) if use_cache else None
        if cached is not None:
            agent = await self._agent_factory()
            page = await agent.session.page()
            replay_params = {**values, **secret_values}
            if start_url:
                replay_params["start_url"] = start_url
            replay = await self.runner.run_in_page(cached, page, replay_params, call_tool=self._call_tool)
            agent.session.remember(page.url)
            self.store.record_run(cached.name, ok=replay.ok)
            if replay.ok:
                self._publish(
                    "workflow.cache_hit",
                    workflow=cached.name,
                    llm_calls_saved=cached.llm_calls_per_run,
                    duration_s=replay.duration_s,
                )
                last = next(reversed(replay.outputs.values()), None) if replay.outputs else None
                return CachedRunResult(
                    goal=goal, source="cache", success=True, result=last, outputs=replay.outputs, workflow=cached.name
                )
            fallback = f"compiled workflow failed: {replay.error}"
            self.store.mark_stale(cached.name, replay.error or "replay failed")
            self._publish("workflow.cache_stale", workflow=cached.name, error=replay.error)

        agent = await self._agent_factory()
        planner = self._planner_factory()
        recorder = WorkflowRecorder()
        workflow_name = name or (cached.name if cached else f"{goal[:48]} [{task_signature(goal, start_url)[:6]}]")
        recorder.start(
            name=workflow_name,
            goal=goal,
            start_url=start_url,
            params={**values, **secret_values},
            secret_names=secret_values.keys(),
        )
        agent.recorder = recorder
        previous_secrets = agent.secrets
        agent.secrets = secret_values
        try:
            run = await agent.run(fill_placeholders(goal, values), planner, start_url=start_url, max_steps=max_steps)
        finally:
            agent.recorder = None
            agent.secrets = previous_secrets
        trace = recorder.finish(success=run.success, llm_calls=run.llm_calls)
        compiled = False
        if trace is not None:
            script = self.compiler.compile(trace)
            saved = self.store.save(trace, script)
            compiled = True
            self._publish("workflow.compiled", workflow=saved.name, steps=saved.steps, llm_calls=run.llm_calls)
        last_output = next(reversed(run.outputs.values()), None) if run.outputs else None
        return CachedRunResult(
            goal=goal,
            source="agent",
            success=run.success,
            result=last_output if last_output is not None else run.result,
            summary=run.result,
            outputs=run.outputs,
            workflow=workflow_name if compiled else None,
            compiled=compiled,
            llm_calls=run.llm_calls,
            error=run.error,
            fallback_reason=fallback,
        )

    def _publish(self, name: str, /, **data: Any) -> None:
        if self._bus is not None:
            self._bus.publish(EventKind.WORKFLOW, name, **data)
