"""Async DAG executor with live trace events.

Independent nodes run concurrently (bounded by ``max_concurrency``). A node
runs once all of its dependencies have finished; if one of them *failed* it is
skipped ("upstream failed"). With ``fail_fast`` the first failure stops new
nodes from starting. Every transition is published as a ``dag`` event, which is
what the dashboard renders as the live delegation graph.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from sub_agent_os.core.errors import RecipeValidationError
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import new_id


class NodeStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class NodeResult(BaseModel):
    id: str
    label: str
    kind: str
    needs: list[str] = Field(default_factory=list)
    status: NodeStatus = NodeStatus.PENDING
    output: Any = None
    provider: str | None = None
    error: str | None = None
    skip_reason: str | None = None
    tolerate_failure: bool = False
    started_at: float | None = None
    finished_at: float | None = None
    detail: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        if self.started_at is None or self.finished_at is None:
            return None
        return (self.finished_at - self.started_at) * 1000

    @property
    def done(self) -> bool:
        return self.status in (NodeStatus.SUCCEEDED, NodeStatus.FAILED, NodeStatus.SKIPPED)


@dataclass
class NodeOutcome:
    output: Any = None
    provider: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


NodeRunner = Callable[[Mapping[str, NodeResult]], Awaitable[NodeOutcome]]
NodeCondition = Callable[[Mapping[str, NodeResult]], bool]


@dataclass
class NodeSpec:
    id: str
    run: NodeRunner
    needs: tuple[str, ...] = ()
    label: str = ""
    kind: str = "task"
    when: NodeCondition | None = None
    tolerate_failure: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class DagRunResult(BaseModel):
    run_id: str
    name: str
    status: Literal["succeeded", "failed"]
    nodes: dict[str, NodeResult]
    started_at: float
    finished_at: float

    @property
    def duration_ms(self) -> float:
        return (self.finished_at - self.started_at) * 1000


def topological_order(nodes: Sequence[tuple[str, Sequence[str]]]) -> list[str]:
    """Kahn's algorithm over ``(id, needs)`` pairs; raises on unknown deps and cycles."""
    ids = [node_id for node_id, _ in nodes]
    if len(ids) != len(set(ids)):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        raise RecipeValidationError(f"duplicate step ids: {', '.join(duplicates)}")
    needs = {node_id: list(deps) for node_id, deps in nodes}
    for node_id, deps in needs.items():
        for dep in deps:
            if dep not in needs:
                raise RecipeValidationError(f"step {node_id!r} needs unknown step {dep!r}")
            if dep == node_id:
                raise RecipeValidationError(f"step {node_id!r} depends on itself")
    remaining = {node_id: set(deps) for node_id, deps in needs.items()}
    order: list[str] = []
    ready = [node_id for node_id in ids if not remaining[node_id]]
    while ready:
        current = ready.pop(0)
        order.append(current)
        for node_id in ids:
            if current in remaining[node_id]:
                remaining[node_id].discard(current)
                if not remaining[node_id] and node_id not in order and node_id not in ready:
                    ready.append(node_id)
    if len(order) != len(ids):
        cycle = sorted(node_id for node_id in ids if node_id not in order)
        raise RecipeValidationError(f"dependency cycle between steps: {', '.join(cycle)}")
    return order


def ancestors(node_id: str, needs: Mapping[str, Sequence[str]]) -> set[str]:
    found: set[str] = set()
    stack = list(needs.get(node_id, ()))
    while stack:
        current = stack.pop()
        if current not in found:
            found.add(current)
            stack.extend(needs.get(current, ()))
    return found


def _preview(value: Any, limit: int = 280) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class DagExecutor:
    def __init__(self, *, bus: EventBus | None = None, max_concurrency: int = 4) -> None:
        self._bus = bus
        self._max_concurrency = max(1, max_concurrency)

    async def run(
        self,
        name: str,
        specs: Sequence[NodeSpec],
        *,
        fail_fast: bool = True,
        run_id: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> DagRunResult:
        order = topological_order([(s.id, s.needs) for s in specs])
        by_id = {spec.id: spec for spec in specs}
        results = {
            spec.id: NodeResult(
                id=spec.id,
                label=spec.label or spec.id,
                kind=spec.kind,
                needs=list(spec.needs),
                tolerate_failure=spec.tolerate_failure,
                detail=dict(spec.meta),
            )
            for spec in specs
        }
        run = run_id or new_id("run")
        started = time.time()
        self._publish(
            "dag.run_started",
            run_id=run,
            name=name,
            meta=dict(meta or {}),
            nodes=[
                {"id": r.id, "label": r.label, "kind": r.kind, "needs": r.needs, "meta": r.detail}
                for r in results.values()
            ],
        )
        semaphore = asyncio.Semaphore(self._max_concurrency)
        running: dict[str, asyncio.Task[None]] = {}
        aborted = False

        async def execute(spec: NodeSpec) -> None:
            result = results[spec.id]
            async with semaphore:
                result.status = NodeStatus.RUNNING
                result.started_at = time.time()
                self._node_event(run, result)
                try:
                    outcome = await spec.run(results)
                except Exception as exc:
                    result.status = NodeStatus.FAILED
                    result.error = f"{type(exc).__name__}: {exc}"
                else:
                    result.status = NodeStatus.SUCCEEDED
                    result.output = outcome.output
                    result.provider = outcome.provider
                    result.detail.update(outcome.detail)
                finally:
                    result.finished_at = time.time()
                self._node_event(run, result)

        def blocking_failure() -> bool:
            return any(r.status is NodeStatus.FAILED and not r.tolerate_failure for r in results.values())

        while True:
            if fail_fast and blocking_failure() and not aborted:
                aborted = True
                for result in results.values():
                    if result.status is NodeStatus.PENDING:
                        self._skip(run, result, "run aborted after a failure")
            for node_id in order:
                result = results[node_id]
                if result.status is not NodeStatus.PENDING or node_id in running:
                    continue
                deps = [results[d] for d in by_id[node_id].needs]
                if not all(d.done for d in deps):
                    continue
                failed = [d.id for d in deps if d.status is NodeStatus.FAILED and not d.tolerate_failure]
                upstream_skipped = [
                    d.id for d in deps if d.status is NodeStatus.SKIPPED and d.skip_reason != "condition is false"
                ]
                if failed or upstream_skipped:
                    self._skip(run, result, f"upstream {', '.join(failed or upstream_skipped)} did not succeed")
                    continue
                condition = by_id[node_id].when
                if condition is not None:
                    try:
                        go = condition(results)
                    except Exception as exc:
                        result.status = NodeStatus.FAILED
                        result.error = f"condition failed: {exc}"
                        result.finished_at = time.time()
                        self._node_event(run, result)
                        continue
                    if not go:
                        self._skip(run, result, "condition is false")
                        continue
                running[node_id] = asyncio.create_task(execute(by_id[node_id]))
            if not running:
                # Topological iteration settles every node whose dependencies are settled
                # within one pass, so anything still pending here can never run.
                for result in results.values():
                    if result.status is NodeStatus.PENDING:
                        self._skip(run, result, "unschedulable")
                break
            done, _ = await asyncio.wait(running.values(), return_when=asyncio.FIRST_COMPLETED)
            for node_id, task in list(running.items()):
                if task in done:
                    del running[node_id]
                    task.result()

        status: Literal["succeeded", "failed"] = "failed" if blocking_failure() else "succeeded"
        finished = time.time()
        self._publish(
            "dag.run_finished",
            run_id=run,
            name=name,
            status=status,
            duration_ms=round((finished - started) * 1000, 1),
        )
        return DagRunResult(
            run_id=run, name=name, status=status, nodes=results, started_at=started, finished_at=finished
        )

    def _skip(self, run_id: str, result: NodeResult, reason: str) -> None:
        result.status = NodeStatus.SKIPPED
        result.skip_reason = reason
        result.finished_at = time.time()
        self._node_event(run_id, result)

    def _node_event(self, run_id: str, result: NodeResult) -> None:
        self._publish(
            "dag.node_updated",
            run_id=run_id,
            node_id=result.id,
            status=result.status.value,
            provider=result.provider,
            error=result.error,
            skip_reason=result.skip_reason,
            preview=_preview(result.output),
            duration_ms=round(result.duration_ms, 1) if result.duration_ms is not None else None,
            detail={k: v for k, v in result.detail.items() if isinstance(v, (str, int, float, bool)) or v is None},
        )

    def _publish(self, name: str, /, **data: Any) -> None:
        if self._bus is not None:
            self._bus.publish(EventKind.DAG, name, **data)
