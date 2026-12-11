"""Dashboard state, rebuilt from the bounded event history.

The browser applies the same reduction incrementally to live WebSocket events,
so ``/api/state`` (first paint / reconnect) and the live stream always agree.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from sub_agent_os import __version__
from sub_agent_os.core.events import Event, EventKind

if TYPE_CHECKING:
    from sub_agent_os.runtime import Runtime

ROUTE_EVENTS = frozenset({"route.completed", "route.failed", "route.deferred"})
TOOL_EVENTS = frozenset({"tool.completed", "tool.denied", "tool.rejected", "guardrail.decision"})


def dag_runs(events: Iterable[Event], *, limit: int = 8) -> list[dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.kind is not EventKind.DAG:
            continue
        data = event.data
        run_id = str(data.get("run_id"))
        if event.name == "dag.run_started":
            nodes = data.get("nodes") or []
            runs[run_id] = {
                "run_id": run_id,
                "name": data.get("name"),
                "meta": data.get("meta") or {},
                "status": "running",
                "started_at": event.ts,
                "finished_at": None,
                "nodes": {
                    str(n["id"]): {**n, "status": "pending", "provider": None, "preview": None, "error": None}
                    for n in nodes
                },
            }
        elif event.name == "dag.node_updated" and run_id in runs:
            node = runs[run_id]["nodes"].get(str(data.get("node_id")))
            if node is not None:
                for key in ("status", "provider", "error", "skip_reason", "preview", "duration_ms", "detail"):
                    node[key] = data.get(key)
        elif event.name == "dag.run_finished" and run_id in runs:
            runs[run_id]["status"] = data.get("status")
            runs[run_id]["finished_at"] = event.ts
    ordered = sorted(runs.values(), key=lambda run: run["started_at"], reverse=True)[:limit]
    return [{**run, "nodes": list(run["nodes"].values())} for run in ordered]


def _event(event: Event) -> dict[str, Any]:
    return {"seq": event.seq, "name": event.name, "ts": event.ts, **event.data}


def build_state(runtime: Runtime) -> dict[str, Any]:
    history = runtime.bus.history()
    limit = runtime.settings.dashboard.max_log_entries
    routes = [_event(e) for e in history if e.kind is EventKind.ROUTE and e.name in ROUTE_EVENTS][-limit:]
    browser = [_event(e) for e in history if e.kind is EventKind.BROWSER][-limit:]
    tools = [_event(e) for e in history if e.kind is EventKind.TOOL and e.name in TOOL_EVENTS][-limit:]
    workflows = [w.model_dump(mode="json") for w in runtime.workflows.list()]
    server = runtime.settings.server
    base = f"http://{server.host}:{server.port}"
    completed = [r for r in routes if r["name"] == "route.completed"]
    return {
        "meta": {
            "version": __version__,
            "mock": runtime.mock_mode,
            "proxy_url": f"{base}/v1",
            "anthropic_base_url": base,
            "refresh_s": runtime.settings.dashboard.quota_refresh_s,
            "server_time": runtime.clock.now(),
        },
        "providers": runtime.router.provider_info(),
        "quotas": {name: status.model_dump(mode="json") for name, status in runtime.quota.snapshot().items()},
        "rules": runtime.router.rules_table(),
        "runs": dag_runs(history),
        "routes": routes,
        "browser": browser,
        "tools": tools,
        "workflows": workflows,
        "confirmations": [request.model_dump(mode="json") for request in runtime.confirmations.pending()],
        "totals": {
            "requests": len(completed),
            "spillovers": sum(1 for r in completed if r.get("spillover")),
            "llm_calls_saved": sum(int(w.get("llm_calls_saved") or 0) for w in workflows),
        },
    }
