"""Dashboard REST + WebSocket behaviour (Starlette TestClient runs the app in its own loop)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sub_agent_os.app import create_app
from sub_agent_os.dashboard.state import dag_runs
from sub_agent_os.runtime import Runtime
from tests.conftest import make_settings

CODE = {"model": "auto", "messages": [{"role": "user", "content": "Fix the bug in parser.py"}]}


@pytest.fixture
def client(tmp_path: Path) -> Any:
    settings = make_settings(tmp_path, {"dashboard": {"quota_refresh_s": 0.2}})
    with TestClient(create_app(settings=settings), base_url="http://127.0.0.1:8787") as test_client:
        yield test_client


def receive_until(ws: Any, predicate: Any, limit: int = 200) -> dict[str, Any]:
    for _ in range(limit):
        message = ws.receive_json()
        if predicate(message):
            return dict(message)
    raise AssertionError("expected message never arrived")


def test_index_and_static_assets(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Delegation graph" in page.text
    assert client.get("/dashboard").status_code == 200
    assert "renderGraph" in client.get("/static/app.js").text
    assert "--claude" in client.get("/static/app.css").text


def test_state_snapshot_shape(client: TestClient) -> None:
    client.post("/v1/chat/completions", json=CODE)
    state = client.get("/api/state").json()
    assert state["meta"]["mock"] is True
    assert state["meta"]["proxy_url"].endswith("/v1")
    assert [p["name"] for p in state["providers"]] == ["claude_pro", "gemini_pro", "chatgpt_free"]
    assert state["quotas"]["claude_pro"]["windows"][0]["used"] == 1
    assert state["totals"]["requests"] == 1
    assert state["routes"][-1]["provider"] == "claude_pro"
    assert any(rule["task"] == "coding" for rule in state["rules"])


def test_websocket_streams_live_events(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        first = ws.receive_json()
        assert first["type"] == "state"
        client.post("/v1/chat/completions", json=CODE)
        route = receive_until(ws, lambda m: m["type"] == "event" and m["event"]["name"] == "route.completed")
        assert route["event"]["data"]["provider"] == "claude_pro"
        quota = receive_until(ws, lambda m: m["type"] == "quotas")
        assert quota["quotas"]["claude_pro"]["windows"][0]["used"] == 1
        ws.send_json({"type": "ping"})
        receive_until(ws, lambda m: m["type"] == "pong")


def test_demo_recipe_produces_a_live_dag(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        assert client.post("/api/demo").status_code == 202
        receive_until(ws, lambda m: m["type"] == "event" and m["event"]["name"] == "dag.run_finished")
    runs = client.get("/api/state").json()["runs"]
    assert runs[0]["name"] == "demo-multi-ai-delegation"
    assert runs[0]["status"] == "succeeded"
    providers = {n["id"]: n["provider"] for n in runs[0]["nodes"]}
    assert providers["research"] == "gemini_pro"
    assert providers["implement"] == "claude_pro"


def test_run_recipe_endpoint_validates(client: TestClient) -> None:
    bad = client.post("/api/recipes/run", json={"recipe": "name: x\nsteps: []"})
    assert bad.status_code == 400
    assert "invalid recipe" in bad.json()["error"]["message"]
    good = client.post(
        "/api/recipes/run",
        json={"recipe": '{"name": "j", "steps": [{"id": "a", "kind": "llm", "prompt": "hi"}]}', "format": "json"},
    )
    assert good.status_code == 202
    assert client.post("/api/recipes/run", json={"nope": 1}).status_code == 400


def test_confirmation_flow_from_dashboard(client: TestClient) -> None:
    runtime: Runtime = client.app.state.runtime  # type: ignore[attr-defined]
    recipe = 'name: guarded\nsteps:\n  - {id: push, kind: tool, tool: shell_run, args: {command: "git push"}}'
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        client.post("/api/recipes/run", json={"recipe": recipe})
        requested = receive_until(ws, lambda m: m["type"] == "event" and m["event"]["name"] == "confirmation.requested")
        request_id = requested["event"]["data"]["request"]["id"]
        assert requested["event"]["data"]["request"]["level"] == "EXTERNAL_ACTION"
        assert client.get("/api/state").json()["confirmations"][0]["id"] == request_id
        ws.send_json({"type": "confirm", "id": request_id, "approved": False})
        receive_until(ws, lambda m: m["type"] == "event" and m["event"]["name"] == "confirmation.resolved")
        finished = receive_until(ws, lambda m: m["type"] == "event" and m["event"]["name"] == "dag.run_finished")
        assert finished["event"]["data"]["status"] == "failed"
    assert client.post(f"/api/confirmations/{request_id}", json={"approved": True}).status_code == 404
    assert runtime.guardrails.audit_log[-1].decision.decided_by == "dashboard"


def test_demo_is_refused_without_mock_providers(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.providers["claude_pro"].adapter = settings.providers["claude_pro"].adapter.model_copy()
    from sub_agent_os.core.config import CliAdapterConfig

    settings.providers["claude_pro"].adapter = CliAdapterConfig(command=["claude"])
    with TestClient(create_app(settings=settings), base_url="http://127.0.0.1") as test_client:
        assert test_client.post("/api/demo").status_code == 409


def test_dag_runs_reducer_orders_newest_first() -> None:
    from sub_agent_os.core.events import EventBus, EventKind

    bus = EventBus()
    for run in ("r1", "r2"):
        bus.publish(
            EventKind.DAG,
            "dag.run_started",
            run_id=run,
            name=run,
            nodes=[{"id": "a", "label": "a", "kind": "llm", "needs": []}],
        )
        time.sleep(0.001)
    bus.publish(EventKind.DAG, "dag.node_updated", run_id="r1", node_id="a", status="succeeded", provider="x")
    bus.publish(EventKind.DAG, "dag.run_finished", run_id="r1", status="succeeded")
    runs = dag_runs(bus.history())
    assert [r["run_id"] for r in runs] == ["r2", "r1"]
    assert runs[1]["nodes"][0]["status"] == "succeeded"
    assert runs[1]["status"] == "succeeded"
