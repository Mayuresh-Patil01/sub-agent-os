"""Dashboard HTTP + WebSocket endpoints.

* ``GET /`` - the single-page dark-mode control room (static, no CDN).
* ``GET /api/state`` - full state snapshot (first paint, reconnects).
* ``WS  /ws`` - live events, periodic quota refreshes; accepts confirmations.
* ``POST /api/confirmations/{id}`` - approve / deny a guarded action.
* ``POST /api/recipes/run`` - run a YAML/JSON recipe in the background.
* ``POST /api/demo`` - run the bundled demo recipe (mock providers only).
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from sub_agent_os.core.errors import RecipeValidationError
from sub_agent_os.dashboard.state import build_state
from sub_agent_os.orchestrator.recipes import parse_recipe

if TYPE_CHECKING:
    from sub_agent_os.runtime import Runtime

STATIC_DIR = Path(__file__).parent / "static"


def demo_recipe_text() -> str:
    return resources.files("sub_agent_os.dashboard").joinpath("demo_recipe.yaml").read_text("utf-8")


def _supplied_token(headers: Any, query: Any) -> str:
    authorization = str(headers.get("authorization", ""))
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return str(headers.get("x-api-key", "") or query.get("token", "") or "")


def build_dashboard_router(runtime: Runtime, *, auth_token: str | None = None) -> APIRouter:
    api = APIRouter()
    index_html = (STATIC_DIR / "index.html").read_text("utf-8")

    def allowed(headers: Any, query: Any) -> bool:
        if not auth_token:
            return True
        supplied = _supplied_token(headers, query)
        return bool(supplied) and secrets.compare_digest(supplied, auth_token)

    def denied() -> JSONResponse:
        return JSONResponse({"error": {"type": "authentication_error", "message": "missing or invalid token"}}, 401)

    @api.get("/", include_in_schema=False)
    @api.get("/dashboard", include_in_schema=False)
    async def index() -> HTMLResponse:
        return HTMLResponse(index_html)

    @api.get("/api/state", response_model=None)
    async def state(request: Request) -> Response:
        if not allowed(request.headers, request.query_params):
            return denied()
        return JSONResponse(build_state(runtime))

    @api.post("/api/confirmations/{request_id}", response_model=None)
    async def confirm(request_id: str, request: Request) -> Response:
        if not allowed(request.headers, request.query_params):
            return denied()
        try:
            body = await request.json()
        except ValueError:
            body = {}
        approved = bool(body.get("approved")) if isinstance(body, dict) else False
        reason = str(body.get("reason", "")) if isinstance(body, dict) else ""
        if not runtime.confirmations.resolve(request_id, approved, reason=reason, decided_by="dashboard"):
            return JSONResponse({"error": {"type": "not_found", "message": "no such pending confirmation"}}, 404)
        return JSONResponse({"id": request_id, "approved": approved})

    async def start_recipe(text: str, fmt: str, inputs: dict[str, Any]) -> Response:
        try:
            recipe = parse_recipe(text, fmt="json" if fmt == "json" else "yaml", origin="dashboard")
        except RecipeValidationError as exc:
            return JSONResponse({"error": {"type": "invalid_recipe", "message": str(exc)}}, 400)
        task = runtime.spawn(runtime.recipes.run(recipe, inputs))
        return JSONResponse({"started": True, "recipe": recipe.name, "task": task.get_name()}, 202)

    @api.post("/api/recipes/run", response_model=None)
    async def run_recipe(request: Request) -> Response:
        if not allowed(request.headers, request.query_params):
            return denied()
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": {"type": "invalid_request", "message": "body must be JSON"}}, 400)
        if not isinstance(body, dict) or not isinstance(body.get("recipe"), str):
            return JSONResponse({"error": {"type": "invalid_request", "message": "'recipe' text is required"}}, 400)
        inputs = body.get("inputs") if isinstance(body.get("inputs"), dict) else {}
        return await start_recipe(body["recipe"], str(body.get("format", "yaml")), inputs or {})

    @api.post("/api/demo", response_model=None)
    async def demo(request: Request) -> Response:
        if not allowed(request.headers, request.query_params):
            return denied()
        if not runtime.mock_mode:
            return JSONResponse(
                {"error": {"type": "conflict", "message": "the demo runs on mock providers; start with --mock"}}, 409
            )
        return await start_recipe(demo_recipe_text(), "yaml", {})

    @api.websocket("/ws")
    async def live(websocket: WebSocket) -> None:
        if not allowed(websocket.headers, websocket.query_params):
            await websocket.close(code=1008, reason="missing or invalid token")
            return
        await websocket.accept()
        subscription = runtime.bus.subscribe(maxsize=2000)
        refresh = runtime.settings.dashboard.quota_refresh_s

        async def pump_events() -> None:
            while True:
                event = await subscription.get()
                await websocket.send_json({"type": "event", "event": event.model_dump(mode="json")})

        async def pump_quotas() -> None:
            while True:
                await asyncio.sleep(refresh)
                snapshot = runtime.quota.snapshot()
                await websocket.send_json(
                    {
                        "type": "quotas",
                        "server_time": runtime.clock.now(),
                        "quotas": {name: status.model_dump(mode="json") for name, status in snapshot.items()},
                    }
                )

        async def receive() -> None:
            while True:
                message = await websocket.receive_json()
                if not isinstance(message, dict):
                    continue
                if message.get("type") == "confirm":
                    runtime.confirmations.resolve(
                        str(message.get("id")), bool(message.get("approved")), decided_by="dashboard"
                    )
                elif message.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})

        tasks: list[asyncio.Task[None]] = []
        try:
            await websocket.send_json({"type": "state", "state": build_state(runtime)})
            tasks = [asyncio.create_task(c) for c in (pump_events(), pump_quotas(), receive())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                with contextlib.suppress(WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
                    task.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            subscription.close()

    return api
