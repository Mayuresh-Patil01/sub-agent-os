"""OpenAI- and Anthropic-compatible local proxy endpoints.

Point any OpenAI SDK at ``http://127.0.0.1:8787/v1`` or any Anthropic SDK /
Claude Code at ``http://127.0.0.1:8787`` (``ANTHROPIC_BASE_URL``). Use the
model ``auto`` (or any vendor model id) for tier-aware routing, ``auto:<task>``
to force a task class, or a provider alias (``claude-pro``, ``gemini-pro``,
``chatgpt-free``) to pin a provider.
"""

from __future__ import annotations

import json
import math
import secrets
from collections.abc import AsyncIterator, Iterator
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.errors import (
    AllProvidersFailedError,
    InvalidRequestError,
    NoRouteError,
    ProviderError,
    TranslationError,
)
from sub_agent_os.core.models import ChatResponse
from sub_agent_os.core.tokens import estimate_request_tokens
from sub_agent_os.gateway.router import TierAwareRouter
from sub_agent_os.gateway.translate import anthropic as anthropic_wire
from sub_agent_os.gateway.translate import openai as openai_wire

Flavor = Literal["openai", "anthropic"]
TASK_HEADER = "x-subagent-task"


def _header_safe(value: str, limit: int = 240) -> str:
    return value.encode("ascii", "replace").decode("ascii")[:limit]


def route_headers(response: ChatResponse) -> dict[str, str]:
    headers = {"x-subagent-provider": response.provider}
    if response.route is not None:
        headers["x-subagent-task"] = response.route.task.value
        headers["x-subagent-spillover"] = "true" if response.route.spillover else "false"
        headers["x-subagent-route-reason"] = _header_safe(response.route.reason)
    return headers


def error_response(
    flavor: Flavor, status: int, message: str, *, headers: dict[str, str] | None = None
) -> JSONResponse:
    openai_types = {400: "invalid_request_error", 401: "authentication_error", 429: "rate_limit_error"}
    anthropic_types = {
        400: "invalid_request_error",
        401: "authentication_error",
        429: "rate_limit_error",
        502: "api_error",
        503: "overloaded_error",
    }
    if flavor == "anthropic":
        body = anthropic_wire.error_body(message, error_type=anthropic_types.get(status, "api_error"))
    else:
        body = openai_wire.error_body(message, error_type=openai_types.get(status, "api_error"))
    return JSONResponse(body, status_code=status, headers=headers)


def exception_response(flavor: Flavor, exc: Exception, clock: Clock) -> JSONResponse:
    if isinstance(exc, (TranslationError, InvalidRequestError)):
        return error_response(flavor, 400, str(exc))
    if isinstance(exc, NoRouteError):
        headers: dict[str, str] = {}
        if exc.retry_at is not None:
            headers["retry-after"] = str(max(1, math.ceil(exc.retry_at - clock.now())))
        return error_response(flavor, 429, str(exc), headers=headers)
    if isinstance(exc, AllProvidersFailedError):
        detail = "; ".join(f"{p}: {d}" for p, d in exc.attempts)
        return error_response(flavor, 502, f"{exc} ({detail})")
    if isinstance(exc, ProviderError):
        return error_response(flavor, 502, str(exc))
    return error_response(flavor, 500, f"internal error: {type(exc).__name__}")


async def _aiter(chunks: Iterator[str]) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


async def _json_body(request: Request) -> Any:
    raw = await request.body()
    try:
        return json.loads(raw or b"null")
    except json.JSONDecodeError as exc:
        raise TranslationError(f"request body is not valid JSON: {exc.msg}") from exc


def build_gateway_router(
    router: TierAwareRouter, *, auth_token: str | None = None, clock: Clock | None = None
) -> APIRouter:
    api = APIRouter()
    the_clock: Clock = clock or SystemClock()

    def authorized(request: Request) -> bool:
        if not auth_token:
            return True
        supplied = request.headers.get("x-api-key", "")
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            supplied = supplied or authorization[7:].strip()
        return bool(supplied) and secrets.compare_digest(supplied, auth_token)

    def unauthorized(flavor: Flavor) -> JSONResponse:
        return error_response(flavor, 401, "missing or invalid proxy token")

    @api.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request) -> Response:
        if not authorized(request):
            return unauthorized("openai")
        try:
            parsed = openai_wire.parse_request(await _json_body(request), task_header=request.headers.get(TASK_HEADER))
            response = await router.complete(parsed.request)
        except Exception as exc:
            return exception_response("openai", exc, the_clock)
        headers = route_headers(response)
        if parsed.stream:
            stream = openai_wire.stream_response(response, include_usage=parsed.include_usage)
            return StreamingResponse(_aiter(stream), media_type="text/event-stream", headers=headers)
        return JSONResponse(openai_wire.render_response(response), headers=headers)

    @api.post("/v1/messages", response_model=None)
    async def messages(request: Request) -> Response:
        if not authorized(request):
            return unauthorized("anthropic")
        try:
            parsed = anthropic_wire.parse_request(
                await _json_body(request), task_header=request.headers.get(TASK_HEADER)
            )
            response = await router.complete(parsed.request)
        except Exception as exc:
            return exception_response("anthropic", exc, the_clock)
        headers = route_headers(response)
        if parsed.stream:
            return StreamingResponse(
                _aiter(anthropic_wire.stream_response(response)), media_type="text/event-stream", headers=headers
            )
        return JSONResponse(anthropic_wire.render_response(response), headers=headers)

    @api.post("/v1/messages/count_tokens", response_model=None)
    async def count_tokens(request: Request) -> Response:
        if not authorized(request):
            return unauthorized("anthropic")
        try:
            parsed = anthropic_wire.parse_request(await _json_body(request))
        except TranslationError as exc:
            return error_response("anthropic", 400, str(exc))
        return JSONResponse({"input_tokens": estimate_request_tokens(parsed.request)})

    @api.get("/v1/models", response_model=None)
    async def models(request: Request) -> Response:
        if not authorized(request):
            return unauthorized("anthropic" if request.headers.get("anthropic-version") else "openai")
        names = router.model_names()
        if request.headers.get("anthropic-version"):
            data = [
                {"type": "model", "id": name, "display_name": name, "created_at": "2026-01-01T00:00:00Z"}
                for name in names
            ]
            return JSONResponse({"data": data, "has_more": False, "first_id": names[0], "last_id": names[-1]})
        return JSONResponse(
            {
                "object": "list",
                "data": [{"id": n, "object": "model", "created": 0, "owned_by": "sub-agent-os"} for n in names],
            }
        )

    @api.post("/v1/route", response_model=None)
    async def dry_run(request: Request) -> Response:
        """Explain how a (OpenAI-format) request would be routed, without sending it."""
        if not authorized(request):
            return unauthorized("openai")
        try:
            parsed = openai_wire.parse_request(await _json_body(request), task_header=request.headers.get(TASK_HEADER))
            decision = router.decide(parsed.request)
        except Exception as exc:
            return exception_response("openai", exc, the_clock)
        return JSONResponse(decision.model_dump(mode="json"))

    @api.get("/v1/quotas", response_model=None)
    async def quotas(request: Request) -> Response:
        if not authorized(request):
            return unauthorized("openai")
        snapshot = router.quota.snapshot()
        return JSONResponse({name: status.model_dump(mode="json") for name, status in snapshot.items()})

    @api.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "providers": [p["name"] for p in router.provider_info()]}

    return api
