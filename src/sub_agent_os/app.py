"""FastAPI application: OpenAI/Anthropic-compatible proxy + control dashboard in one process."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from sub_agent_os import __version__
from sub_agent_os.core.config import Settings, load_settings
from sub_agent_os.dashboard.security import LocalOriginGuard
from sub_agent_os.dashboard.server import STATIC_DIR, build_dashboard_router
from sub_agent_os.gateway.server import build_gateway_router
from sub_agent_os.runtime import Runtime


def proxy_token(settings: Settings) -> str | None:
    env_name = settings.server.auth_token_env
    return os.environ.get(env_name) or None if env_name else None


def create_app(runtime: Runtime | None = None, *, settings: Settings | None = None, mock: bool = False) -> FastAPI:
    """Build the app. A runtime passed in stays owned by the caller (not closed on shutdown)."""
    owned = runtime is None
    rt = runtime or Runtime(settings or load_settings(mock=mock))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owned:
                await rt.aclose()

    app = FastAPI(
        title="sub-agent-os",
        version=__version__,
        summary="Tier-aware multi-AI subscription orchestrator",
        lifespan=lifespan,
    )
    token = proxy_token(rt.settings)
    app.add_middleware(
        LocalOriginGuard,
        allowed_hosts=rt.settings.server.allowed_hosts,
        allowed_origins=rt.settings.server.allowed_origins,
    )
    app.include_router(build_gateway_router(rt.router, auth_token=token, clock=rt.clock))
    app.include_router(build_dashboard_router(rt, auth_token=token))
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.state.runtime = rt
    return app
