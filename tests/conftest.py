"""Shared fixtures: deterministic clocks, mock runtimes and a local website for Playwright."""

from __future__ import annotations

import asyncio
import functools
import http.server
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.core.clock import FakeClock
from sub_agent_os.core.config import Settings, deep_merge, load_settings
from sub_agent_os.core.events import EventBus
from sub_agent_os.desktop_mcp.guardrails import ConfirmationHook
from sub_agent_os.gateway.providers.mock import MockProvider
from sub_agent_os.runtime import Runtime

FIXTURES = Path(__file__).parent / "fixtures"
SITE = FIXTURES / "site"


def make_settings(
    tmp_path: Path, overrides: dict[str, Any] | None = None, *, realistic_spacing: bool = False
) -> Settings:
    """Mock settings in a temp dir. Real-clock tests drop ChatGPT Free's 8 s request spacing
    (``realistic_spacing=True`` keeps it, for FakeClock tests where waiting is free)."""
    base: dict[str, Any] = {
        "storage": {"data_dir": str(tmp_path / "data"), "persist_quota": False},
        "guardrails": {"workspace_dir": str(tmp_path / "workspace")},
        "browser": {"profile_dir": None, "headless": True, "retry_backoff_s": 0.05, "reconnect_backoff_s": 0.1},
        "routing": {"retry_backoff_s": 0.0},
        "server": {"allowed_hosts": ["127.0.0.1", "localhost", "testserver", "test"]},
    }
    if not realistic_spacing:
        base["providers"] = {"chatgpt_free": {"rate_limit": {"min_interval_s": 0.0}}}
    return load_settings(mock=True, overrides=deep_merge(base, overrides or {}), environ={})


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


RuntimeFactory = Callable[..., Runtime]


@pytest.fixture
async def runtime_factory(tmp_path: Path) -> AsyncIterator[RuntimeFactory]:
    created: list[Runtime] = []

    def factory(
        overrides: dict[str, Any] | None = None,
        *,
        clock: FakeClock | None = None,
        hook: ConfirmationHook | None = None,
        **kwargs: Any,
    ) -> Runtime:
        runtime = Runtime(
            make_settings(tmp_path, overrides), clock=clock, confirmation_hook=hook, **kwargs
        )
        created.append(runtime)
        return runtime

    yield factory
    for runtime in created:
        await runtime.aclose()


def mock(runtime: Runtime, name: str) -> MockProvider:
    provider = runtime.providers[name]
    assert isinstance(provider, MockProvider)
    return provider


@pytest.fixture
def bus(clock: FakeClock) -> EventBus:
    return EventBus(clock=clock)


# --------------------------------------------------------------------------- local website


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return None


@pytest.fixture(scope="session")
def site_url() -> Iterator[str]:
    handler = functools.partial(_QuietHandler, directory=str(SITE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@functools.cache
def _chromium_available() -> bool:
    async def probe() -> bool:
        from playwright.async_api import async_playwright

        try:
            async with async_playwright() as pw:
                browser = await pw.chromium.launch()
                await browser.close()
            return True
        except Exception:
            return False

    return asyncio.run(probe())


@pytest.fixture
def require_browser() -> None:
    """Browser test modules use ``pytest.mark.usefixtures("require_browser")`` to skip cleanly."""
    if not _chromium_available():
        pytest.skip("Playwright Chromium is not installed")
