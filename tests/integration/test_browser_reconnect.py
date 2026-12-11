"""Reconnection edge cases: crashed CDP browsers, closed contexts and tabs, give-up behaviour."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import subprocess
import time
import urllib.request
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from sub_agent_os.browser_agent import BrowserAgent, BrowserSession, ClickAction, NavigateAction
from sub_agent_os.core.config import BrowserConfig
from sub_agent_os.core.events import EventBus, EventKind

pytestmark = [pytest.mark.browser, pytest.mark.usefixtures("require_browser")]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ExternalChrome:
    """A Chromium the user started themselves with --remote-debugging-port."""

    def __init__(self, executable: str, profile: Path, port: int) -> None:
        self.executable, self.profile, self.port = executable, profile, port
        self.process: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.process = subprocess.Popen(
            [
                self.executable,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-component-update",
                "--no-first-run",
                f"--remote-debugging-port={self.port}",
                f"--user-data-dir={self.profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError):
                urllib.request.urlopen(f"{self.url}/json/version", timeout=1).read()
                return
            time.sleep(0.1)
        raise RuntimeError("chromium did not expose its DevTools endpoint")

    def kill(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait(10)
        self.process = None


@pytest.fixture
async def chrome(tmp_path: Path) -> AsyncIterator[ExternalChrome]:
    async with async_playwright() as pw:
        executable = pw.chromium.executable_path
    browser = ExternalChrome(executable, tmp_path / "chrome-profile", free_port())
    browser.start()
    yield browser
    browser.kill()


SessionFactory = Callable[..., BrowserSession]


@pytest.fixture
async def sessions() -> AsyncIterator[SessionFactory]:
    created: list[BrowserSession] = []

    def factory(**config: object) -> BrowserSession:
        defaults: dict[str, object] = {
            "headless": True,
            "reconnect_backoff_s": 0.2,
            "retry_backoff_s": 0.2,
            "default_timeout_ms": 4000,
        }
        session = BrowserSession(BrowserConfig.model_validate({**defaults, **config}), bus=EventBus())
        created.append(session)
        return session

    yield factory
    for session in created:
        await session.close()


async def test_cdp_browser_crash_is_survived_with_url_restore_and_healing(
    chrome: ExternalChrome, sessions: SessionFactory, site_url: str
) -> None:
    session = sessions(cdp_url=chrome.url, action_retries=3)
    agent = BrowserAgent(session)
    assert (await agent.execute(NavigateAction(url=f"{site_url}/rerender.html"))).ok
    save = (await agent.snapshot()).find(name="Save", role="button", exact=True)
    assert save is not None
    chrome.kill()
    await asyncio.sleep(0.3)
    chrome.start()  # user restarts Chrome on the same port
    result = await agent.execute(ClickAction(ref=save.ref))
    assert result.ok, result.error
    assert result.reconnected
    assert result.healed
    assert session.reconnects >= 1
    assert session.mode == "cdp"
    page = await session.page()
    assert page.url == f"{site_url}/rerender.html"  # last URL restored in the new browser
    assert await page.locator("#count").inner_text() == "1"
    names = [e.name for e in session._bus.history([EventKind.BROWSER])]  # type: ignore[union-attr]
    assert "browser.disconnected" in names
    assert "browser.reconnected" in names


async def test_concurrent_recovery_reconnects_once(
    chrome: ExternalChrome, sessions: SessionFactory, site_url: str
) -> None:
    session = sessions(cdp_url=chrome.url)
    agent = BrowserAgent(session)
    await agent.execute(NavigateAction(url=f"{site_url}/login.html"))
    chrome.kill()
    await asyncio.sleep(0.3)
    chrome.start()
    snapshots = await asyncio.gather(agent.snapshot(), agent.snapshot(), agent.snapshot())
    assert all(s.find(name="Sign in") is not None for s in snapshots)
    assert session.reconnects == 1


async def test_gives_up_after_bounded_attempts_when_browser_is_gone(
    chrome: ExternalChrome, sessions: SessionFactory, site_url: str
) -> None:
    session = sessions(cdp_url=chrome.url, reconnect_attempts=2, reconnect_backoff_s=0.05, action_retries=1)
    agent = BrowserAgent(session)
    await agent.execute(NavigateAction(url=f"{site_url}/login.html"))
    button = (await agent.snapshot()).find(name="Sign in")
    assert button is not None
    chrome.kill()
    started = time.monotonic()
    result = await agent.execute(ClickAction(ref=button.ref))
    assert not result.ok
    assert result.reconnected
    assert "BrowserDisconnectedError" in (result.error or "")
    assert "after 2 attempts" in (result.error or "")
    assert time.monotonic() - started < 30
    failures = [e for e in session._bus.history([EventKind.BROWSER]) if e.name == "browser.reconnect_failed"]  # type: ignore[union-attr]
    assert len(failures) >= 2


async def test_persistent_profile_context_closed_externally(
    sessions: SessionFactory, site_url: str, tmp_path: Path
) -> None:
    session = sessions(profile_dir=str(tmp_path / "profile"))
    agent = BrowserAgent(session)
    await agent.execute(NavigateAction(url=f"{site_url}/login.html"))
    page = await session.page()
    await page.evaluate("localStorage.setItem('logged_in', 'yes')")  # state that must survive
    assert session.context is not None
    await session.context.close()  # e.g. the user closed the browser window
    snapshot = await agent.snapshot()
    assert snapshot.url == f"{site_url}/login.html"
    assert session.reconnects == 1
    reopened = await session.page()
    assert await reopened.evaluate("localStorage.getItem('logged_in')") == "yes"  # same profile on disk


async def test_closed_tab_is_replaced_and_restored(sessions: SessionFactory, site_url: str) -> None:
    session = sessions(profile_dir=None)
    agent = BrowserAgent(session)
    await agent.execute(NavigateAction(url=f"{site_url}/dashboard.html?user=zoe"))
    await (await session.page()).close()
    snapshot = await agent.snapshot()
    assert snapshot.url == f"{site_url}/dashboard.html?user=zoe"
    assert session.reconnects == 0  # only the tab was replaced


async def test_closing_a_cdp_session_leaves_the_users_browser_running(
    chrome: ExternalChrome, sessions: SessionFactory, site_url: str
) -> None:
    session = sessions(cdp_url=chrome.url)
    await BrowserAgent(session).execute(NavigateAction(url=f"{site_url}/login.html"))
    await session.close()
    assert chrome.process is not None
    assert chrome.process.poll() is None
    status = await asyncio.to_thread(lambda: urllib.request.urlopen(f"{chrome.url}/json/version", timeout=2).status)
    assert status == 200
