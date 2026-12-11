"""Browser session management with automatic reconnection.

Modes (chosen from :class:`BrowserConfig`):

* ``cdp``        - attach to an already running Chrome/Chromium through its
                   DevTools endpoint (``--remote-debugging-port``), reusing its
                   default context and therefore every logged-in session;
* ``persistent`` - launch Chromium on a persistent ``user_data_dir`` profile so
                   logins survive restarts;
* ``ephemeral``  - throwaway browser (tests, CI).

The session notices disconnects (browser crash, the user closing the window,
the DevTools endpoint restarting) through Playwright events and through errors
raised by actions. The next :meth:`BrowserSession.page` call reconnects with
exponential backoff and restores the last known URL. A *generation* counter
makes concurrent recovery attempts collapse into a single reconnect.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from pathlib import Path
from types import TracebackType
from typing import Literal

from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright
from playwright.async_api import Error as PlaywrightError

from sub_agent_os.core.config import BrowserConfig
from sub_agent_os.core.errors import BrowserDisconnectedError
from sub_agent_os.core.events import EventBus, EventKind

logger = logging.getLogger(__name__)

SessionMode = Literal["cdp", "persistent", "ephemeral"]

_DISCONNECT = re.compile(
    r"target (?:page, context or browser )?(?:has been |was )?closed|browser has been closed|browser closed"
    r"|connection (?:closed|refused|reset)|has been disconnected|disconnected|websocket (?:is not open|error)"
    r"|session closed|page (?:has been )?closed|context (?:has been )?closed|target crashed|page crashed"
    r"|econnrefused|not connected|execution context was destroyed",
    re.IGNORECASE,
)


def is_disconnect_error(exc: BaseException) -> bool:
    """True when an exception means the page/context/browser is gone."""
    if type(exc).__name__ == "TargetClosedError" or isinstance(exc, BrowserDisconnectedError):
        return True
    return isinstance(exc, PlaywrightError) and bool(_DISCONNECT.search(str(exc)))


class BrowserSession:
    def __init__(
        self,
        config: BrowserConfig,
        *,
        bus: EventBus | None = None,
        playwright: Playwright | None = None,
    ) -> None:
        self.config = config
        self._bus = bus
        self._playwright = playwright
        self._owns_playwright = playwright is None
        self._playwright_cm: object | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._connected = False
        self._lock = asyncio.Lock()
        self._closed = False
        self.generation = 0
        self.reconnects = 0
        self.last_url: str | None = None

    @property
    def mode(self) -> SessionMode:
        if self.config.cdp_url:
            return "cdp"
        return "persistent" if self.config.profile_dir else "ephemeral"

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def context(self) -> BrowserContext | None:
        return self._context

    async def __aenter__(self) -> BrowserSession:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    # -- lifecycle -------------------------------------------------------------

    async def start(self) -> None:
        async with self._lock:
            if not self.is_connected:
                await self._connect_with_retry("initial connect")

    async def _ensure_playwright(self) -> Playwright:
        if self._playwright is None:
            manager = async_playwright()
            self._playwright_cm = manager
            self._playwright = await manager.start()
        return self._playwright

    def _profile_path(self) -> Path:
        assert self.config.profile_dir is not None
        return Path(self.config.profile_dir).expanduser()

    async def _connect(self) -> None:
        pw = await self._ensure_playwright()
        config = self.config
        if self.mode == "cdp":
            assert config.cdp_url is not None
            browser = await pw.chromium.connect_over_cdp(config.cdp_url, timeout=config.default_timeout_ms)
            browser.on("disconnected", self._on_disconnect)
            context = browser.contexts[0] if browser.contexts else await browser.new_context()
            self._browser = browser
        elif self.mode == "persistent":
            profile = self._profile_path()
            await asyncio.to_thread(profile.mkdir, parents=True, exist_ok=True)
            context = await pw.chromium.launch_persistent_context(
                str(profile),
                headless=config.headless,
                executable_path=config.executable_path,
                channel=config.channel,
                args=config.launch_args,
            )
            self._browser = None
        else:
            browser = await pw.chromium.launch(
                headless=config.headless,
                executable_path=config.executable_path,
                channel=config.channel,
                args=config.launch_args,
            )
            browser.on("disconnected", self._on_disconnect)
            context = await browser.new_context()
            self._browser = browser
        context.on("close", self._on_disconnect)
        context.set_default_timeout(config.default_timeout_ms)
        self._context = context
        self._page = None
        self._connected = True
        self.generation += 1
        self._publish("browser.connected", mode=self.mode, generation=self.generation)

    def _on_disconnect(self, *_: object) -> None:
        if self._connected:
            self._connected = False
            self._publish("browser.disconnected", mode=self.mode, generation=self.generation)

    def mark_broken(self, generation: int) -> None:
        """Called when an action hit a disconnect error on connection ``generation``."""
        if generation == self.generation and self._connected:
            self._connected = False
            self._publish("browser.disconnected", mode=self.mode, generation=generation, detected_by="action")

    async def _teardown(self) -> None:
        context, browser = self._context, self._browser
        self._context = self._browser = self._page = None
        self._connected = False
        with contextlib.suppress(Exception):
            if self.mode == "cdp" and browser is not None:
                await browser.close()  # for CDP this only disconnects; the user's browser keeps running
            elif context is not None:
                await context.close()
        with contextlib.suppress(Exception):
            if browser is not None and self.mode == "ephemeral":
                await browser.close()

    async def _connect_with_retry(self, reason: str) -> None:
        delay = self.config.reconnect_backoff_s
        last_error: BaseException | None = None
        for attempt in range(1, self.config.reconnect_attempts + 1):
            try:
                await self._connect()
                return
            except PlaywrightError as exc:
                last_error = exc
                self._publish("browser.reconnect_failed", attempt=attempt, reason=reason, error=str(exc)[:300])
                if attempt < self.config.reconnect_attempts:
                    await asyncio.sleep(delay)
                    delay *= 2
        raise BrowserDisconnectedError(
            f"could not connect to the browser ({self.mode}) after {self.config.reconnect_attempts} attempts: "
            f"{last_error}"
        )

    async def _reconnect_locked(self, reason: str) -> None:
        if self._closed:
            raise BrowserDisconnectedError("browser session is closed")
        await self._teardown()
        await self._connect_with_retry(reason)
        self.reconnects += 1
        self._publish("browser.reconnected", reason=reason, reconnects=self.reconnects, restore_url=self.last_url)

    async def reconnect(self, reason: str = "manual") -> None:
        async with self._lock:
            await self._reconnect_locked(reason)

    async def _open_page(self) -> Page:
        assert self._context is not None
        pages = [p for p in self._context.pages if not p.is_closed()]
        page = pages[0] if pages else await self._context.new_page()
        if self.last_url and page.url in ("", "about:blank") and not self.last_url.startswith("about:"):
            try:
                await page.goto(self.last_url, wait_until="domcontentloaded")
            except PlaywrightError as exc:
                logger.warning("could not restore %s after reconnect: %s", self.last_url, exc)
        return page

    async def page(self) -> Page:
        """The session's working page, reconnecting / reopening it when needed."""
        async with self._lock:
            if self._closed:
                raise BrowserDisconnectedError("browser session is closed")
            if not self.is_connected:
                if self.generation == 0:
                    await self._connect_with_retry("initial connect")
                else:
                    await self._reconnect_locked("connection lost")
            if self._page is None or self._page.is_closed():
                try:
                    self._page = await self._open_page()
                except PlaywrightError as exc:
                    if not is_disconnect_error(exc):
                        raise
                    await self._reconnect_locked("context unusable")
                    self._page = await self._open_page()
            return self._page

    async def new_page(self) -> Page:
        """An additional tab in the same (logged-in) context, e.g. for a web-UI provider."""
        await self.page()
        async with self._lock:
            assert self._context is not None
            return await self._context.new_page()

    def remember(self, url: str) -> None:
        if url and not url.startswith(("about:", "chrome-error:")):
            self.last_url = url

    async def close(self) -> None:
        self._closed = True
        async with self._lock:
            await self._teardown()
            if self._owns_playwright and self._playwright is not None:
                with contextlib.suppress(Exception):
                    await self._playwright.stop()
                self._playwright = None

    def _publish(self, name: str, /, **data: object) -> None:
        if self._bus is not None:
            self._bus.publish(EventKind.BROWSER, name, **data)
