"""Chat web UIs driven through a persistent, logged-in browser profile.

The driver is selector-configured (see :class:`WebUISelectors`) because chat
UIs change their markup frequently. It types the prompt, submits, waits for a
*new* assistant message, then waits until generation finishes (the busy
indicator disappears and the text stops changing for ``settle_ms``). A visible
limit banner becomes a ``QuotaExhaustedError`` with the advertised reset time.

Automating a consumer web UI may conflict with a provider's terms of service;
check them, and prefer official CLIs/APIs where available.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from typing import Protocol

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import ProviderConfig, WebUIAdapterConfig
from sub_agent_os.core.errors import (
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuotaExhaustedError,
)
from sub_agent_os.core.models import ChatRequest, ChatResponse, Usage
from sub_agent_os.core.tokens import estimate_request_tokens, estimate_text_tokens
from sub_agent_os.gateway.providers.base import BaseProvider
from sub_agent_os.gateway.providers.limits import parse_reset_hint
from sub_agent_os.gateway.providers.prompting import parse_emulated_output, render_transcript

PageFactory = Callable[[], Awaitable[Page]]


class WebUIDriver(Protocol):
    async def send(self, prompt: str, *, timeout_s: float) -> str: ...

    async def close(self) -> None: ...


class PlaywrightWebUIDriver:
    def __init__(
        self,
        settings: WebUIAdapterConfig,
        page_factory: PageFactory,
        *,
        provider: str = "web_ui",
        clock: Clock | None = None,
        poll_interval_s: float = 0.1,
    ) -> None:
        self._settings = settings
        self._page_factory = page_factory
        self._provider = provider
        self._clock: Clock = clock or SystemClock()
        self._poll = poll_interval_s
        self._page: Page | None = None
        self._limit_pattern = re.compile(settings.selectors.limit_text_pattern, re.I)

    async def _ensure_page(self) -> Page:
        if self._page is None or self._page.is_closed():
            self._page = await self._page_factory()
        return self._page

    async def _check_limits(self, page: Page) -> None:
        selector = self._settings.selectors.limit_banner
        if not selector:
            return
        banner = page.locator(selector)
        if await banner.count() and await banner.first.is_visible():
            text = (await banner.first.inner_text()).strip()
            if not text or self._limit_pattern.search(text):
                raise QuotaExhaustedError(
                    text or "usage limit banner shown",
                    provider=self._provider,
                    reset_at=parse_reset_hint(text, now=self._clock.now()),
                )

    async def _busy(self, page: Page) -> bool:
        selector = self._settings.selectors.busy
        if not selector:
            return False
        indicator = page.locator(selector)
        return bool(await indicator.count()) and await indicator.first.is_visible()

    async def send(self, prompt: str, *, timeout_s: float) -> str:
        page = await self._ensure_page()
        selectors = self._settings.selectors
        deadline = time.monotonic() + timeout_s
        if self._settings.new_chat_each_request or not page.url.startswith(self._settings.url):
            if selectors.new_chat and page.url.startswith(self._settings.url):
                await page.locator(selectors.new_chat).first.click()
            else:
                await page.goto(self._settings.url, wait_until="domcontentloaded")
        await self._check_limits(page)
        responses = page.locator(selectors.response)
        before = await responses.count()
        box = page.locator(selectors.input).first
        await box.wait_for(state="visible", timeout=timeout_s * 1000)
        await box.click()
        await box.fill(prompt)
        if selectors.submit:
            await page.locator(selectors.submit).first.click()
        else:
            await box.press("Enter")

        while await responses.count() <= before:
            await self._check_limits(page)
            if time.monotonic() > deadline:
                raise ProviderTimeoutError("no reply appeared in the chat UI", provider=self._provider)
            await asyncio.sleep(self._poll)

        last_text = ""
        stable_since = time.monotonic()
        settle_s = self._settings.settle_ms / 1000
        while True:
            text = (await responses.last.inner_text()).strip()
            now = time.monotonic()
            if text != last_text:
                last_text, stable_since = text, now
            elif text and not await self._busy(page) and now - stable_since >= settle_s:
                return text
            await self._check_limits(page)
            if now > deadline:
                raise ProviderTimeoutError("chat UI reply did not finish in time", provider=self._provider)
            await asyncio.sleep(self._poll)

    async def close(self) -> None:
        if self._page is not None and not self._page.is_closed():
            await self._page.close()
        self._page = None


class WebUIProvider(BaseProvider):
    transport = "web_ui"

    def __init__(
        self,
        name: str,
        config: ProviderConfig,
        *,
        driver: WebUIDriver | None = None,
        page_factory: PageFactory | None = None,
        clock: Clock | None = None,
    ) -> None:
        super().__init__(name, config)
        adapter = config.adapter
        if not isinstance(adapter, WebUIAdapterConfig):
            raise TypeError("WebUIProvider needs a 'web_ui' adapter config")
        self.settings = adapter
        if driver is None and page_factory is not None:
            driver = PlaywrightWebUIDriver(adapter, page_factory, provider=name, clock=clock)
        self._driver = driver
        self._lock = asyncio.Lock()  # one conversation at a time per profile

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if self._driver is None:
            raise ProviderUnavailableError(
                f"{self.name}: no browser session available for the web UI driver",
                provider=self.name,
                retryable=False,
            )
        prompt = render_transcript(request)
        started = time.perf_counter()
        async with self._lock:
            try:
                text = await self._driver.send(prompt, timeout_s=self.settings.timeout_s)
            except ProviderError:
                raise
            except PlaywrightError as exc:
                raise ProviderUnavailableError(f"web UI automation failed: {exc}", provider=self.name) from exc
        content, finish = parse_emulated_output(text, request)
        return ChatResponse(
            provider=self.name,
            model=self.settings.model_name,
            content=content,
            finish_reason=finish,
            usage=Usage(input_tokens=estimate_request_tokens(request), output_tokens=estimate_text_tokens(text)),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def aclose(self) -> None:
        if self._driver is not None:
            await self._driver.close()
