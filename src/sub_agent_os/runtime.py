"""Composition root: builds and owns every subsystem from one :class:`Settings`.

The CLI, the FastAPI app and the tests all go through :class:`Runtime`, so the
wiring (quota persistence, guardrail hooks, browser session sharing between the
web-UI provider and the browser agent, workflow cache...) lives in one place.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from playwright.async_api import Page

from sub_agent_os.browser_agent.agent import BrowserAgent, Planner
from sub_agent_os.browser_agent.planner import LLMPlanner
from sub_agent_os.browser_agent.sanitize import PromptInjectionSanitizer
from sub_agent_os.browser_agent.session import BrowserSession
from sub_agent_os.browser_agent.tools import register_browser_tools
from sub_agent_os.compiler.store import (
    CachedRunResult,
    CachedTaskExecutor,
    WorkflowRunner,
    WorkflowRunResult,
    WorkflowStore,
)
from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import Settings, load_settings
from sub_agent_os.core.errors import ToolError, WorkflowRunError
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.desktop_mcp import build_desktop_toolkit
from sub_agent_os.desktop_mcp.guardrails import (
    ConfirmationHook,
    GuardrailEngine,
    GuardrailPolicy,
    PendingConfirmations,
)
from sub_agent_os.gateway.providers import build_providers
from sub_agent_os.gateway.providers.base import ProviderAdapter
from sub_agent_os.gateway.quota import MemoryQuotaStore, QuotaManager, QuotaStore, SqliteQuotaStore
from sub_agent_os.gateway.router import TierAwareRouter
from sub_agent_os.orchestrator.delegate import Delegator
from sub_agent_os.orchestrator.runner import RecipeRunner

logger = logging.getLogger(__name__)

PlannerFactory = Callable[[], Planner]


class Runtime:
    def __init__(
        self,
        settings: Settings,
        *,
        clock: Clock | None = None,
        bus: EventBus | None = None,
        providers: Mapping[str, ProviderAdapter] | None = None,
        quota_store: QuotaStore | None = None,
        confirmation_hook: ConfirmationHook | None = None,
        data_dir: str | Path | None = None,
        workspace_dir: str | Path | None = None,
        browser_session: BrowserSession | None = None,
        planner_factory: PlannerFactory | None = None,
    ) -> None:
        self.settings = settings
        self.clock: Clock = clock or SystemClock()
        self.bus = bus or EventBus(clock=self.clock)
        self.data_dir = Path(data_dir).expanduser() if data_dir else settings.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        all_mock = all(p.adapter.kind == "mock" for p in settings.providers.values()) and not providers
        if quota_store is None:
            # Mock traffic must never count against the real plans' persisted usage.
            quota_store = (
                SqliteQuotaStore(self.data_dir / "quota.sqlite3")
                if settings.storage.persist_quota and not all_mock
                else MemoryQuotaStore()
            )
        self.quota = QuotaManager(settings.providers, clock=self.clock, store=quota_store, bus=self.bus)
        self.providers = build_providers(
            settings, clock=self.clock, page_factory=self._web_ui_page, overrides=providers
        )
        self.router = TierAwareRouter(settings, self.providers, self.quota, clock=self.clock, bus=self.bus)

        self.confirmations = PendingConfirmations(bus=self.bus)
        self.guardrails = GuardrailEngine(
            GuardrailPolicy.from_config(settings.guardrails),
            hook=confirmation_hook or self.confirmations,
            bus=self.bus,
            clock=self.clock,
        )
        self.desktop = build_desktop_toolkit(
            settings.guardrails, guardrails=self.guardrails, bus=self.bus, workspace_dir=workspace_dir
        )
        self.tools = self.desktop.registry
        self.sanitizer = PromptInjectionSanitizer(settings.browser.sanitizer)

        self.workflows = WorkflowStore(self.data_dir / "workflows")
        self.workflow_runner = WorkflowRunner(
            default_args=self._workflow_args(), timeout_ms=settings.browser.default_timeout_ms
        )
        self._session = browser_session
        self._owns_session = browser_session is None
        self._agent: BrowserAgent | None = None
        self._browser_lock: asyncio.Lock | None = None
        self._planner_factory = planner_factory
        self.cache = CachedTaskExecutor(
            store=self.workflows,
            agent_factory=self.browser_agent,
            planner_factory=self.make_planner,
            runner=self.workflow_runner,
            bus=self.bus,
            call_tool=self.call_tool,
        )
        self.recipes = RecipeRunner(
            router=self.router, tools=self.tools, browser=self, workflows=self, bus=self.bus, clock=self.clock
        )
        self.delegator = Delegator(self.router, self.recipes)
        register_browser_tools(self.tools, self.browser_agent, lambda: self._agent)
        self.background: set[asyncio.Task[Any]] = set()

    @classmethod
    def from_config(
        cls,
        path: str | os.PathLike[str] | None = None,
        *,
        mock: bool = False,
        overrides: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Runtime:
        return cls(load_settings(path, mock=mock, overrides=overrides), **kwargs)

    @property
    def mock_mode(self) -> bool:
        return all(adapter.transport == "mock" for adapter in self.providers.values())

    def _workflow_args(self) -> list[str]:
        browser = self.settings.browser
        args: list[str] = []
        if browser.executable_path:
            args += ["--executable-path", browser.executable_path]
        if browser.cdp_url:
            args += ["--cdp-url", browser.cdp_url]
        return args

    # -- browser ---------------------------------------------------------------

    def _lock(self) -> asyncio.Lock:
        if self._browser_lock is None:
            self._browser_lock = asyncio.Lock()
        return self._browser_lock

    async def browser_session(self) -> BrowserSession:
        async with self._lock():
            if self._session is None:
                self._session = BrowserSession(self.settings.browser, bus=self.bus)
            if not self._session.is_connected and self._session.generation == 0:
                await self._session.start()
            return self._session

    async def browser_agent(self) -> BrowserAgent:
        session = await self.browser_session()
        if self._agent is None or self._agent.session is not session:
            self._agent = BrowserAgent(
                session,
                config=self.settings.browser,
                sanitizer=self.sanitizer,
                guardrails=self.guardrails,
                bus=self.bus,
                upload_root=self.desktop.workspace.root,
            )
        return self._agent

    async def _web_ui_page(self) -> Page:
        session = await self.browser_session()
        return await session.new_page()

    def make_planner(self) -> Planner:
        if self._planner_factory is not None:
            return self._planner_factory()
        return LLMPlanner(self.router.complete, sanitizer=self.sanitizer)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        result = await self.tools.call(name, arguments, source="workflow")
        if result.is_error:
            raise ToolError(result.text())
        return result.structured or result.text()

    # -- recipe runner protocols --------------------------------------------------

    async def run_browser_task(
        self,
        *,
        goal: str,
        start_url: str | None,
        params: Mapping[str, str],
        secrets: Mapping[str, str],
        max_steps: int,
        use_cache: bool,
    ) -> CachedRunResult:
        return await self.cache.run(
            goal, start_url=start_url, params=params, secrets=secrets, use_cache=use_cache, max_steps=max_steps
        )

    async def run_workflow(self, name: str, params: Mapping[str, str]) -> WorkflowRunResult:
        workflow = self.workflows.get(name)
        if workflow is None:
            raise WorkflowRunError(f"unknown workflow {name!r}")
        agent = await self.browser_agent()
        page = await agent.session.page()
        result = await self.workflow_runner.run_in_page(workflow, page, params, call_tool=self.call_tool)
        agent.session.remember(page.url)
        self.workflows.record_run(workflow.name, ok=result.ok)
        self.bus.publish(
            EventKind.WORKFLOW,
            "workflow.replayed",
            workflow=workflow.name,
            ok=result.ok,
            error=result.error,
            llm_calls_saved=workflow.llm_calls_per_run if result.ok else 0,
        )
        return result

    # -- lifecycle -----------------------------------------------------------------

    def spawn(self, coroutine: Any) -> asyncio.Task[Any]:
        """Run a background coroutine, keeping a reference until it finishes."""
        task: asyncio.Task[Any] = asyncio.create_task(coroutine)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task

    async def aclose(self) -> None:
        for task in list(self.background):
            task.cancel()
        for task in list(self.background):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await self.router.aclose()
        if self._session is not None and self._owns_session:
            await self._session.close()
        self.desktop.apps.terminate_all()
        self.quota.close()
