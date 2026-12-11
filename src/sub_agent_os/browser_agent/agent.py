"""The browser agent: guarded action execution with retries and self-healing.

``execute`` runs one action:

1. classify it (READ_ONLY / LOCAL_WRITE / EXTERNAL_ACTION) and ask the guardrails;
2. resolve the ref to its tagged element and perform the action;
3. on failure, recover and retry (``action_retries`` times, with backoff):
   * **disconnect** (browser crashed / closed / CDP endpoint restarted) -> the
     session reconnects and restores the last URL, then the element is healed;
   * **stale ref** (the element was re-rendered) or **timeout** -> re-snapshot
     and *heal*: find the element that best matches the remembered descriptor
     (role, accessible name similarity, stable attributes such as id/test-id).

``run`` is the observe -> plan -> act loop driven by a :class:`Planner`.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page
from pydantic import BaseModel, Field

from sub_agent_os.browser_agent.actions import (
    ActionRecorder,
    ActionResult,
    BrowserAction,
    ClickAction,
    DoneAction,
    ExtractAction,
    NavigateAction,
    PressAction,
    ScrollAction,
    SelectAction,
    TypeAction,
    UploadAction,
    WaitAction,
    action_ref,
    classify_action,
    describe_action,
)
from sub_agent_os.browser_agent.sanitize import PromptInjectionSanitizer
from sub_agent_os.browser_agent.session import BrowserSession, is_disconnect_error
from sub_agent_os.browser_agent.snapshot import ElementDescriptor, PageSnapshot, SnapshotEngine
from sub_agent_os.core.config import BrowserConfig
from sub_agent_os.core.errors import ActionDeniedError, BrowserDisconnectedError, ElementNotFoundError, PlannerError
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import new_id
from sub_agent_os.core.placeholders import fill_placeholders
from sub_agent_os.desktop_mcp.guardrails import ActionRequest, GuardrailEngine, redact

logger = logging.getLogger(__name__)

_IDENTITY_ATTRIBUTES = ("data-testid", "data-test", "data-qa", "id", "name", "aria-label", "placeholder", "href")
_TEXTUAL_ROLES = frozenset({"textbox", "searchbox", "combobox"})


class PlannerDecision(BaseModel):
    action: BrowserAction
    thought: str = ""


class Planner(Protocol):
    calls: int

    async def next_action(
        self, goal: str, snapshot: PageSnapshot, history: Sequence[ActionResult]
    ) -> PlannerDecision: ...


class AgentRunResult(BaseModel):
    run_id: str
    goal: str
    success: bool
    result: str | None = None
    error: str | None = None
    steps: list[ActionResult] = Field(default_factory=list)
    outputs: dict[str, str] = Field(default_factory=dict)
    llm_calls: int = 0
    final_url: str | None = None


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def match_score(target: ElementDescriptor, candidate: ElementDescriptor) -> float:
    """How likely ``candidate`` is the element ``target`` described (0..1)."""
    if candidate.role == target.role:
        score = 0.35
    elif {candidate.role, target.role} <= _TEXTUAL_ROLES:
        score = 0.2
    else:
        return 0.0
    a, b = _normalise(target.name), _normalise(candidate.name)
    similarity = 1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0
    score += 0.35 * similarity
    for key in _IDENTITY_ATTRIBUTES:
        value = target.attributes.get(key)
        if value and candidate.attributes.get(key) == value:
            score += 0.2
            break
    if target.tag and target.tag == candidate.tag:
        score += 0.05
    if target.css and target.css == candidate.css:
        score += 0.05
    if target.nth == candidate.nth:
        score += 0.05
    return min(1.0, score)


def best_match(
    target: ElementDescriptor, candidates: Iterable[ElementDescriptor], *, min_score: float
) -> ElementDescriptor | None:
    scored = sorted(((match_score(target, c), c) for c in candidates), key=lambda pair: pair[0], reverse=True)
    if not scored or scored[0][0] < min_score:
        return None
    return scored[0][1]


class BrowserAgent:
    def __init__(
        self,
        session: BrowserSession,
        *,
        config: BrowserConfig | None = None,
        sanitizer: PromptInjectionSanitizer | None = None,
        guardrails: GuardrailEngine | None = None,
        bus: EventBus | None = None,
        upload_root: str | Path | None = None,
    ) -> None:
        self.session = session
        self.config = config or session.config
        self.sanitizer = sanitizer or PromptInjectionSanitizer(self.config.sanitizer)
        self.snapshots = SnapshotEngine(
            self.sanitizer,
            mode=self.config.snapshot_mode,
            max_nodes=self.config.snapshot_max_nodes,
            max_name_chars=self.config.snapshot_max_name_chars,
            include_text=self.config.snapshot_include_text,
        )
        self.guardrails = guardrails
        self._bus = bus
        self.upload_root = Path(upload_root).expanduser().resolve() if upload_root else None
        self.recorder: ActionRecorder | None = None
        # Secret values the planner only ever sees as {{name}} placeholders; they are
        # substituted at type-time, so they never reach an LLM, an event or a trace.
        self.secrets: dict[str, str] = {}
        self.last_snapshot: PageSnapshot | None = None
        self._elements: dict[str, ElementDescriptor] = {}
        self.history: list[ActionResult] = []

    # -- observation -----------------------------------------------------------

    async def snapshot(self) -> PageSnapshot:
        page = await self.session.page()
        try:
            snapshot = await self.snapshots.capture(page)
        except PlaywrightError as exc:
            if not is_disconnect_error(exc):
                raise
            self.session.mark_broken(self.session.generation)
            snapshot = await self.snapshots.capture(await self.session.page())
        self.session.remember(snapshot.url)
        self.last_snapshot = snapshot
        self._elements.update(snapshot.elements)
        self._publish(
            "browser.snapshot",
            url=snapshot.url,
            mode=snapshot.mode,
            elements=len(snapshot.elements),
            tokens=snapshot.token_estimate,
            risk=snapshot.report.risk_score,
            findings=[f.rule for f in snapshot.report.findings][:10],
        )
        return snapshot

    def element(self, ref: str) -> ElementDescriptor | None:
        return self._elements.get(ref)

    # -- action execution ------------------------------------------------------

    def _check_domain(self, url: str) -> None:
        allowed = self.config.allowed_domains
        if not allowed:
            return
        host = (urlsplit(url).hostname or "").lower()
        if not any(host == d.lower() or host.endswith("." + d.lower()) for d in allowed):
            raise ActionDeniedError(f"navigation to {host or url!r} is outside the allowed domains")

    def _check_uploads(self, files: Sequence[str]) -> list[str]:
        resolved: list[str] = []
        for name in files:
            path = Path(name).expanduser()
            if not path.is_absolute() and self.upload_root is not None:
                path = self.upload_root / path
            path = path.resolve()
            if self.upload_root is not None and not path.is_relative_to(self.upload_root):
                raise ActionDeniedError(f"upload of {name!r} is outside the upload root {self.upload_root}")
            if not path.is_file():
                raise ActionDeniedError(f"upload file {name!r} does not exist")
            resolved.append(str(path))
        return resolved

    async def execute(self, action: BrowserAction, *, skip_guardrails: bool = False) -> ActionResult:
        started = time.perf_counter()
        ref = action_ref(action)
        element = self._elements.get(ref) if ref else None
        level = classify_action(action, element)
        url_before = self.session.last_url or ""
        if ref is not None and element is None:
            return self._finish(
                ActionResult(action=action, ok=False, error=f"unknown element ref {ref!r}", level=level),
                started,
            )
        try:
            if isinstance(action, NavigateAction):
                self._check_domain(action.url)
            if isinstance(action, UploadAction):
                action = action.model_copy(update={"files": self._check_uploads(action.files)})
        except ActionDeniedError as exc:
            return self._finish(
                ActionResult(action=action, ok=False, error=str(exc), denied=True, level=level, element=element),
                started,
            )
        if self.guardrails is not None and not skip_guardrails:
            decision = await self.guardrails.evaluate(
                ActionRequest(
                    tool=f"browser.{action.type}",
                    level=level,
                    summary=describe_action(action, element),
                    arguments=redact(action.model_dump(mode="json")),
                    source="browser",
                )
            )
            if not decision.approved:
                return self._finish(
                    ActionResult(
                        action=action,
                        ok=False,
                        error=f"denied by guardrails: {decision.reason}",
                        denied=True,
                        level=level,
                        element=element,
                    ),
                    started,
                )

        current, current_element = action, element
        healed_from: str | None = None
        reconnected = False
        reconnects_before = self.session.reconnects  # reconnects can also happen inside session.page()
        last_error = ""
        max_attempts = 1 + self.config.action_retries
        for attempt in range(1, max_attempts + 1):
            generation = self.session.generation
            try:
                page = await self.session.page()
                url_before = page.url
                output = await self._perform(page, current)
                url_after = page.url
                self.session.remember(url_after)
                reconnected = reconnected or self.session.reconnects > reconnects_before
                return self._finish(
                    ActionResult(
                        action=current,
                        ok=True,
                        output=output,
                        attempts=attempt,
                        healed=healed_from is not None,
                        healed_from=healed_from,
                        reconnected=reconnected,
                        url_before=url_before,
                        url_after=url_after,
                        element=current_element,
                        level=level,
                    ),
                    started,
                )
            except (PlaywrightError, ElementNotFoundError, BrowserDisconnectedError) as exc:
                last_error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
                if is_disconnect_error(exc):
                    reconnected = True
                    self.session.mark_broken(generation)
                if attempt == max_attempts:
                    break
                await asyncio.sleep(self.config.retry_backoff_s * 2 ** (attempt - 1))
                if current_element is not None:
                    try:
                        healed = await self._heal(current_element)
                    except (PlaywrightError, BrowserDisconnectedError) as heal_error:
                        logger.debug("healing failed: %s", heal_error)
                        healed = None
                    if healed is not None:
                        # a heal re-resolved the element (possibly re-tagged with the same ref
                        # string in a fresh document after a reconnect)
                        healed_from = healed_from or action_ref(current)
                        if healed.ref != action_ref(current):
                            current = current.model_copy(update={"ref": healed.ref})
                        current_element = healed
        return self._finish(
            ActionResult(
                action=current,
                ok=False,
                error=last_error,
                attempts=max_attempts,
                healed=healed_from is not None,
                healed_from=healed_from,
                reconnected=reconnected or self.session.reconnects > reconnects_before,
                url_before=url_before,
                url_after=self.session.last_url or "",
                element=current_element,
                level=level,
            ),
            started,
        )

    async def _heal(self, target: ElementDescriptor) -> ElementDescriptor | None:
        snapshot = await self.snapshot()
        match = best_match(target, snapshot.elements.values(), min_score=self.config.heal_min_score)
        self._publish(
            "browser.heal",
            target=f"{target.role} {target.name!r}",
            ref=target.ref,
            healed_ref=match.ref if match else None,
            success=match is not None,
        )
        return match

    async def _locate(self, page: Page, ref: str) -> Locator:
        locator = self.snapshots.locator(page, ref)
        if await locator.count() == 0:
            raise ElementNotFoundError(f"element {ref} is no longer on the page")
        return locator.first

    async def _settle(self, page: Page) -> None:
        await page.wait_for_timeout(50)
        with contextlib.suppress(PlaywrightError):
            await page.wait_for_load_state("domcontentloaded", timeout=self.config.default_timeout_ms)

    async def _perform(self, page: Page, action: BrowserAction) -> str | None:
        timeout = self.config.default_timeout_ms
        if isinstance(action, NavigateAction):
            await page.goto(action.url, wait_until="domcontentloaded", timeout=timeout * 3)
            return None
        if isinstance(action, ClickAction):
            locator = await self._locate(page, action.ref)
            await locator.click(button=action.button, click_count=2 if action.double else 1, timeout=timeout)
            await self._settle(page)
            return None
        if isinstance(action, TypeAction):
            locator = await self._locate(page, action.ref)
            text = fill_placeholders(action.text, self.secrets) if self.secrets else action.text
            if action.clear:
                await locator.fill(text, timeout=timeout)
            else:
                await locator.press_sequentially(text, timeout=timeout)
            if action.submit:
                await locator.press("Enter", timeout=timeout)
                await self._settle(page)
            return None
        if isinstance(action, PressAction):
            if action.ref:
                await (await self._locate(page, action.ref)).press(action.key, timeout=timeout)
            else:
                await page.keyboard.press(action.key)
            await self._settle(page)
            return None
        if isinstance(action, SelectAction):
            locator = await self._locate(page, action.ref)
            try:
                await locator.select_option(label=action.values, timeout=timeout)
            except PlaywrightError:
                await locator.select_option(value=action.values, timeout=timeout)
            return None
        if isinstance(action, ScrollAction):
            if action.ref:
                await (await self._locate(page, action.ref)).scroll_into_view_if_needed(timeout=timeout)
            else:
                dx = {"left": -action.amount, "right": action.amount}.get(action.direction, 0)
                dy = {"up": -action.amount, "down": action.amount}.get(action.direction, 0)
                await page.evaluate("([dx, dy]) => window.scrollBy(dx, dy)", [dx, dy])
            return None
        if isinstance(action, ExtractAction):
            if action.ref:
                locator = await self._locate(page, action.ref)
                raw = (
                    await locator.get_attribute(action.attribute, timeout=timeout)
                    if action.attribute
                    else await locator.inner_text(timeout=timeout)
                )
            else:
                raw = await page.inner_text("body", timeout=timeout)
            return self.sanitizer.sanitize((raw or "").strip()).text
        if isinstance(action, UploadAction):
            await self._upload(page, action)
            return None
        if isinstance(action, WaitAction):
            if action.text:
                await page.get_by_text(action.text).first.wait_for(state="visible", timeout=timeout)
            elif action.seconds:
                await asyncio.sleep(action.seconds)
            return None
        return None  # DoneAction

    async def _upload(self, page: Page, action: UploadAction) -> None:
        timeout = self.config.default_timeout_ms
        locator = await self._locate(page, action.ref)
        element = self._elements.get(action.ref)
        if element is not None and element.tag == "input" and element.attributes.get("type") == "file":
            await locator.set_input_files(action.files, timeout=timeout)
            return
        nested = locator.locator("input[type=file]")
        if await nested.count():
            await nested.first.set_input_files(action.files, timeout=timeout)
            return
        async with page.expect_file_chooser(timeout=timeout) as chooser_info:
            await locator.click(timeout=timeout)
        chooser = await chooser_info.value
        await chooser.set_files(action.files, timeout=timeout)

    def _finish(self, result: ActionResult, started: float) -> ActionResult:
        result.duration_ms = (time.perf_counter() - started) * 1000
        self.history.append(result)
        if result.ok and self.recorder is not None and self.recorder.active:
            self.recorder.record_action(result)
        action = result.action
        self._publish(
            "browser.action",
            action=action.type,
            ref=action_ref(action),
            target=f"{result.element.role} {result.element.name!r}" if result.element else None,
            ok=result.ok,
            level=result.level.name,
            attempts=result.attempts,
            healed=result.healed,
            reconnected=result.reconnected,
            denied=result.denied,
            error=result.error,
            url=result.url_after or result.url_before,
            duration_ms=round(result.duration_ms, 1),
        )
        return result

    # -- autonomous loop -------------------------------------------------------

    async def run(
        self,
        goal: str,
        planner: Planner,
        *,
        start_url: str | None = None,
        max_steps: int = 20,
        max_consecutive_failures: int = 3,
    ) -> AgentRunResult:
        run_id = new_id("brun")
        calls_before = planner.calls
        self._publish("browser.run_started", run_id=run_id, goal=goal, start_url=start_url)
        steps: list[ActionResult] = []
        outputs: dict[str, str] = {}
        result = AgentRunResult(run_id=run_id, goal=goal, success=False)
        if start_url:
            first = await self.execute(NavigateAction(url=start_url))
            steps.append(first)
            if not first.ok:
                result.error = f"could not open {start_url}: {first.error}"
        failures = 0
        if result.error is None:
            for _ in range(max_steps):
                snapshot = await self.snapshot()
                try:
                    decision = await planner.next_action(goal, snapshot, steps)
                except PlannerError as exc:
                    result.error = f"planner failed: {exc}"
                    break
                if isinstance(decision.action, DoneAction):
                    result.success = decision.action.success
                    result.result = decision.action.result
                    break
                step = await self.execute(decision.action)
                steps.append(step)
                if step.ok and isinstance(step.action, ExtractAction) and step.output is not None:
                    outputs[step.action.name or f"extract_{len(outputs) + 1}"] = step.output
                failures = 0 if step.ok else failures + 1
                if failures >= max_consecutive_failures:
                    result.error = f"{failures} consecutive failed actions; last: {step.error}"
                    break
            else:
                result.error = f"goal not reached within {max_steps} steps"
        if result.success and result.result is None and outputs:
            result.result = next(reversed(outputs.values()))
        result.steps = steps
        result.outputs = outputs
        result.llm_calls = planner.calls - calls_before
        result.final_url = self.session.last_url
        self._publish(
            "browser.run_finished",
            run_id=run_id,
            goal=goal,
            success=result.success,
            steps=len(steps),
            llm_calls=result.llm_calls,
            error=result.error,
        )
        return result

    def _publish(self, name: str, /, **data: Any) -> None:
        if self._bus is not None:
            self._bus.publish(EventKind.BROWSER, name, **data)


def outputs_from(results: Sequence[ActionResult]) -> Mapping[str, str]:
    """Named extract outputs from a list of action results."""
    named: dict[str, str] = {}
    for index, result in enumerate(results, start=1):
        if result.ok and isinstance(result.action, ExtractAction) and result.output is not None:
            named[result.action.name or f"extract_{index}"] = result.output
    return named
