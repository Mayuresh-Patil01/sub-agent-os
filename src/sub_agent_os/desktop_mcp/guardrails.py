"""Three-tier guardrail policy with pluggable confirmation hooks.

Every tool call and browser action is classified as ``READ_ONLY``,
``LOCAL_WRITE`` or ``EXTERNAL_ACTION``. Levels up to ``auto_approve_up_to``
run immediately; higher levels need an explicit ``ConfirmationDecision`` from
a hook (console prompt, dashboard button, MCP elicitation...); anything above
``max_level`` is always refused. No hook means *deny* - the safe default.
"""

from __future__ import annotations

import asyncio
import re
import sys
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TextIO

from pydantic import BaseModel, Field

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import GuardrailConfig
from sub_agent_os.core.errors import ActionDeniedError
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import ActionLevel, ActionLevelField, new_id

_SENSITIVE_KEY = re.compile(r"pass(word|wd|phrase)?|secret|token|api[_-]?key|credential|cookie|otp|pin\b", re.I)


def redact(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of ``arguments`` with values of sensitive-looking keys masked."""
    clean: dict[str, Any] = {}
    for key, value in arguments.items():
        if _SENSITIVE_KEY.search(key):
            clean[key] = "***"
        elif isinstance(value, Mapping):
            clean[key] = redact(value)
        elif isinstance(value, str) and len(value) > 500:
            clean[key] = value[:500] + f"... ({len(value)} chars)"
        else:
            clean[key] = value
    return clean


class ActionRequest(BaseModel):
    id: str = Field(default_factory=lambda: new_id("act"))
    tool: str
    level: ActionLevelField
    summary: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    source: str = "tool"


class ConfirmationDecision(BaseModel):
    approved: bool
    reason: str = ""
    decided_by: str = "policy"


class AuditEntry(BaseModel):
    ts: float
    request: ActionRequest
    decision: ConfirmationDecision


ConfirmationHook = Callable[[ActionRequest], Awaitable[ConfirmationDecision | bool]]


class GuardrailPolicy(BaseModel):
    auto_approve_up_to: ActionLevelField = ActionLevel.LOCAL_WRITE
    max_level: ActionLevelField = ActionLevel.EXTERNAL_ACTION
    confirmation_timeout_s: float = Field(default=120.0, gt=0)

    @classmethod
    def from_config(cls, config: GuardrailConfig) -> GuardrailPolicy:
        return cls(
            auto_approve_up_to=config.auto_approve_up_to,
            max_level=config.max_level,
            confirmation_timeout_s=config.confirmation_timeout_s,
        )


class GuardrailEngine:
    def __init__(
        self,
        policy: GuardrailPolicy | None = None,
        *,
        hook: ConfirmationHook | None = None,
        bus: EventBus | None = None,
        clock: Clock | None = None,
        audit_size: int = 1000,
    ) -> None:
        self.policy = policy or GuardrailPolicy()
        self._hook = hook
        self._bus = bus
        self._clock: Clock = clock or SystemClock()
        self._audit: deque[AuditEntry] = deque(maxlen=audit_size)

    @property
    def hook(self) -> ConfirmationHook | None:
        return self._hook

    def set_hook(self, hook: ConfirmationHook | None) -> None:
        self._hook = hook

    @property
    def audit_log(self) -> list[AuditEntry]:
        return list(self._audit)

    async def evaluate(self, request: ActionRequest) -> ConfirmationDecision:
        """Decide on ``request``; never raises for a denial."""
        policy = self.policy
        if request.level > policy.max_level:
            decision = ConfirmationDecision(
                approved=False,
                reason=f"{request.level.name} actions are disabled (max level {policy.max_level.name})",
            )
        elif request.level <= policy.auto_approve_up_to:
            decision = ConfirmationDecision(approved=True, reason="auto-approved by policy")
        elif self._hook is None:
            decision = ConfirmationDecision(
                approved=False, reason="confirmation required but no confirmation hook is configured"
            )
        else:
            try:
                raw = await asyncio.wait_for(self._hook(request), timeout=policy.confirmation_timeout_s)
            except TimeoutError:
                decision = ConfirmationDecision(approved=False, reason="confirmation timed out", decided_by="timeout")
            except Exception as exc:  # a broken hook must fail closed
                decision = ConfirmationDecision(
                    approved=False, reason=f"confirmation hook failed: {exc}", decided_by="error"
                )
            else:
                decision = (
                    raw
                    if isinstance(raw, ConfirmationDecision)
                    else ConfirmationDecision(
                        approved=bool(raw), reason="approved" if raw else "declined", decided_by="hook"
                    )
                )
        self._audit.append(AuditEntry(ts=self._clock.now(), request=request, decision=decision))
        if self._bus is not None:
            self._bus.publish(
                EventKind.TOOL,
                "guardrail.decision",
                request=request.model_dump(mode="json"),
                decision=decision.model_dump(mode="json"),
            )
        return decision

    async def authorize(self, request: ActionRequest) -> ConfirmationDecision:
        """Like :meth:`evaluate` but raises :class:`ActionDeniedError` on denial."""
        decision = await self.evaluate(request)
        if not decision.approved:
            raise ActionDeniedError(f"{request.tool} ({request.level.name}) denied: {decision.reason}")
        return decision


# --------------------------------------------------------------------------- hooks


async def deny_all(request: ActionRequest) -> ConfirmationDecision:
    return ConfirmationDecision(approved=False, reason="denied by deny_all hook", decided_by="deny_all")


async def approve_all(request: ActionRequest) -> ConfirmationDecision:
    """Development/testing only: approves everything that reaches the hook."""
    return ConfirmationDecision(approved=True, reason="approved by approve_all hook", decided_by="approve_all")


class ConsoleConfirmationHook:
    """Ask on the terminal. Suitable for interactive CLI sessions."""

    def __init__(self, *, input_fn: Callable[[str], str] = input, output: TextIO | None = None) -> None:
        self._input = input_fn
        self._output = output or sys.stderr

    async def __call__(self, request: ActionRequest) -> ConfirmationDecision:
        prompt = (
            f"\n[sub-agent-os] {request.level.name} action requested by {request.source}:\n"
            f"  {request.tool}: {request.summary}\nApprove? [y/N] "
        )
        self._output.write(prompt)
        self._output.flush()
        answer = await asyncio.to_thread(self._input, "")
        approved = answer.strip().lower() in ("y", "yes")
        return ConfirmationDecision(
            approved=approved,
            reason="approved at console" if approved else "declined at console",
            decided_by="console",
        )


class PendingConfirmations:
    """Confirmation queue resolved from a UI (the dashboard) or an API call."""

    def __init__(self, *, bus: EventBus | None = None) -> None:
        self._bus = bus
        self._pending: dict[str, tuple[ActionRequest, asyncio.Future[ConfirmationDecision]]] = {}

    async def __call__(self, request: ActionRequest) -> ConfirmationDecision:
        future: asyncio.Future[ConfirmationDecision] = asyncio.get_running_loop().create_future()
        self._pending[request.id] = (request, future)
        self._publish("confirmation.requested", request=request.model_dump(mode="json"))
        try:
            return await future
        finally:
            self._pending.pop(request.id, None)
            if not future.done():
                future.cancel()
                self._publish("confirmation.expired", id=request.id)

    def resolve(self, request_id: str, approved: bool, *, reason: str = "", decided_by: str = "dashboard") -> bool:
        entry = self._pending.get(request_id)
        if entry is None or entry[1].done():
            return False
        decision = ConfirmationDecision(
            approved=approved, reason=reason or ("approved" if approved else "declined"), decided_by=decided_by
        )
        entry[1].set_result(decision)
        self._publish("confirmation.resolved", id=request_id, decision=decision.model_dump(mode="json"))
        return True

    def pending(self) -> list[ActionRequest]:
        return [request for request, _ in self._pending.values()]

    def _publish(self, name: str, /, **data: Any) -> None:
        if self._bus is not None:
            self._bus.publish(EventKind.CONFIRMATION, name, **data)
