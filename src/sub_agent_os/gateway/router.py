"""Tier-aware multi-provider router.

Routing is a two-step process:

1. :meth:`TierAwareRouter.decide` classifies the request, takes the task's
   preference list from the routing rules and evaluates every candidate:
   enabled? capable (vision, documents, tools, context window)? circuit
   closed? quota available / near limit / exhausted / cooling down?
   Available providers keep their preference order; *near-limit* providers move
   behind them (their remaining headroom is reserved for pinned requests and
   for when nothing else can serve); exhausted ones drop out. Choosing anything
   other than the task's primary is a *spillover*.

2. :meth:`TierAwareRouter.complete` walks the candidates. Each attempt
   reserves quota, respects the provider's concurrency/spacing guard, then:
   success commits usage; a provider-reported quota limit puts the provider in
   cooldown and spills over; short rate limits are retried after
   ``retry-after``; transient errors are retried with backoff and counted by
   the circuit breaker; invalid requests spill over without penalty.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import RoutingRule, Settings
from sub_agent_os.core.errors import (
    AllProvidersFailedError,
    InvalidRequestError,
    NoRouteError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitedError,
)
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import ChatRequest, ChatResponse, Message, RouteInfo, TaskKind, new_id
from sub_agent_os.gateway.classifier import Classification, TaskClassifier
from sub_agent_os.gateway.providers.base import ProviderAdapter
from sub_agent_os.gateway.quota import QuotaManager, QuotaState
from sub_agent_os.gateway.resilience import CircuitBreaker, ProviderRateLimiter

logger = logging.getLogger(__name__)

AUTO_MODELS = frozenset({"", "auto", "default", "sub-agent-os", "subagent"})


class CandidateState(StrEnum):
    AVAILABLE = "available"
    NEAR_LIMIT = "near_limit"
    EXHAUSTED = "exhausted"
    COOLDOWN = "cooldown"
    CIRCUIT_OPEN = "circuit_open"
    INCAPABLE = "incapable"
    DISABLED = "disabled"
    EXCLUDED = "excluded"


_QUOTA_TO_CANDIDATE = {
    QuotaState.AVAILABLE: CandidateState.AVAILABLE,
    QuotaState.NEAR_LIMIT: CandidateState.NEAR_LIMIT,
    QuotaState.EXHAUSTED: CandidateState.EXHAUSTED,
    QuotaState.COOLDOWN: CandidateState.COOLDOWN,
}


class CandidateEvaluation(BaseModel):
    provider: str
    rank: int
    state: CandidateState
    reason: str
    resets_at: float | None = None


class RoutingDecision(BaseModel):
    id: str = Field(default_factory=lambda: new_id("route"))
    task: TaskKind
    confidence: float
    signals: list[str]
    est_tokens: int
    requested_model: str
    pinned: str | None
    primary: str | None
    candidates: list[str]
    evaluations: list[CandidateEvaluation]
    spillover: bool
    reason: str
    rule_reason: str
    retry_at: float | None = None

    @property
    def chosen(self) -> str | None:
        return self.candidates[0] if self.candidates else None

    def evaluation(self, provider: str) -> CandidateEvaluation | None:
        return next((e for e in self.evaluations if e.provider == provider), None)


class AttemptRecord(BaseModel):
    provider: str
    outcome: str
    detail: str = ""
    latency_ms: float = 0.0


class TierAwareRouter:
    def __init__(
        self,
        settings: Settings,
        providers: Mapping[str, ProviderAdapter],
        quota: QuotaManager,
        *,
        clock: Clock | None = None,
        bus: EventBus | None = None,
        classifier: TaskClassifier | None = None,
    ) -> None:
        self._settings = settings
        self._routing = settings.routing
        self._providers = dict(providers)
        self._quota = quota
        self._clock: Clock = clock or SystemClock()
        self._bus = bus
        self._classifier = classifier or TaskClassifier(settings.routing)
        self.breakers = {
            name: CircuitBreaker(settings.circuit, self._clock) for name in settings.providers
        }
        self.limiters = {
            name: ProviderRateLimiter(config.rate_limit, self._clock)
            for name, config in settings.providers.items()
        }
        self._aliases: dict[str, str] = {}
        for name, config in settings.providers.items():
            for alias in (name, name.replace("_", "-"), *config.aliases):
                self._aliases[alias.lower()] = name

    # -- introspection -------------------------------------------------------

    @property
    def providers(self) -> dict[str, ProviderAdapter]:
        return dict(self._providers)

    @property
    def quota(self) -> QuotaManager:
        return self._quota

    def rule_for(self, task: TaskKind) -> RoutingRule:
        rule = self._routing.rule_for(task)
        return rule or RoutingRule(task=task, prefer=list(self._routing.default), reason="default order")

    def rules_table(self) -> list[dict[str, Any]]:
        return [
            {"task": task.value, "prefer": rule.prefer, "reason": rule.reason}
            for task in TaskKind
            for rule in [self.rule_for(task)]
        ]

    def provider_info(self) -> list[dict[str, Any]]:
        info = []
        for name, config in self._settings.providers.items():
            adapter = self._providers.get(name)
            info.append(
                {
                    "name": name,
                    "display_name": config.display_name,
                    "role": config.role,
                    "tier": config.tier,
                    "description": config.description,
                    "enabled": config.enabled,
                    "capabilities": [c.value for c in config.capabilities],
                    "context_window": config.context_window,
                    "transport": adapter.transport if adapter else "none",
                    "aliases": [name.replace("_", "-"), *config.aliases],
                    "circuit": self.breakers[name].state.value,
                    "rate_limit": config.rate_limit.model_dump(),
                }
            )
        return info

    def model_names(self) -> list[str]:
        names = ["auto", *[f"auto:{task.value}" for task in TaskKind]]
        for name, config in self._settings.providers.items():
            names.extend([name.replace("_", "-"), *config.aliases])
        return list(dict.fromkeys(names))

    def resolve_model(self, model: str) -> tuple[str | None, TaskKind | None]:
        """Map a client-supplied model name to (pinned provider, task hint)."""
        key = model.strip().lower()
        if key in AUTO_MODELS:
            return None, None
        for prefix in ("auto:", "auto/"):
            if key.startswith(prefix):
                try:
                    return None, TaskKind(key[len(prefix) :])
                except ValueError:
                    valid = ", ".join(t.value for t in TaskKind)
                    raise InvalidRequestError(f"unknown task in model {model!r}; valid: {valid}") from None
        if key in self._aliases:
            return self._aliases[key], None
        # Vendor model ids (e.g. what an SDK sends by default) are routed automatically.
        return None, None

    # -- planning ------------------------------------------------------------

    def classify(self, request: ChatRequest) -> Classification:
        _, alias_task = self.resolve_model(request.model)
        return self._classifier.classify(request, hint=alias_task)

    def _evaluate(
        self, name: str, rank: int, classification: Classification, exclude: Collection[str]
    ) -> CandidateEvaluation:
        config = self._settings.providers[name]
        if name in exclude:
            return CandidateEvaluation(provider=name, rank=rank, state=CandidateState.EXCLUDED, reason="excluded")
        if not config.enabled or name not in self._providers:
            return CandidateEvaluation(
                provider=name, rank=rank, state=CandidateState.DISABLED, reason="disabled"
            )
        missing = classification.requires - config.capability_set
        if missing:
            return CandidateEvaluation(
                provider=name,
                rank=rank,
                state=CandidateState.INCAPABLE,
                reason="missing capability: " + ", ".join(sorted(m.value for m in missing)),
            )
        if classification.est_tokens > config.context_window:
            return CandidateEvaluation(
                provider=name,
                rank=rank,
                state=CandidateState.INCAPABLE,
                reason=f"~{classification.est_tokens:,} tokens exceed the {config.context_window:,}-token context",
            )
        breaker = self.breakers[name]
        if not breaker.available():
            return CandidateEvaluation(
                provider=name,
                rank=rank,
                state=CandidateState.CIRCUIT_OPEN,
                reason=f"circuit open after {breaker.failures} consecutive failures",
                resets_at=self._clock.now() + breaker.seconds_until_half_open(),
            )
        check = self._quota.check(name, est_tokens=classification.est_tokens)
        return CandidateEvaluation(
            provider=name,
            rank=rank,
            state=_QUOTA_TO_CANDIDATE[check.state],
            reason=check.reason,
            resets_at=check.resets_at,
        )

    def decide(self, request: ChatRequest, *, exclude: Collection[str] = ()) -> RoutingDecision:
        pinned, alias_task = self.resolve_model(request.model)
        classification = self._classifier.classify(request, hint=alias_task)
        rule = self.rule_for(classification.task)
        if pinned is not None:
            order = [pinned]
        else:
            order = list(dict.fromkeys(rule.prefer))
            if self._routing.fallback_to_any:
                for name in [*self._routing.default, *self._settings.providers]:
                    if name not in order:
                        order.append(name)
        evaluations = [self._evaluate(name, rank, classification, exclude) for rank, name in enumerate(order)]
        candidates = [e.provider for e in evaluations if e.state is CandidateState.AVAILABLE] + [
            e.provider for e in evaluations if e.state is CandidateState.NEAR_LIMIT
        ]
        primary = next((e.provider for e in evaluations if e.state is not CandidateState.EXCLUDED), None)
        chosen = candidates[0] if candidates else None
        spillover = chosen is not None and chosen != primary
        retry_at: float | None = None
        if chosen is None:
            waits = [e.resets_at for e in evaluations if e.resets_at is not None]
            retry_at = min(waits) if waits else None
        return RoutingDecision(
            task=classification.task,
            confidence=classification.confidence,
            signals=list(classification.signals),
            est_tokens=classification.est_tokens,
            requested_model=request.model,
            pinned=pinned,
            primary=primary,
            candidates=candidates,
            evaluations=evaluations,
            spillover=spillover,
            reason=self._explain(classification.task, rule, primary, chosen, evaluations),
            rule_reason=rule.reason,
            retry_at=retry_at,
        )

    @staticmethod
    def _explain(
        task: TaskKind,
        rule: RoutingRule,
        primary: str | None,
        chosen: str | None,
        evaluations: list[CandidateEvaluation],
    ) -> str:
        if chosen is None:
            blocked = "; ".join(f"{e.provider}: {e.reason}" for e in evaluations)
            return f"no provider can serve {task.value} right now ({blocked})"
        if chosen == primary:
            return f"{task.value} -> {chosen}: {rule.reason or 'preferred provider'}"
        primary_eval = next((e for e in evaluations if e.provider == primary), None)
        why = primary_eval.reason if primary_eval else "unavailable"
        return f"{task.value} -> {chosen}: spillover from {primary} ({why})"

    def _defer_seconds(self, decision: RoutingDecision) -> float | None:
        window = self._routing.defer_if_reset_within_s
        if window <= 0 or decision.pinned is not None or decision.primary is None:
            return None
        primary = decision.evaluation(decision.primary)
        if primary is None or primary.resets_at is None:
            return None
        if primary.state not in (CandidateState.EXHAUSTED, CandidateState.COOLDOWN):
            return None
        wait = primary.resets_at - self._clock.now()
        return wait if 0 < wait <= window else None

    # -- execution -----------------------------------------------------------

    async def complete(self, request: ChatRequest, *, exclude: Collection[str] = ()) -> ChatResponse:
        decision = self.decide(request, exclude=exclude)
        wait = self._defer_seconds(decision)
        if wait is not None:
            self._publish(
                "route.deferred",
                route_id=decision.id,
                task=decision.task.value,
                provider=decision.primary,
                wait_s=round(wait, 3),
            )
            await self._clock.sleep(wait)
            decision = self.decide(request, exclude=exclude)
        self._publish("route.decided", **self._decision_summary(decision))
        if not decision.candidates:
            self._publish("route.failed", route_id=decision.id, task=decision.task.value, reason=decision.reason)
            raise NoRouteError(decision.reason, retry_at=decision.retry_at)

        attempts: list[AttemptRecord] = []
        for provider in decision.candidates:
            response = await self._try_provider(provider, request, decision, attempts)
            if response is None:
                continue
            response.route = RouteInfo(
                task=decision.task,
                provider=provider,
                reason=decision.reason if provider == decision.chosen else self._spill_reason(decision, provider, attempts),
                primary=decision.primary,
                spillover=provider != decision.primary,
                attempts=[f"{a.provider}:{a.outcome}" for a in attempts],
            )
            self._publish(
                "route.completed",
                route_id=decision.id,
                task=decision.task.value,
                provider=provider,
                primary=decision.primary,
                spillover=provider != decision.primary,
                reason=response.route.reason,
                latency_ms=round(response.latency_ms, 1),
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                attempts=[a.model_dump() for a in attempts],
            )
            return response

        self._publish(
            "route.failed",
            route_id=decision.id,
            task=decision.task.value,
            reason="all candidates failed",
            attempts=[a.model_dump() for a in attempts],
        )
        if attempts and all(a.outcome == "invalid_request" for a in attempts):
            raise InvalidRequestError(attempts[-1].detail)
        if attempts and all(a.outcome in ("quota", "quota_exhausted", "rate_limited") for a in attempts):
            retry = self.decide(request, exclude=exclude).retry_at
            raise NoRouteError(
                "every candidate is out of quota: "
                + "; ".join(f"{a.provider}: {a.detail}" for a in attempts),
                retry_at=retry,
            )
        raise AllProvidersFailedError(
            "all candidate providers failed", attempts=[(a.provider, f"{a.outcome}: {a.detail}") for a in attempts]
        )

    @staticmethod
    def _spill_reason(decision: RoutingDecision, provider: str, attempts: list[AttemptRecord]) -> str:
        failed = "; ".join(f"{a.provider} {a.outcome}" for a in attempts if a.provider != provider)
        return f"{decision.task.value} -> {provider}: spillover after {failed or 'earlier candidates failed'}"

    async def _try_provider(
        self,
        name: str,
        request: ChatRequest,
        decision: RoutingDecision,
        attempts: list[AttemptRecord],
    ) -> ChatResponse | None:
        adapter = self._providers[name]
        breaker = self.breakers[name]
        limiter = self.limiters[name]
        max_attempts = self._routing.max_attempts_per_provider
        for attempt in range(1, max_attempts + 1):
            if not breaker.acquire():
                attempts.append(AttemptRecord(provider=name, outcome="circuit_open", detail="circuit open"))
                return None
            reservation = self._quota.try_reserve(name, est_tokens=decision.est_tokens)
            if reservation is None:
                breaker.release_trial()
                reason = self._quota.check(name, est_tokens=decision.est_tokens).reason
                attempts.append(AttemptRecord(provider=name, outcome="quota", detail=reason))
                return None
            started = self._clock.monotonic()
            settled = False
            try:
                async with limiter.slot():
                    response = await adapter.complete(request)
                self._quota.commit(reservation, tokens=response.usage.total_tokens)
                breaker.record_success()
                settled = True
                attempts.append(
                    AttemptRecord(
                        provider=name, outcome="ok", latency_ms=(self._clock.monotonic() - started) * 1000
                    )
                )
                return response
            except QuotaExhaustedError as exc:
                until = self._quota.mark_exhausted(name, until=exc.reset_at, reason=str(exc)[:200])
                attempts.append(
                    AttemptRecord(provider=name, outcome="quota_exhausted", detail=f"{exc} (cooldown until {until:.0f})")
                )
                self._publish_attempt(decision, attempts[-1])
                return None
            except RateLimitedError as exc:
                attempts.append(AttemptRecord(provider=name, outcome="rate_limited", detail=str(exc)))
                self._publish_attempt(decision, attempts[-1])
                wait = exc.retry_after
                if attempt < max_attempts and wait is not None and wait <= self._routing.max_retry_after_s:
                    self._quota.release(reservation)
                    breaker.release_trial()
                    await self._clock.sleep(wait)
                    continue
                self._quota.mark_exhausted(
                    name, until=self._clock.now() + (wait if wait is not None else 60.0), reason=f"rate limited: {exc}"
                )
                return None
            except InvalidRequestError as exc:
                attempts.append(AttemptRecord(provider=name, outcome="invalid_request", detail=str(exc)))
                self._publish_attempt(decision, attempts[-1])
                return None
            except ProviderError as exc:
                breaker.record_failure()
                settled = True
                attempts.append(AttemptRecord(provider=name, outcome="error", detail=str(exc)))
                self._publish_attempt(decision, attempts[-1])
                if exc.retryable and attempt < max_attempts and breaker.available():
                    self._quota.release(reservation)
                    await self._clock.sleep(self._routing.retry_backoff_s * 2 ** (attempt - 1))
                    continue
                return None
            except Exception as exc:  # an adapter bug must never take the router down
                logger.exception("provider %s raised an unexpected error", name)
                breaker.record_failure()
                settled = True
                attempts.append(AttemptRecord(provider=name, outcome="error", detail=f"{type(exc).__name__}: {exc}"))
                self._publish_attempt(decision, attempts[-1])
                return None
            finally:
                # Idempotent: a no-op after commit, frees capacity on any failure or cancellation.
                self._quota.release(reservation)
                if not settled:
                    breaker.release_trial()
        return None

    async def cross_check(
        self, question: str, answer: ChatResponse, *, reviewer: str | None = None
    ) -> ChatResponse:
        """Ask a *different* provider (ChatGPT Free by default rules) for a second opinion."""
        prompt = (
            "Cross-check the answer below. Point out factual or logical errors, risky assumptions "
            "and missing edge cases; say 'LGTM' if it holds up.\n\n"
            f"Question:\n{question}\n\nAnswer from {answer.provider}:\n{answer.text()}"
        )
        request = ChatRequest(
            messages=[Message.user(prompt)],
            task_hint=TaskKind.CROSS_CHECK,
            model=reviewer or "auto",
        )
        return await self.complete(request, exclude=() if reviewer else (answer.provider,))

    # -- events --------------------------------------------------------------

    def _decision_summary(self, decision: RoutingDecision) -> dict[str, Any]:
        return {
            "route_id": decision.id,
            "task": decision.task.value,
            "requested_model": decision.requested_model,
            "chosen": decision.chosen,
            "primary": decision.primary,
            "spillover": decision.spillover,
            "reason": decision.reason,
            "candidates": decision.candidates,
            "evaluations": [e.model_dump(mode="json") for e in decision.evaluations],
        }

    def _publish_attempt(self, decision: RoutingDecision, attempt: AttemptRecord) -> None:
        self._publish("route.attempt", route_id=decision.id, task=decision.task.value, **attempt.model_dump())

    def _publish(self, name: str, /, **data: Any) -> None:
        if self._bus is not None:
            self._bus.publish(EventKind.ROUTE, name, **data)

    async def aclose(self) -> None:
        for adapter in self._providers.values():
            try:
                await adapter.aclose()
            except Exception:  # pragma: no cover - best-effort shutdown
                logger.exception("error closing provider %s", adapter.name)
