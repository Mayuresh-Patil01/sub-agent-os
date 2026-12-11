"""Routing and quota-spillover behaviour of the tier-aware router."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.core.clock import FakeClock
from sub_agent_os.core.config import Settings
from sub_agent_os.core.errors import (
    AllProvidersFailedError,
    InvalidRequestError,
    NoRouteError,
    ProviderUnavailableError,
    QuotaExhaustedError,
    RateLimitedError,
)
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import ChatRequest, ImagePart, Message, Role, TaskKind, TextPart
from sub_agent_os.gateway.providers.mock import MockProvider
from sub_agent_os.gateway.quota import QuotaManager
from sub_agent_os.gateway.resilience import CircuitState
from sub_agent_os.gateway.router import CandidateState, TierAwareRouter
from tests.conftest import make_settings

CODE = "Refactor this Python function and add unit tests"
RESEARCH = "Research the state of the art in battery chemistry and cite sources"
BRAINSTORM = "Brainstorm names for a coffee shop"


class Harness:
    def __init__(self, settings: Settings, clock: FakeClock) -> None:
        self.clock = clock
        self.bus = EventBus(clock=clock)
        self.quota = QuotaManager(settings.providers, clock=clock, bus=self.bus)
        self.mocks = {name: MockProvider(name, cfg, clock=clock) for name, cfg in settings.providers.items()}
        self.router = TierAwareRouter(settings, self.mocks, self.quota, clock=clock, bus=self.bus)

    async def ask(self, text: str, **kwargs: Any) -> Any:
        return await self.router.complete(ChatRequest.model_validate({"messages": [Message.user(text)], **kwargs}))

    def use(self, provider: str, times: int) -> None:
        for _ in range(times):
            self.quota.record(provider)


def circuit(h: Harness, provider: str) -> CircuitState:
    return h.router.breakers[provider].state


@pytest.fixture
def make(tmp_path: Path, clock: FakeClock) -> Callable[..., Harness]:
    def build(overrides: dict[str, Any] | None = None) -> Harness:
        return Harness(make_settings(tmp_path, overrides, realistic_spacing=True), clock)

    return build


@pytest.fixture
def h(make: Callable[..., Harness]) -> Harness:
    return make()


@pytest.mark.parametrize(
    ("prompt", "provider"),
    [(CODE, "claude_pro"), (RESEARCH, "gemini_pro"), (BRAINSTORM, "chatgpt_free"), ("What's 7*6?", "chatgpt_free")],
)
async def test_routes_by_provider_strength(h: Harness, prompt: str, provider: str) -> None:
    response = await h.ask(prompt)
    assert response.provider == provider
    assert response.route is not None
    assert not response.route.spillover


async def test_multimodal_prefers_gemini_and_skips_incapable(h: Harness) -> None:
    pdf = {"type": "document", "media_type": "application/pdf", "data": "JVBERi0" * 50}
    message = {"role": "user", "content": [{"type": "text", "text": "summarise"}, pdf]}
    decision = h.router.decide(ChatRequest.model_validate({"messages": [message]}))
    assert decision.task is TaskKind.MULTIMODAL
    assert decision.chosen == "gemini_pro"
    chatgpt = decision.evaluation("chatgpt_free")
    assert chatgpt is not None
    assert chatgpt.state is CandidateState.INCAPABLE


async def test_oversized_context_has_no_route(h: Harness) -> None:
    h.use("gemini_pro", 30)
    decision = h.router.decide(ChatRequest(messages=[Message.user("analyse " + "token " * 150_000)]))  # ~225k
    assert decision.chosen is None  # only Gemini's 1M window fits, and it is busy
    assert "exceed" in decision.reason


async def test_long_context_never_spills_to_small_context_window(h: Harness) -> None:
    h.use("gemini_pro", 30)  # per-minute window full
    decision = h.router.decide(ChatRequest(messages=[Message.user("analyse " + "token " * 120_000)]))  # ~180k tokens
    assert decision.task is TaskKind.LONG_CONTEXT
    assert decision.chosen == "claude_pro"
    assert decision.spillover
    chatgpt = decision.evaluation("chatgpt_free")
    assert chatgpt is not None
    assert chatgpt.state is CandidateState.INCAPABLE
    assert "context" in chatgpt.reason


async def test_near_limit_primary_spills_over_but_keeps_reserve(h: Harness) -> None:
    h.use("claude_pro", 40)  # 41/45 >= 90% threshold
    response = await h.ask(CODE)
    assert response.provider == "gemini_pro"
    assert response.route is not None
    assert response.route.spillover
    assert response.route.primary == "claude_pro"
    assert "near limit" in response.route.reason
    pinned = await h.ask(CODE, model="claude-pro")  # explicit pin may use the reserve
    assert pinned.provider == "claude_pro"


async def test_near_limit_provider_is_still_used_when_nothing_else_can(make: Callable[..., Harness]) -> None:
    h = make()
    h.use("claude_pro", 41)
    h.quota.mark_exhausted("gemini_pro", until=h.clock.now() + 600, reason="limit")
    h.quota.mark_exhausted("chatgpt_free", until=h.clock.now() + 600, reason="limit")
    response = await h.ask(CODE)
    assert response.provider == "claude_pro"


async def test_exhausted_window_spills_and_returns_after_reset(h: Harness) -> None:
    h.use("claude_pro", 45)
    spilled = await h.ask(CODE)
    assert spilled.provider == "gemini_pro"
    h.clock.advance(5 * 3600)  # Claude's 5-hour session resets
    back = await h.ask(CODE)
    assert back.provider == "claude_pro"


async def test_provider_reported_limit_triggers_cooldown_and_spillover(h: Harness) -> None:
    reset_at = h.clock.now() + 3600
    h.mocks["claude_pro"].fail_next(QuotaExhaustedError("Claude AI usage limit reached", reset_at=reset_at))
    first = await h.ask(CODE)
    assert first.provider == "gemini_pro"
    assert first.route is not None
    assert first.route.attempts[0] == "claude_pro:quota_exhausted"
    second = await h.ask(CODE)  # cooldown: Claude is not even tried
    assert second.provider == "gemini_pro"
    assert h.mocks["claude_pro"].call_count == 1
    h.clock.set(reset_at)
    assert (await h.ask(CODE)).provider == "claude_pro"


async def test_mock_hard_cap_is_learned_from_the_provider(h: Harness) -> None:
    h.mocks["claude_pro"].set_hard_limit(2, reset_in_s=900)
    providers = [(await h.ask(CODE)).provider for _ in range(4)]
    assert providers == ["claude_pro", "claude_pro", "gemini_pro", "gemini_pro"]
    status = h.quota.status("claude_pro")
    assert status.state.value == "cooldown"
    assert status.cooldown_until == pytest.approx(h.clock.now() + 900)


async def test_short_rate_limit_is_retried_on_the_same_provider(h: Harness) -> None:
    h.mocks["claude_pro"].fail_next(RateLimitedError("slow down", retry_after=2.0))
    response = await h.ask(CODE)
    assert response.provider == "claude_pro"
    assert 2.0 in h.clock.slept
    assert response.route is not None
    assert response.route.attempts == ["claude_pro:rate_limited", "claude_pro:ok"]


async def test_long_rate_limit_spills_and_cools_down(h: Harness) -> None:
    h.mocks["claude_pro"].fail_next(RateLimitedError("slow down", retry_after=120))
    response = await h.ask(CODE)
    assert response.provider == "gemini_pro"
    assert h.quota.check("claude_pro").state.value == "cooldown"


async def test_transient_errors_retry_then_spill_and_open_circuit(make: Callable[..., Harness]) -> None:
    h = make({"routing": {"max_attempts_per_provider": 2}, "circuit": {"failure_threshold": 2, "recovery_s": 30}})
    h.mocks["claude_pro"].fail_next(ProviderUnavailableError("502"), times=2)
    response = await h.ask(CODE)
    assert response.provider == "gemini_pro"
    assert h.router.breakers["claude_pro"].state is CircuitState.OPEN
    decision = h.router.decide(ChatRequest(messages=[Message.user(CODE)]))
    claude = decision.evaluation("claude_pro")
    assert claude is not None
    assert claude.state is CandidateState.CIRCUIT_OPEN
    h.clock.advance(30)  # half-open: one trial request goes through and closes the circuit
    assert (await h.ask(CODE)).provider == "claude_pro"
    assert circuit(h, "claude_pro") is CircuitState.CLOSED


async def test_invalid_request_everywhere_raises_invalid_request(h: Harness) -> None:
    for mock in h.mocks.values():
        mock.fail_next(InvalidRequestError("bad schema"))
    with pytest.raises(InvalidRequestError):
        await h.ask(CODE)
    assert all(h.router.breakers[name].state is CircuitState.CLOSED for name in h.mocks)


async def test_all_quota_exhausted_raises_no_route_with_retry_time(h: Harness) -> None:
    for name in h.mocks:
        h.quota.mark_exhausted(name, until=h.clock.now() + 100 * (list(h.mocks).index(name) + 1), reason="limit")
    with pytest.raises(NoRouteError) as caught:
        await h.ask(CODE)
    assert caught.value.retry_at == pytest.approx(h.clock.now() + 100)


async def test_all_providers_failing_raises_all_failed(h: Harness) -> None:
    for mock in h.mocks.values():
        mock.fail_next(ProviderUnavailableError("down", retryable=False))
    with pytest.raises(AllProvidersFailedError) as caught:
        await h.ask(CODE)
    assert [provider for provider, _ in caught.value.attempts] == ["claude_pro", "gemini_pro", "chatgpt_free"]


async def test_unexpected_adapter_exception_is_contained(h: Harness) -> None:
    h.mocks["claude_pro"].fail_next(ZeroDivisionError("adapter bug"))
    response = await h.ask(CODE)
    assert response.provider == "gemini_pro"


async def test_defers_for_imminent_reset_instead_of_spilling(make: Callable[..., Harness]) -> None:
    h = make({"routing": {"defer_if_reset_within_s": 120}})
    h.quota.mark_exhausted("claude_pro", until=h.clock.now() + 90, reason="limit")
    with h.bus.subscribe([EventKind.ROUTE]) as events:
        response = await h.ask(CODE)
        names = [e.name for e in events.drain()]
    assert response.provider == "claude_pro"
    assert 90 in h.clock.slept
    assert names[0] == "route.deferred"


async def test_does_not_defer_when_reset_is_far(make: Callable[..., Harness]) -> None:
    h = make({"routing": {"defer_if_reset_within_s": 60}})
    h.quota.mark_exhausted("claude_pro", until=h.clock.now() + 3600, reason="limit")
    assert (await h.ask(CODE)).provider == "gemini_pro"


async def test_pinned_provider_never_spills(h: Harness) -> None:
    h.quota.mark_exhausted("claude_pro", until=h.clock.now() + 600, reason="limit")
    with pytest.raises(NoRouteError):
        await h.ask(RESEARCH, model="claude")


async def test_model_aliases_and_task_hints(h: Harness) -> None:
    assert h.router.resolve_model("auto") == (None, None)
    assert h.router.resolve_model("auto:research") == (None, TaskKind.RESEARCH)
    assert h.router.resolve_model("Gemini-Pro") == ("gemini_pro", None)
    assert h.router.resolve_model("gpt-4o-mini") == (None, None)  # vendor ids are auto-routed
    with pytest.raises(InvalidRequestError):
        h.router.resolve_model("auto:nonsense")
    response = await h.ask("hello there", model="auto:coding")
    assert response.provider == "claude_pro"
    assert "auto:coding" in h.router.model_names()


async def test_concurrent_burst_respects_quota(make: Callable[..., Harness]) -> None:
    h = make(
        {
            "providers": {
                "claude_pro": {
                    "quotas": [{"name": "s", "kind": "session", "window_s": 18000, "limit": 3}],
                    "spillover_threshold": 1.0,
                    "rate_limit": {"max_concurrency": 10},
                }
            }
        }
    )
    h.mocks["claude_pro"].latency_s = 0.01
    responses = await asyncio.gather(*(h.ask(CODE) for _ in range(8)))
    providers = [r.provider for r in responses]
    assert providers.count("claude_pro") == 3
    assert h.quota.status("claude_pro").windows[0].used == 3


async def test_chatgpt_free_spacing_guard(h: Harness) -> None:
    start = h.clock.monotonic()
    await h.ask(BRAINSTORM)
    await h.ask("Brainstorm slogans for a gym")
    assert h.clock.monotonic() - start >= 8.0  # min_interval_s from the conservative guard


async def test_chatgpt_free_per_minute_guard_spills_to_pro(h: Harness) -> None:
    providers = []
    for i in range(4):
        providers.append((await h.ask(f"Brainstorm idea set {i}")).provider)
    assert providers[:2] == ["chatgpt_free", "chatgpt_free"]
    assert providers[2:] == ["gemini_pro", "gemini_pro"]  # 3rd/minute is near limit (80%)


async def test_cross_check_uses_a_different_provider(h: Harness) -> None:
    answer = await h.ask(CODE)
    review = await h.router.cross_check(CODE, answer)
    assert answer.provider == "claude_pro"
    assert review.provider == "chatgpt_free"
    assert review.route is not None
    assert review.route.task is TaskKind.CROSS_CHECK
    pinned = await h.router.cross_check(CODE, answer, reviewer="gemini-pro")
    assert pinned.provider == "gemini_pro"


async def test_route_events_describe_spillover(h: Harness) -> None:
    h.use("claude_pro", 45)
    with h.bus.subscribe([EventKind.ROUTE]) as events:
        await h.ask(CODE)
        published = events.drain()
    decided = next(e for e in published if e.name == "route.decided")
    completed = next(e for e in published if e.name == "route.completed")
    assert decided.data["chosen"] == "gemini_pro"
    assert decided.data["spillover"] is True
    assert completed.data["provider"] == "gemini_pro"
    assert completed.data["primary"] == "claude_pro"


async def test_disabled_provider_is_skipped(make: Callable[..., Harness]) -> None:
    h = make({"providers": {"claude_pro": {"enabled": False}}})
    response = await h.ask(CODE)
    assert response.provider == "gemini_pro"


async def test_vision_request_skips_text_only_provider(make: Callable[..., Harness]) -> None:
    h = make({"providers": {"gemini_pro": {"enabled": False}, "claude_pro": {"capabilities": ["text"]}}})
    message = Message(role=Role.USER, content=[TextPart(text="what is this?"), ImagePart(url="https://x/y.png")])
    response = await h.router.complete(ChatRequest(messages=[message]))
    assert response.provider == "chatgpt_free"


def test_rules_table_and_provider_info(h: Harness) -> None:
    table = {row["task"]: row["prefer"] for row in h.router.rules_table()}
    assert table["coding"][0] == "claude_pro"
    assert table["research"][0] == "gemini_pro"
    assert table["brainstorm"][0] == "chatgpt_free"
    info = {p["name"]: p for p in h.router.provider_info()}
    assert info["chatgpt_free"]["role"] == "secondary"
    assert info["claude_pro"]["transport"] == "mock"
