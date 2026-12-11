"""Per-provider resilience primitives: circuit breaker and rate limiter."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import StrEnum

from sub_agent_os.core.clock import Clock
from sub_agent_os.core.config import CircuitConfig, RateLimitConfig


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Classic three-state breaker for *errors* (quota is handled separately).

    After ``failure_threshold`` consecutive failures the circuit opens and the
    provider is skipped for ``recovery_s``; then a single trial request is
    allowed (half-open). Success closes the circuit, failure re-opens it.
    """

    def __init__(self, config: CircuitConfig, clock: Clock) -> None:
        self._config = config
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_in_flight = False

    @property
    def state(self) -> CircuitState:
        if self._opened_at is None:
            return CircuitState.CLOSED
        if self._clock.monotonic() - self._opened_at >= self._config.recovery_s:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    @property
    def failures(self) -> int:
        return self._failures

    def seconds_until_half_open(self) -> float:
        if self._opened_at is None:
            return 0.0
        elapsed = self._clock.monotonic() - self._opened_at
        return max(0.0, self._config.recovery_s - elapsed)

    def available(self) -> bool:
        """Non-mutating check used when planning a route."""
        state = self.state
        return state is CircuitState.CLOSED or (
            state is CircuitState.HALF_OPEN and not self._trial_in_flight
        )

    def acquire(self) -> bool:
        """Mutating check used right before dispatching a request."""
        state = self.state
        if state is CircuitState.CLOSED:
            return True
        if state is CircuitState.HALF_OPEN and not self._trial_in_flight:
            self._trial_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._trial_in_flight = False

    def record_failure(self) -> None:
        self._failures += 1
        self._trial_in_flight = False
        if self._opened_at is not None or self._failures >= self._config.failure_threshold:
            self._opened_at = self._clock.monotonic()

    def release_trial(self) -> None:
        """A half-open trial ended without a verdict (e.g. quota spillover)."""
        self._trial_in_flight = False

    def reset(self) -> None:
        self.record_success()


class ProviderRateLimiter:
    """Bounded concurrency plus minimum spacing between request starts."""

    def __init__(self, config: RateLimitConfig, clock: Clock) -> None:
        self._config = config
        self._clock = clock
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        self._spacing_lock = asyncio.Lock()
        self._next_start = float("-inf")

    @property
    def config(self) -> RateLimitConfig:
        return self._config

    def projected_wait(self) -> float:
        return max(0.0, self._next_start - self._clock.monotonic())

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        async with self._semaphore:
            async with self._spacing_lock:
                wait = self._next_start - self._clock.monotonic()
                if wait > 0:
                    await self._clock.sleep(wait)
                self._next_start = self._clock.monotonic() + self._config.min_interval_s
            yield
