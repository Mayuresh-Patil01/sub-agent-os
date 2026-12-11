"""Tier-aware quota accounting.

Each provider has one or more *windows* (see :class:`QuotaWindowConfig`):

* ``rolling``  - usage inside a sliding window (e.g. 3 requests / minute);
* ``session``  - a window that opens with the first request and lasts N
  seconds (Claude Pro's 5-hour session, ChatGPT Free's message cap);
* ``daily``    - resets at a fixed local time (Gemini's midnight-Pacific reset).

Requests *reserve* capacity before they are dispatched and *commit* the
actual usage afterwards, so a burst of concurrent requests can never
overshoot a window. Provider-reported limits ("usage limit reached, resets at
3 PM") override the estimated counters through :meth:`QuotaManager.mark_exhausted`.
Usage events and cooldowns can be persisted (SQLite) so a restart does not
reset the counters.
"""

from __future__ import annotations

import bisect
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import ProviderConfig, QuotaUnit, QuotaWindowConfig, QuotaWindowKind
from sub_agent_os.core.events import EventBus, EventKind


class QuotaState(StrEnum):
    AVAILABLE = "available"
    NEAR_LIMIT = "near_limit"
    EXHAUSTED = "exhausted"
    COOLDOWN = "cooldown"


@dataclass(frozen=True, slots=True)
class UsageEvent:
    ts: float
    requests: int
    tokens: int


@dataclass(frozen=True, slots=True)
class Reservation:
    id: str
    provider: str
    ts: float
    requests: int
    tokens: int


@dataclass(frozen=True, slots=True)
class Cooldown:
    until: float
    reason: str


class WindowStatus(BaseModel):
    name: str
    kind: QuotaWindowKind
    unit: QuotaUnit
    limit: int
    used: int
    reserved: int
    remaining: int
    utilization: float
    window_start: float | None
    resets_at: float | None
    window_s: float | None = None
    reset_time: str | None = None
    reset_timezone: str | None = None


class ProviderQuotaStatus(BaseModel):
    provider: str
    display_name: str
    role: str
    tier: str
    state: QuotaState
    headroom: float
    spillover_threshold: float
    windows: list[WindowStatus]
    cooldown_until: float | None = None
    cooldown_reason: str | None = None
    next_change_at: float | None = None


class QuotaCheck(BaseModel):
    provider: str
    state: QuotaState
    allowed: bool
    reason: str
    resets_at: float | None = None
    binding_window: str | None = None


# --------------------------------------------------------------------------- persistence


class QuotaStore(Protocol):
    def load_events(self, since: float) -> list[tuple[str, UsageEvent]]: ...

    def append_event(self, provider: str, event: UsageEvent) -> None: ...

    def load_cooldowns(self) -> dict[str, Cooldown]: ...

    def save_cooldown(self, provider: str, cooldown: Cooldown) -> None: ...

    def clear_cooldown(self, provider: str) -> None: ...

    def close(self) -> None: ...


class MemoryQuotaStore:
    """Process-local store; share one instance between managers to simulate restarts."""

    def __init__(self) -> None:
        self.events: list[tuple[str, UsageEvent]] = []
        self.cooldowns: dict[str, Cooldown] = {}

    def load_events(self, since: float) -> list[tuple[str, UsageEvent]]:
        return [(p, e) for p, e in self.events if e.ts >= since]

    def append_event(self, provider: str, event: UsageEvent) -> None:
        self.events.append((provider, event))

    def load_cooldowns(self) -> dict[str, Cooldown]:
        return dict(self.cooldowns)

    def save_cooldown(self, provider: str, cooldown: Cooldown) -> None:
        self.cooldowns[provider] = cooldown

    def clear_cooldown(self, provider: str) -> None:
        self.cooldowns.pop(provider, None)

    def close(self) -> None:
        return None


class SqliteQuotaStore:
    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS usage_events (
        provider TEXT NOT NULL,
        ts REAL NOT NULL,
        requests INTEGER NOT NULL,
        tokens INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_usage_events_ts ON usage_events (ts);
    CREATE TABLE IF NOT EXISTS cooldowns (
        provider TEXT PRIMARY KEY,
        until REAL NOT NULL,
        reason TEXT NOT NULL
    );
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(self._SCHEMA)

    def load_events(self, since: float) -> list[tuple[str, UsageEvent]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT provider, ts, requests, tokens FROM usage_events WHERE ts >= ? ORDER BY ts",
                (since,),
            ).fetchall()
            self._conn.execute("DELETE FROM usage_events WHERE ts < ?", (since,))
        return [(str(p), UsageEvent(float(ts), int(r), int(t))) for p, ts, r, t in rows]

    def append_event(self, provider: str, event: UsageEvent) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO usage_events (provider, ts, requests, tokens) VALUES (?, ?, ?, ?)",
                (provider, event.ts, event.requests, event.tokens),
            )

    def load_cooldowns(self) -> dict[str, Cooldown]:
        with self._lock:
            rows = self._conn.execute("SELECT provider, until, reason FROM cooldowns").fetchall()
        return {str(p): Cooldown(float(until), str(reason)) for p, until, reason in rows}

    def save_cooldown(self, provider: str, cooldown: Cooldown) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO cooldowns (provider, until, reason) VALUES (?, ?, ?) "
                "ON CONFLICT(provider) DO UPDATE SET until = excluded.until, reason = excluded.reason",
                (provider, cooldown.until, cooldown.reason),
            )

    def clear_cooldown(self, provider: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM cooldowns WHERE provider = ?", (provider,))

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# --------------------------------------------------------------------------- window maths


@dataclass(frozen=True, slots=True)
class _WindowEval:
    used: int
    reserved: int
    start: float | None
    resets_at: float | None
    counted: tuple[UsageEvent, ...]


def _units(window: QuotaWindowConfig, requests: int, tokens: int) -> int:
    return requests if window.unit is QuotaUnit.REQUESTS else tokens


def daily_bounds(window: QuotaWindowConfig, now: float) -> tuple[float, float]:
    """Start and end (UNIX time) of the daily window containing ``now``.

    Arithmetic happens in local wall-clock time, so the reset stays at the
    configured local time across DST changes.
    """
    tz = ZoneInfo(window.reset_timezone)
    hour, minute = (int(part) for part in window.reset_time.split(":"))
    local_now = datetime.fromtimestamp(now, tz)
    today_reset = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    start = today_reset if local_now >= today_reset else today_reset - timedelta(days=1)
    end = start + timedelta(days=1)
    return start.timestamp(), end.timestamp()


def _evaluate(
    window: QuotaWindowConfig,
    events: Sequence[UsageEvent],
    reservations: Sequence[Reservation],
    now: float,
) -> _WindowEval:
    reserved = sum(_units(window, r.requests, r.tokens) for r in reservations)
    if window.kind is QuotaWindowKind.ROLLING:
        assert window.window_s is not None
        start = now - window.window_s
        counted = tuple(e for e in events if start < e.ts <= now)
        used = sum(_units(window, e.requests, e.tokens) for e in counted)
        resets_at = counted[0].ts + window.window_s if counted else None
        return _WindowEval(used, reserved, start, resets_at, counted)
    if window.kind is QuotaWindowKind.SESSION:
        assert window.window_s is not None
        anchor: float | None = None
        for event in events:
            if event.ts > now:
                break
            if anchor is None or event.ts >= anchor + window.window_s:
                anchor = event.ts
        if anchor is not None and now < anchor + window.window_s:
            counted = tuple(e for e in events if anchor <= e.ts <= now)
            used = sum(_units(window, e.requests, e.tokens) for e in counted)
            return _WindowEval(used, reserved, anchor, anchor + window.window_s, counted)
        if reservations:  # in-flight requests will open the next session
            opened = min(r.ts for r in reservations)
            return _WindowEval(0, reserved, opened, opened + window.window_s, ())
        return _WindowEval(0, reserved, None, None, ())
    start, end = daily_bounds(window, now)
    counted = tuple(e for e in events if start <= e.ts <= now)
    used = sum(_units(window, e.requests, e.tokens) for e in counted)
    return _WindowEval(used, reserved, start, end, counted)


def _fits_at(window: QuotaWindowConfig, evaluation: _WindowEval, need: int) -> float | None:
    """Earliest UNIX time at which ``need`` more units fit (``None`` if unknown)."""
    if window.kind is not QuotaWindowKind.ROLLING:
        return evaluation.resets_at
    assert window.window_s is not None
    excess = evaluation.used + evaluation.reserved + need - window.limit
    freed = 0
    for event in evaluation.counted:
        freed += _units(window, event.requests, event.tokens)
        if freed >= excess:
            return event.ts + window.window_s
    return None


# --------------------------------------------------------------------------- manager


class QuotaManager:
    def __init__(
        self,
        providers: Mapping[str, ProviderConfig],
        *,
        clock: Clock | None = None,
        store: QuotaStore | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self._providers = dict(providers)
        self._clock: Clock = clock or SystemClock()
        self._store: QuotaStore = store or MemoryQuotaStore()
        self._bus = bus
        self._lock = threading.RLock()
        self._events: dict[str, list[UsageEvent]] = {name: [] for name in self._providers}
        self._reservations: dict[str, dict[str, Reservation]] = {n: {} for n in self._providers}
        self._cooldowns: dict[str, Cooldown] = {}
        self._load()

    # -- setup ---------------------------------------------------------------

    def _retention_s(self, provider: str) -> float:
        windows = self._providers[provider].quotas
        return 3 * max((w.horizon_s for w in windows), default=86_400.0)

    def _load(self) -> None:
        now = self._clock.now()
        if not self._providers:
            return
        since = now - max(self._retention_s(p) for p in self._providers)
        for provider, event in self._store.load_events(since):
            if provider in self._events:
                bisect.insort(self._events[provider], event, key=lambda e: e.ts)
        for provider, cooldown in self._store.load_cooldowns().items():
            if provider in self._providers and cooldown.until > now:
                self._cooldowns[provider] = cooldown

    def _config(self, provider: str) -> ProviderConfig:
        try:
            return self._providers[provider]
        except KeyError:
            raise ValueError(f"unknown provider {provider!r}") from None

    @property
    def providers(self) -> list[str]:
        return list(self._providers)

    # -- queries -------------------------------------------------------------

    def check(self, provider: str, *, est_tokens: int = 0, requests: int = 1) -> QuotaCheck:
        with self._lock:
            return self._check_locked(provider, requests, est_tokens)

    def _active_cooldown(self, provider: str, now: float) -> Cooldown | None:
        cooldown = self._cooldowns.get(provider)
        if cooldown is None:
            return None
        if cooldown.until > now:
            return cooldown
        del self._cooldowns[provider]
        self._store.clear_cooldown(provider)
        return None

    def _check_locked(self, provider: str, requests: int, tokens: int) -> QuotaCheck:
        config = self._config(provider)
        now = self._clock.now()
        cooldown = self._active_cooldown(provider, now)
        if cooldown is not None:
            return QuotaCheck(
                provider=provider,
                state=QuotaState.COOLDOWN,
                allowed=False,
                reason=f"cooling down: {cooldown.reason}",
                resets_at=cooldown.until,
            )
        state = QuotaState.AVAILABLE
        reason = "within quota"
        binding: str | None = None
        exhausted_until: list[float | None] = []
        reservations = list(self._reservations[provider].values())
        for window in config.quotas:
            evaluation = _evaluate(window, self._events[provider], reservations, now)
            need = _units(window, requests, tokens)
            projected = evaluation.used + evaluation.reserved + need
            if projected > window.limit:
                exhausted_until.append(_fits_at(window, evaluation, need))
                if state is not QuotaState.EXHAUSTED:
                    state, binding = QuotaState.EXHAUSTED, window.name
                    reason = (
                        f"{window.name} exhausted ({evaluation.used + evaluation.reserved}"
                        f"/{window.limit} {window.unit})"
                    )
            elif state is QuotaState.AVAILABLE and projected > window.limit * config.spillover_threshold:
                state, binding = QuotaState.NEAR_LIMIT, window.name
                reason = (
                    f"{window.name} near limit ({projected}/{window.limit} {window.unit}, "
                    f"threshold {config.spillover_threshold:.0%})"
                )
        resets_at: float | None = None
        if exhausted_until:
            resets_at = None if None in exhausted_until else max(t for t in exhausted_until if t)
        return QuotaCheck(
            provider=provider,
            state=state,
            allowed=state in (QuotaState.AVAILABLE, QuotaState.NEAR_LIMIT),
            reason=reason,
            resets_at=resets_at,
            binding_window=binding,
        )

    def status(self, provider: str) -> ProviderQuotaStatus:
        with self._lock:
            return self._status_locked(provider)

    def _status_locked(self, provider: str) -> ProviderQuotaStatus:
        config = self._config(provider)
        now = self._clock.now()
        check = self._check_locked(provider, 1, 0)
        reservations = list(self._reservations[provider].values())
        windows: list[WindowStatus] = []
        headroom = 1.0
        change_times: list[float] = []
        for window in config.quotas:
            evaluation = _evaluate(window, self._events[provider], reservations, now)
            consumed = evaluation.used + evaluation.reserved
            remaining = max(0, window.limit - consumed)
            headroom = min(headroom, remaining / window.limit)
            if evaluation.resets_at is not None and consumed > 0:
                change_times.append(evaluation.resets_at)
            windows.append(
                WindowStatus(
                    name=window.name,
                    kind=window.kind,
                    unit=window.unit,
                    limit=window.limit,
                    used=evaluation.used,
                    reserved=evaluation.reserved,
                    remaining=remaining,
                    utilization=round(min(1.0, consumed / window.limit), 4),
                    window_start=evaluation.start,
                    resets_at=evaluation.resets_at,
                    window_s=window.window_s,
                    reset_time=window.reset_time if window.kind is QuotaWindowKind.DAILY else None,
                    reset_timezone=window.reset_timezone if window.kind is QuotaWindowKind.DAILY else None,
                )
            )
        cooldown = self._cooldowns.get(provider)
        if check.state is QuotaState.COOLDOWN and cooldown is not None:
            change_times.append(cooldown.until)
        return ProviderQuotaStatus(
            provider=provider,
            display_name=config.display_name,
            role=config.role,
            tier=config.tier,
            state=check.state,
            headroom=round(headroom, 4),
            spillover_threshold=config.spillover_threshold,
            windows=windows,
            cooldown_until=cooldown.until if check.state is QuotaState.COOLDOWN and cooldown else None,
            cooldown_reason=cooldown.reason if check.state is QuotaState.COOLDOWN and cooldown else None,
            next_change_at=check.resets_at or (min(change_times) if change_times else None),
        )

    def snapshot(self) -> dict[str, ProviderQuotaStatus]:
        with self._lock:
            return {name: self._status_locked(name) for name in self._providers}

    # -- mutations -----------------------------------------------------------

    def try_reserve(
        self, provider: str, *, est_tokens: int = 0, allow_near_limit: bool = True
    ) -> Reservation | None:
        with self._lock:
            check = self._check_locked(provider, 1, est_tokens)
            if not check.allowed or (check.state is QuotaState.NEAR_LIMIT and not allow_near_limit):
                return None
            reservation = Reservation(
                id=uuid.uuid4().hex,
                provider=provider,
                ts=self._clock.now(),
                requests=1,
                tokens=max(0, est_tokens),
            )
            self._reservations[provider][reservation.id] = reservation
        self._publish(provider)
        return reservation

    def commit(self, reservation: Reservation, *, tokens: int | None = None) -> None:
        with self._lock:
            if self._reservations[reservation.provider].pop(reservation.id, None) is None:
                return  # already committed or released
            event = UsageEvent(
                ts=reservation.ts,
                requests=reservation.requests,
                tokens=reservation.tokens if tokens is None else max(0, tokens),
            )
            self._append_locked(reservation.provider, event)
        self._publish(reservation.provider)

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            removed = self._reservations[reservation.provider].pop(reservation.id, None)
        if removed is not None:
            self._publish(reservation.provider)

    def record(
        self, provider: str, *, requests: int = 1, tokens: int = 0, ts: float | None = None
    ) -> None:
        """Record usage that did not go through a reservation (imports, manual use)."""
        with self._lock:
            self._config(provider)
            when = self._clock.now() if ts is None else ts
            self._append_locked(provider, UsageEvent(when, requests, tokens))
        self._publish(provider)

    def _append_locked(self, provider: str, event: UsageEvent) -> None:
        bisect.insort(self._events[provider], event, key=lambda e: e.ts)
        self._store.append_event(provider, event)
        cutoff = self._clock.now() - self._retention_s(provider)
        events = self._events[provider]
        if events and events[0].ts < cutoff:
            self._events[provider] = [e for e in events if e.ts >= cutoff]

    def mark_exhausted(self, provider: str, *, until: float | None, reason: str) -> float:
        """Put a provider in cooldown (provider-reported limit). Returns the cooldown end."""
        with self._lock:
            config = self._config(provider)
            now = self._clock.now()
            end = until if until is not None and until > now else now + config.default_cooldown_s
            current = self._cooldowns.get(provider)
            if current is not None and current.until > end:
                end = current.until
            cooldown = Cooldown(until=end, reason=reason)
            self._cooldowns[provider] = cooldown
            self._store.save_cooldown(provider, cooldown)
        self._publish(provider)
        return end

    def clear_cooldown(self, provider: str) -> None:
        with self._lock:
            self._config(provider)
            self._cooldowns.pop(provider, None)
            self._store.clear_cooldown(provider)
        self._publish(provider)

    def _publish(self, provider: str) -> None:
        if self._bus is None:
            return
        status = self.status(provider)
        self._bus.publish(
            EventKind.QUOTA, "quota.updated", provider=provider, status=status.model_dump(mode="json")
        )

    def close(self) -> None:
        self._store.close()
