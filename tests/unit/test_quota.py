from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from sub_agent_os.core.clock import FakeClock
from sub_agent_os.core.config import ProviderConfig
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.gateway.quota import (
    MemoryQuotaStore,
    QuotaManager,
    QuotaState,
    SqliteQuotaStore,
    daily_bounds,
)


def provider(*windows: dict[str, Any], threshold: float = 0.9) -> ProviderConfig:
    return ProviderConfig.model_validate(
        {
            "display_name": "Test",
            "spillover_threshold": threshold,
            "quotas": list(windows),
            "adapter": {"kind": "mock"},
        }
    )


def manager(clock: FakeClock, *windows: dict[str, Any], threshold: float = 0.9, **kwargs: Any) -> QuotaManager:
    return QuotaManager({"p": provider(*windows, threshold=threshold)}, clock=clock, **kwargs)


def test_rolling_window_expires_old_usage(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "minute", "kind": "rolling", "window_s": 60, "limit": 3})
    for _ in range(3):
        quota.record("p")
        clock.advance(10)
    check = quota.check("p")
    assert check.state is QuotaState.EXHAUSTED
    assert check.resets_at == pytest.approx(clock.now() - 30 + 60)  # first event expires
    clock.advance(30)
    assert quota.check("p").state is not QuotaState.EXHAUSTED


def test_session_window_anchors_at_first_request_and_resets(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "s5h", "kind": "session", "window_s": 18000, "limit": 2})
    start = clock.now()
    quota.record("p")
    clock.advance(3600)
    quota.record("p")
    status = quota.status("p")
    assert status.state is QuotaState.EXHAUSTED
    assert status.windows[0].window_start == start
    assert status.windows[0].resets_at == start + 18000
    clock.set(start + 18000)  # the whole session ends, not a sliding window
    assert quota.check("p").state is QuotaState.AVAILABLE
    quota.record("p")
    assert quota.status("p").windows[0].window_start == clock.now()  # new session anchored here


def test_daily_window_resets_at_local_time(clock: FakeClock) -> None:
    window = {
        "name": "daily",
        "kind": "daily",
        "limit": 2,
        "reset_time": "00:00",
        "reset_timezone": "America/Los_Angeles",
    }
    la = ZoneInfo("America/Los_Angeles")
    clock.set(datetime(2026, 3, 10, 23, 0, tzinfo=la).timestamp())
    quota = manager(clock, window)
    quota.record("p")
    quota.record("p")
    check = quota.check("p")
    assert check.state is QuotaState.EXHAUSTED
    assert check.resets_at == datetime(2026, 3, 11, 0, 0, tzinfo=la).timestamp()
    clock.advance(3600)
    assert quota.check("p").state is QuotaState.AVAILABLE


def test_daily_bounds_follow_wall_clock_across_dst() -> None:
    from sub_agent_os.core.config import QuotaWindowConfig

    window = QuotaWindowConfig.model_validate(
        {"name": "d", "kind": "daily", "limit": 1, "reset_time": "00:00", "reset_timezone": "America/Los_Angeles"}
    )
    la = ZoneInfo("America/Los_Angeles")
    start, end = daily_bounds(window, datetime(2026, 3, 8, 12, 0, tzinfo=la).timestamp())  # DST starts that night
    assert end - start == 23 * 3600


def test_token_windows_count_tokens(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "tokens", "kind": "rolling", "window_s": 3600, "limit": 1000, "unit": "tokens"})
    quota.record("p", tokens=700)
    assert quota.check("p", est_tokens=150).state is QuotaState.AVAILABLE  # 850/1000
    assert quota.check("p", est_tokens=250).state is QuotaState.NEAR_LIMIT  # 950/1000 > 90%
    assert quota.check("p", est_tokens=400).state is QuotaState.EXHAUSTED


def test_threshold_of_one_means_no_reserve(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 3}, threshold=1.0)
    quota.record("p")
    quota.record("p")
    assert quota.check("p").state is QuotaState.AVAILABLE  # the last unit is usable


def test_near_limit_threshold(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 10}, threshold=0.8)
    for _ in range(7):
        quota.record("p")
    assert quota.check("p").state is QuotaState.AVAILABLE  # 8/10 projected: not past 80%
    quota.record("p")
    check = quota.check("p")  # 9/10 projected: past the threshold
    assert check.state is QuotaState.NEAR_LIMIT
    assert check.allowed
    assert "near limit" in check.reason


def test_reservations_prevent_concurrent_overshoot(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 3})
    reservations = [quota.try_reserve("p") for _ in range(5)]
    granted = [r for r in reservations if r is not None]
    assert len(granted) == 3
    quota.release(granted[0])
    assert quota.try_reserve("p") is not None
    quota.commit(granted[1], tokens=42)
    quota.commit(granted[1], tokens=42)  # double commit is a no-op
    status = quota.status("p")
    assert status.windows[0].used == 1
    assert status.windows[0].reserved == 2


def test_try_reserve_can_refuse_near_limit(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 2}, threshold=0.4)
    assert quota.try_reserve("p", allow_near_limit=False) is None
    assert quota.try_reserve("p") is not None


def test_provider_reported_exhaustion_creates_cooldown(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 100})
    until = quota.mark_exhausted("p", until=clock.now() + 600, reason="usage limit reached")
    check = quota.check("p")
    assert check.state is QuotaState.COOLDOWN
    assert not check.allowed
    assert check.resets_at == until
    assert quota.mark_exhausted("p", until=clock.now() + 60, reason="shorter") == until  # never shortened
    clock.advance(600)
    assert quota.check("p").state is QuotaState.AVAILABLE


def test_cooldown_without_reset_time_uses_default(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 100})
    until = quota.mark_exhausted("p", until=None, reason="limit")
    assert until == clock.now() + 1800
    quota.clear_cooldown("p")
    assert quota.check("p").state is QuotaState.AVAILABLE


def test_events_are_published_on_changes(clock: FakeClock) -> None:
    bus = EventBus(clock=clock)
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 5}, bus=bus)
    with bus.subscribe([EventKind.QUOTA]) as sub:
        reservation = quota.try_reserve("p")
        assert reservation is not None
        quota.commit(reservation)
        events = sub.drain()
    assert [e.name for e in events] == ["quota.updated", "quota.updated"]
    assert events[-1].data["status"]["windows"][0]["used"] == 1


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_usage_and_cooldowns_survive_restart(clock: FakeClock, tmp_path: Path, store_kind: str) -> None:
    window = {"name": "s", "kind": "session", "window_s": 18000, "limit": 3}
    store = MemoryQuotaStore() if store_kind == "memory" else SqliteQuotaStore(tmp_path / "q.sqlite3")
    first = manager(clock, window, store=store)
    first.record("p")
    first.record("p")
    first.mark_exhausted("p", until=clock.now() + 900, reason="told so")
    if store_kind == "sqlite":
        first.close()
        store = SqliteQuotaStore(tmp_path / "q.sqlite3")
    second = manager(clock, window, store=store)
    status = second.status("p")
    assert status.windows[0].used == 2
    assert status.state is QuotaState.COOLDOWN
    assert status.cooldown_reason == "told so"
    second.close()


def test_unknown_provider_is_rejected(clock: FakeClock) -> None:
    quota = manager(clock, {"name": "w", "kind": "rolling", "window_s": 60, "limit": 1})
    with pytest.raises(ValueError, match="unknown provider"):
        quota.check("nope")


def test_provider_without_windows_is_always_available(clock: FakeClock) -> None:
    quota = QuotaManager({"p": provider()}, clock=clock)
    for _ in range(100):
        quota.record("p")
    assert quota.status("p").state is QuotaState.AVAILABLE
    assert quota.status("p").headroom == 1.0
