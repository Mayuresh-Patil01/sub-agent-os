from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.core.clock import FakeClock
from sub_agent_os.core.config import CONFIG_ENV_VAR, deep_merge, load_settings, persona_for
from sub_agent_os.core.errors import ConfigError
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import ActionLevel


def test_default_settings_describe_the_three_subscriptions() -> None:
    settings = load_settings(environ={})
    assert list(settings.providers) == ["claude_pro", "gemini_pro", "chatgpt_free"]
    assert settings.providers["claude_pro"].adapter.kind == "cli"
    assert settings.providers["chatgpt_free"].adapter.kind == "web_ui"
    assert settings.providers["chatgpt_free"].rate_limit.max_concurrency == 1
    assert settings.guardrails.auto_approve_up_to is ActionLevel.LOCAL_WRITE
    assert settings.routing.rule_for(settings.routing.rules[0].task) is not None


def test_mock_mode_swaps_adapters_without_mutating_overrides() -> None:
    overrides: dict[str, Any] = {
        "providers": {"extra_bot": {"display_name": "Extra", "adapter": {"kind": "cli", "command": ["x"]}}}
    }
    settings = load_settings(mock=True, overrides=overrides, environ={})
    assert {p.adapter.kind for p in settings.providers.values()} == {"mock"}
    assert overrides["providers"]["extra_bot"]["adapter"]["kind"] == "cli"  # caller's dict untouched


def test_user_file_deep_merges_and_env_var_is_honoured(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "providers:\n  claude_pro:\n    spillover_threshold: 0.5\nrouting:\n  defer_if_reset_within_s: 30\n"
    )
    settings = load_settings(environ={CONFIG_ENV_VAR: str(config)})
    assert settings.providers["claude_pro"].spillover_threshold == 0.5
    assert settings.providers["claude_pro"].display_name == "Claude Pro"  # merged, not replaced
    assert settings.routing.defer_if_reset_within_s == 30


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"routing": {"default": ["nope"]}}, "unknown providers"),
        ({"providers": {"claude_pro": {"quotas": [{"name": "x", "kind": "rolling", "limit": 1}]}}}, "needs window_s"),
        (
            {
                "providers": {
                    "claude_pro": {"quotas": [{"name": "d", "kind": "daily", "limit": 1, "reset_time": "25:00"}]}
                }
            },
            "HH:MM",
        ),
        ({"guardrails": {"auto_approve_up_to": "SUPERUSER"}}, "unknown action level"),
        ({"providers": {"gemini_pro": {"aliases": ["claude"]}}}, "alias"),
    ],
)
def test_invalid_configuration_is_reported_clearly(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings(overrides=overrides, environ={})


def test_unreadable_config_file_raises_config_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("providers: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_settings(broken, environ={})


def test_helpers() -> None:
    assert deep_merge({"a": {"b": 1, "c": 2}, "l": [1]}, {"a": {"b": 3}, "l": [2]}) == {"a": {"b": 3, "c": 2}, "l": [2]}
    assert persona_for("my_claude") == "claude"
    assert persona_for("gemini-x") == "gemini"
    assert persona_for("openai_free") == "chatgpt"
    assert persona_for("local") == "generic"


async def test_event_bus_filters_bounds_and_keeps_history() -> None:
    bus = EventBus(clock=FakeClock(), history_size=5, queue_size=2)
    routes = bus.subscribe([EventKind.ROUTE])
    everything = bus.subscribe()
    for i in range(4):
        bus.publish(EventKind.ROUTE, "route.completed", n=i)
    bus.publish(EventKind.QUOTA, "quota.updated", provider="x")
    assert [e.data["n"] for e in routes.drain()] == [2, 3]  # oldest dropped, newest kept
    assert routes.dropped == 2
    assert [e.kind for e in everything.drain()] == [EventKind.ROUTE, EventKind.QUOTA]
    assert len(bus.history()) == 5
    assert [e.name for e in bus.history([EventKind.QUOTA])] == ["quota.updated"]
    routes.close()
    assert bus.subscriber_count == 1


async def test_subscription_async_iteration() -> None:
    bus = EventBus()
    with bus.subscribe() as subscription:
        bus.publish(EventKind.LOG, "hello", text="hi")
        event = await asyncio.wait_for(anext(aiter(subscription)), 1)
        assert event.data == {"text": "hi"}
    assert bus.subscriber_count == 0
