"""Provider adapters and the factory that builds them from configuration."""

from __future__ import annotations

from collections.abc import Mapping

from sub_agent_os.core.clock import Clock
from sub_agent_os.core.config import ProviderConfig, Settings
from sub_agent_os.gateway.providers.base import BaseProvider, ProviderAdapter
from sub_agent_os.gateway.providers.cli import CliProvider
from sub_agent_os.gateway.providers.http_api import AnthropicApiProvider, OpenAIApiProvider
from sub_agent_os.gateway.providers.mock import MockProvider
from sub_agent_os.gateway.providers.web_ui import PageFactory, WebUIProvider


def build_provider(
    name: str,
    config: ProviderConfig,
    *,
    clock: Clock | None = None,
    page_factory: PageFactory | None = None,
) -> ProviderAdapter:
    kind = config.adapter.kind
    if kind == "mock":
        return MockProvider(name, config, clock=clock)
    if kind == "cli":
        return CliProvider(name, config, clock=clock)
    if kind == "anthropic_api":
        return AnthropicApiProvider(name, config, clock=clock)
    if kind == "openai_api":
        return OpenAIApiProvider(name, config, clock=clock)
    return WebUIProvider(name, config, page_factory=page_factory, clock=clock)


def build_providers(
    settings: Settings,
    *,
    clock: Clock | None = None,
    page_factory: PageFactory | None = None,
    overrides: Mapping[str, ProviderAdapter] | None = None,
) -> dict[str, ProviderAdapter]:
    providers: dict[str, ProviderAdapter] = {}
    for name, config in settings.providers.items():
        if overrides and name in overrides:
            providers[name] = overrides[name]
        else:
            providers[name] = build_provider(name, config, clock=clock, page_factory=page_factory)
    return providers


__all__ = [
    "AnthropicApiProvider",
    "BaseProvider",
    "CliProvider",
    "MockProvider",
    "OpenAIApiProvider",
    "ProviderAdapter",
    "WebUIProvider",
    "build_provider",
    "build_providers",
]
