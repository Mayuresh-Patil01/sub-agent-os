"""Provider adapter contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Protocol, runtime_checkable

from sub_agent_os.core.config import ProviderConfig
from sub_agent_os.core.models import ChatRequest, ChatResponse


@runtime_checkable
class ProviderAdapter(Protocol):
    """Anything that can turn a canonical request into a canonical response.

    Implementations raise the :mod:`sub_agent_os.core.errors` provider errors
    (``QuotaExhaustedError``, ``RateLimitedError``, ``ProviderUnavailableError``,
    ``InvalidRequestError``...) so the router can retry or spill over.
    """

    name: str

    @property
    def transport(self) -> str: ...

    async def complete(self, request: ChatRequest) -> ChatResponse: ...

    async def aclose(self) -> None: ...


class BaseProvider(ABC):
    transport: ClassVar[str] = "base"

    def __init__(self, name: str, config: ProviderConfig) -> None:
        self.name = name
        self.config = config

    @abstractmethod
    async def complete(self, request: ChatRequest) -> ChatResponse: ...

    async def aclose(self) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.config.display_name,
            "transport": self.transport,
            "adapter": self.config.adapter.kind,
        }
