"""HTTP API adapters: Anthropic Messages and any OpenAI-compatible endpoint.

The OpenAI-compatible adapter also covers Gemini through Google's official
OpenAI-compatible endpoint. Note that API usage is billed separately from
consumer subscriptions; the CLI and web-UI adapters are the subscription paths.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import AnthropicApiAdapterConfig, OpenAIApiAdapterConfig, ProviderConfig
from sub_agent_os.core.errors import (
    InvalidRequestError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuotaExhaustedError,
    RateLimitedError,
)
from sub_agent_os.core.models import ChatRequest, ChatResponse
from sub_agent_os.gateway.providers.base import BaseProvider
from sub_agent_os.gateway.providers.limits import looks_like_quota_message, parse_reset_hint
from sub_agent_os.gateway.translate import anthropic as anthropic_wire
from sub_agent_os.gateway.translate import openai as openai_wire


def _retry_after_seconds(headers: httpx.Headers, now: float) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(raw).timestamp() - now)
        except (TypeError, ValueError):
            return None


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500] or f"HTTP {response.status_code}"
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str):
            return error
        if body.get("message"):
            return str(body["message"])
    return str(body)[:500]


class HttpProvider(BaseProvider):
    transport = "http"

    def __init__(
        self,
        name: str,
        config: ProviderConfig,
        *,
        client: httpx.AsyncClient | None = None,
        environ: Mapping[str, str] | None = None,
        clock: Clock | None = None,
    ) -> None:
        super().__init__(name, config)
        self._client = client
        self._owns_client = client is None
        self._environ = os.environ if environ is None else environ
        self._clock: Clock = clock or SystemClock()

    def _http(self, timeout_s: float) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0))
        return self._client

    def _api_key(self, env_var: str) -> str:
        key = self._environ.get(env_var)
        if not key:
            raise ProviderUnavailableError(
                f"{self.name}: environment variable {env_var} is not set", provider=self.name, retryable=False
            )
        return key

    def map_error(self, response: httpx.Response) -> ProviderError:
        message = _error_message(response)
        status = response.status_code
        now = self._clock.now()
        if status == 429:
            if looks_like_quota_message(message) or "quota" in message.lower():
                return QuotaExhaustedError(message, provider=self.name, reset_at=parse_reset_hint(message, now=now))
            return RateLimitedError(
                message, provider=self.name, retry_after=_retry_after_seconds(response.headers, now)
            )
        if status in (401, 403):
            return ProviderUnavailableError(
                f"authentication failed ({status}): {message}", provider=self.name, retryable=False
            )
        if status == 404:
            return ProviderUnavailableError(f"not found (404): {message}", provider=self.name, retryable=False)
        if status == 408:
            return ProviderTimeoutError(message, provider=self.name)
        if status in (400, 413, 422):
            return InvalidRequestError(message, provider=self.name)
        return ProviderUnavailableError(f"upstream error ({status}): {message}", provider=self.name)

    async def post_json(
        self, url: str, body: dict[str, Any], headers: dict[str, str], timeout_s: float
    ) -> tuple[Any, float]:
        started = time.perf_counter()
        try:
            response = await self._http(timeout_s).post(url, json=body, headers=headers, timeout=timeout_s)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"timed out calling {url}", provider=self.name) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"network error calling {url}: {exc}", provider=self.name) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:
            raise self.map_error(response)
        try:
            return response.json(), latency_ms
        except ValueError as exc:
            raise ProviderResponseError("upstream returned non-JSON body", provider=self.name) from exc

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None


class AnthropicApiProvider(HttpProvider):
    def _settings(self) -> AnthropicApiAdapterConfig:
        adapter = self.config.adapter
        assert isinstance(adapter, AnthropicApiAdapterConfig)
        return adapter

    async def complete(self, request: ChatRequest) -> ChatResponse:
        settings = self._settings()
        body = anthropic_wire.to_upstream_body(
            request, model=settings.model, default_max_tokens=settings.default_max_tokens
        )
        headers = {
            "x-api-key": self._api_key(settings.api_key_env),
            "anthropic-version": settings.anthropic_version,
            "content-type": "application/json",
        }
        url = settings.base_url.rstrip("/") + "/v1/messages"
        data, latency_ms = await self.post_json(url, body, headers, settings.timeout_s)
        return anthropic_wire.from_upstream_body(
            data, provider=self.name, model=settings.model, latency_ms=latency_ms
        )


class OpenAIApiProvider(HttpProvider):
    def _settings(self) -> OpenAIApiAdapterConfig:
        adapter = self.config.adapter
        assert isinstance(adapter, OpenAIApiAdapterConfig)
        return adapter

    async def complete(self, request: ChatRequest) -> ChatResponse:
        settings = self._settings()
        body = openai_wire.to_upstream_body(request, model=settings.model)
        headers = {
            "authorization": f"Bearer {self._api_key(settings.api_key_env)}",
            "content-type": "application/json",
            **settings.extra_headers,
        }
        url = settings.base_url.rstrip("/") + "/chat/completions"
        data, latency_ms = await self.post_json(url, body, headers, settings.timeout_s)
        return openai_wire.from_upstream_body(data, provider=self.name, model=settings.model, latency_ms=latency_ms)
