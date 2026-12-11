"""Subscription CLIs as providers (Claude Code, Gemini CLI, Codex CLI, ...).

The CLI is executed directly (never through a shell); the prompt goes either
to stdin or into a ``{prompt}`` placeholder argument. Output can be plain text,
a JSON object or JSON lines, with dotted paths selecting the reply text,
error flag/message and token usage.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import time
from typing import Any

from sub_agent_os.core.clock import Clock, SystemClock
from sub_agent_os.core.config import CliAdapterConfig, ProviderConfig
from sub_agent_os.core.errors import (
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from sub_agent_os.core.models import ChatRequest, ChatResponse, Usage
from sub_agent_os.core.tokens import estimate_request_tokens, estimate_text_tokens
from sub_agent_os.gateway.providers.base import BaseProvider
from sub_agent_os.gateway.providers.limits import limit_error
from sub_agent_os.gateway.providers.prompting import parse_emulated_output, render_transcript


def dig(value: Any, path: str | None) -> Any:
    """Follow a dotted path (``usage.input_tokens``, ``items.0.text``) into JSON data."""
    if path is None:
        return None
    current = value
    for key in path.split("."):
        if isinstance(current, dict):
            current = current.get(key)
        elif isinstance(current, list) and key.isdigit() and int(key) < len(current):
            current = current[int(key)]
        else:
            return None
    return current


class CliProvider(BaseProvider):
    transport = "cli"

    def __init__(self, name: str, config: ProviderConfig, *, clock: Clock | None = None) -> None:
        super().__init__(name, config)
        adapter = config.adapter
        if not isinstance(adapter, CliAdapterConfig):
            raise TypeError("CliProvider needs a 'cli' adapter config")
        self.settings: CliAdapterConfig = adapter
        self._clock: Clock = clock or SystemClock()

    def _argv(self, prompt: str) -> list[str]:
        if self.settings.prompt_mode == "arg":
            return [arg.replace("{prompt}", prompt) for arg in self.settings.command]
        return list(self.settings.command)

    def _limit_check(self, text: str) -> None:
        error = limit_error(text, provider=self.name, now=self._clock.now())
        if error is not None:
            raise error

    def _parse(self, stdout: str) -> tuple[str, Usage | None]:
        output = self.settings.output
        if output.format == "text":
            return stdout.strip(), None
        if output.format == "json":
            try:
                data = json.loads(stdout)
            except json.JSONDecodeError as exc:
                raise ProviderResponseError(f"CLI did not print JSON: {stdout[:200]!r}", provider=self.name) from exc
            objects = [data]
        else:
            objects = []
            for line in stdout.splitlines():
                with contextlib.suppress(json.JSONDecodeError):
                    objects.append(json.loads(line))
            if not objects:
                raise ProviderResponseError("CLI printed no JSON lines", provider=self.name)
        for obj in reversed(objects):
            failed = dig(obj, output.error_flag_path)
            error_message = dig(obj, output.error_message_path)
            if failed is True or error_message:
                message = str(error_message or dig(obj, output.text_path) or "CLI reported an error")
                self._limit_check(message)
                raise ProviderUnavailableError(f"CLI error: {message[:300]}", provider=self.name)
        text: str | None = None
        usage_source: Any = None
        for obj in reversed(objects):
            candidate = dig(obj, output.text_path) if output.text_path else None
            if isinstance(candidate, str):
                text, usage_source = candidate, obj
                break
        if text is None:
            raise ProviderResponseError(
                f"CLI output has no text at {output.text_path!r}", provider=self.name
            )
        usage: Usage | None = None
        in_tokens = dig(usage_source, output.input_tokens_path)
        out_tokens = dig(usage_source, output.output_tokens_path)
        if isinstance(in_tokens, int) or isinstance(out_tokens, int):
            usage = Usage(
                input_tokens=in_tokens if isinstance(in_tokens, int) else 0,
                output_tokens=out_tokens if isinstance(out_tokens, int) else 0,
            )
        return text, usage

    async def complete(self, request: ChatRequest) -> ChatResponse:
        prompt = render_transcript(request)
        argv = self._argv(prompt)
        executable = shutil.which(argv[0])
        if executable is None:
            raise ProviderUnavailableError(
                f"{self.name}: command {argv[0]!r} not found on PATH", provider=self.name, retryable=False
            )
        env = {**os.environ, **self.settings.env}
        started = time.perf_counter()
        try:
            process = await asyncio.create_subprocess_exec(
                executable,
                *argv[1:],
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self.settings.cwd,
            )
        except OSError as exc:
            raise ProviderUnavailableError(f"cannot start {argv[0]!r}: {exc}", provider=self.name) from exc
        stdin = prompt.encode() if self.settings.prompt_mode == "stdin" else b""
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                process.communicate(stdin), timeout=self.settings.timeout_s
            )
        except TimeoutError as exc:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise ProviderTimeoutError(
                f"{self.name}: CLI did not finish within {self.settings.timeout_s:.0f}s", provider=self.name
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if process.returncode != 0:
            self._limit_check(f"{stderr}\n{stdout}")
            tail = (stderr or stdout).strip()[-400:]
            raise ProviderUnavailableError(
                f"{self.name}: CLI exited with {process.returncode}: {tail}", provider=self.name
            )
        # Successful replies are never scanned for limit notices: a normal answer that
        # merely *mentions* rate limits must not be mistaken for one. Limits are
        # detected from non-zero exits and explicit error fields instead.
        text, usage = self._parse(stdout)
        content, finish = parse_emulated_output(text, request)
        return ChatResponse(
            provider=self.name,
            model=self.settings.model_name,
            content=content,
            finish_reason=finish,
            usage=usage
            or Usage(input_tokens=estimate_request_tokens(request), output_tokens=estimate_text_tokens(text)),
            latency_ms=latency_ms,
        )
