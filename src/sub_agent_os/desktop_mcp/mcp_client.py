"""Minimal MCP stdio client, plus import of remote tools into the local registry.

Imported tools run through the *local* guardrails. Remote annotations are not
trusted: unless a level is configured explicitly, imported tools default to
``EXTERNAL_ACTION`` (confirmation required).
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import TracebackType
from typing import Any

from sub_agent_os import __version__
from sub_agent_os.core.errors import ToolError
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp.mcp_server import LATEST_PROTOCOL_VERSION, METHOD_NOT_FOUND
from sub_agent_os.desktop_mcp.registry import ToolDefinition, ToolOutput, ToolRegistry

logger = logging.getLogger(__name__)

ElicitationHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class McpClientError(Exception):
    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class McpStdioClient:
    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        elicitation_handler: ElicitationHandler | None = None,
        request_timeout_s: float = 60.0,
        client_name: str = "sub-agent-os",
    ) -> None:
        self._command = list(command)
        self._env = dict(env) if env is not None else None
        self._cwd = cwd
        self._elicitation = elicitation_handler
        self._timeout = request_timeout_s
        self._client_name = client_name
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._ids = itertools.count(1)
        self._write_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self.server_info: dict[str, Any] = {}

    async def __aenter__(self) -> McpStdioClient:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def start(self) -> dict[str, Any]:
        env = {**os.environ, **(self._env or {})}
        self._process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
            cwd=self._cwd,
            limit=16 * 1024 * 1024,
        )
        self._reader = asyncio.create_task(self._read_loop())
        capabilities: dict[str, Any] = {"elicitation": {}} if self._elicitation else {}
        result = await self.request(
            "initialize",
            {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": capabilities,
                "clientInfo": {"name": self._client_name, "version": __version__},
            },
        )
        self.server_info = result
        await self._write({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    async def _write(self, payload: dict[str, Any]) -> None:
        if self._process is None or self._process.stdin is None:
            raise McpClientError("client is not started")
        async with self._write_lock:
            self._process.stdin.write(json.dumps(payload).encode() + b"\n")
            await self._process.stdin.drain()

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request_id = next(self._ids)
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        await self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        try:
            return await asyncio.wait_for(future, timeout=self._timeout)
        finally:
            self._pending.pop(request_id, None)

    async def _answer_server_request(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message.get("id")}
        if method == "ping":
            reply["result"] = {}
        elif method == "elicitation/create" and self._elicitation is not None:
            params = message.get("params") if isinstance(message.get("params"), dict) else {}
            try:
                reply["result"] = await self._elicitation(params or {})
            except Exception as exc:
                reply["error"] = {"code": -32603, "message": f"elicitation failed: {exc}"}
        else:
            reply["error"] = {"code": METHOD_NOT_FOUND, "message": f"unsupported request {method!r}"}
        await self._write(reply)

    async def _read_loop(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        stdout = self._process.stdout
        try:
            while line := await stdout.readline():
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("ignoring non-JSON line from MCP server: %r", line[:200])
                    continue
                if not isinstance(message, dict):
                    continue
                if "method" in message and "id" in message:
                    task = asyncio.create_task(self._answer_server_request(message))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
                elif "id" in message:
                    future = self._pending.get(message["id"]) if isinstance(message["id"], int) else None
                    if future is None or future.done():
                        continue
                    if "error" in message:
                        error = message["error"] if isinstance(message["error"], dict) else {}
                        future.set_exception(
                            McpClientError(str(error.get("message", "error")), code=error.get("code"))
                        )
                    else:
                        result = message.get("result")
                        future.set_result(result if isinstance(result, dict) else {})
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(McpClientError("MCP server closed the connection"))

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self.request("tools/list")
        tools = result.get("tools")
        return [t for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []

    async def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return await self.request("tools/call", {"name": name, "arguments": dict(arguments or {})})

    async def ping(self) -> None:
        await self.request("ping")

    async def close(self) -> None:
        process = self._process
        if process is None:
            return
        if process.stdin is not None and not process.stdin.is_closing():
            process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
        if self._reader is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader
        self._process = None


def _passthrough(raw: dict[str, Any]) -> dict[str, Any]:
    return dict(raw)


def _result_text(result: Mapping[str, Any]) -> str:
    content = result.get("content")
    if not isinstance(content, list):
        return ""
    return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text")


async def import_remote_tools(
    registry: ToolRegistry,
    client: McpStdioClient,
    *,
    prefix: str = "",
    default_level: ActionLevel = ActionLevel.EXTERNAL_ACTION,
    levels: Mapping[str, ActionLevel] | None = None,
) -> list[str]:
    """Register every tool of a connected MCP server in ``registry``; returns the new names."""
    imported: list[str] = []
    for remote in await client.list_tools():
        remote_name = str(remote.get("name", ""))
        if not remote_name:
            continue

        async def handler(args: dict[str, Any], _remote: str = remote_name) -> ToolOutput:
            result = await client.call_tool(_remote, args)
            if result.get("isError"):
                raise ToolError(_result_text(result) or f"remote tool {_remote} failed")
            structured = result.get("structuredContent")
            return structured if isinstance(structured, dict) else _result_text(result)

        schema = remote.get("inputSchema")
        local_name = f"{prefix}{remote_name}"

        def summarize(args: dict[str, Any], _name: str = local_name) -> str:
            return f"{_name}({json.dumps(args)[:200]})"
        registry.register(
            ToolDefinition(
                name=local_name,
                description=str(remote.get("description") or f"Remote MCP tool {remote_name}"),
                input_schema=schema if isinstance(schema, dict) else {"type": "object"},
                parse=_passthrough,
                handler=handler,
                level=(levels or {}).get(remote_name, default_level),
                summarize=summarize,
            )
        )
        imported.append(local_name)
    return imported
