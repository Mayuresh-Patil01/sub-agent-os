"""Model Context Protocol server exposing the tool registry over stdio.

Implements the JSON-RPC 2.0 lifecycle (``initialize`` / ``notifications/initialized``
/ ``ping``) and the tools capability (``tools/list``, ``tools/call``) with
protocol-version negotiation. Requests are processed concurrently, which lets
a tool call wait for an ``elicitation/create`` round-trip: when the client
declares the elicitation capability, ``EXTERNAL_ACTION`` confirmations are
asked of the *client's user* through :meth:`McpServer.elicitation_hook`.

Wire format (stdio transport): one JSON message per line on stdin/stdout;
logs go to stderr.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import sys
from collections.abc import Awaitable, Callable
from typing import Any

from sub_agent_os import __version__
from sub_agent_os.core.errors import ToolNotFoundError, ToolValidationError
from sub_agent_os.desktop_mcp.guardrails import ActionRequest, ConfirmationDecision, ConfirmationHook
from sub_agent_os.desktop_mcp.registry import ToolRegistry

logger = logging.getLogger(__name__)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

SendFn = Callable[[dict[str, Any] | list[dict[str, Any]]], Awaitable[None]]


class JsonRpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def error_message(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": error}


class McpServer:
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        name: str = "sub-agent-os",
        version: str = __version__,
        instructions: str | None = None,
        request_timeout_s: float = 300.0,
    ) -> None:
        self.registry = registry
        self.name = name
        self.version = version
        self.instructions = instructions or (
            "Workspace-confined file, shell and app tools with three-tier guardrails. "
            "EXTERNAL_ACTION tools require the user's confirmation."
        )
        self.protocol_version: str | None = None
        self.client_capabilities: dict[str, Any] = {}
        self.client_info: dict[str, Any] = {}
        self._send: SendFn | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._ids = itertools.count(1)
        self._request_timeout_s = request_timeout_s

    # -- message handling ----------------------------------------------------

    async def handle_message(self, message: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        if isinstance(message, list):
            if not message:
                return error_message(None, INVALID_REQUEST, "empty batch")
            replies = [reply for item in message if (reply := await self._handle_one(item)) is not None]
            return replies or None
        return await self._handle_one(message)

    async def _handle_one(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return error_message(None, INVALID_REQUEST, "Invalid Request")
        if "method" not in message:
            if "id" in message and ("result" in message or "error" in message):
                self._resolve_pending(message)
                return None
            return error_message(message.get("id"), INVALID_REQUEST, "Invalid Request")
        method = message["method"]
        is_notification = "id" not in message
        msg_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(method, str) or not isinstance(params, dict):
            return None if is_notification else error_message(msg_id, INVALID_REQUEST, "Invalid Request")
        try:
            result = await self._dispatch(method, params, notification=is_notification)
        except JsonRpcError as exc:
            return None if is_notification else error_message(msg_id, exc.code, exc.message, exc.data)
        except Exception as exc:
            logger.exception("MCP method %s failed", method)
            return None if is_notification else error_message(msg_id, INTERNAL_ERROR, f"Internal error: {exc}")
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    async def _dispatch(self, method: str, params: dict[str, Any], *, notification: bool) -> Any:
        if method == "initialize":
            requested = params.get("protocolVersion")
            self.protocol_version = (
                requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
            )
            capabilities = params.get("capabilities")
            self.client_capabilities = capabilities if isinstance(capabilities, dict) else {}
            client_info = params.get("clientInfo")
            self.client_info = client_info if isinstance(client_info, dict) else {}
            return {
                "protocolVersion": self.protocol_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.name, "version": self.version},
                "instructions": self.instructions,
            }
        if method.startswith("notifications/"):
            return None
        if notification:
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.registry.list_tools()}
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(name, str) or not name:
                raise JsonRpcError(INVALID_PARAMS, "params.name must be a tool name")
            if not isinstance(arguments, dict):
                raise JsonRpcError(INVALID_PARAMS, "params.arguments must be an object")
            try:
                result = await self.registry.call(name, arguments, source="mcp")
            except ToolNotFoundError:
                raise JsonRpcError(INVALID_PARAMS, f"Unknown tool: {name}") from None
            except ToolValidationError as exc:
                raise JsonRpcError(INVALID_PARAMS, str(exc)) from None
            return result.to_mcp()
        if method == "resources/list":
            return {"resources": []}
        if method == "prompts/list":
            return {"prompts": []}
        raise JsonRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

    # -- server -> client requests ---------------------------------------------

    @property
    def supports_elicitation(self) -> bool:
        return "elicitation" in self.client_capabilities

    def _resolve_pending(self, message: dict[str, Any]) -> None:
        future = self._pending.pop(str(message.get("id")), None)
        if future is None or future.done():
            return
        if "error" in message:
            error = message["error"] if isinstance(message["error"], dict) else {}
            future.set_exception(
                JsonRpcError(int(error.get("code", INTERNAL_ERROR)), str(error.get("message", "client error")))
            )
        else:
            result = message.get("result")
            future.set_result(result if isinstance(result, dict) else {})

    async def request_client(
        self, method: str, params: dict[str, Any], *, timeout_s: float | None = None
    ) -> dict[str, Any]:
        if self._send is None:
            raise JsonRpcError(INTERNAL_ERROR, "no transport attached")
        request_id = f"srv-{next(self._ids)}"
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        try:
            return await asyncio.wait_for(future, timeout=timeout_s or self._request_timeout_s)
        finally:
            self._pending.pop(request_id, None)

    def elicitation_hook(self) -> ConfirmationHook:
        """A guardrail hook that asks the MCP client's user to approve an action."""

        async def hook(request: ActionRequest) -> ConfirmationDecision:
            if not self.supports_elicitation:
                return ConfirmationDecision(
                    approved=False,
                    reason="the MCP client cannot ask for confirmation (no elicitation support)",
                    decided_by="mcp",
                )
            result = await self.request_client(
                "elicitation/create",
                {
                    "message": (
                        f"sub-agent-os wants to perform an {request.level.name} action:\n"
                        f"{request.tool}: {request.summary}"
                    ),
                    "requestedSchema": {
                        "type": "object",
                        "properties": {
                            "approve": {
                                "type": "boolean",
                                "title": "Approve this action",
                                "description": request.summary,
                            }
                        },
                        "required": ["approve"],
                    },
                },
            )
            action = result.get("action")
            content = result.get("content") if isinstance(result.get("content"), dict) else {}
            approved = action == "accept" and bool(content and content.get("approve") is True)
            return ConfirmationDecision(
                approved=approved, reason=f"client responded: {action}", decided_by="mcp-elicitation"
            )

        return hook

    # -- transport -------------------------------------------------------------

    async def serve(
        self,
        reader: asyncio.StreamReader,
        write: Callable[[bytes], Awaitable[None]],
    ) -> None:
        async def send(payload: dict[str, Any] | list[dict[str, Any]]) -> None:
            await write(json.dumps(payload, separators=(",", ":")).encode() + b"\n")

        self._send = send
        tasks: set[asyncio.Task[None]] = set()

        async def process(message: Any) -> None:
            reply = await self.handle_message(message)
            if reply is not None:
                await send(reply)

        while line := await reader.readline():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                message = json.loads(stripped)
            except json.JSONDecodeError:
                await send(error_message(None, PARSE_ERROR, "Parse error"))
                continue
            if isinstance(message, dict) and "method" not in message:
                self._resolve_pending(message)  # responses must never queue behind tool calls
                continue
            task = asyncio.create_task(process(message))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def serve_stdio(server: McpServer) -> None:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    lock = asyncio.Lock()

    async def write(data: bytes) -> None:
        async with lock:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()

    await server.serve(reader, write)
