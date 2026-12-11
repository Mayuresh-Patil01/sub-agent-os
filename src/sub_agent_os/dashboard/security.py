"""Local-service hardening: Host and Origin checks for HTTP and WebSocket.

A dashboard on 127.0.0.1 is reachable by any web page the user opens. Two
classic attacks follow: **DNS rebinding** (an attacker's domain re-resolves to
127.0.0.1, so its pages become "same-origin" with us) and **cross-site
requests** (a page silently POSTs to localhost, e.g. to approve a guarded
action). The guard rejects requests whose ``Host`` is not an allowed local name
and requests carrying an ``Origin`` that is not this server (or explicitly
allowed). Non-browser clients (SDKs, curl) send no ``Origin`` and are unaffected.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send


def _hostname(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8787
        return host[1 : host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class LocalOriginGuard:
    def __init__(self, app: ASGIApp, *, allowed_hosts: Iterable[str], allowed_origins: Iterable[str] = ()) -> None:
        self.app = app
        hosts = {h.strip().lower() for h in allowed_hosts}
        self.any_host = "*" in hosts
        self.allowed_hosts = hosts - {"*"}
        self.allowed_origins = {o.rstrip("/").lower() for o in allowed_origins}

    def _reject_reason(self, scope: Scope) -> str | None:
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        if not self.any_host and _hostname(host) not in self.allowed_hosts:
            return f"host {host!r} is not allowed"
        origin = headers.get("origin")
        if origin and origin != "null":
            normalised = origin.rstrip("/").lower()
            if normalised not in self.allowed_origins and urlsplit(normalised).netloc != host.lower():
                return f"cross-origin request from {origin!r} is not allowed"
        elif origin == "null":
            return "opaque origins are not allowed"
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        reason = self._reject_reason(scope)
        if reason is None:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": reason[:120]})
            return
        body = json.dumps({"error": {"type": "forbidden", "message": reason}}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})
