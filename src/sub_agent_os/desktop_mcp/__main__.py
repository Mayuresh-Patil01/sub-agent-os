"""``python -m sub_agent_os.desktop_mcp``: run the MCP tool server over stdio."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from sub_agent_os.core.config import load_settings
from sub_agent_os.desktop_mcp import build_desktop_toolkit
from sub_agent_os.desktop_mcp.guardrails import GuardrailEngine, GuardrailPolicy, approve_all
from sub_agent_os.desktop_mcp.mcp_server import McpServer, serve_stdio


def run_stdio_server(
    *, config: str | None = None, workspace: str | None = None, allow_external: bool = False
) -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings(config)
    engine = GuardrailEngine(GuardrailPolicy.from_config(settings.guardrails))
    toolkit = build_desktop_toolkit(settings.guardrails, guardrails=engine, workspace_dir=workspace)
    server = McpServer(toolkit.registry)
    # EXTERNAL_ACTION confirmations go to the MCP client's user via elicitation,
    # unless the operator explicitly pre-approves them.
    engine.set_hook(approve_all if allow_external else server.elicitation_hook())
    try:
        asyncio.run(serve_stdio(server))
    finally:
        toolkit.apps.terminate_all()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sub_agent_os.desktop_mcp", description=__doc__)
    parser.add_argument("--config", help="path to a sub-agent-os YAML config")
    parser.add_argument("--workspace", help="workspace directory (overrides guardrails.workspace_dir)")
    parser.add_argument(
        "--allow-external",
        action="store_true",
        help="pre-approve EXTERNAL_ACTION tools instead of asking the client (not recommended)",
    )
    args = parser.parse_args(argv)
    run_stdio_server(config=args.config, workspace=args.workspace, allow_external=args.allow_external)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
