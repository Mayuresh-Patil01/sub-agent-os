"""``subagent`` command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from typing import Any

from sub_agent_os import __version__
from sub_agent_os.core.config import load_settings
from sub_agent_os.core.errors import SubAgentError
from sub_agent_os.core.models import ChatRequest, Message, TaskKind
from sub_agent_os.desktop_mcp.guardrails import ConfirmationHook, ConsoleConfirmationHook, deny_all
from sub_agent_os.runtime import Runtime


def _pairs(values: Sequence[str] | None, flag: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"{flag} expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        parsed[key.strip()] = value
    return parsed


def _hook() -> ConfirmationHook:
    return ConsoleConfirmationHook() if sys.stdin.isatty() else deny_all


def _runtime(args: argparse.Namespace) -> Runtime:
    settings = load_settings(args.config, mock=args.mock)
    return Runtime(settings, confirmation_hook=_hook())


def _print(data: Any, as_json: bool, human: Callable[[], None]) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
    else:
        human()


async def _with_runtime(args: argparse.Namespace, body: Callable[[Runtime], Coroutine[Any, Any, int]]) -> int:
    runtime = _runtime(args)
    try:
        return await body(runtime)
    finally:
        await runtime.aclose()


# --------------------------------------------------------------------------- commands


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from sub_agent_os.app import create_app

    settings = load_settings(args.config, mock=args.mock)
    host = args.host or settings.server.host
    port = args.port or settings.server.port
    settings = settings.model_copy(update={"server": settings.server.model_copy(update={"host": host, "port": port})})
    app = create_app(settings=settings)
    print(
        f"sub-agent-os {__version__}: proxy http://{host}:{port}/v1, dashboard http://{host}:{port}/", file=sys.stderr
    )
    uvicorn.run(app, host=host, port=port, log_level=args.log_level)
    return 0


def _request(args: argparse.Namespace) -> ChatRequest:
    return ChatRequest(
        messages=[Message.user(args.prompt)],
        model=args.model,
        task_hint=TaskKind(args.task) if args.task else None,
    )


async def cmd_ask(args: argparse.Namespace) -> int:
    async def body(runtime: Runtime) -> int:
        response = await runtime.router.complete(_request(args))

        def human() -> None:
            route = response.route
            if route is not None:
                spill = f" (spillover from {route.primary})" if route.spillover else ""
                print(f"[{route.task.value} -> {response.provider}{spill}]", file=sys.stderr)
            print(response.text())

        _print(response.model_dump(mode="json"), args.json, human)
        return 0

    return await _with_runtime(args, body)


async def cmd_route(args: argparse.Namespace) -> int:
    async def body(runtime: Runtime) -> int:
        decision = runtime.router.decide(_request(args))

        def human() -> None:
            print(decision.reason)
            for evaluation in decision.evaluations:
                marker = "*" if evaluation.provider == decision.chosen else " "
                print(f" {marker} {evaluation.provider:14} {evaluation.state.value:12} {evaluation.reason}")

        _print(decision.model_dump(mode="json"), args.json, human)
        return 0

    return await _with_runtime(args, body)


async def cmd_quota(args: argparse.Namespace) -> int:
    async def body(runtime: Runtime) -> int:
        snapshot = runtime.quota.snapshot()

        def human() -> None:
            for name, status in snapshot.items():
                print(f"{status.display_name} ({name}): {status.state.value}")
                for window in status.windows:
                    reset = ""
                    if window.resets_at and window.used + window.reserved:
                        reset = f", frees up in {max(0, int(window.resets_at - time.time())) // 60} min"
                    print(
                        f"  {window.name:12} {window.used + window.reserved:>6}/{window.limit:<6} {window.unit}{reset}"
                    )

        _print({k: v.model_dump(mode="json") for k, v in snapshot.items()}, args.json, human)
        return 0

    return await _with_runtime(args, body)


def cmd_recipe_validate(args: argparse.Namespace) -> int:
    from sub_agent_os.orchestrator.recipes import load_recipe

    recipe = load_recipe(args.file)
    print(f"{args.file}: OK ({recipe.name}, {len(recipe.steps)} steps, inputs: {', '.join(recipe.inputs) or 'none'})")
    return 0


async def cmd_recipe_run(args: argparse.Namespace) -> int:
    from sub_agent_os.orchestrator.recipes import load_recipe

    recipe = load_recipe(args.file)

    async def body(runtime: Runtime) -> int:
        result = await runtime.recipes.run(recipe, _pairs(args.input, "--input"))

        def human() -> None:
            print(f"{result.recipe}: {result.status} in {result.duration_ms / 1000:.1f} s")
            for step in result.steps.values():
                who = f" via {step.provider}" if step.provider else ""
                extra = f" ({step.error or step.skip_reason})" if (step.error or step.skip_reason) else ""
                print(f"  {step.id:16} {step.status.value:10}{who}{extra}")
            for name, value in result.outputs.items():
                print(f"\n== {name} ==\n{value}")

        _print(result.model_dump(mode="json"), args.json, human)
        return 0 if result.ok else 1

    return await _with_runtime(args, body)


async def cmd_delegate(args: argparse.Namespace) -> int:
    async def body(runtime: Runtime) -> int:
        result = await runtime.delegator.delegate(args.goal)

        def human() -> None:
            for step in result.steps.values():
                print(f"  {step.id:16} {step.status.value:10} via {step.provider}")
            print(f"\n{result.outputs.get('answer', '')}")

        _print(result.model_dump(mode="json"), args.json, human)
        return 0 if result.ok else 1

    return await _with_runtime(args, body)


async def cmd_workflow(args: argparse.Namespace) -> int:
    async def body(runtime: Runtime) -> int:
        store = runtime.workflows
        if args.workflow_command == "list":
            workflows = store.list()
            _print(
                [w.model_dump(mode="json") for w in workflows],
                args.json,
                lambda: print(
                    "\n".join(
                        f"{w.name}: {w.steps} steps, {w.runs} replays, {w.llm_calls_saved} LLM calls saved"
                        + (" [stale]" if w.stale else "")
                        for w in workflows
                    )
                    or "no compiled workflows"
                ),
            )
            return 0
        workflow = store.get(args.name)
        if workflow is None:
            print(f"unknown workflow {args.name!r}", file=sys.stderr)
            return 2
        if args.workflow_command == "show":
            print(await asyncio.to_thread(Path(workflow.script_path).read_text, "utf-8"))
            return 0
        extra = ["--headed"] if args.headed else []
        result = await runtime.workflow_runner.run_subprocess(workflow, _pairs(args.param, "--param"), extra_args=extra)
        store.record_run(workflow.name, ok=result.ok)
        _print(
            result.model_dump(mode="json"),
            args.json,
            lambda: print(json.dumps(result.outputs, indent=2) if result.ok else result.error),
        )
        return 0 if result.ok else 1

    return await _with_runtime(args, body)


async def cmd_browser_open(args: argparse.Namespace) -> int:
    from sub_agent_os.browser_agent.session import BrowserSession

    settings = load_settings(args.config)
    config = settings.browser.model_copy(update={"headless": False})
    async with BrowserSession(config) as session:
        page = await session.page()
        closed = asyncio.Event()
        page.on("close", lambda _: closed.set())
        page.context.on("close", lambda _: closed.set())
        if args.url:
            await page.goto(args.url)
        print("Log in to your providers in the opened window; close it (or press Ctrl+C) when done.", file=sys.stderr)
        await closed.wait()
    return 0


async def cmd_snapshot(args: argparse.Namespace) -> int:
    from sub_agent_os.browser_agent import BrowserAgent, BrowserSession

    settings = load_settings(args.config)
    config = settings.browser.model_copy(update={"profile_dir": None, "snapshot_mode": args.mode})
    async with BrowserSession(config) as session:
        agent = BrowserAgent(session)
        page = await session.page()
        await page.goto(args.url, wait_until="domcontentloaded")
        snapshot = await agent.snapshot()
        print(snapshot.text)
        print(
            f"\n# {snapshot.mode} snapshot: {len(snapshot.elements)} elements, ~{snapshot.token_estimate} tokens, "
            f"injection risk {snapshot.report.risk_score:.2f}",
            file=sys.stderr,
        )
    return 0


def cmd_mcp_serve(args: argparse.Namespace) -> int:
    from sub_agent_os.desktop_mcp.__main__ import run_stdio_server

    run_stdio_server(config=args.config, workspace=args.workspace, allow_external=args.allow_external)
    return 0


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="subagent", description="Tier-aware multi-AI subscription orchestrator")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="YAML config file (default: $SUBAGENT_CONFIG or built-in defaults)")
    common.add_argument("--mock", action="store_true", help="use offline mock providers")
    common.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", parents=[common], help="run the proxy and dashboard")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(handler=cmd_serve)

    for name, handler, text in (
        ("ask", cmd_ask, "send one prompt through the router"),
        ("route", cmd_route, "explain how a prompt would be routed (no call)"),
    ):
        command = sub.add_parser(name, parents=[common], help=text)
        command.add_argument("prompt")
        command.add_argument("--model", default="auto", help="auto, auto:<task> or a provider alias")
        command.add_argument("--task", choices=[t.value for t in TaskKind])
        command.set_defaults(handler=handler)

    quota = sub.add_parser("quota", parents=[common], help="show quota windows")
    quota.set_defaults(handler=cmd_quota)

    recipe = sub.add_parser("recipe", help="validate or run YAML/JSON recipes")
    recipe_sub = recipe.add_subparsers(dest="recipe_command", required=True)
    validate = recipe_sub.add_parser("validate", parents=[common], help="check a recipe without running it")
    validate.add_argument("file")
    validate.set_defaults(handler=cmd_recipe_validate)
    run = recipe_sub.add_parser("run", parents=[common], help="run a recipe")
    run.add_argument("file")
    run.add_argument("--input", action="append", metavar="KEY=VALUE")
    run.set_defaults(handler=cmd_recipe_run)

    delegate = sub.add_parser("delegate", parents=[common], help="auto-plan a goal across providers and run it")
    delegate.add_argument("goal")
    delegate.set_defaults(handler=cmd_delegate)

    workflow = sub.add_parser("workflow", help="manage compiled workflows")
    workflow_sub = workflow.add_subparsers(dest="workflow_command", required=True)
    listing = workflow_sub.add_parser("list", parents=[common])
    listing.set_defaults(handler=cmd_workflow)
    show = workflow_sub.add_parser("show", parents=[common])
    show.add_argument("name")
    show.set_defaults(handler=cmd_workflow)
    replay = workflow_sub.add_parser("run", parents=[common])
    replay.add_argument("name")
    replay.add_argument("--param", action="append", metavar="KEY=VALUE")
    replay.add_argument("--headed", action="store_true")
    replay.set_defaults(handler=cmd_workflow)

    browser = sub.add_parser("browser", help="browser profile utilities")
    browser_sub = browser.add_subparsers(dest="browser_command", required=True)
    open_cmd = browser_sub.add_parser("open", parents=[common], help="open the persistent profile to log in")
    open_cmd.add_argument("url", nargs="?")
    open_cmd.set_defaults(handler=cmd_browser_open)

    snapshot = sub.add_parser("snapshot", parents=[common], help="print the compact accessibility snapshot of a URL")
    snapshot.add_argument("url")
    snapshot.add_argument("--mode", choices=["auto", "cdp", "dom"], default="auto")
    snapshot.set_defaults(handler=cmd_snapshot)

    mcp = sub.add_parser("mcp", help="Model Context Protocol server")
    mcp_sub = mcp.add_subparsers(dest="mcp_command", required=True)
    mcp_serve = mcp_sub.add_parser("serve", parents=[common], help="serve desktop tools over stdio")
    mcp_serve.add_argument("--workspace")
    mcp_serve.add_argument("--allow-external", action="store_true")
    mcp_serve.set_defaults(handler=cmd_mcp_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler = args.handler
    try:
        result = handler(args)
        if asyncio.iscoroutine(result):
            result = asyncio.run(result)
        return int(result)
    except SubAgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
