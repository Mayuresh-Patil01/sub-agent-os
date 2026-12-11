"""Compile a :class:`WorkflowTrace` into a standalone, deterministic Playwright script.

The generated file is both

* a **CLI program** - ``python workflow.py --username alice`` replays the steps
  with no LLM calls (secrets come from ``SUBAGENT_SECRET_<NAME>`` env vars), and
* an **importable module** - ``run_steps(page, params)`` lets sub-agent-os replay it
  inside an existing, logged-in browser session.

Every dynamic value is emitted with ``repr()`` (page text can never inject code),
comments are stripped of line breaks, and the result is validated with
``ast.parse`` + ``compile`` before it is returned.
"""

from __future__ import annotations

import ast
import datetime as dt
import re
from typing import Any

from sub_agent_os import __version__
from sub_agent_os.compiler.trace import StepKind, WorkflowStep, WorkflowTrace
from sub_agent_os.core.errors import CompilerError

_LINE_BREAKS = re.compile(r"[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029]+")

RUNTIME = '''
_PLACEHOLDER = re.compile(r"\\{\\{\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*\\}\\}")


def _fill(template: str, params: dict[str, str]) -> str:
    return _PLACEHOLDER.sub(lambda m: params.get(m.group(1), m.group(0)), template)


def _fill_deep(value: Any, params: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _fill(value, params)
    if isinstance(value, list):
        return [_fill_deep(v, params) for v in value]
    if isinstance(value, dict):
        return {k: _fill_deep(v, params) for k, v in value.items()}
    return value


def _path_url(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path or '/'}"


def _build(page: Page, spec: dict[str, Any], params: dict[str, str]) -> Locator:
    by, value = spec["by"], _fill(spec["value"], params)
    if by == "test_id":
        return page.get_by_test_id(value).first
    if by == "role":
        return page.get_by_role(spec["role"], name=value, exact=spec.get("exact", True)).nth(spec.get("nth", 0))
    if by == "label":
        return page.get_by_label(value, exact=True).first
    if by == "placeholder":
        return page.get_by_placeholder(value, exact=True).first
    if by == "text":
        return page.get_by_text(value, exact=True).first
    return page.locator(value).first


async def _locate(
    page: Page, candidates: list[dict[str, Any]], timeout_ms: int, params: dict[str, str]
) -> Locator:
    """First candidate that matches, polling until the timeout (pages may still be loading)."""
    if not candidates:
        raise RuntimeError("step has no locator")
    deadline = time.monotonic() + timeout_ms / 1000
    while True:
        for spec in candidates:
            locator = _build(page, spec, params)
            try:
                if await locator.count() > 0:
                    return locator
            except PlaywrightError:
                continue
        if time.monotonic() > deadline:
            raise RuntimeError("no locator matched: " + json.dumps(candidates)[:400])
        await asyncio.sleep(0.1)


async def _expect_url(page: Page, expected: str, timeout_ms: int) -> None:
    deadline = time.monotonic() + timeout_ms / 1000
    while _path_url(page.url) != expected:
        if time.monotonic() > deadline:
            raise RuntimeError(f"expected to reach {expected}, still at {page.url}")
        await asyncio.sleep(0.1)


async def _settle(page: Page, timeout_ms: int) -> None:
    await page.wait_for_timeout(50)
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
    except PlaywrightError:
        pass


async def _upload(page: Page, target: Locator, files: list[str], timeout_ms: int) -> None:
    kind = await target.evaluate("el => el.tagName.toLowerCase() + ':' + (el.type || '').toLowerCase()")
    if kind == "input:file":
        await target.set_input_files(files)
        return
    nested = target.locator("input[type=file]")
    if await nested.count():
        await nested.first.set_input_files(files)
        return
    async with page.expect_file_chooser(timeout=timeout_ms) as chooser:
        await target.click()
    await (await chooser.value).set_files(files)


async def _select(target: Locator, values: list[str]) -> None:
    try:
        await target.select_option(label=values)
    except PlaywrightError:
        await target.select_option(value=values)
'''

MAIN = """

def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compiled workflow: " + WORKFLOW["name"])
    for param in PARAMS:
        flag = "--" + param["name"].replace("_", "-")
        if param["secret"]:
            env = "SUBAGENT_SECRET_" + param["name"].upper()
            parser.add_argument(flag, dest=param["name"], default=None, help=f"secret (default: ${env})")
        else:
            parser.add_argument(flag, dest=param["name"], default=param["default"], help=param["description"] or None)
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--user-data-dir", help="persistent browser profile (reuses logins)")
    parser.add_argument("--cdp-url", help="attach to a running Chrome (http://127.0.0.1:9222)")
    parser.add_argument("--executable-path", help="Chromium/Chrome binary")
    parser.add_argument("--timeout-ms", type=int, default=15000)
    parser.add_argument("--yes", action="store_true", help="pre-approve guarded tool steps")
    return parser.parse_args(argv)


async def _main(args: argparse.Namespace) -> int:
    params: dict[str, str] = {}
    missing: list[str] = []
    for param in PARAMS:
        value = getattr(args, param["name"])
        if value is None and param["secret"]:
            value = os.environ.get("SUBAGENT_SECRET_" + param["name"].upper())
        if value is None:
            missing.append(param["name"])
        else:
            params[param["name"]] = value
    if missing:
        print(json.dumps({"ok": False, "workflow": WORKFLOW["name"], "error": f"missing parameters: {missing}"}))
        return 2

    call_tool: Any = None
    if WORKFLOW["uses_tools"]:
        from sub_agent_os.desktop_mcp.standalone import call_tool as _call_tool

        async def call_tool(name: str, arguments: dict[str, Any]) -> Any:
            return await _call_tool(name, arguments, assume_yes=args.yes)

    started = time.monotonic()
    async with async_playwright() as pw:
        if args.cdp_url:
            browser = await pw.chromium.connect_over_cdp(args.cdp_url)
            context = browser.contexts[0] if browser.contexts else await browser.new_context()
            page = await context.new_page()
            close: Any = page.close
        elif args.user_data_dir:
            context = await pw.chromium.launch_persistent_context(
                args.user_data_dir, headless=not args.headed, executable_path=args.executable_path
            )
            page = context.pages[0] if context.pages else await context.new_page()
            close = context.close
        else:
            browser = await pw.chromium.launch(headless=not args.headed, executable_path=args.executable_path)
            context = await browser.new_context()
            page = await context.new_page()
            close = browser.close
        context.set_default_timeout(args.timeout_ms)
        try:
            outputs = await run_steps(page, params, timeout_ms=args.timeout_ms, call_tool=call_tool)
        except Exception as exc:
            print(json.dumps({"ok": False, "workflow": WORKFLOW["name"], "error": f"{type(exc).__name__}: {exc}",
                              "url": page.url}))
            return 1
        finally:
            await close()
    print(json.dumps({"ok": True, "workflow": WORKFLOW["name"], "outputs": outputs,
                      "steps": WORKFLOW["steps"], "duration_s": round(time.monotonic() - started, 3)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_main(_parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
"""


def _comment(text: str) -> str:
    return _LINE_BREAKS.sub(" ", text).strip()[:160]


def _lit(value: Any) -> str:
    """A Python literal for JSON-like data (``repr`` of str/int/float/bool/None/list/dict)."""
    return repr(value)


class WorkflowCompiler:
    def compile(self, trace: WorkflowTrace) -> str:
        if not trace.steps:
            raise CompilerError("cannot compile an empty trace")
        uses_tools = any(step.kind is StepKind.TOOL for step in trace.steps)
        metadata = {
            "name": trace.name,
            "goal": trace.goal,
            "start_url": trace.start_url,
            "signature": trace.signature,
            "steps": len(trace.steps),
            "llm_calls_replaced": trace.llm_calls,
            "outputs": trace.outputs,
            "uses_tools": uses_tools,
            "compiled_with": f"sub-agent-os {__version__}",
            "recorded_at": dt.datetime.fromtimestamp(trace.created_at, dt.UTC).isoformat(timespec="seconds"),
        }
        params = [p.model_dump() for p in trace.params]
        lines: list[str] = [
            "#!/usr/bin/env python3",
            '"""Compiled sub-agent-os workflow (deterministic Playwright replay, no LLM calls).',
            "",
            "Run ``python <this file> --help`` for parameters. Secret parameters are read from",
            "SUBAGENT_SECRET_<NAME> environment variables and are never written to this file.",
            "Import it and call ``run_steps(page, params)`` to replay inside an existing session.",
            '"""',
            "",
            f"# Workflow: {_comment(trace.name)}",
            f"# Goal: {_comment(trace.goal)}",
            "",
            "from __future__ import annotations",
            "",
            "import argparse",
            "import asyncio",
            "import json",
            "import os",
            "import re",
            "import sys",
            "import time",
            "from collections.abc import Awaitable, Callable",
            "from typing import Any",
            "from urllib.parse import urlsplit",
            "",
            "from playwright.async_api import Error as PlaywrightError",
            "from playwright.async_api import Locator, Page, async_playwright",
            "",
            f"WORKFLOW: dict[str, Any] = {_lit(metadata)}",
            f"PARAMS: list[dict[str, Any]] = {_lit(params)}",
            RUNTIME,
            "",
            "async def run_steps(",
            "    page: Page,",
            "    params: dict[str, str],",
            "    *,",
            "    timeout_ms: int = 15000,",
            "    call_tool: Callable[[str, dict[str, Any]], Awaitable[Any]] | None = None,",
            ") -> dict[str, str]:",
            '    """Replay the recorded steps on ``page``; returns named extract outputs."""',
            "    outputs: dict[str, str] = {}",
        ]
        for step in trace.steps:
            lines.append("")
            lines.append(f"    # step {step.index}: {_comment(step.description or step.kind.value)}")
            lines.extend(f"    {line}" for line in self._step(step))
        lines.append("    return outputs")
        lines.append(MAIN)
        source = "\n".join(lines) + "\n"
        self.validate(source)
        return source

    @staticmethod
    def validate(source: str) -> None:
        try:
            tree = ast.parse(source)
            compile(tree, "<compiled-workflow>", "exec")
        except SyntaxError as exc:  # pragma: no cover - indicates a compiler bug
            raise CompilerError(f"generated code is invalid: {exc}") from exc

    def _step(self, step: WorkflowStep) -> list[str]:
        locate = f"target = await _locate(page, {_lit([c.model_dump() for c in step.locators])}, timeout_ms, params)"
        after: list[str] = []
        if step.expect_url:
            after.append(f"await _expect_url(page, {_lit(step.expect_url)}, timeout_ms)")
        kind = step.kind
        if kind is StepKind.NAVIGATE:
            return [
                f'await page.goto(_fill({_lit(step.value or "about:blank")}, params), wait_until="domcontentloaded")'
            ]
        if kind is StepKind.CLICK:
            count = 2 if step.double else 1
            return [
                locate,
                f"await target.click(button={_lit(step.button)}, click_count={count})",
                "await _settle(page, timeout_ms)",
                *after,
            ]
        if kind is StepKind.TYPE:
            fill = "fill" if step.clear else "press_sequentially"
            body = [locate, f"await target.{fill}(_fill({_lit(step.value or '')}, params))"]
            if step.submit:
                body += ['await target.press("Enter")', "await _settle(page, timeout_ms)"]
            return body + after
        if kind is StepKind.PRESS:
            key = _lit(step.value or "Enter")
            if step.locators:
                return [locate, f"await target.press({key})", "await _settle(page, timeout_ms)", *after]
            return [f"await page.keyboard.press({key})", "await _settle(page, timeout_ms)", *after]
        if kind is StepKind.SELECT:
            return [locate, f"await _select(target, [_fill(v, params) for v in {_lit(step.values)}])", *after]
        if kind is StepKind.SCROLL:
            if step.locators:
                return [locate, "await target.scroll_into_view_if_needed()"]
            amount = step.amount or 600
            direction = step.direction or "down"
            dx = {"left": -amount, "right": amount}.get(direction, 0)
            dy = {"up": -amount, "down": amount}.get(direction, 0)
            return [f'await page.evaluate("([dx, dy]) => window.scrollBy(dx, dy)", [{dx}, {dy}])']
        if kind is StepKind.UPLOAD:
            return [locate, f"await _upload(page, target, [_fill(f, params) for f in {_lit(step.values)}], timeout_ms)"]
        if kind is StepKind.EXTRACT:
            name = _lit(step.output or f"extract_{step.index}")
            if not step.locators:
                return [f'outputs[{name}] = (await page.inner_text("body")).strip()']
            if step.attribute:
                return [locate, f'outputs[{name}] = (await target.get_attribute({_lit(step.attribute)})) or ""']
            return [locate, f"outputs[{name}] = (await target.inner_text()).strip()"]
        if kind is StepKind.WAIT:
            if step.value:
                return [
                    f'await page.get_by_text({_lit(step.value)}).first.wait_for(state="visible", timeout=timeout_ms)'
                ]
            return [f"await asyncio.sleep({float(step.seconds or 1.0)!r})"]
        assert kind is StepKind.TOOL
        return [
            "if call_tool is None:",
            f"    raise RuntimeError({_lit(f'step {step.index} needs a tool runner')})",
            f"await call_tool({_lit(step.tool)}, _fill_deep({_lit(step.tool_args)}, params))",
        ]
