"""Guardrails, tool registry, sandboxed file/shell/app tools."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.core.config import GuardrailConfig, ShellConfig
from sub_agent_os.core.errors import ActionDeniedError, SandboxViolationError, ToolNotFoundError, ToolValidationError
from sub_agent_os.core.events import EventBus, EventKind
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp import build_desktop_toolkit
from sub_agent_os.desktop_mcp.apps import AppLauncher, LaunchArgs
from sub_agent_os.desktop_mcp.fs_tools import Workspace
from sub_agent_os.desktop_mcp.guardrails import (
    ActionRequest,
    ConfirmationDecision,
    ConsoleConfirmationHook,
    GuardrailEngine,
    GuardrailPolicy,
    PendingConfirmations,
    approve_all,
    deny_all,
    redact,
)
from sub_agent_os.desktop_mcp.shell import SandboxedShell


def request(level: ActionLevel, tool: str = "t") -> ActionRequest:
    return ActionRequest(tool=tool, level=level, summary="do a thing")


# --------------------------------------------------------------------------- guardrails


async def test_three_tier_policy() -> None:
    engine = GuardrailEngine(GuardrailPolicy(), hook=None)
    assert (await engine.evaluate(request(ActionLevel.READ_ONLY))).approved
    assert (await engine.evaluate(request(ActionLevel.LOCAL_WRITE))).approved
    external = await engine.evaluate(request(ActionLevel.EXTERNAL_ACTION))
    assert not external.approved
    assert "no confirmation hook" in external.reason
    with pytest.raises(ActionDeniedError):
        await engine.authorize(request(ActionLevel.EXTERNAL_ACTION))
    assert len(engine.audit_log) == 4


async def test_hooks_approve_deny_timeout_and_crash() -> None:
    approve = GuardrailEngine(hook=approve_all)
    assert (await approve.evaluate(request(ActionLevel.EXTERNAL_ACTION))).approved
    deny = GuardrailEngine(hook=deny_all)
    assert not (await deny.evaluate(request(ActionLevel.EXTERNAL_ACTION))).approved

    async def slow(_: ActionRequest) -> bool:
        await asyncio.sleep(10)
        return True

    timeout = GuardrailEngine(GuardrailPolicy(confirmation_timeout_s=0.05), hook=slow)
    decision = await timeout.evaluate(request(ActionLevel.EXTERNAL_ACTION))
    assert not decision.approved
    assert decision.decided_by == "timeout"

    async def broken(_: ActionRequest) -> bool:
        raise RuntimeError("hook crashed")

    crashed = await GuardrailEngine(hook=broken).evaluate(request(ActionLevel.EXTERNAL_ACTION))
    assert not crashed.approved
    assert "hook crashed" in crashed.reason


async def test_policy_ceiling_and_stricter_auto_approval() -> None:
    read_only = GuardrailEngine(
        GuardrailPolicy(auto_approve_up_to=ActionLevel.READ_ONLY, max_level=ActionLevel.LOCAL_WRITE), hook=approve_all
    )
    assert (await read_only.evaluate(request(ActionLevel.LOCAL_WRITE))).decided_by == "approve_all"
    ceiling = await read_only.evaluate(request(ActionLevel.EXTERNAL_ACTION))
    assert not ceiling.approved
    assert "disabled" in ceiling.reason


async def test_pending_confirmations_round_trip() -> None:
    bus = EventBus()
    pending = PendingConfirmations(bus=bus)
    engine = GuardrailEngine(hook=pending, bus=bus)
    task = asyncio.create_task(engine.evaluate(request(ActionLevel.EXTERNAL_ACTION, "pay")))
    await asyncio.sleep(0)
    [waiting] = pending.pending()
    assert waiting.tool == "pay"
    assert pending.resolve(waiting.id, True, reason="looks fine")
    assert not pending.resolve(waiting.id, True)  # already resolved
    assert (await task).approved
    names = [e.name for e in bus.history([EventKind.CONFIRMATION])]
    assert names == ["confirmation.requested", "confirmation.resolved"]


async def test_console_hook_reads_terminal_answer() -> None:
    class Sink:
        def __init__(self) -> None:
            self.text = ""

        def write(self, s: str) -> int:
            self.text += s
            return len(s)

        def flush(self) -> None:
            return None

    sink = Sink()
    hook = ConsoleConfirmationHook(input_fn=lambda _: "y", output=sink)  # type: ignore[arg-type]
    decision = await hook(request(ActionLevel.EXTERNAL_ACTION))
    assert isinstance(decision, ConfirmationDecision)
    assert decision.approved
    assert "Approve?" in sink.text


def test_redaction_of_sensitive_arguments() -> None:
    assert redact({"password": "x", "nested": {"api_key": "k"}, "path": "a.txt"}) == {
        "password": "***",
        "nested": {"api_key": "***"},
        "path": "a.txt",
    }


# --------------------------------------------------------------------------- registry + file tools


@pytest.fixture
def toolkit(tmp_path: Path) -> Any:
    engine = GuardrailEngine(hook=deny_all)
    return build_desktop_toolkit(GuardrailConfig(workspace_dir=str(tmp_path / "ws")), guardrails=engine, bus=EventBus())


async def test_registry_lists_mcp_tools_with_schemas(toolkit: Any) -> None:
    tools = {t["name"]: t for t in toolkit.registry.list_tools()}
    assert {"fs_read", "fs_write", "shell_run", "app_launch"} <= set(tools)
    assert tools["fs_write"]["inputSchema"]["required"] == ["path", "content"]
    assert tools["fs_read"]["annotations"]["readOnlyHint"] is True


async def test_file_tools_round_trip(toolkit: Any) -> None:
    call = toolkit.registry.call
    written = await call("fs_write", {"path": "notes/a.txt", "content": "hello\nworld"})
    assert not written.is_error
    assert written.structured["bytes"] == 11
    assert (await call("fs_write", {"path": "notes/a.txt", "content": "x"})).is_error  # no silent overwrite
    await call("fs_append", {"path": "notes/a.txt", "content": "!"})
    read = await call("fs_read", {"path": "notes/a.txt"})
    assert read.structured["content"] == "hello\nworld!"
    found = await call("fs_search", {"glob": "*.txt", "contains": "world"})
    assert found.structured["matches"][0]["line"] == 2
    await call("fs_copy", {"source": "notes/a.txt", "destination": "notes/b.txt"})
    await call("fs_move", {"source": "notes/b.txt", "destination": "archive/b.txt"})
    listing = await call("fs_list", {"path": ".", "recursive": True})
    paths = {e["path"] for e in listing.structured["entries"]}
    assert {"notes/a.txt", "archive/b.txt"} <= paths
    deleted = await call("fs_delete", {"path": "archive/b.txt"})
    assert deleted.structured["trashed_to"].startswith(".trash/")
    stat = await call("fs_stat", {"path": "notes/a.txt"})
    assert stat.structured["type"] == "file"


@pytest.mark.parametrize("path", ["../escape.txt", "/etc/passwd", "~/secrets", "a/../../b"])
async def test_paths_cannot_escape_workspace(toolkit: Any, path: str) -> None:
    result = await toolkit.registry.call("fs_read", {"path": path})
    assert result.is_error
    assert "SandboxViolationError" in result.text()


async def test_symlink_escape_is_blocked(toolkit: Any, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    os.symlink(outside, toolkit.workspace.root / "link.txt")
    result = await toolkit.registry.call("fs_read", {"path": "link.txt"})
    assert result.is_error
    assert "outside the workspace" in result.text()


async def test_registry_protocol_errors(toolkit: Any) -> None:
    with pytest.raises(ToolNotFoundError):
        await toolkit.registry.call("nope", {})
    with pytest.raises(ToolValidationError, match="path"):
        await toolkit.registry.call("fs_read", {})


async def test_registry_listener_and_events(toolkit: Any) -> None:
    calls: list[str] = []
    toolkit.registry.add_listener(lambda name, args, result, level: calls.append(f"{name}:{level.name}"))
    await toolkit.registry.call("fs_write", {"path": "x.txt", "content": "1"})
    assert calls == ["fs_write:LOCAL_WRITE"]


def test_workspace_resolution_rules(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    assert ws.resolve("a/b") == ws.root / "a" / "b"
    assert ws.display(ws.root) == "."
    with pytest.raises(SandboxViolationError):
        ws.resolve("bad\x00name")


# --------------------------------------------------------------------------- shell


@pytest.fixture
def shell(tmp_path: Path) -> SandboxedShell:
    config = ShellConfig(extra_allow={"python3": ActionLevel.LOCAL_WRITE}, timeout_s=5)
    return SandboxedShell(Workspace(tmp_path / "ws"), config)


@pytest.mark.parametrize(
    ("command", "level"),
    [
        ("ls -la", ActionLevel.READ_ONLY),
        ("git status", ActionLevel.READ_ONLY),
        ("git commit -m x", ActionLevel.LOCAL_WRITE),
        ("git push origin main", ActionLevel.EXTERNAL_ACTION),
        ("git frobnicate", ActionLevel.EXTERNAL_ACTION),  # unknown subcommands / aliases
        ("curl https://example.com", ActionLevel.EXTERNAL_ACTION),
        ("pip list", ActionLevel.READ_ONLY),
        ("pip install requests", ActionLevel.EXTERNAL_ACTION),
        ("find . -delete", ActionLevel.LOCAL_WRITE),
        ("mkdir build", ActionLevel.LOCAL_WRITE),
    ],
)
def test_shell_classification(shell: SandboxedShell, command: str, level: ActionLevel) -> None:
    assert shell.plan(command).level is level


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("ls | wc -l", "pipes"),
        ("echo hi > out.txt", "redirection"),
        ("echo $(whoami)", "substitution"),
        ("rm -rf /", "allow-list"),
        ("/bin/ls", "by name"),
        ("cat /etc/passwd", "outside the workspace"),
        ("grep -f/etc/shadow x", "outside the workspace"),
        ("cat --input=../../x", "outside the workspace"),
        ("find . -exec rm {} ;", "chaining"),
        ("find . -exec rm {} +", "not allowed"),
        ("git -c alias.x=!sh x", "not allowed"),
        ("sort -o/tmp/out data.txt", "not allowed"),
        ("", "empty command"),
    ],
)
def test_shell_rejections(shell: SandboxedShell, command: str, message: str) -> None:
    with pytest.raises(SandboxViolationError, match=message):
        shell.plan(command)


async def test_shell_runs_in_workspace_with_scrubbed_env(
    shell: SandboxedShell, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    result = await shell.run(
        ["python3", "-c", "import os; print(os.getcwd()); print(os.environ.get('ANTHROPIC_API_KEY'))"]
    )
    assert result.exit_code == 0
    cwd, key = result.stdout.splitlines()
    assert Path(cwd) == shell.workspace.root
    assert key == "None"


async def test_shell_timeout_kills_process_group(shell: SandboxedShell) -> None:
    result = await shell.run(["python3", "-c", "import time; time.sleep(30)"], timeout_s=0.5)
    assert result.timed_out
    assert result.duration_ms < 5000


async def test_shell_output_is_capped_and_stdin_supported(tmp_path: Path) -> None:
    config = ShellConfig(extra_allow={"python3": ActionLevel.LOCAL_WRITE}, max_output_bytes=100)
    shell = SandboxedShell(Workspace(tmp_path / "ws"), config)
    big = await shell.run(["python3", "-c", "print('x' * 5000)"])
    assert big.truncated
    assert len(big.stdout) == 100
    echoed = await shell.run("cat", stdin="piped text")
    assert echoed.stdout == "piped text"


async def test_shell_tool_goes_through_guardrails(toolkit: Any) -> None:
    allowed = await toolkit.registry.call("shell_run", {"command": "echo hello"})
    assert not allowed.is_error
    assert allowed.structured["stdout"].strip() == "hello"
    external = await toolkit.registry.call("shell_run", {"command": "curl https://example.com"})
    assert external.is_error
    assert "denied" in external.text()
    rejected = await toolkit.registry.call("shell_run", {"command": "cat /etc/passwd"})
    assert rejected.is_error
    assert "Not allowed" in rejected.text()


# --------------------------------------------------------------------------- apps


async def test_app_launcher_allow_list(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    launcher = AppLauncher({"sleeper": [sys.executable, "-c", "import time; time.sleep(30)"]}, ws)
    result = await launcher.launch(LaunchArgs(app="sleeper"))
    assert result["pid"] > 0
    with pytest.raises(SandboxViolationError):
        launcher.plan(LaunchArgs(app="calculator"))
    with pytest.raises(SandboxViolationError):
        launcher.plan(LaunchArgs(app="sleeper", args=["../../etc/passwd"]))
    launcher.terminate_all()
    assert launcher.launched == []
