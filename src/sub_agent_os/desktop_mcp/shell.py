"""Sandboxed command execution.

Defense in depth, not a hard security boundary:

* no shell: the command is tokenised with ``shlex`` and executed directly, so
  pipes, redirection, globbing and command substitution simply do not exist;
* executables must be bare names on an allow-list, each with a guardrail level
  (git/pip/npm subcommands are classified individually, unknown subcommands
  default to ``EXTERNAL_ACTION`` because aliases can run arbitrary code);
* known exec-escape flags (``find -exec``, ``git -c``, ``sort --compress-program``...)
  are refused;
* path-like arguments and the working directory must resolve inside the workspace;
* the environment is scrubbed (no API keys leak), ``HOME``/``TMPDIR`` point
  into the workspace;
* CPU, address-space, file-size and core-dump limits are applied through a
  tiny exec launcher (safer than ``preexec_fn``); the whole process group is
  killed on timeout and output is capped.

For untrusted workloads run sub-agent-os inside a container or VM.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import shlex
import shutil
import signal
import sys
import time
from collections.abc import Sequence

from pydantic import BaseModel, Field

from sub_agent_os.core.config import ShellConfig
from sub_agent_os.core.errors import SandboxViolationError
from sub_agent_os.core.models import ActionLevel, ActionLevelField
from sub_agent_os.desktop_mcp.fs_tools import Workspace
from sub_agent_os.desktop_mcp.registry import ToolRegistry, model_tool

_CHAINING_TOKENS = frozenset({"|", "||", "&&", ";", "&", ">", ">>", "<", "<<", "<<<", "2>", "2>>", "&>", "2>&1"})
_SUBSTITUTION = ("$(", "`", "${")

_LAUNCHER = (
    "import json, os, resource, sys\n"
    "for name, value in json.loads(sys.argv[1]).items():\n"
    "    try:\n"
    "        resource.setrlimit(getattr(resource, name), (value, value))\n"
    "    except (AttributeError, OSError, ValueError):\n"
    "        pass\n"
    "os.execv(sys.argv[2], sys.argv[2:])\n"
)


class ShellArgs(BaseModel):
    command: str | list[str] = Field(
        description="Command line (tokenised with shlex; no shell features) or an argv list"
    )
    cwd: str = Field(default=".", description="Working directory relative to the workspace")
    timeout_s: float | None = Field(default=None, gt=0, le=600)
    stdin: str | None = Field(default=None, description="Text piped to the command's stdin")


class CommandPlan(BaseModel):
    argv: list[str]
    level: ActionLevelField
    cwd: str
    reason: str


class ShellResult(BaseModel):
    argv: list[str]
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False
    duration_ms: float = 0.0
    level: ActionLevelField = ActionLevel.READ_ONLY


def _looks_like_path(token: str) -> bool:
    return token.startswith(("/", "~", "./", "../")) or "/" in token or token in (".", "..")


async def _read_capped(stream: asyncio.StreamReader | None, cap: int) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    kept = bytearray()
    truncated = False
    while chunk := await stream.read(65_536):
        room = cap - len(kept)
        if room > 0:
            kept.extend(chunk[:room])
        if len(chunk) > max(room, 0):
            truncated = True
    return bytes(kept), truncated


class SandboxedShell:
    def __init__(self, workspace: Workspace, config: ShellConfig | None = None) -> None:
        self.workspace = workspace
        self.config = config or ShellConfig()

    def plan(self, command: str | Sequence[str], *, cwd: str = ".") -> CommandPlan:
        """Validate a command and classify it; raises ``SandboxViolationError`` if not allowed."""
        try:
            argv = shlex.split(command) if isinstance(command, str) else [str(a) for a in command]
        except ValueError as exc:
            raise SandboxViolationError(f"cannot parse command: {exc}") from exc
        if not argv:
            raise SandboxViolationError("empty command")
        for token in argv:
            if token in _CHAINING_TOKENS:
                raise SandboxViolationError(
                    f"{token!r}: pipes, redirection and chaining are not supported (no shell is used); "
                    "run one command per call"
                )
            if any(fragment in token for fragment in _SUBSTITUTION):
                raise SandboxViolationError("command substitution and variable expansion are not supported")
        executable = argv[0]
        if "/" in executable or "\\" in executable:
            raise SandboxViolationError("executables must be given by name, not by path")
        allow = self.config.effective_allow()
        if executable not in allow:
            allowed = ", ".join(sorted(allow))
            raise SandboxViolationError(f"{executable!r} is not on the shell allow-list ({allowed})")
        for prefix in self.config.denied_args.get(executable, []):
            short_option = len(prefix) == 2 and prefix.startswith("-") and prefix[1] != "-"
            for token in argv[1:]:
                attached = short_option and token.startswith(prefix)  # e.g. sort -o/tmp/x
                if token == prefix or token.startswith(prefix + "=") or attached:
                    raise SandboxViolationError(f"argument {token!r} is not allowed for {executable}")
        level = allow[executable]
        reason = f"{executable} is {level.name}"
        table = self.config.subcommands.get(executable)
        subcommand = next((a for a in argv[1:] if not a.startswith("-")), None)
        if table is not None and subcommand is not None:
            # A subcommand table defines the level (both ways: `pip list` is read-only even
            # though bare `pip` is external); unknown subcommands get the conservative default.
            level = table.get(subcommand, self.config.unknown_subcommand_level)
            reason = f"{executable} {subcommand} is {level.name}"
        if executable == "find" and "-delete" in argv:
            level, reason = max(level, ActionLevel.LOCAL_WRITE), "find -delete removes files"
        working_dir = self.workspace.resolve(cwd)
        if not working_dir.is_dir():
            raise SandboxViolationError(f"working directory {cwd!r} does not exist in the workspace")
        for token in argv[1:]:
            if token.startswith("--"):
                if "=" not in token:
                    continue
                value = token.split("=", 1)[1]  # --file=/etc/passwd
            elif token.startswith("-"):
                value = token[2:]  # attached short-option value: -f/etc/passwd
                if not value:
                    continue
            else:
                value = token
            if _looks_like_path(value) and not value.startswith(("http://", "https://")):
                self.workspace.resolve(value, base=working_dir)
        return CommandPlan(argv=argv, level=level, cwd=self.workspace.display(working_dir), reason=reason)

    def _environment(self) -> dict[str, str]:
        env = {key: os.environ[key] for key in self.config.env_passthrough if key in os.environ}
        temp = self.workspace.root / ".tmp"
        temp.mkdir(exist_ok=True)
        env.update({"HOME": str(self.workspace.root), "TMPDIR": str(temp), "PYTHONDONTWRITEBYTECODE": "1"})
        return env

    def _limits(self, timeout_s: float) -> dict[str, int]:
        return {
            "RLIMIT_CPU": math.ceil(timeout_s) + 1,
            "RLIMIT_AS": self.config.memory_limit_mb * 1024 * 1024,
            "RLIMIT_FSIZE": self.workspace.max_write_bytes * 10,
            "RLIMIT_CORE": 0,
        }

    async def run(
        self,
        command: str | Sequence[str],
        *,
        cwd: str = ".",
        timeout_s: float | None = None,
        stdin: str | None = None,
    ) -> ShellResult:
        plan = self.plan(command, cwd=cwd)
        env = self._environment()
        executable = shutil.which(plan.argv[0], path=env.get("PATH"))
        if executable is None:
            raise SandboxViolationError(f"{plan.argv[0]!r} is allowed but not installed")
        timeout = timeout_s or self.config.timeout_s
        if os.name == "posix":
            argv = [
                sys.executable,
                "-I",
                "-c",
                _LAUNCHER,
                json.dumps(self._limits(timeout)),
                executable,
                *plan.argv[1:],
            ]
        else:  # pragma: no cover - resource limits are POSIX-only
            argv = [executable, *plan.argv[1:]]
        started = time.perf_counter()
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.workspace.resolve(plan.cwd)),
            env=env,
            start_new_session=True,
        )
        if stdin is not None and process.stdin is not None:
            process.stdin.write(stdin.encode())
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                await process.stdin.drain()
            process.stdin.close()
        cap = self.config.max_output_bytes
        readers = asyncio.gather(_read_capped(process.stdout, cap), _read_capped(process.stderr, cap))
        timed_out = False
        try:
            (out, out_cut), (err, err_cut) = await asyncio.wait_for(readers, timeout=timeout)
            await process.wait()
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            out, out_cut, err, err_cut = b"", False, b"command timed out", False
        return ShellResult(
            argv=plan.argv,
            exit_code=process.returncode,
            stdout=out.decode("utf-8", errors="replace"),
            stderr=err.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            truncated=out_cut or err_cut,
            duration_ms=(time.perf_counter() - started) * 1000,
            level=plan.level,
        )

    def register(self, registry: ToolRegistry) -> None:
        def level_of(args: ShellArgs) -> ActionLevel:
            return self.plan(args.command, cwd=args.cwd).level

        async def handler(args: ShellArgs) -> dict[str, object]:
            result = await self.run(args.command, cwd=args.cwd, timeout_s=args.timeout_s, stdin=args.stdin)
            return result.model_dump(mode="json")

        def summarize(args: ShellArgs) -> str:
            text = args.command if isinstance(args.command, str) else shlex.join(args.command)
            return f"run `{text}` in {args.cwd}"

        registry.register(
            model_tool(
                "shell_run",
                "Run one allow-listed command inside the workspace (no shell, no pipes).",
                ShellArgs,
                handler,
                level=level_of,
                summarize=summarize,
            )
        )
