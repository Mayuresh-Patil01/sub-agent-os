"""Allow-listed desktop application launcher."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from sub_agent_os.core.errors import SandboxViolationError
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp.fs_tools import Workspace
from sub_agent_os.desktop_mcp.registry import ToolDefinition, ToolRegistry, model_tool


class LaunchArgs(BaseModel):
    app: str = Field(description="Name of an allow-listed application")
    args: list[str] = Field(default_factory=list, description="Extra arguments (URLs or workspace paths)")


class NoArgs(BaseModel):
    pass


class AppLauncher:
    def __init__(self, apps: Mapping[str, Sequence[str]], workspace: Workspace) -> None:
        self._apps = {name: list(argv) for name, argv in apps.items() if argv}
        self.workspace = workspace
        self.launched: list[subprocess.Popen[bytes]] = []

    def available(self) -> dict[str, list[str]]:
        return {name: list(argv) for name, argv in self._apps.items()}

    def plan(self, args: LaunchArgs) -> list[str]:
        if args.app not in self._apps:
            raise SandboxViolationError(f"{args.app!r} is not an allow-listed application")
        base = self._apps[args.app]
        executable = shutil.which(base[0])
        if executable is None:
            raise SandboxViolationError(f"{base[0]!r} (for {args.app!r}) is not installed")
        extra: list[str] = []
        for arg in args.args:
            if "\x00" in arg:
                raise SandboxViolationError("argument contains a NUL byte")
            if arg.startswith(("http://", "https://", "-")):
                extra.append(arg)
            else:
                extra.append(str(self.workspace.resolve(arg)))
        return [executable, *base[1:], *extra]

    async def launch(self, args: LaunchArgs) -> dict[str, Any]:
        argv = self.plan(args)
        # A detached GUI app outlives this call: spawn with Popen (off the event loop) rather
        # than an asyncio subprocess whose transport would be tied to this loop.
        process = await asyncio.to_thread(
            subprocess.Popen,
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=self.workspace.root,
            start_new_session=True,
        )
        self.launched.append(process)
        return {"app": args.app, "pid": process.pid, "argv": argv}

    async def list_apps(self, args: NoArgs) -> dict[str, Any]:
        return {"apps": sorted(self._apps)}

    def terminate_all(self) -> None:
        for process in self.launched:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        self.launched.clear()

    def register(self, registry: ToolRegistry) -> None:
        tools: list[ToolDefinition[Any]] = [
            model_tool(
                "app_launch",
                "Launch an allow-listed desktop application.",
                LaunchArgs,
                self.launch,
                level=ActionLevel.LOCAL_WRITE,
                summarize=lambda a: f"launch {a.app} {' '.join(a.args)}".strip(),
            ),
            model_tool(
                "app_list",
                "List the applications that may be launched.",
                NoArgs,
                self.list_apps,
                level=ActionLevel.READ_ONLY,
                summarize=lambda a: "list launchable apps",
            ),
        ]
        for tool in tools:
            registry.register(tool)
