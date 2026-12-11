"""Workspace-confined file tools.

Every path is resolved (following symlinks) and must stay inside the
workspace root, so ``../`` tricks, absolute paths and symlinks pointing
outside are all refused. Writes are atomic (temp file + ``os.replace``) and
deletes move entries into ``.trash`` so they can be recovered.
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sub_agent_os.core.errors import SandboxViolationError, ToolError
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp.registry import ToolDefinition, ToolRegistry, model_tool

TRASH_DIR = ".trash"


class Workspace:
    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        max_read_bytes: int = 2_000_000,
        max_write_bytes: int = 10_000_000,
        create: bool = True,
    ) -> None:
        path = Path(root).expanduser()
        if create:
            path.mkdir(parents=True, exist_ok=True)
        self.root = path.resolve()
        self.max_read_bytes = max_read_bytes
        self.max_write_bytes = max_write_bytes

    def resolve(self, user_path: str | os.PathLike[str], *, base: Path | None = None) -> Path:
        text = os.fspath(user_path)
        if "\x00" in text:
            raise SandboxViolationError("path contains a NUL byte")
        if text.startswith("~"):
            raise SandboxViolationError(f"home-relative paths are not allowed: {text!r}")
        raw = Path(text)
        candidate = raw if raw.is_absolute() else (base or self.root) / raw
        resolved = candidate.resolve(strict=False)
        if resolved != self.root and not resolved.is_relative_to(self.root):
            raise SandboxViolationError(f"path {text!r} is outside the workspace")
        return resolved

    def display(self, path: Path) -> str:
        relative = path.relative_to(self.root)
        return relative.as_posix() if relative.parts else "."

    @property
    def trash(self) -> Path:
        return self.root / TRASH_DIR


# --------------------------------------------------------------------------- argument models


class PathArgs(BaseModel):
    path: str = Field(description="Path relative to the workspace root")


class ReadArgs(PathArgs):
    max_bytes: int | None = Field(default=None, gt=0, description="Read at most this many bytes")
    encoding: str = "utf-8"


class ListArgs(BaseModel):
    path: str = "."
    pattern: str = Field(default="*", description="fnmatch pattern applied to entry names")
    recursive: bool = False
    include_hidden: bool = False
    max_entries: int = Field(default=200, gt=0, le=5000)


class SearchArgs(BaseModel):
    path: str = "."
    glob: str = Field(default="*", description="fnmatch pattern for relative file paths")
    contains: str | None = Field(default=None, description="Only files containing this text")
    max_results: int = Field(default=100, gt=0, le=2000)


class WriteArgs(PathArgs):
    content: str
    overwrite: bool = False
    create_dirs: bool = True


class AppendArgs(PathArgs):
    content: str


class TransferArgs(BaseModel):
    source: str
    destination: str
    overwrite: bool = False


class DeleteArgs(PathArgs):
    recursive: bool = False


def _entry(workspace: Workspace, path: Path) -> dict[str, Any]:
    kind = "symlink" if path.is_symlink() else "dir" if path.is_dir() else "file"
    entry: dict[str, Any] = {"path": workspace.display(path), "type": kind}
    if kind == "file":
        entry["size"] = path.stat().st_size
    return entry


def _atomic_write(target: Path, data: bytes) -> None:
    fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


class FileTools:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    async def read(self, args: ReadArgs) -> dict[str, Any]:
        path = self.workspace.resolve(args.path)
        if not path.is_file():
            raise ToolError(f"{args.path!r} is not a file")
        limit = min(args.max_bytes or self.workspace.max_read_bytes, self.workspace.max_read_bytes)

        def _read() -> bytes:
            with path.open("rb") as handle:
                return handle.read(limit + 1)

        data = await asyncio.to_thread(_read)
        return {
            "path": self.workspace.display(path),
            "content": data[:limit].decode(args.encoding, errors="replace"),
            "truncated": len(data) > limit,
            "size": path.stat().st_size,
        }

    async def stat(self, args: PathArgs) -> dict[str, Any]:
        path = self.workspace.resolve(args.path)
        if not path.exists():
            raise ToolError(f"{args.path!r} does not exist")
        info = path.stat()
        return {**_entry(self.workspace, path), "modified": info.st_mtime, "mode": oct(info.st_mode & 0o777)}

    def _walk(self, start: Path, *, recursive: bool, include_hidden: bool) -> list[Path]:
        found: list[Path] = []
        if not recursive:
            return sorted(start.iterdir())
        for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = sorted(d for d in dirnames if include_hidden or not d.startswith("."))
            for name in [*dirnames, *sorted(filenames)]:
                found.append(current / name)
        return found

    async def list_dir(self, args: ListArgs) -> dict[str, Any]:
        start = self.workspace.resolve(args.path)
        if not start.is_dir():
            raise ToolError(f"{args.path!r} is not a directory")
        entries: list[dict[str, Any]] = []
        truncated = False
        for path in await asyncio.to_thread(
            self._walk, start, recursive=args.recursive, include_hidden=args.include_hidden
        ):
            if not args.include_hidden and path.name.startswith("."):
                continue
            if not fnmatch.fnmatch(path.name, args.pattern):
                continue
            if len(entries) >= args.max_entries:
                truncated = True
                break
            entries.append(_entry(self.workspace, path))
        return {"path": self.workspace.display(start), "entries": entries, "truncated": truncated}

    async def search(self, args: SearchArgs) -> dict[str, Any]:
        start = self.workspace.resolve(args.path)
        if not start.is_dir():
            raise ToolError(f"{args.path!r} is not a directory")

        def _search() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            for path in self._walk(start, recursive=True, include_hidden=False):
                if not path.is_file() or path.is_symlink():
                    continue
                relative = self.workspace.display(path)
                if not fnmatch.fnmatch(relative, args.glob) and not fnmatch.fnmatch(path.name, args.glob):
                    continue
                match: dict[str, Any] = {"path": relative}
                if args.contains is not None:
                    if path.stat().st_size > self.workspace.max_read_bytes:
                        continue
                    text = path.read_text("utf-8", errors="replace")
                    if args.contains not in text:
                        continue
                    line_no = text[: text.index(args.contains)].count("\n") + 1
                    match["line"] = line_no
                    match["snippet"] = text.splitlines()[line_no - 1][:200]
                results.append(match)
                if len(results) >= args.max_results:
                    break
            return results

        matches = await asyncio.to_thread(_search)
        return {"matches": matches, "count": len(matches)}

    def _check_size(self, content: str) -> bytes:
        data = content.encode("utf-8")
        if len(data) > self.workspace.max_write_bytes:
            raise ToolError(f"content is {len(data)} bytes; limit is {self.workspace.max_write_bytes}")
        return data

    async def write(self, args: WriteArgs) -> dict[str, Any]:
        path = self.workspace.resolve(args.path)
        data = self._check_size(args.content)
        if path.is_dir():
            raise ToolError(f"{args.path!r} is a directory")
        if path.exists() and not args.overwrite:
            raise ToolError(f"{args.path!r} exists; pass overwrite=true to replace it")
        if args.create_dirs:
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.parent.is_dir():
            raise ToolError(f"parent directory of {args.path!r} does not exist")
        await asyncio.to_thread(_atomic_write, path, data)
        return {"path": self.workspace.display(path), "bytes": len(data)}

    async def append(self, args: AppendArgs) -> dict[str, Any]:
        path = self.workspace.resolve(args.path)
        data = self._check_size(args.content)
        if path.exists() and path.stat().st_size + len(data) > self.workspace.max_write_bytes:
            raise ToolError("append would exceed the maximum file size")
        path.parent.mkdir(parents=True, exist_ok=True)

        def _append() -> None:
            with path.open("ab") as handle:
                handle.write(data)

        await asyncio.to_thread(_append)
        return {"path": self.workspace.display(path), "appended_bytes": len(data)}

    async def mkdir(self, args: PathArgs) -> dict[str, Any]:
        path = self.workspace.resolve(args.path)
        path.mkdir(parents=True, exist_ok=True)
        return {"path": self.workspace.display(path)}

    def _transfer_paths(self, args: TransferArgs) -> tuple[Path, Path]:
        source = self.workspace.resolve(args.source)
        destination = self.workspace.resolve(args.destination)
        if not source.exists():
            raise ToolError(f"{args.source!r} does not exist")
        if source == self.workspace.root:
            raise SandboxViolationError("cannot move or copy the workspace root")
        if destination.exists() and not args.overwrite:
            raise ToolError(f"{args.destination!r} exists; pass overwrite=true to replace it")
        destination.parent.mkdir(parents=True, exist_ok=True)
        return source, destination

    async def move(self, args: TransferArgs) -> dict[str, Any]:
        source, destination = self._transfer_paths(args)
        await asyncio.to_thread(shutil.move, str(source), str(destination))
        return {"source": args.source, "destination": self.workspace.display(destination)}

    async def copy(self, args: TransferArgs) -> dict[str, Any]:
        source, destination = self._transfer_paths(args)
        if source.is_dir():
            await asyncio.to_thread(shutil.copytree, source, destination, symlinks=True, dirs_exist_ok=args.overwrite)
        else:
            await asyncio.to_thread(shutil.copy2, source, destination, follow_symlinks=False)
        return {"source": args.source, "destination": self.workspace.display(destination)}

    async def delete(self, args: DeleteArgs) -> dict[str, Any]:
        path = self.workspace.resolve(args.path)
        if path == self.workspace.root or path == self.workspace.trash:
            raise SandboxViolationError("refusing to delete the workspace root or its trash")
        if not path.exists() and not path.is_symlink():
            raise ToolError(f"{args.path!r} does not exist")
        if path.is_dir() and not path.is_symlink() and any(path.iterdir()) and not args.recursive:
            raise ToolError(f"{args.path!r} is a non-empty directory; pass recursive=true")
        self.workspace.trash.mkdir(exist_ok=True)
        target = self.workspace.trash / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.monotonic_ns()}-{path.name}"
        await asyncio.to_thread(shutil.move, str(path), str(target))
        return {"path": args.path, "trashed_to": self.workspace.display(target)}

    def register(self, registry: ToolRegistry) -> None:
        r, w = ActionLevel.READ_ONLY, ActionLevel.LOCAL_WRITE
        tools: list[ToolDefinition[Any]] = [
            model_tool(
                "fs_read",
                "Read a text file from the workspace.",
                ReadArgs,
                self.read,
                level=r,
                summarize=lambda a: f"read {a.path}",
            ),
            model_tool(
                "fs_stat",
                "Show metadata for a workspace path.",
                PathArgs,
                self.stat,
                level=r,
                summarize=lambda a: f"stat {a.path}",
            ),
            model_tool(
                "fs_list",
                "List a workspace directory.",
                ListArgs,
                self.list_dir,
                level=r,
                summarize=lambda a: f"list {a.path} ({a.pattern})",
            ),
            model_tool(
                "fs_search",
                "Find workspace files by glob and optional text.",
                SearchArgs,
                self.search,
                level=r,
                summarize=lambda a: f"search {a.glob} for {a.contains!r}",
            ),
            model_tool(
                "fs_write",
                "Create or overwrite a text file (atomic).",
                WriteArgs,
                self.write,
                level=w,
                summarize=lambda a: f"write {len(a.content)} chars to {a.path}",
            ),
            model_tool(
                "fs_append",
                "Append text to a file.",
                AppendArgs,
                self.append,
                level=w,
                summarize=lambda a: f"append {len(a.content)} chars to {a.path}",
            ),
            model_tool(
                "fs_mkdir",
                "Create a directory (and parents).",
                PathArgs,
                self.mkdir,
                level=w,
                summarize=lambda a: f"mkdir {a.path}",
            ),
            model_tool(
                "fs_move",
                "Move or rename a file or directory.",
                TransferArgs,
                self.move,
                level=w,
                summarize=lambda a: f"move {a.source} -> {a.destination}",
            ),
            model_tool(
                "fs_copy",
                "Copy a file or directory.",
                TransferArgs,
                self.copy,
                level=w,
                summarize=lambda a: f"copy {a.source} -> {a.destination}",
            ),
            model_tool(
                "fs_delete",
                "Delete by moving into the workspace trash (recoverable).",
                DeleteArgs,
                self.delete,
                level=w,
                summarize=lambda a: f"trash {a.path}",
            ),
        ]
        for tool in tools:
            registry.register(tool)
