"""Recorded workflow traces: the compiler's input."""

from __future__ import annotations

import hashlib
import re
import time
from enum import StrEnum
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from sub_agent_os.core.placeholders import fill_placeholders as fill_placeholders
from sub_agent_os.core.placeholders import placeholders as placeholders

PARAM_NAME = r"^[A-Za-z_][A-Za-z0-9_]*$"


class LocatorCandidate(BaseModel):
    by: Literal["test_id", "role", "css", "label", "placeholder", "text"]
    value: str
    role: str | None = None
    exact: bool = True
    nth: int = 0


class StepKind(StrEnum):
    NAVIGATE = "navigate"
    CLICK = "click"
    TYPE = "type"
    PRESS = "press"
    SELECT = "select"
    SCROLL = "scroll"
    UPLOAD = "upload"
    EXTRACT = "extract"
    WAIT = "wait"
    TOOL = "tool"


class WorkflowStep(BaseModel):
    index: int
    kind: StepKind
    description: str = ""
    locators: list[LocatorCandidate] = Field(default_factory=list)
    value: str | None = None
    values: list[str] = Field(default_factory=list)
    submit: bool = False
    clear: bool = True
    button: Literal["left", "right", "middle"] = "left"
    double: bool = False
    direction: Literal["up", "down", "left", "right"] | None = None
    amount: int | None = None
    attribute: str | None = None
    output: str | None = None
    seconds: float | None = None
    tool: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    expect_url: str | None = None


class WorkflowParam(BaseModel):
    name: str = Field(pattern=PARAM_NAME)
    default: str | None = None
    secret: bool = False
    description: str = ""


class WorkflowTrace(BaseModel):
    version: Literal[1] = 1
    name: str
    goal: str
    start_url: str | None = None
    created_at: float = Field(default_factory=time.time)
    steps: list[WorkflowStep] = Field(default_factory=list)
    params: list[WorkflowParam] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    signature: str = ""


def path_url(url: str) -> str:
    """``scheme://host/path`` - the part of a URL a replay must reproduce exactly."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path or '/'}"


def task_signature(goal: str, start_url: str | None) -> str:
    """Cache key for "the same task": normalised goal template + start host.

    Keep variable data in ``params`` (not in the goal text) so different values
    still hit the same compiled workflow.
    """
    normalised = re.sub(r"\s+", " ", goal.strip().lower())
    host = urlsplit(start_url).netloc.lower() if start_url else ""
    return hashlib.sha256(f"{normalised}|{host}".encode()).hexdigest()[:16]


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:60] or "workflow"
