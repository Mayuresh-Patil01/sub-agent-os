"""Record successful browser/tool steps of an agent run as a :class:`WorkflowTrace`.

Only actions that *succeeded* are kept: failed attempts, retries and healing
detours disappear, and a healed step records the element it finally acted on.
Typed values that equal a run parameter are replaced by ``{{name}}``
placeholders; secrets are only ever recorded as placeholders.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from sub_agent_os.browser_agent.actions import (
    ActionResult,
    ClickAction,
    DoneAction,
    ExtractAction,
    NavigateAction,
    PressAction,
    ScrollAction,
    SelectAction,
    TypeAction,
    UploadAction,
    WaitAction,
    describe_action,
)
from sub_agent_os.browser_agent.sanitize import REDACTION_MARKER
from sub_agent_os.browser_agent.snapshot import ElementDescriptor
from sub_agent_os.compiler.trace import (
    LocatorCandidate,
    StepKind,
    WorkflowParam,
    WorkflowStep,
    WorkflowTrace,
    path_url,
    placeholders,
    task_signature,
)
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp.registry import ToolResult

PLAYWRIGHT_ROLES = frozenset(
    {
        "alert",
        "alertdialog",
        "article",
        "banner",
        "button",
        "cell",
        "checkbox",
        "columnheader",
        "combobox",
        "complementary",
        "contentinfo",
        "dialog",
        "form",
        "grid",
        "gridcell",
        "heading",
        "img",
        "link",
        "list",
        "listbox",
        "listitem",
        "main",
        "menu",
        "menubar",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "navigation",
        "option",
        "paragraph",
        "radio",
        "radiogroup",
        "region",
        "row",
        "rowheader",
        "search",
        "searchbox",
        "slider",
        "spinbutton",
        "status",
        "switch",
        "tab",
        "table",
        "tablist",
        "tabpanel",
        "textbox",
        "toolbar",
        "tree",
        "treeitem",
    }
)
_SIMPLE_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


def locator_candidates(element: ElementDescriptor, *, prefer_css: bool = False) -> list[LocatorCandidate]:
    """Ordered fallback chain of Playwright locators for a recorded element."""
    attrs = element.attributes
    name = element.raw_name or element.name
    semantic: list[LocatorCandidate] = []
    structural: list[LocatorCandidate] = []
    if attrs.get("data-testid"):
        semantic.append(LocatorCandidate(by="test_id", value=attrs["data-testid"]))
    if element.role in PLAYWRIGHT_ROLES and name and REDACTION_MARKER not in name:
        semantic.append(LocatorCandidate(by="role", role=element.role, value=name, nth=element.nth))
    if attrs.get("id"):
        identifier = attrs["id"]
        css = (
            f"#{identifier}"
            if _SIMPLE_ID.match(identifier)
            else f'[id="{identifier.replace(chr(34), chr(92) + chr(34))}"]'
        )
        structural.append(LocatorCandidate(by="css", value=css))
    if attrs.get("placeholder"):
        semantic.append(LocatorCandidate(by="placeholder", value=attrs["placeholder"]))
    if element.css:
        structural.append(LocatorCandidate(by="css", value=element.css))
    if element.role in ("button", "link") and element.text:
        semantic.append(LocatorCandidate(by="text", value=element.text))
    ordered = [*structural, *semantic] if prefer_css else [*semantic[:2], *structural, *semantic[2:]]
    unique: list[LocatorCandidate] = []
    for candidate in ordered:
        if all((c.by, c.value, c.role) != (candidate.by, candidate.value, candidate.role) for c in unique):
            unique.append(candidate)
    return unique


class WorkflowRecorder:
    def __init__(self) -> None:
        self._active = False
        self._name = ""
        self._goal = ""
        self._start_url: str | None = None
        self._params: dict[str, str] = {}
        self._secret_names: set[str] = set()
        self._steps: list[WorkflowStep] = []
        self._outputs: list[str] = []
        self._extra_params: list[WorkflowParam] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def steps(self) -> list[WorkflowStep]:
        return list(self._steps)

    def start(
        self,
        *,
        name: str,
        goal: str,
        start_url: str | None = None,
        params: Mapping[str, str] | None = None,
        secret_names: Iterable[str] = (),
    ) -> None:
        self._active = True
        self._name, self._goal, self._start_url = name, goal, start_url
        self._params = {k: v for k, v in (params or {}).items() if v}
        if start_url:
            # replays start wherever they are asked to (a moved page must fail loudly, not
            # silently replay the old one)
            self._params.setdefault("start_url", start_url)
        self._secret_names = set(secret_names)
        self._steps, self._outputs, self._extra_params = [], [], []

    def discard(self) -> None:
        self._active = False
        self._steps.clear()

    def _parameterize(self, text: str) -> str:
        for name, value in sorted(self._params.items(), key=lambda item: -len(item[1])):
            if text == value:
                return "{{" + name + "}}"
            if len(value) >= 4:  # short values only match exactly (avoid replacing every "a")
                text = text.replace(value, "{{" + name + "}}")
        return text

    def _secret_placeholder(self) -> str:
        name = f"secret_{len(self._extra_params) + 1}"
        self._extra_params.append(WorkflowParam(name=name, secret=True, description="secret typed during recording"))
        return "{{" + name + "}}"

    def record_action(self, result: ActionResult) -> None:
        if not self._active or not result.ok:
            return
        action = result.action
        element = result.element
        index = len(self._steps) + 1
        locators = locator_candidates(element, prefer_css=isinstance(action, UploadAction)) if element else []
        # labels that embed a run parameter ("Welcome, alice@...") must match other values on replay
        locators = [c.model_copy(update={"value": self._parameterize(c.value)}) for c in locators]
        moved = bool(result.url_after) and path_url(result.url_after) != path_url(result.url_before or result.url_after)
        expect = path_url(result.url_after) if moved and not isinstance(action, NavigateAction) else None
        base: dict[str, Any] = {
            "index": index,
            "description": describe_action(action, element),
            "locators": locators,
            "expect_url": expect,
        }
        step: WorkflowStep | None
        if isinstance(action, NavigateAction):
            step = WorkflowStep(**base, kind=StepKind.NAVIGATE, value=self._parameterize(action.url))
        elif isinstance(action, ClickAction):
            step = WorkflowStep(**base, kind=StepKind.CLICK, button=action.button, double=action.double)
        elif isinstance(action, TypeAction):
            if action.sensitive and not placeholders(action.text):
                value = self._secret_placeholder()  # never store a literal secret
            else:
                value = self._parameterize(action.text)
            step = WorkflowStep(**base, kind=StepKind.TYPE, value=value, submit=action.submit, clear=action.clear)
        elif isinstance(action, PressAction):
            step = WorkflowStep(**base, kind=StepKind.PRESS, value=action.key)
        elif isinstance(action, SelectAction):
            step = WorkflowStep(**base, kind=StepKind.SELECT, values=[self._parameterize(v) for v in action.values])
        elif isinstance(action, ScrollAction):
            step = WorkflowStep(**base, kind=StepKind.SCROLL, direction=action.direction, amount=action.amount)
        elif isinstance(action, UploadAction):
            step = WorkflowStep(**base, kind=StepKind.UPLOAD, values=[self._parameterize(f) for f in action.files])
        elif isinstance(action, ExtractAction):
            output = action.name or f"extract_{len(self._outputs) + 1}"
            self._outputs.append(output)
            step = WorkflowStep(**base, kind=StepKind.EXTRACT, attribute=action.attribute, output=output)
        elif isinstance(action, WaitAction):
            step = WorkflowStep(**base, kind=StepKind.WAIT, value=action.text, seconds=action.seconds)
        else:
            assert isinstance(action, DoneAction)
            step = None
        if step is not None:
            self._steps.append(step)

    def record_tool(self, name: str, arguments: dict[str, Any], result: ToolResult, level: ActionLevel) -> None:
        """Registry listener: capture successful tool calls made during the run."""
        if not self._active or result.is_error:
            return
        args = {k: self._parameterize(v) if isinstance(v, str) else v for k, v in arguments.items()}
        self._steps.append(
            WorkflowStep(
                index=len(self._steps) + 1,
                kind=StepKind.TOOL,
                description=f"tool {name} ({level.name})",
                tool=name,
                tool_args=args,
            )
        )

    def finish(self, *, success: bool, llm_calls: int = 0) -> WorkflowTrace | None:
        """Return the trace of a successful run (``None`` for failed runs)."""
        self._active = False
        if not success or not self._steps:
            return None
        params = [
            WorkflowParam(
                name=name, default=None if name in self._secret_names else value, secret=name in self._secret_names
            )
            for name, value in self._params.items()
        ]
        known = {p.name for p in params}
        for secret in sorted(self._secret_names - known):
            params.append(WorkflowParam(name=secret, secret=True))
        params.extend(self._extra_params)
        return WorkflowTrace(
            name=self._name,
            goal=self._goal,
            start_url=self._start_url,
            steps=list(self._steps),
            params=params,
            outputs=list(self._outputs),
            llm_calls=llm_calls,
            signature=task_signature(self._goal, self._start_url),
        )
