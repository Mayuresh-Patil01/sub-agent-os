"""Browser actions, their results, and their guardrail classification."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_serializer

from sub_agent_os.browser_agent.snapshot import ElementDescriptor
from sub_agent_os.core.models import ActionLevel, ActionLevelField


class _Action(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NavigateAction(_Action):
    type: Literal["navigate"] = "navigate"
    url: str = Field(min_length=1, max_length=4000)


class ClickAction(_Action):
    type: Literal["click"] = "click"
    ref: str
    button: Literal["left", "right", "middle"] = "left"
    double: bool = False


class TypeAction(_Action):
    type: Literal["type"] = "type"
    ref: str
    text: str
    clear: bool = True
    submit: bool = False
    sensitive: bool = False

    @field_serializer("text")
    def _mask_sensitive(self, text: str) -> str:
        # Secrets never leave the process through logs, events, audit entries or APIs.
        return "********" if self.sensitive else text


class PressAction(_Action):
    type: Literal["press"] = "press"
    key: str = Field(min_length=1, max_length=40)
    ref: str | None = None


class SelectAction(_Action):
    type: Literal["select"] = "select"
    ref: str
    values: list[str] = Field(min_length=1)


class ScrollAction(_Action):
    type: Literal["scroll"] = "scroll"
    direction: Literal["up", "down", "left", "right"] = "down"
    amount: int = Field(default=600, gt=0, le=20_000)
    ref: str | None = None


class ExtractAction(_Action):
    type: Literal["extract"] = "extract"
    ref: str | None = None
    attribute: str | None = None
    name: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class UploadAction(_Action):
    type: Literal["upload"] = "upload"
    ref: str
    files: list[str] = Field(min_length=1)


class WaitAction(_Action):
    type: Literal["wait"] = "wait"
    seconds: float | None = Field(default=None, gt=0, le=30)
    text: str | None = None


class DoneAction(_Action):
    type: Literal["done"] = "done"
    result: str | None = None
    success: bool = True


BrowserAction = Annotated[
    NavigateAction
    | ClickAction
    | TypeAction
    | PressAction
    | SelectAction
    | ScrollAction
    | ExtractAction
    | UploadAction
    | WaitAction
    | DoneAction,
    Field(discriminator="type"),
]
ACTION_ADAPTER: TypeAdapter[BrowserAction] = TypeAdapter(BrowserAction)
ACTION_TYPES = ("navigate", "click", "type", "press", "select", "scroll", "extract", "upload", "wait", "done")


def parse_action(data: Any) -> BrowserAction:
    return ACTION_ADAPTER.validate_python(data)


def action_ref(action: BrowserAction) -> str | None:
    return getattr(action, "ref", None)


class ActionResult(BaseModel):
    action: BrowserAction
    ok: bool
    output: str | None = None
    error: str | None = None
    attempts: int = 1
    healed: bool = False
    healed_from: str | None = None
    reconnected: bool = False
    denied: bool = False
    url_before: str = ""
    url_after: str = ""
    element: ElementDescriptor | None = None
    level: ActionLevelField = ActionLevel.READ_ONLY
    duration_ms: float = 0.0

    def summary(self) -> str:
        target = f" {self.element.role} {self.element.name!r}" if self.element else ""
        status = "ok" if self.ok else f"failed: {self.error}"
        healed = f" (healed {self.healed_from}->{action_ref(self.action)})" if self.healed else ""
        return f"{self.action.type}{target}{healed} -> {status}"


class ActionRecorder(Protocol):
    """Anything that wants successful actions (the workflow compiler's recorder)."""

    @property
    def active(self) -> bool: ...

    def record_action(self, result: ActionResult) -> None: ...


_SENSITIVE_CONTROL = re.compile(
    r"\b(?:buy|purchase|pay|checkout|place (?:the )?order|order now|subscribe|donate|transfer|wire"
    r"|send(?: money| message| email| invite)?|submit (?:payment|order|application)|confirm (?:payment|purchase|order)"
    r"|delete|remove account|close account|deactivate|unsubscribe|publish|post|tweet|share|reply|book(?: now)?"
    r"|sign (?:the )?contract|accept (?:the )?(?:offer|terms))\b",
    re.IGNORECASE,
)


def classify_action(action: BrowserAction, element: ElementDescriptor | None) -> ActionLevel:
    """Guardrail level of a browser action.

    Observation is READ_ONLY; ordinary interaction is LOCAL_WRITE (it changes page
    state); uploads and activating controls whose label implies an irreversible or
    outward-facing effect (pay, send, delete, publish...) are EXTERNAL_ACTION.
    """
    if isinstance(action, (ScrollAction, ExtractAction, WaitAction, DoneAction, NavigateAction)):
        return ActionLevel.READ_ONLY
    if isinstance(action, UploadAction):
        return ActionLevel.EXTERNAL_ACTION
    label = " ".join(filter(None, [element.name, element.text] if element else []))
    activates = isinstance(action, (ClickAction, PressAction, SelectAction)) or (
        isinstance(action, TypeAction) and action.submit
    )
    if activates and label and _SENSITIVE_CONTROL.search(label):
        return ActionLevel.EXTERNAL_ACTION
    return ActionLevel.LOCAL_WRITE


def describe_action(action: BrowserAction, element: ElementDescriptor | None) -> str:
    target = f"{element.role} {element.name!r}" if element else ""
    if isinstance(action, NavigateAction):
        return f"navigate to {action.url}"
    if isinstance(action, TypeAction):
        shown = "********" if action.sensitive else repr(action.text[:60])
        return f"type {shown} into {target}" + (" and submit" if action.submit else "")
    if isinstance(action, UploadAction):
        return f"upload {', '.join(action.files)} via {target}"
    if isinstance(action, SelectAction):
        return f"select {action.values} in {target}"
    if isinstance(action, PressAction):
        return f"press {action.key}" + (f" in {target}" if target else "")
    if isinstance(action, ScrollAction):
        return f"scroll {target or action.direction}"
    if isinstance(action, ExtractAction):
        return f"extract {target or 'page text'}"
    if isinstance(action, WaitAction):
        return f"wait for {action.text!r}" if action.text else f"wait {action.seconds}s"
    if isinstance(action, DoneAction):
        return "finish"
    return f"click {target}"
