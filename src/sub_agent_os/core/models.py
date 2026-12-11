"""Canonical, provider-neutral data models shared by every subsystem.

Every adapter translates *to* and *from* these models, so routing, quota
accounting, recording and the dashboard never need to know which wire format
(OpenAI, Anthropic, CLI transcript, web UI) a request arrived in.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from enum import IntEnum, StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)


def new_id(prefix: str) -> str:
    """Return a short, collision-resistant identifier such as ``msg_3f2a...``."""
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class TaskKind(StrEnum):
    """What a (sub)task needs. This is the primary routing signal."""

    CODING = "coding"
    STRUCTURED_OUTPUT = "structured_output"
    TOOL_CALLING = "tool_calling"
    ACTION_PLANNING = "action_planning"
    LONG_CONTEXT = "long_context"
    MULTIMODAL = "multimodal"
    RESEARCH = "research"
    BRAINSTORM = "brainstorm"
    SHORT_UTILITY = "short_utility"
    CROSS_CHECK = "cross_check"
    GENERAL = "general"


class Capability(StrEnum):
    TEXT = "text"
    VISION = "vision"
    DOCUMENTS = "documents"
    VIDEO = "video"
    AUDIO = "audio"
    TOOLS = "tools"
    STRUCTURED_OUTPUT = "structured_output"


class ActionLevel(IntEnum):
    """Three-tier guardrail classification of an action's side effects.

    ``READ_ONLY``        observes state only (read a file, take a snapshot).
    ``LOCAL_WRITE``      mutates state confined to this machine / sandbox.
    ``EXTERNAL_ACTION``  has effects outside the machine (network sends,
                         purchases, uploads, messages) and needs explicit
                         confirmation unless the policy says otherwise.
    """

    READ_ONLY = 0
    LOCAL_WRITE = 1
    EXTERNAL_ACTION = 2


def parse_action_level(value: object) -> object:
    """Accept ``ActionLevel`` names (case-insensitive) as well as integers."""
    if isinstance(value, str) and not value.isdigit():
        try:
            return ActionLevel[value.strip().upper()]
        except KeyError as exc:
            names = ", ".join(level.name for level in ActionLevel)
            raise ValueError(f"unknown action level {value!r}; expected one of {names}") from exc
    return value


ActionLevelField = Annotated[
    ActionLevel,
    BeforeValidator(parse_action_level),
    PlainSerializer(lambda level: level.name, return_type=str),
]


# --------------------------------------------------------------------------- content


class TextPart(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["image"] = "image"
    media_type: str = "image/png"
    data: str | None = None
    url: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ImagePart:
        if (self.data is None) == (self.url is None):
            raise ValueError("an image needs exactly one of 'data' (base64) or 'url'")
        return self


class DocumentPart(BaseModel):
    """PDFs, videos, audio and other large binary or text attachments."""

    model_config = ConfigDict(frozen=True)

    type: Literal["document"] = "document"
    media_type: str = "application/pdf"
    data: str | None = None
    url: str | None = None
    text: str | None = None
    name: str | None = None

    @model_validator(mode="after")
    def _has_source(self) -> DocumentPart:
        if self.data is None and self.url is None and self.text is None:
            raise ValueError("a document needs 'data', 'url' or 'text'")
        return self

    @property
    def is_video(self) -> bool:
        return self.media_type.startswith("video/")

    @property
    def is_audio(self) -> bool:
        return self.media_type.startswith("audio/")


class ToolCallPart(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResultPart(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    content: str
    is_error: bool = False


ContentPart = Annotated[
    TextPart | ImagePart | DocumentPart | ToolCallPart | ToolResultPart,
    Field(discriminator="type"),
]
OutputPart = Annotated[TextPart | ToolCallPart, Field(discriminator="type")]


class Message(BaseModel):
    role: Role
    content: list[ContentPart] = Field(default_factory=list)

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role=Role.USER, content=[TextPart(text=text)])

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role=Role.ASSISTANT, content=[TextPart(text=text)])

    def text(self) -> str:
        return "\n".join(part.text for part in self.content if isinstance(part, TextPart))


# --------------------------------------------------------------------------- requests


class ToolSpec(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ToolChoice(BaseModel):
    mode: Literal["auto", "none", "required", "tool"] = "auto"
    name: str | None = None

    @model_validator(mode="after")
    def _name_for_tool_mode(self) -> ToolChoice:
        if self.mode == "tool" and not self.name:
            raise ValueError("tool_choice mode 'tool' requires a tool name")
        return self


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"] = "text"
    name: str | None = None
    json_schema: dict[str, Any] | None = None
    strict: bool = False

    @property
    def wants_json(self) -> bool:
        return self.type != "text"


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    system: str | None = None
    tools: list[ToolSpec] = Field(default_factory=list)
    tool_choice: ToolChoice | None = None
    response_format: ResponseFormat | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    stop: list[str] = Field(default_factory=list)
    model: str = "auto"
    task_hint: TaskKind | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def iter_parts(self) -> Iterator[ContentPart]:
        for message in self.messages:
            yield from message.content

    def text_corpus(self) -> str:
        """All human-readable text in the request (system prompt included)."""
        chunks: list[str] = [self.system] if self.system else []
        for part in self.iter_parts():
            if isinstance(part, TextPart):
                chunks.append(part.text)
            elif isinstance(part, ToolResultPart):
                chunks.append(part.content)
            elif isinstance(part, DocumentPart) and part.text:
                chunks.append(part.text)
        return "\n".join(chunks)

    def last_user_text(self) -> str:
        for message in reversed(self.messages):
            if message.role is Role.USER:
                text = message.text()
                if text:
                    return text
        return ""


# --------------------------------------------------------------------------- responses


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"


class Usage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class RouteInfo(BaseModel):
    """How the router reached the provider that produced a response."""

    task: TaskKind
    provider: str
    reason: str
    primary: str | None = None
    spillover: bool = False
    attempts: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    id: str = Field(default_factory=lambda: new_id("resp"))
    provider: str
    model: str
    content: list[OutputPart] = Field(default_factory=list)
    finish_reason: FinishReason = FinishReason.STOP
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    route: RouteInfo | None = None
    created: float = Field(default_factory=time.time)

    def text(self) -> str:
        return "".join(part.text for part in self.content if isinstance(part, TextPart))

    def tool_calls(self) -> list[ToolCallPart]:
        return [part for part in self.content if isinstance(part, ToolCallPart)]
