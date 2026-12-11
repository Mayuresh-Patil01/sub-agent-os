from __future__ import annotations

import pytest

from sub_agent_os.core.config import load_settings
from sub_agent_os.core.models import (
    Capability,
    ChatRequest,
    DocumentPart,
    ImagePart,
    Message,
    ResponseFormat,
    Role,
    TaskKind,
    TextPart,
    ToolSpec,
)
from sub_agent_os.gateway.classifier import TaskClassifier

CLASSIFIER = TaskClassifier(load_settings(environ={}).routing)


def classify(text: str, **kwargs: object) -> TaskKind:
    request = ChatRequest.model_validate({"messages": [Message.user(text)], **kwargs})
    return CLASSIFIER.classify(request).task


@pytest.mark.parametrize(
    ("prompt", "task"),
    [
        ("Refactor this Python module and add pytest unit tests", TaskKind.CODING),
        ("```js\nconst x = 1\n```\nwhy does this throw?", TaskKind.CODING),
        ("Traceback (most recent call last):\n  File 'app.py', line 3", TaskKind.CODING),
        ("Research recent studies on sleep and memory, cite sources", TaskKind.RESEARCH),
        ("Compare the market trends for EVs in 2025 and 2026", TaskKind.RESEARCH),
        ("Brainstorm ten names for a bakery", TaskKind.BRAINSTORM),
        ("Can you double-check this answer for me?", TaskKind.CROSS_CHECK),
        ("Plan the steps to fill out the form in the browser", TaskKind.ACTION_PLANNING),
        ("Translate 'good morning' to French", TaskKind.SHORT_UTILITY),
        ("hi", TaskKind.SHORT_UTILITY),
        ("Tell me a long story about a lighthouse keeper " * 20, TaskKind.GENERAL),
    ],
)
def test_keyword_classification(prompt: str, task: TaskKind) -> None:
    assert classify(prompt) is task


def test_hard_signals_win_over_keywords() -> None:
    image = Message(role=Role.USER, content=[TextPart(text="refactor this code"), ImagePart(url="https://x/y.png")])
    result = CLASSIFIER.classify(ChatRequest(messages=[image]))
    assert result.task is TaskKind.MULTIMODAL
    assert Capability.VISION in result.requires

    video = Message(role=Role.USER, content=[DocumentPart(media_type="video/mp4", data="AAAA" * 10)])
    assert Capability.VIDEO in CLASSIFIER.classify(ChatRequest(messages=[video])).requires

    tools = classify("what's the weather", tools=[ToolSpec(name="get_weather")])
    assert tools is TaskKind.TOOL_CALLING

    schema = classify("list three colours", response_format=ResponseFormat(type="json_schema", json_schema={}))
    assert schema is TaskKind.STRUCTURED_OUTPUT


def test_long_context_threshold() -> None:
    result = CLASSIFIER.classify(ChatRequest(messages=[Message.user("summarise " + "word " * 120_000)]))
    assert result.task is TaskKind.LONG_CONTEXT
    assert result.est_tokens >= 100_000


def test_explicit_hints_override_everything() -> None:
    request = ChatRequest(messages=[Message.user("brainstorm names")], task_hint=TaskKind.CODING)
    result = CLASSIFIER.classify(request)
    assert result.task is TaskKind.CODING
    assert result.confidence == 1.0
    assert (
        CLASSIFIER.classify(ChatRequest(messages=[Message.user("x")]), hint=TaskKind.RESEARCH).task is TaskKind.RESEARCH
    )


def test_tool_choice_none_does_not_require_tools() -> None:
    request = ChatRequest.model_validate(
        {"messages": [Message.user("hello")], "tools": [ToolSpec(name="t")], "tool_choice": {"mode": "none"}}
    )
    assert Capability.TOOLS not in CLASSIFIER.requirements(request)
