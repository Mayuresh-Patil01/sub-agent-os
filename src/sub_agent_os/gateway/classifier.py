"""Heuristic task classification.

Routing needs a fast, deterministic answer to "what kind of work is this?".
Hard signals (attachments, tools, JSON schemas, context size) win over keyword
scoring; an explicit hint (``task_hint`` or a ``auto:<task>`` model alias)
wins over everything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sub_agent_os.core.config import RoutingConfig
from sub_agent_os.core.models import (
    Capability,
    ChatRequest,
    DocumentPart,
    ImagePart,
    TaskKind,
)
from sub_agent_os.core.tokens import estimate_request_tokens


@dataclass(frozen=True, slots=True)
class Classification:
    task: TaskKind
    confidence: float
    signals: tuple[str, ...]
    est_tokens: int
    requires: frozenset[Capability]


def _rx(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE | re.MULTILINE) for p in patterns)


# Strong signals score 3, keyword signals score 1.
_STRONG: dict[TaskKind, tuple[re.Pattern[str], ...]] = {
    TaskKind.CODING: _rx(
        r"```",
        r"Traceback \(most recent call last\)",
        r"^\s*(?:async\s+def|def|class|import|from\s+\S+\s+import|function|const|let|var|fn|func|package)\s+\w+",
        r"\b\w+\.(?:py|ts|tsx|js|jsx|go|rs|java|kt|cpp|cc|h|hpp|cs|rb|php|swift|sql)\b",
    ),
}

_KEYWORDS: dict[TaskKind, tuple[re.Pattern[str], ...]] = {
    TaskKind.CODING: _rx(
        r"\b(?:refactor\w*|debug\w*|bugs?|stack ?traces?|exceptions?|compil\w+|unit tests?|pytest"
        r"|type ?errors?|segfault|null pointer|regex|sql|api endpoints?|codebase|source code"
        r"|pull request|merge conflict|linter|mypy|typescript|python|javascript|rust|golang"
        r"|java|kotlin|c\+\+|implement\w*|functions? (?:that|to|which)|code)\b",
    ),
    TaskKind.ACTION_PLANNING: _rx(
        r"\b(?:plan (?:the )?steps|step[- ]by[- ]step plan|next action|action plan|browser|click"
        r"|navigate|fill (?:in|out) the form|automate|workflow|agent|task breakdown|decompose)\b",
    ),
    TaskKind.RESEARCH: _rx(
        r"\b(?:research|investigate|literature|sources?|citations?|cite|references|survey"
        r"|state of the art|compar(?:e|ison)|market|trends?|analy[sz]e|analysis|deep dive"
        r"|white ?paper|papers?|stud(?:y|ies)|evidence|web search|latest news|synthesi[sz]e"
        r"|summari[sz]e (?:this|the) (?:paper|report|document|pdf|video|transcript))\b",
    ),
    TaskKind.CROSS_CHECK: _rx(
        r"\b(?:double[- ]check|second opinion|sanity[- ]check|fact[- ]check|cross[- ]check"
        r"|verify (?:this|that|the|my)|critique|is (?:this|that) (?:correct|right|accurate)"
        r"|review (?:this|my|the) (?:answer|response|solution|reasoning|claim))\b",
    ),
    TaskKind.BRAINSTORM: _rx(
        r"\b(?:brainstorm\w*|ideas?|come up with|names? for|slogans?|taglines?|creative"
        r"|alternatives|what are some|suggestions?|inspiration)\b",
    ),
    TaskKind.SHORT_UTILITY: _rx(
        r"\b(?:translate|convert|reformat|rephrase|reword|fix (?:the )?(?:grammar|typos?)|spell"
        r"|define|definition of|what is|what's|how many|calculate|tl;?dr|one[- ]liner|unit conversion)\b",
    ),
}

# Tie-break order when keyword scores are equal.
_PRIORITY: tuple[TaskKind, ...] = (
    TaskKind.CODING,
    TaskKind.ACTION_PLANNING,
    TaskKind.RESEARCH,
    TaskKind.CROSS_CHECK,
    TaskKind.BRAINSTORM,
    TaskKind.SHORT_UTILITY,
)


class TaskClassifier:
    def __init__(self, routing: RoutingConfig) -> None:
        self._routing = routing

    def requirements(self, request: ChatRequest) -> frozenset[Capability]:
        required: set[Capability] = {Capability.TEXT}
        for part in request.iter_parts():
            if isinstance(part, ImagePart):
                required.add(Capability.VISION)
            elif isinstance(part, DocumentPart):
                if part.is_video:
                    required.add(Capability.VIDEO)
                elif part.is_audio:
                    required.add(Capability.AUDIO)
                elif part.text is None:
                    required.add(Capability.DOCUMENTS)
        if request.tools and (request.tool_choice is None or request.tool_choice.mode != "none"):
            required.add(Capability.TOOLS)
        if request.response_format is not None and request.response_format.type == "json_schema":
            required.add(Capability.STRUCTURED_OUTPUT)
        return frozenset(required)

    def classify(self, request: ChatRequest, *, hint: TaskKind | None = None) -> Classification:
        est_tokens = estimate_request_tokens(request)
        requires = self.requirements(request)
        explicit = hint or request.task_hint
        if explicit is not None:
            return Classification(explicit, 1.0, (f"explicit hint: {explicit}",), est_tokens, requires)

        media = requires & {Capability.VISION, Capability.DOCUMENTS, Capability.VIDEO, Capability.AUDIO}
        if media:
            names = ", ".join(sorted(m.value for m in media))
            return Classification(
                TaskKind.MULTIMODAL, 0.95, (f"attachments need: {names}",), est_tokens, requires
            )
        if est_tokens >= self._routing.long_context_threshold_tokens:
            return Classification(
                TaskKind.LONG_CONTEXT,
                0.95,
                (f"~{est_tokens:,} tokens >= {self._routing.long_context_threshold_tokens:,}",),
                est_tokens,
                requires,
            )
        if Capability.TOOLS in requires:
            names = ", ".join(t.name for t in request.tools[:5])
            return Classification(
                TaskKind.TOOL_CALLING, 0.9, (f"tools offered: {names}",), est_tokens, requires
            )
        if request.response_format is not None and request.response_format.wants_json:
            return Classification(
                TaskKind.STRUCTURED_OUTPUT,
                0.9,
                (f"response_format={request.response_format.type}",),
                est_tokens,
                requires,
            )

        text = request.last_user_text() or request.text_corpus()
        scores: dict[TaskKind, int] = {}
        signals: list[str] = []
        for task, patterns in _STRONG.items():
            for pattern in patterns:
                if pattern.search(text):
                    scores[task] = scores.get(task, 0) + 3
                    signals.append(f"{task}: /{pattern.pattern[:32]}/")
        for task, patterns in _KEYWORDS.items():
            for pattern in patterns:
                hits = {m.group(0).lower() for m in pattern.finditer(text)}
                if hits:
                    scores[task] = scores.get(task, 0) + len(hits)
                    signals.append(f"{task}: {', '.join(sorted(hits)[:4])}")
        if scores:
            best = max(scores.values())
            task = next(t for t in _PRIORITY if scores.get(t) == best)
            confidence = min(0.9, 0.45 + 0.1 * best)
            return Classification(task, confidence, tuple(signals), est_tokens, requires)
        if len(text) <= self._routing.short_prompt_chars:
            return Classification(
                TaskKind.SHORT_UTILITY,
                0.5,
                (f"short prompt ({len(text)} chars)",),
                est_tokens,
                requires,
            )
        return Classification(TaskKind.GENERAL, 0.4, ("no strong signal",), est_tokens, requires)
