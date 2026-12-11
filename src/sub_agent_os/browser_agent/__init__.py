"""CDP / accessibility-tree browser agent with self-healing and prompt-injection defenses."""

from sub_agent_os.browser_agent.actions import (
    ActionResult,
    BrowserAction,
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
    classify_action,
    parse_action,
)
from sub_agent_os.browser_agent.agent import AgentRunResult, BrowserAgent, PlannerDecision, best_match, match_score
from sub_agent_os.browser_agent.planner import LLMPlanner, ScriptedPlanner, ScriptedStep
from sub_agent_os.browser_agent.sanitize import (
    SAFETY_PREAMBLE,
    PromptInjectionSanitizer,
    SanitizationReport,
    SanitizedText,
)
from sub_agent_os.browser_agent.session import BrowserSession, is_disconnect_error
from sub_agent_os.browser_agent.snapshot import ElementDescriptor, PageSnapshot, SnapshotEngine

__all__ = [
    "SAFETY_PREAMBLE",
    "ActionResult",
    "AgentRunResult",
    "BrowserAction",
    "BrowserAgent",
    "BrowserSession",
    "ClickAction",
    "DoneAction",
    "ElementDescriptor",
    "ExtractAction",
    "LLMPlanner",
    "NavigateAction",
    "PageSnapshot",
    "PlannerDecision",
    "PressAction",
    "PromptInjectionSanitizer",
    "SanitizationReport",
    "SanitizedText",
    "ScriptedPlanner",
    "ScriptedStep",
    "ScrollAction",
    "SelectAction",
    "SnapshotEngine",
    "TypeAction",
    "UploadAction",
    "WaitAction",
    "best_match",
    "classify_action",
    "is_disconnect_error",
    "match_score",
    "parse_action",
]
