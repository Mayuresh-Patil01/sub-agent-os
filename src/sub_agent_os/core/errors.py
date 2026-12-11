"""Exception hierarchy.

Provider errors carry enough structure for the router to decide between
*retry the same provider*, *spill over to the next provider* and *give up*.
"""

from __future__ import annotations


class SubAgentError(Exception):
    """Base class for every error raised by sub-agent-os."""


class ConfigError(SubAgentError):
    """Invalid or unreadable configuration."""


# --------------------------------------------------------------------------- providers


class ProviderError(SubAgentError):
    """A provider failed to produce a response."""

    retryable: bool = False

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider


class QuotaExhaustedError(ProviderError):
    """The provider reports that the plan's usage limit has been reached.

    ``reset_at`` is a UNIX timestamp when the provider said capacity returns,
    if it said so at all.
    """

    def __init__(
        self, message: str, *, provider: str | None = None, reset_at: float | None = None
    ) -> None:
        super().__init__(message, provider=provider)
        self.reset_at = reset_at


class RateLimitedError(ProviderError):
    """Short-term throttling (HTTP 429 and friends). Usually worth one retry."""

    retryable = True

    def __init__(
        self, message: str, *, provider: str | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(message, provider=provider)
        self.retry_after = retry_after


class ProviderUnavailableError(ProviderError):
    """Network failure, 5xx, crashed CLI, closed browser: transient by default."""

    retryable = True

    def __init__(
        self, message: str, *, provider: str | None = None, retryable: bool = True
    ) -> None:
        super().__init__(message, provider=provider)
        self.retryable = retryable


class ProviderTimeoutError(ProviderUnavailableError):
    """The provider did not answer within its timeout."""


class ProviderResponseError(ProviderError):
    """The provider answered, but the answer could not be parsed."""


class InvalidRequestError(ProviderError):
    """The request itself was rejected (bad shape, too long for this provider...)."""


class NoRouteError(SubAgentError):
    """No configured provider can currently serve the request."""

    def __init__(self, message: str, *, retry_at: float | None = None) -> None:
        super().__init__(message)
        self.retry_at = retry_at


class AllProvidersFailedError(SubAgentError):
    """Every candidate provider was tried and failed."""

    def __init__(self, message: str, *, attempts: list[tuple[str, str]]) -> None:
        super().__init__(message)
        self.attempts = attempts


class TranslationError(SubAgentError):
    """A wire-format payload could not be translated to the canonical model."""


# --------------------------------------------------------------------------- guardrails / tools


class GuardrailError(SubAgentError):
    """Base class for policy violations."""


class ActionDeniedError(GuardrailError):
    """The guardrail policy or a confirmation hook refused an action."""


class SandboxViolationError(GuardrailError):
    """A path escaped the workspace or a command is not allowed."""


class ToolError(SubAgentError):
    """A tool failed while executing."""


class ToolNotFoundError(ToolError):
    """No tool with the requested name is registered."""


class ToolValidationError(ToolError):
    """Tool arguments failed schema validation."""


# --------------------------------------------------------------------------- browser


class BrowserError(SubAgentError):
    """Base class for browser automation failures."""


class BrowserDisconnectedError(BrowserError):
    """The browser went away and could not be reconnected."""


class ElementNotFoundError(BrowserError):
    """A snapshot reference no longer resolves to an element on the page."""


class ActionFailedError(BrowserError):
    """A browser action failed after all retries and healing attempts."""


class InjectionBlockedError(BrowserError):
    """Untrusted page content was withheld because of prompt-injection risk."""


class PlannerError(BrowserError):
    """The planner could not produce a valid next action."""


# --------------------------------------------------------------------------- recipes / compiler


class RecipeError(SubAgentError):
    """Base class for recipe problems."""


class RecipeValidationError(RecipeError):
    """A recipe failed to parse or validate."""


class StepFailedError(RecipeError):
    """A recipe step failed."""


class CompilerError(SubAgentError):
    """A recorded trace could not be compiled into a script."""


class WorkflowRunError(CompilerError):
    """A compiled workflow failed to run."""
