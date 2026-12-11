"""Typed configuration.

The packaged ``default_config.yaml`` is the single source of defaults. User
files are deep-merged on top (mappings merge, lists replace), then the result
is validated into :class:`Settings`.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping
from enum import StrEnum
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from sub_agent_os.core.errors import ConfigError
from sub_agent_os.core.models import ActionLevel, ActionLevelField, Capability, TaskKind

CONFIG_ENV_VAR = "SUBAGENT_CONFIG"
_HHMM = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- quotas


class QuotaWindowKind(StrEnum):
    ROLLING = "rolling"  # sliding window: usage in the last ``window_s`` seconds
    SESSION = "session"  # window opens at the first request and lasts ``window_s``
    DAILY = "daily"  # resets every day at ``reset_time`` in ``reset_timezone``


class QuotaUnit(StrEnum):
    REQUESTS = "requests"
    TOKENS = "tokens"


class QuotaWindowConfig(_Strict):
    name: str = Field(min_length=1)
    kind: QuotaWindowKind = QuotaWindowKind.ROLLING
    limit: int = Field(gt=0)
    unit: QuotaUnit = QuotaUnit.REQUESTS
    window_s: float | None = Field(default=None, gt=0)
    reset_time: str = "00:00"
    reset_timezone: str = "UTC"

    @model_validator(mode="after")
    def _check_shape(self) -> QuotaWindowConfig:
        if self.kind in (QuotaWindowKind.ROLLING, QuotaWindowKind.SESSION):
            if self.window_s is None:
                raise ValueError(f"quota window {self.name!r} ({self.kind}) needs window_s")
        else:
            if not _HHMM.match(self.reset_time):
                raise ValueError(f"reset_time must be HH:MM, got {self.reset_time!r}")
            try:
                ZoneInfo(self.reset_timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"unknown timezone {self.reset_timezone!r} (install 'tzdata' if missing)") from exc
        return self

    @property
    def horizon_s(self) -> float:
        """How far back usage events can still matter for this window."""
        return self.window_s if self.window_s is not None else 86_400.0


class RateLimitConfig(_Strict):
    max_concurrency: int = Field(default=4, ge=1)
    min_interval_s: float = Field(default=0.0, ge=0.0)


# --------------------------------------------------------------------------- adapters


class MockAdapterConfig(_Strict):
    kind: Literal["mock"] = "mock"
    persona: Literal["claude", "gemini", "chatgpt", "generic"] = "generic"
    latency_s: float = Field(default=0.0, ge=0.0)
    model_name: str = "mock"
    timeout_s: float = Field(default=60.0, gt=0)


class CliOutputConfig(_Strict):
    format: Literal["text", "json", "jsonl"] = "text"
    text_path: str | None = None
    error_flag_path: str | None = None
    error_message_path: str | None = None
    input_tokens_path: str | None = None
    output_tokens_path: str | None = None


class CliAdapterConfig(_Strict):
    kind: Literal["cli"] = "cli"
    command: list[str] = Field(min_length=1)
    prompt_mode: Literal["stdin", "arg"] = "stdin"
    output: CliOutputConfig = Field(default_factory=CliOutputConfig)
    timeout_s: float = Field(default=300.0, gt=0)
    model_name: str = "cli"
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None

    @model_validator(mode="after")
    def _prompt_placeholder(self) -> CliAdapterConfig:
        if self.prompt_mode == "arg" and not any("{prompt}" in arg for arg in self.command):
            raise ValueError("prompt_mode 'arg' needs a '{prompt}' placeholder in command")
        return self


class AnthropicApiAdapterConfig(_Strict):
    kind: Literal["anthropic_api"] = "anthropic_api"
    base_url: str = "https://api.anthropic.com"
    model: str
    api_key_env: str = "ANTHROPIC_API_KEY"
    anthropic_version: str = "2023-06-01"
    timeout_s: float = Field(default=300.0, gt=0)
    default_max_tokens: int = Field(default=4096, gt=0)


class OpenAIApiAdapterConfig(_Strict):
    kind: Literal["openai_api"] = "openai_api"
    base_url: str = "https://api.openai.com/v1"
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = Field(default=300.0, gt=0)
    extra_headers: dict[str, str] = Field(default_factory=dict)


class WebUISelectors(_Strict):
    input: str = "#prompt-textarea"
    submit: str | None = "[data-testid='send-button']"
    response: str = "[data-message-author-role='assistant']"
    busy: str | None = "[data-testid='stop-button']"
    new_chat: str | None = None
    limit_banner: str | None = None
    limit_text_pattern: str = (
        r"(usage|message|rate) (limit|cap)|limit reached|reached (the|your) limit"
        r"|try again (after|at|in)"
    )


class WebUIAdapterConfig(_Strict):
    kind: Literal["web_ui"] = "web_ui"
    url: str
    selectors: WebUISelectors = Field(default_factory=WebUISelectors)
    timeout_s: float = Field(default=180.0, gt=0)
    settle_ms: int = Field(default=1200, ge=0)
    new_chat_each_request: bool = True
    model_name: str = "web-ui"


AdapterConfig = Annotated[
    MockAdapterConfig | CliAdapterConfig | AnthropicApiAdapterConfig | OpenAIApiAdapterConfig | WebUIAdapterConfig,
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------- providers & routing


class ProviderConfig(_Strict):
    display_name: str
    role: Literal["primary", "secondary"] = "primary"
    tier: str = "pro"
    description: str = ""
    enabled: bool = True
    aliases: list[str] = Field(default_factory=list)
    context_window: int = Field(default=128_000, gt=0)
    max_output_tokens: int = Field(default=8_192, gt=0)
    capabilities: list[Capability] = Field(default_factory=lambda: [Capability.TEXT])
    quotas: list[QuotaWindowConfig] = Field(default_factory=list)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    spillover_threshold: float = Field(default=0.9, gt=0.0, le=1.0)
    default_cooldown_s: float = Field(default=1800.0, gt=0.0)
    adapter: AdapterConfig

    @property
    def capability_set(self) -> frozenset[Capability]:
        return frozenset(self.capabilities)

    @field_validator("quotas")
    @classmethod
    def _unique_window_names(cls, quotas: list[QuotaWindowConfig]) -> list[QuotaWindowConfig]:
        names = [q.name for q in quotas]
        if len(names) != len(set(names)):
            raise ValueError("quota window names must be unique per provider")
        return quotas


class RoutingRule(_Strict):
    task: TaskKind
    prefer: list[str] = Field(min_length=1)
    reason: str = ""


class RoutingConfig(_Strict):
    default: list[str] = Field(min_length=1)
    rules: list[RoutingRule] = Field(default_factory=list)
    fallback_to_any: bool = True
    long_context_threshold_tokens: int = Field(default=100_000, gt=0)
    short_prompt_chars: int = Field(default=280, ge=0)
    defer_if_reset_within_s: float = Field(default=0.0, ge=0.0)
    max_attempts_per_provider: int = Field(default=2, ge=1)
    retry_backoff_s: float = Field(default=0.5, ge=0.0)
    max_retry_after_s: float = Field(default=10.0, ge=0.0)

    def rule_for(self, task: TaskKind) -> RoutingRule | None:
        return next((rule for rule in self.rules if rule.task is task), None)


class CircuitConfig(_Strict):
    failure_threshold: int = Field(default=3, ge=1)
    recovery_s: float = Field(default=30.0, gt=0.0)


# --------------------------------------------------------------------------- guardrails


_R, _W, _X = ActionLevel.READ_ONLY, ActionLevel.LOCAL_WRITE, ActionLevel.EXTERNAL_ACTION

# Executables that cannot be coaxed into running *other* programs through their
# arguments stay low; interpreters can do anything (including network I/O), so they
# default to EXTERNAL_ACTION. Known exec-escape flags are refused in ``DEFAULT_SHELL_DENIED_ARGS``.
DEFAULT_SHELL_ALLOW: dict[str, ActionLevel] = {
    **dict.fromkeys(
        [
            "ls",
            "cat",
            "head",
            "tail",
            "wc",
            "grep",
            "find",
            "echo",
            "pwd",
            "date",
            "sort",
            "uniq",
            "diff",
            "stat",
            "du",
            "file",
            "true",
            "false",
            "basename",
            "dirname",
            "realpath",
            "printf",
            "jq",
            "tree",
        ],
        _R,
    ),
    **dict.fromkeys(["mkdir", "touch", "cp", "mv", "sleep"], _W),
    "git": _R,
    **dict.fromkeys(["python", "python3", "node", "pip", "npm", "curl", "wget"], _X),
}

DEFAULT_SHELL_SUBCOMMANDS: dict[str, dict[str, ActionLevel]] = {
    "git": {
        **dict.fromkeys(
            ["status", "log", "diff", "show", "branch", "rev-parse", "ls-files", "blame", "tag"],
            _R,
        ),
        **dict.fromkeys(
            ["add", "commit", "checkout", "switch", "init", "stash", "restore", "merge", "rebase", "reset", "rm", "mv"],
            _W,
        ),
        # Anything else (push, fetch, clone, config, aliases that can run shell code) is external.
    },
    "pip": {**dict.fromkeys(["list", "show", "freeze", "check"], _R)},
    "npm": {**dict.fromkeys(["ls", "list", "view", "outdated"], _R)},
}

# Argument prefixes that would let an allow-listed binary execute arbitrary programs
# or write outside the guardrail model. Matching arguments are refused outright.
DEFAULT_SHELL_DENIED_ARGS: dict[str, list[str]] = {
    "find": ["-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls"],
    "sort": ["--compress-program", "-o", "--output"],
    "date": ["-s", "--set"],
    "git": ["-c", "--config-env", "--exec-path", "--upload-pack", "--receive-pack"],
    "tree": ["-o"],
}


class ShellConfig(_Strict):
    timeout_s: float = Field(default=20.0, gt=0.0)
    max_output_bytes: int = Field(default=65_536, gt=0)
    memory_limit_mb: int = Field(default=2048, gt=0)
    allow: dict[str, ActionLevelField] = Field(default_factory=lambda: dict(DEFAULT_SHELL_ALLOW))
    extra_allow: dict[str, ActionLevelField] = Field(default_factory=dict)
    subcommands: dict[str, dict[str, ActionLevelField]] = Field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_SHELL_SUBCOMMANDS.items()}
    )
    # Subcommands missing from ``subcommands`` get this level (aliases may run shell code).
    unknown_subcommand_level: ActionLevelField = ActionLevel.EXTERNAL_ACTION
    denied_args: dict[str, list[str]] = Field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_SHELL_DENIED_ARGS.items()}
    )
    env_passthrough: list[str] = Field(default_factory=lambda: ["PATH", "LANG", "LC_ALL", "TZ"])

    def effective_allow(self) -> dict[str, ActionLevel]:
        return {**self.allow, **self.extra_allow}


class GuardrailConfig(_Strict):
    auto_approve_up_to: ActionLevelField = ActionLevel.LOCAL_WRITE
    max_level: ActionLevelField = ActionLevel.EXTERNAL_ACTION
    confirmation_timeout_s: float = Field(default=120.0, gt=0.0)
    workspace_dir: str = "~/.sub-agent-os/workspace"
    max_read_bytes: int = Field(default=2_000_000, gt=0)
    max_write_bytes: int = Field(default=10_000_000, gt=0)
    shell: ShellConfig = Field(default_factory=ShellConfig)
    apps: dict[str, list[str]] = Field(default_factory=dict)


# --------------------------------------------------------------------------- browser & misc


class SanitizerConfig(_Strict):
    mode: Literal["annotate", "redact", "block"] = "redact"
    block_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    max_chars: int = Field(default=24_000, gt=0)


class BrowserConfig(_Strict):
    profile_dir: str | None = "~/.sub-agent-os/browser-profile"
    cdp_url: str | None = None
    headless: bool = True
    executable_path: str | None = None
    channel: str | None = None
    launch_args: list[str] = Field(default_factory=list)
    default_timeout_ms: int = Field(default=10_000, gt=0)
    action_retries: int = Field(default=2, ge=0)
    retry_backoff_s: float = Field(default=0.3, ge=0.0)
    reconnect_attempts: int = Field(default=3, ge=1)
    reconnect_backoff_s: float = Field(default=0.5, ge=0.0)
    snapshot_mode: Literal["auto", "cdp", "dom"] = "auto"
    snapshot_max_nodes: int = Field(default=400, gt=0)
    snapshot_max_name_chars: int = Field(default=100, gt=8)
    snapshot_include_text: bool = True
    heal_min_score: float = Field(default=0.7, gt=0.0, le=1.0)
    allowed_domains: list[str] = Field(default_factory=list)
    sanitizer: SanitizerConfig = Field(default_factory=SanitizerConfig)


class StorageConfig(_Strict):
    data_dir: str = "~/.sub-agent-os"
    persist_quota: bool = True


class ServerConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(default=8787, ge=0, le=65535)
    auth_token_env: str | None = "SUBAGENT_PROXY_TOKEN"
    # Host-header allow-list (DNS-rebinding defence); "*" disables the check.
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost", "::1"])
    # Extra browser origins allowed to call the API (same-origin is always allowed).
    allowed_origins: list[str] = Field(default_factory=list)


class DashboardConfig(_Strict):
    quota_refresh_s: float = Field(default=5.0, gt=0.0)
    max_log_entries: int = Field(default=300, gt=0)


class Settings(_Strict):
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    routing: RoutingConfig
    circuit: CircuitConfig = Field(default_factory=CircuitConfig)
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)

    @model_validator(mode="after")
    def _check_references(self) -> Settings:
        known = set(self.providers)
        referenced = list(self.routing.default)
        for rule in self.routing.rules:
            referenced.extend(rule.prefer)
        unknown = sorted({name for name in referenced if name not in known})
        if unknown:
            raise ValueError(f"routing references unknown providers: {', '.join(unknown)}")
        tasks = [rule.task for rule in self.routing.rules]
        if len(tasks) != len(set(tasks)):
            raise ValueError("routing.rules has more than one rule for the same task")
        seen: dict[str, str] = {}
        for name, provider in self.providers.items():
            for alias in [name, *provider.aliases]:
                key = alias.lower()
                if key in seen and seen[key] != name:
                    raise ValueError(f"alias {alias!r} is used by {seen[key]!r} and {name!r}")
                seen[key] = name
        return self

    @property
    def data_dir(self) -> Path:
        return Path(self.storage.data_dir).expanduser()


# --------------------------------------------------------------------------- loading


def default_config_dict() -> dict[str, Any]:
    text = resources.files("sub_agent_os.core").joinpath("default_config.yaml").read_text("utf-8")
    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        raise ConfigError("packaged default_config.yaml is not a mapping")
    return loaded


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``override`` into a copy of ``base``: mappings merge, everything else replaces."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def persona_for(provider_name: str) -> Literal["claude", "gemini", "chatgpt", "generic"]:
    lowered = provider_name.lower()
    if "claude" in lowered or "anthropic" in lowered:
        return "claude"
    if "gemini" in lowered or "google" in lowered:
        return "gemini"
    if "chatgpt" in lowered or "gpt" in lowered or "openai" in lowered:
        return "chatgpt"
    return "generic"


def _read_yaml_file(path: Path) -> dict[str, Any]:
    try:
        loaded = yaml.safe_load(path.read_text("utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"config file {path} must contain a mapping at the top level")
    return loaded


def format_validation_error(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  - {location}: {error['msg']}")
    return "\n".join(lines)


def load_settings(
    path: str | os.PathLike[str] | None = None,
    *,
    mock: bool = False,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load defaults, merge the user's file and ``overrides``, then validate.

    ``mock=True`` swaps every provider adapter for an offline mock with the
    matching persona, which is how tests and ``subagent serve --mock`` run.
    """
    env = os.environ if environ is None else environ
    data = default_config_dict()
    config_path = path if path is not None else env.get(CONFIG_ENV_VAR)
    if config_path:
        data = deep_merge(data, _read_yaml_file(Path(config_path).expanduser()))
    if overrides:
        data = deep_merge(data, overrides)
    if mock:
        data = copy.deepcopy(data)  # never mutate caller-owned override mappings
        providers = data.get("providers", {})
        for name, provider in providers.items():
            if isinstance(provider, dict):
                display = str(provider.get("display_name", name))
                provider["adapter"] = {
                    "kind": "mock",
                    "persona": persona_for(name),
                    "model_name": f"{display} (mock)",
                }
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise ConfigError("invalid configuration:\n" + format_validation_error(exc)) from exc
