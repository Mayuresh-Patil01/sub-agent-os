"""YAML/JSON recipes: declarative multi-AI workflows.

Example (YAML)::

    version: 1
    name: research-then-build
    inputs:
      topic: {type: string, default: "rate limiting for LLM proxies"}
    steps:
      - id: research            # -> Gemini Pro (research)
        kind: llm
        task: research
        prompt: "Research {{ inputs.topic }}. List key techniques with sources."
      - id: ideas               # -> ChatGPT Free (brainstorm), runs in parallel
        kind: llm
        task: brainstorm
        prompt: "Brainstorm 5 unusual angles on {{ inputs.topic }}."
      - id: implement           # -> Claude Pro (coding)
        kind: llm
        task: coding
        needs: [research, ideas]
        prompt: |
          Implement a Python module for {{ inputs.topic }} using:
          {{ steps.research.output }}
          {{ steps.ideas.output }}
      - id: review              # second opinion from a *different* provider
        kind: cross_check
        target: implement
        needs: [implement]
      - id: save
        kind: tool
        tool: fs_write
        needs: [implement, review]
        args: {path: "out/impl.md", content: "{{ steps.implement.output }}", overwrite: true}
    outputs:
      code: "{{ steps.implement.output }}"
      review: "{{ steps.review.output }}"

Validation happens at load time: unique ids, known dependencies, no cycles,
and every ``{{ steps.X }}`` a step reads must be one of its (transitive)
``needs`` - so a recipe cannot read data that is not guaranteed to exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from sub_agent_os.core.config import format_validation_error
from sub_agent_os.core.errors import RecipeError, RecipeValidationError
from sub_agent_os.core.models import TaskKind
from sub_agent_os.orchestrator.dag import ancestors, topological_order
from sub_agent_os.orchestrator.templating import ALLOWED_ROOTS, TemplateEngine

STEP_ID = r"^[A-Za-z_][A-Za-z0-9_]*$"
_ANALYZER = TemplateEngine()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetryPolicy(_Strict):
    attempts: int = Field(default=1, ge=1, le=5)
    backoff_s: float = Field(default=0.5, ge=0.0, le=60.0)


class BaseStep(_Strict):
    id: str = Field(pattern=STEP_ID)
    name: str | None = None
    needs: list[str] = Field(default_factory=list)
    when: str | None = Field(default=None, description="Jinja expression; the step is skipped when false")
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    on_error: Literal["fail", "continue"] = "fail"
    timeout_s: float | None = Field(default=None, gt=0)

    def templates(self) -> list[str]:
        return []

    def local_names(self) -> set[str]:
        """Extra template variables a step may use (besides inputs/steps)."""
        return set()


class LLMStep(BaseStep):
    kind: Literal["llm"] = "llm"
    prompt: str
    system: str | None = None
    provider: str = Field(default="auto", description="auto, auto:<task> or a provider alias")
    task: TaskKind | None = None
    output: Literal["text", "json"] = "text"
    json_schema: dict[str, Any] | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    def templates(self) -> list[str]:
        return [self.prompt, *([self.system] if self.system else [])]


class CrossCheckStep(BaseStep):
    kind: Literal["cross_check"] = "cross_check"
    target: str = Field(pattern=STEP_ID, description="step whose output gets a second opinion")
    question: str | None = Field(default=None, description="what the target answered (defaults to its prompt)")
    provider: str | None = Field(default=None, description="reviewer alias; default: best provider != author")

    def templates(self) -> list[str]:
        return [self.question] if self.question else []


class ToolStep(BaseStep):
    kind: Literal["tool"] = "tool"
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)

    def templates(self) -> list[str]:
        return _strings(self.args)


class BrowserStep(BaseStep):
    kind: Literal["browser"] = "browser"
    goal: str
    start_url: str | None = None
    params: dict[str, str] = Field(default_factory=dict)
    secrets: dict[str, str] = Field(default_factory=dict, description="values typed via {{name}} placeholders")
    max_steps: int = Field(default=15, ge=1, le=100)
    use_cache: bool = True

    def templates(self) -> list[str]:
        return [self.goal, *([self.start_url] if self.start_url else []), *self.params.values(), *self.secrets.values()]

    def local_names(self) -> set[str]:
        return set(self.params) | set(self.secrets)


class WorkflowRunStep(BaseStep):
    kind: Literal["workflow"] = "workflow"
    workflow: str
    params: dict[str, str] = Field(default_factory=dict)

    def templates(self) -> list[str]:
        return list(self.params.values())


RecipeStep = Annotated[LLMStep | CrossCheckStep | ToolStep | BrowserStep | WorkflowRunStep, Field(discriminator="kind")]


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    if isinstance(value, dict):
        return [s for item in value.values() for s in _strings(item)]
    return []


class RecipeInput(_Strict):
    type: Literal["string", "number", "integer", "boolean", "json"] = "string"
    default: Any = None
    required: bool | None = None
    description: str = ""

    @property
    def is_required(self) -> bool:
        return self.required if self.required is not None else self.default is None


class Recipe(_Strict):
    version: Literal[1] = 1
    name: str = Field(min_length=1)
    description: str = ""
    inputs: dict[str, RecipeInput] = Field(default_factory=dict)
    steps: list[RecipeStep] = Field(min_length=1)
    outputs: dict[str, str] = Field(default_factory=dict)
    max_concurrency: int = Field(default=4, ge=1, le=32)
    fail_fast: bool = True

    @model_validator(mode="after")
    def _validate_graph(self) -> Recipe:
        try:
            topological_order([(step.id, step.needs) for step in self.steps])
        except RecipeValidationError as exc:
            raise ValueError(str(exc)) from None
        needs = {step.id: step.needs for step in self.steps}
        problems: list[str] = []
        for step in self.steps:
            visible = ancestors(step.id, needs)
            if isinstance(step, CrossCheckStep) and step.target not in visible:
                problems.append(f"step {step.id!r}: target {step.target!r} must be listed in needs")
            sources = [(t, False) for t in step.templates()] + ([(step.when, True)] if step.when else [])
            for source, is_expression in sources:
                problems.extend(self._check_template(step.id, source, visible, step.local_names(), is_expression))
        all_steps = set(needs)
        for name, template in self.outputs.items():
            problems.extend(self._check_template(f"outputs.{name}", template, all_steps, set(), False))
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def _check_template(
        self, owner: str, source: str, visible: set[str], local: set[str], is_expression: bool
    ) -> list[str]:
        try:
            if is_expression:
                variables = _ANALYZER.expression_variables(source)
                references = _ANALYZER.expression_references(source)
            else:
                variables = _ANALYZER.variables(source)
                references = _ANALYZER.references(source)
        except RecipeError as exc:
            return [f"{owner}: {exc}"]
        problems = [
            f"{owner}: unknown template variable {name!r} (use inputs.* or steps.*)"
            for name in sorted(variables - ALLOWED_ROOTS - local)
        ]
        for root, key in sorted(references):
            if root == "inputs" and key not in self.inputs:
                problems.append(f"{owner}: unknown input {key!r}")
            if root == "steps" and key not in visible:
                problems.append(f"{owner}: reads steps.{key} but does not depend on it (add it to needs)")
        return problems


def parse_recipe(text: str, *, fmt: Literal["yaml", "json"] | None = None, origin: str = "<recipe>") -> Recipe:
    try:
        data = json.loads(text) if fmt == "json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise RecipeValidationError(f"{origin}: cannot parse {fmt or 'yaml'}: {exc}") from exc
    if not isinstance(data, dict):
        raise RecipeValidationError(f"{origin}: a recipe must be a mapping")
    try:
        return Recipe.model_validate(data)
    except ValidationError as exc:
        raise RecipeValidationError(f"{origin}: invalid recipe:\n{format_validation_error(exc)}") from exc


def load_recipe(path: str | Path) -> Recipe:
    file = Path(path)
    try:
        text = file.read_text("utf-8")
    except OSError as exc:
        raise RecipeValidationError(f"cannot read recipe {file}: {exc}") from exc
    fmt: Literal["yaml", "json"] = "json" if file.suffix.lower() == ".json" else "yaml"
    return parse_recipe(text, fmt=fmt, origin=str(file))


def _coerce(name: str, spec: RecipeInput, value: Any) -> Any:
    try:
        if spec.type == "string":
            return (
                value
                if isinstance(value, str)
                else json.dumps(value)
                if isinstance(value, (dict, list))
                else str(value)
            )
        if spec.type == "integer":
            return int(value)
        if spec.type == "number":
            return float(value)
        if spec.type == "boolean":
            if isinstance(value, bool):
                return value
            lowered = str(value).strip().lower()
            if lowered in ("true", "yes", "1", "on"):
                return True
            if lowered in ("false", "no", "0", "off"):
                return False
            raise ValueError(f"not a boolean: {value!r}")
        return json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError) as exc:
        raise RecipeValidationError(f"input {name!r} must be {spec.type}: {exc}") from exc


def resolve_inputs(recipe: Recipe, provided: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(provided) - set(recipe.inputs))
    if unknown:
        raise RecipeValidationError(f"unknown inputs: {', '.join(unknown)}")
    values: dict[str, Any] = {}
    missing: list[str] = []
    for name, spec in recipe.inputs.items():
        if name in provided:
            values[name] = _coerce(name, spec, provided[name])
        elif spec.default is not None:
            values[name] = _coerce(name, spec, spec.default)
        elif spec.is_required:
            missing.append(name)
        else:
            values[name] = None
    if missing:
        raise RecipeValidationError(f"missing required inputs: {', '.join(missing)}")
    return values
