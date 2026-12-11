"""DAG executor, YAML/JSON recipes, the recipe runner and delegation (mock providers)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.core.errors import RecipeValidationError, StepFailedError
from sub_agent_os.core.events import EventKind
from sub_agent_os.desktop_mcp.guardrails import approve_all
from sub_agent_os.orchestrator.dag import DagExecutor, NodeOutcome, NodeResult, NodeSpec, NodeStatus, topological_order
from sub_agent_os.orchestrator.recipes import load_recipe, parse_recipe, resolve_inputs
from sub_agent_os.orchestrator.runner import check_json_shape
from sub_agent_os.orchestrator.templating import TemplateEngine
from tests.conftest import RuntimeFactory, mock

RECIPES = Path(__file__).parents[2] / "recipes"


def node(
    node_id: str,
    needs: tuple[str, ...] = (),
    *,
    fail: bool = False,
    delay: float = 0.0,
    log: list[str] | None = None,
    **kwargs: Any,
) -> NodeSpec:
    async def run(results: Mapping[str, NodeResult]) -> NodeOutcome:
        if log is not None:
            log.append(f"start:{node_id}")
        await asyncio.sleep(delay)
        if fail:
            raise RuntimeError(f"{node_id} broke")
        if log is not None:
            log.append(f"end:{node_id}")
        return NodeOutcome(output=f"{node_id}-out", provider="p")

    return NodeSpec(id=node_id, run=run, needs=needs, **kwargs)


# --------------------------------------------------------------------------- DAG


async def test_dag_runs_independent_nodes_concurrently() -> None:
    log: list[str] = []
    result = await DagExecutor(max_concurrency=4).run(
        "t", [node("a", delay=0.05, log=log), node("b", delay=0.05, log=log), node("c", ("a", "b"), log=log)]
    )
    assert result.status == "succeeded"
    assert log.index("start:b") < log.index("end:a")  # a and b overlapped
    assert log[-2:] == ["start:c", "end:c"]


async def test_dag_failure_skips_dependents_and_fail_fast_stops_the_rest() -> None:
    result = await DagExecutor(max_concurrency=1).run(
        "t", [node("a", fail=True), node("b", ("a",)), node("c")], fail_fast=True
    )
    assert result.status == "failed"
    assert result.nodes["a"].status is NodeStatus.FAILED
    assert "a broke" in (result.nodes["a"].error or "")
    assert result.nodes["b"].status is NodeStatus.SKIPPED
    assert result.nodes["c"].status in (NodeStatus.SKIPPED, NodeStatus.SUCCEEDED)


async def test_dag_continue_on_error_and_conditions() -> None:
    specs = [
        node("flaky", fail=True, tolerate_failure=True),
        node("after", ("flaky",)),
        node("never", when=lambda results: False),
        node("downstream", ("never",)),
    ]
    result = await DagExecutor().run("t", specs, fail_fast=False)
    assert result.status == "succeeded"  # tolerated failure
    assert result.nodes["after"].status is NodeStatus.SUCCEEDED
    assert result.nodes["never"].skip_reason == "condition is false"
    assert result.nodes["downstream"].status is NodeStatus.SUCCEEDED  # condition-skips do not cascade


def test_topological_order_validation() -> None:
    assert topological_order([("b", ["a"]), ("a", [])]) == ["a", "b"]
    with pytest.raises(RecipeValidationError, match="cycle"):
        topological_order([("a", ["b"]), ("b", ["a"])])
    with pytest.raises(RecipeValidationError, match="unknown"):
        topological_order([("a", ["zzz"])])
    with pytest.raises(RecipeValidationError, match="duplicate"):
        topological_order([("a", []), ("a", [])])


# --------------------------------------------------------------------------- recipes


VALID = """
version: 1
name: demo
inputs:
  topic: {type: string, default: caching}
  depth: {type: integer, default: 2}
steps:
  - {id: research, kind: llm, task: research, prompt: "Research {{ inputs.topic }} at depth {{ inputs.depth }}"}
  - {id: build, kind: llm, task: coding, needs: [research], prompt: "Build using {{ steps.research.output }}"}
outputs:
  result: "{{ steps.build.output }}"
"""


def test_yaml_and_json_recipes_parse_identically() -> None:
    yaml_recipe = parse_recipe(VALID)
    json_recipe = parse_recipe(json.dumps(yaml_recipe.model_dump(mode="json")), fmt="json")
    assert yaml_recipe == json_recipe
    assert [s.id for s in yaml_recipe.steps] == ["research", "build"]


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ('{id: x, kind: llm, prompt: "{{ steps.research.output }}"}', "does not depend on it"),
        ('{id: x, kind: llm, prompt: "{{ inputs.nope }}"}', "unknown input"),
        ('{id: x, kind: llm, prompt: "{{ secrets }}"}', "unknown template variable"),
        ('{id: x, kind: llm, needs: [ghost], prompt: "hi"}', "unknown step"),
        ('{id: research, kind: llm, prompt: "dup"}', "duplicate"),
        ('{id: x, kind: llm, prompt: "{{ unclosed"}', "syntax error"),
        ('{id: x, kind: teleport, prompt: "hi"}', "kind"),
        ('{id: "bad-id", kind: llm, prompt: "hi"}', "id"),
        ("{id: x, kind: cross_check, target: research}", "must be listed in needs"),
        ('{id: x, kind: llm, prompt: "hi", surprise: 1}', "surprise"),
    ],
)
def test_recipe_validation_errors(patch: str, message: str) -> None:
    broken = VALID.replace("outputs:", f"  - {patch}\noutputs:")
    with pytest.raises(RecipeValidationError, match=message):
        parse_recipe(broken)


def test_recipe_parse_errors_and_inputs() -> None:
    with pytest.raises(RecipeValidationError, match="mapping"):
        parse_recipe("- just\n- a list")
    with pytest.raises(RecipeValidationError, match="cannot parse"):
        parse_recipe("{not json", fmt="json")
    recipe = parse_recipe(VALID)
    assert resolve_inputs(recipe, {"depth": "5"}) == {"topic": "caching", "depth": 5}
    with pytest.raises(RecipeValidationError, match="unknown inputs"):
        resolve_inputs(recipe, {"colour": "red"})
    with pytest.raises(RecipeValidationError, match="integer"):
        resolve_inputs(recipe, {"depth": "deep"})
    required = parse_recipe(
        "name: r\ninputs: {who: {type: string}}\nsteps: [{id: a, kind: llm, prompt: '{{ inputs.who }}'}]"
    )
    with pytest.raises(RecipeValidationError, match="missing required"):
        resolve_inputs(required, {})


def test_bundled_recipes_validate() -> None:
    files = sorted(RECIPES.glob("*.y*ml")) + sorted(RECIPES.glob("*.json"))
    assert files, "example recipes are missing"
    for path in files:
        assert load_recipe(path).steps


def test_template_engine_is_sandboxed_and_strict() -> None:
    engine = TemplateEngine()
    assert engine.render("{{ inputs.x | tojson }}", {"inputs": {"x": {"a": "<b>"}}}) == '{"a": "<b>"}'
    assert "untrusted_content" in engine.render("{{ 'hi' | untrusted }}", {})
    from sub_agent_os.core.errors import RecipeError

    with pytest.raises(RecipeError):
        engine.render("{{ missing }}", {})
    with pytest.raises(RecipeError):  # sandbox blocks attribute escapes
        engine.render("{{ ''.__class__.__mro__ }}", {})
    assert engine.references("{{ steps.a.output }} {{ steps['b'].x }} {{ inputs.c }}") == {
        ("steps", "a"),
        ("steps", "b"),
        ("inputs", "c"),
    }


def test_check_json_shape() -> None:
    schema = {"type": "object", "required": ["name"], "properties": {"age": {"type": "integer"}}}
    assert check_json_shape({"name": "x", "age": 3}, schema) == []
    assert check_json_shape({"age": "3"}, schema) == ["missing required key 'name'", "'age' should be integer"]
    assert check_json_shape([], schema) == ["expected object, got list"]


# --------------------------------------------------------------------------- runner (mock providers)


MULTI_AI = """
name: multi-ai
inputs: {topic: {default: "rate limiting"}}
steps:
  - {id: research, kind: llm, task: research, prompt: "Research {{ inputs.topic }}"}
  - {id: ideas, kind: llm, task: brainstorm, prompt: "Brainstorm {{ inputs.topic }}"}
  - id: plan
    kind: llm
    task: structured_output
    output: json
    json_schema: {type: object, properties: {steps: {type: array}}, required: [steps]}
    needs: [research, ideas]
    prompt: "Plan using {{ steps.research.output }} and {{ steps.ideas.output }}"
  - {id: code, kind: llm, task: coding, needs: [plan], prompt: "Implement {{ steps.plan.output | tojson }}"}
  - {id: review, kind: cross_check, target: code, needs: [code]}
  - id: save
    kind: tool
    tool: fs_write
    needs: [code, review]
    args: {path: "out/{{ inputs.topic | replace(' ', '_') }}.md", content: "{{ steps.code.output }}", overwrite: true}
outputs:
  code: "{{ steps.code.output }}"
  reviewer: "{{ steps.review.provider }}"
"""


async def test_recipe_routes_each_step_to_the_right_provider(runtime_factory: RuntimeFactory) -> None:
    runtime = runtime_factory()
    result = await runtime.recipes.run(parse_recipe(MULTI_AI))
    assert result.ok, result.steps
    providers = {sid: step.provider for sid, step in result.steps.items()}
    assert providers == {
        "research": "gemini_pro",
        "ideas": "chatgpt_free",
        "plan": "claude_pro",
        "code": "claude_pro",
        "review": "chatgpt_free",
        "save": "local",
    }
    assert isinstance(result.steps["plan"].output, dict)
    assert "steps" in result.steps["plan"].output
    assert result.outputs["reviewer"] == "chatgpt_free"
    saved = runtime.desktop.workspace.root / "out" / "rate_limiting.md"
    assert saved.read_text().startswith("Here is a focused implementation")
    dag_events = [e.name for e in runtime.bus.history([EventKind.DAG])]
    assert dag_events[0] == "dag.run_started"
    assert dag_events[-1] == "dag.run_finished"


async def test_recipe_retry_on_error_and_condition(runtime_factory: RuntimeFactory) -> None:
    from sub_agent_os.core.errors import ProviderUnavailableError

    runtime = runtime_factory({"routing": {"max_attempts_per_provider": 1, "fallback_to_any": False}})
    recipe = parse_recipe(
        """
name: resilient
steps:
  - {id: flaky, kind: llm, provider: claude-pro, prompt: "hi", retry: {attempts: 2, backoff_s: 0}}
  - {id: optional, kind: llm, provider: claude-pro, prompt: "maybe", on_error: continue, needs: [flaky]}
  - {id: gated, kind: llm, prompt: "never", when: "inputs | length > 5"}
  - {id: tail, kind: llm, task: general, needs: [optional], prompt: "{{ steps.optional.status }}"}
"""
    )
    claude = mock(runtime, "claude_pro")
    claude.fail_next(ProviderUnavailableError("blip", retryable=False))  # first attempt of `flaky`
    claude.enqueue("flaky ok")
    claude.fail_next(ProviderUnavailableError("down", retryable=False), times=2)  # both attempts of `optional`
    result = await runtime.recipes.run(recipe)
    assert result.steps["flaky"].detail["attempts"] == 2
    assert result.steps["flaky"].output == "flaky ok"
    assert result.steps["optional"].status is NodeStatus.FAILED
    assert result.steps["gated"].status is NodeStatus.SKIPPED
    assert result.steps["tail"].status is NodeStatus.SUCCEEDED
    assert result.ok


async def test_recipe_failure_propagates(runtime_factory: RuntimeFactory) -> None:
    runtime = runtime_factory()
    recipe = parse_recipe(
        "name: f\nsteps:\n"
        "  - {id: t, kind: tool, tool: fs_read, args: {path: missing.txt}}\n"
        "  - {id: after, kind: llm, needs: [t], prompt: x}"
    )
    result = await runtime.recipes.run(recipe)
    assert not result.ok
    assert result.steps["t"].status is NodeStatus.FAILED
    assert "not a file" in (result.steps["t"].error or "")
    assert result.steps["after"].status is NodeStatus.SKIPPED


async def test_recipe_json_output_must_match_schema(runtime_factory: RuntimeFactory) -> None:
    runtime = runtime_factory()
    mock(runtime, "claude_pro").enqueue('{"wrong": true}')
    recipe = parse_recipe(
        "name: j\nsteps:\n"
        "  - {id: s, kind: llm, provider: claude, output: json, prompt: x,\n"
        "     json_schema: {type: object, required: [steps]}}"
    )
    result = await runtime.recipes.run(recipe)
    assert "does not match its schema" in (result.steps["s"].error or "")


async def test_guarded_tool_step_needs_approval(runtime_factory: RuntimeFactory) -> None:
    recipe = parse_recipe("name: g\nsteps:\n  - {id: push, kind: tool, tool: shell_run, args: {command: 'git push'}}")
    denied = await runtime_factory({"guardrails": {"confirmation_timeout_s": 0.2}}).recipes.run(recipe)
    assert "denied" in (denied.steps["push"].error or "")  # nobody approved in the dashboard queue
    approved = await runtime_factory(hook=approve_all).recipes.run(recipe)
    assert "denied" not in (approved.steps["push"].error or "")


async def test_browser_and_workflow_steps_need_a_backend(runtime_factory: RuntimeFactory) -> None:
    from sub_agent_os.orchestrator.runner import RecipeRunner

    runtime = runtime_factory()
    bare = RecipeRunner(router=runtime.router)
    recipe = parse_recipe(
        "name: b\nsteps:\n"
        "  - {id: web, kind: browser, goal: 'log in as {{ user }}', params: {user: bob}}\n"
        "  - {id: wf, kind: workflow, workflow: x}"
    )
    result = await bare.run(recipe)
    assert "no browser" in (result.steps["web"].error or "")
    assert result.steps["wf"].status is NodeStatus.SKIPPED or "no workflow" in (result.steps["wf"].error or "")


async def test_delegation_plans_and_runs_a_multi_ai_dag(runtime_factory: RuntimeFactory) -> None:
    runtime = runtime_factory()
    plan = await runtime.delegator.plan("Build a CLI that summarises PDFs")
    assert [s.id for s in plan.subtasks] == ["research", "ideas", "implement", "review"]
    recipe = runtime.delegator.to_recipe("Build a CLI that summarises PDFs", plan)
    assert "{{ inputs.prompt_research }}" in recipe.steps[0].prompt  # type: ignore[union-attr]
    result = await runtime.delegator.delegate("Build a CLI that summarises PDFs")
    assert result.ok
    assert {s.provider for s in result.steps.values()} == {"gemini_pro", "chatgpt_free", "claude_pro"}
    assert result.outputs["answer"]


async def test_delegation_rejects_invalid_plan(runtime_factory: RuntimeFactory) -> None:
    from sub_agent_os.core.errors import PlannerError

    runtime = runtime_factory()
    mock(runtime, "claude_pro").enqueue('{"subtasks": []}')
    with pytest.raises(PlannerError):
        await runtime.delegator.plan("anything")


async def test_model_written_template_syntax_is_inert(runtime_factory: RuntimeFactory) -> None:
    runtime = runtime_factory()
    mock(runtime, "claude_pro").enqueue(
        json.dumps(
            {"subtasks": [{"id": "a", "task": "coding", "prompt": "{{ ''.__class__ }} {% for x in range(9) %}"}]}
        )
    )
    plan = await runtime.delegator.plan("x")
    result = await runtime.recipes.run(runtime.delegator.to_recipe("x", plan))
    assert result.ok  # the payload was passed as an input value, never rendered as a template
    prompt = mock(runtime, "claude_pro").calls[-2].last_user_text()
    assert "{{ ''.__class__ }}" in prompt


def test_step_failed_error_is_a_recipe_error() -> None:
    from sub_agent_os.core.errors import RecipeError

    assert issubclass(StepFailedError, RecipeError)
