"""Automatic multi-AI delegation: plan a goal into a DAG of typed subtasks, then run it.

The planner (``action_planning`` -> Claude Pro by default) returns a strict JSON
plan; each subtask carries a task kind, so the router sends research to Gemini,
code to Claude, brainstorming and cross-checks to ChatGPT Free, and a final
synthesis step merges the leaves. Model-written prompts are passed as recipe
*inputs* (never embedded in templates), so they cannot inject template code.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from sub_agent_os.core.errors import PlannerError
from sub_agent_os.core.models import ChatRequest, Message, ResponseFormat, TaskKind
from sub_agent_os.gateway.providers.prompting import extract_json
from sub_agent_os.gateway.router import TierAwareRouter
from sub_agent_os.orchestrator.recipes import LLMStep, Recipe, RecipeInput
from sub_agent_os.orchestrator.runner import RecipeRunner, RecipeRunResult

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subtasks": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "task": {"type": "string", "enum": [t.value for t in TaskKind]},
                    "prompt": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "task", "prompt"],
            },
        }
    },
    "required": ["subtasks"],
}

PLANNER_PROMPT = (
    "Break the goal below into 2-6 subtasks that different AI assistants can work on. "
    "Give each a short snake_case id, a task kind ({kinds}), a self-contained prompt and the ids "
    "it depends on. Use research for investigation, coding for implementation, brainstorm for "
    "ideation and cross_check for reviews. Reply with JSON only.\n\nGoal: {goal}"
)


class Subtask(BaseModel):
    id: str
    task: TaskKind
    prompt: str = Field(min_length=1)
    depends_on: list[str] = Field(default_factory=list)


class DelegationPlan(BaseModel):
    subtasks: list[Subtask] = Field(min_length=1, max_length=8)


def _identifier(raw: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip()).strip("_") or "task"
    if base[0].isdigit():
        base = f"t_{base}"
    candidate, counter = base[:40], 2
    while candidate in taken or candidate == "synthesis":
        candidate = f"{base[:36]}_{counter}"
        counter += 1
    taken.add(candidate)
    return candidate


class Delegator:
    def __init__(self, router: TierAwareRouter, runner: RecipeRunner) -> None:
        self.router = router
        self.runner = runner

    async def plan(self, goal: str) -> DelegationPlan:
        request = ChatRequest(
            messages=[Message.user(PLANNER_PROMPT.format(goal=goal, kinds=", ".join(t.value for t in TaskKind)))],
            response_format=ResponseFormat(type="json_schema", name="subtask_plan", json_schema=PLAN_SCHEMA),
            task_hint=TaskKind.ACTION_PLANNING,
            temperature=0.0,
        )
        response = await self.router.complete(request)
        try:
            plan = DelegationPlan.model_validate(extract_json(response.text()))
        except ValidationError as exc:
            raise PlannerError(f"invalid delegation plan: {exc}") from exc
        taken: set[str] = set()
        renamed = {task.id: _identifier(task.id, taken) for task in plan.subtasks}
        subtasks = [
            Subtask(
                id=renamed[task.id],
                task=task.task,
                prompt=task.prompt,
                depends_on=[renamed[d] for d in task.depends_on if d in renamed and d != task.id],
            )
            for task in plan.subtasks
        ]
        return DelegationPlan(subtasks=subtasks)

    def to_recipe(self, goal: str, plan: DelegationPlan) -> Recipe:
        inputs: dict[str, RecipeInput] = {"goal": RecipeInput(default=goal)}
        steps: list[LLMStep] = []
        depended_on = {dep for task in plan.subtasks for dep in task.depends_on}
        for task in plan.subtasks:
            inputs[f"prompt_{task.id}"] = RecipeInput(default=task.prompt)
            context = "".join(
                f"\n\nResult of {dep}:\n{{{{ steps.{dep}.output }}}}" for dep in task.depends_on
            )
            steps.append(
                LLMStep(
                    id=task.id,
                    task=task.task,
                    needs=list(task.depends_on),
                    prompt=f"{{{{ inputs.prompt_{task.id} }}}}{context}",
                )
            )
        leaves = [task.id for task in plan.subtasks if task.id not in depended_on]
        sections = "".join(f"\n\n## {leaf}\n{{{{ steps.{leaf}.output }}}}" for leaf in leaves)
        steps.append(
            LLMStep(
                id="synthesis",
                task=TaskKind.GENERAL,
                needs=leaves,
                prompt="Goal: {{ inputs.goal }}\nCombine the sub-results into one final answer." + sections,
            )
        )
        return Recipe(
            name=f"delegate: {goal[:60]}",
            inputs=inputs,
            steps=list(steps),
            outputs={"answer": "{{ steps.synthesis.output }}"},
        )

    async def delegate(self, goal: str) -> RecipeRunResult:
        plan = await self.plan(goal)
        return await self.runner.run(self.to_recipe(goal, plan))
