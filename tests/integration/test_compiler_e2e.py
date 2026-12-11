"""Record -> compile -> replay, standalone and from the deterministic cache."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from sub_agent_os.core.events import EventKind
from sub_agent_os.core.models import ChatRequest
from tests.conftest import RuntimeFactory, mock

pytestmark = [pytest.mark.browser, pytest.mark.usefixtures("require_browser")]

GOAL = "Sign in as {{email}} with password {{password}} and read the greeting"


def model_planner(request: ChatRequest) -> str:
    """Plays the planner LLM; works on both the original and the redesigned login page."""
    prompt = request.last_user_text()
    page = prompt.split("Current page:", 1)[1]

    def ref(role: str, name_pattern: str) -> str:
        match = re.search(rf'{role} "(?:{name_pattern})[^"]*" \[ref=(e\d+)\]', page)
        assert match, f"{role} /{name_pattern}/ missing"
        return match.group(1)

    if "dashboard.html" in page:
        if "extract heading" in prompt:
            return json.dumps({"action": {"type": "done", "result": "greeting read"}})
        return json.dumps({"action": {"type": "extract", "ref": ref("heading", "Welcome"), "name": "greeting"}})
    if "type textbox 'Email'" not in prompt:
        return json.dumps({"action": {"type": "type", "ref": ref("textbox", "Email"), "text": "alice@example.com"}})
    if "type textbox 'Password'" not in prompt:
        return json.dumps(
            {"action": {"type": "type", "ref": ref("textbox", "Password"), "text": "{{password}}", "sensitive": True}}
        )
    return json.dumps({"action": {"type": "click", "ref": ref("button", "Sign in|Log in")}})


async def test_record_compile_and_replay_standalone(runtime_factory: RuntimeFactory, site_url: str) -> None:
    runtime = runtime_factory()
    claude = mock(runtime, "claude_pro")
    claude.enqueue(*[model_planner] * 12)
    first = await runtime.cache.run(
        GOAL, start_url=f"{site_url}/login.html", params={"email": "alice@example.com"}, secrets={"password": "hunter2"}
    )
    assert first.success, first.error
    assert first.source == "agent"
    assert first.compiled
    assert first.outputs["greeting"] == "Welcome, alice@example.com"
    assert first.llm_calls == len(claude.calls) >= 5

    workflow = runtime.workflows.get(first.workflow or "")
    assert workflow is not None
    assert workflow.llm_calls_per_run == first.llm_calls
    source = await asyncio.to_thread(Path(workflow.script_path).read_text)
    assert "hunter2" not in source
    assert "alice@example.com" in source
    assert {p.name: p.secret for p in workflow.params} == {"email": False, "password": True, "start_url": False}

    # The compiled script is a standalone program: run it with a *different* user, no LLM at all.
    env = {**os.environ, "SUBAGENT_SECRET_PASSWORD": "hunter2"}
    completed = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, workflow.script_path, "--email", "bob@example.com"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert report["ok"]
    assert report["outputs"]["greeting"] == "Welcome, bob@example.com"
    help_run = await asyncio.to_thread(
        subprocess.run, [sys.executable, workflow.script_path, "--help"], capture_output=True, text=True, check=False
    )
    help_text = help_run.stdout
    assert "--email" in help_text
    assert "SUBAGENT_SECRET_PASSWORD" in help_text

    missing = await asyncio.to_thread(
        subprocess.run, [sys.executable, workflow.script_path], capture_output=True, text=True, timeout=60, check=False
    )
    assert missing.returncode == 2
    assert "password" in missing.stdout


async def test_second_run_hits_the_cache_without_spending_quota(runtime_factory: RuntimeFactory, site_url: str) -> None:
    runtime = runtime_factory()
    claude = mock(runtime, "claude_pro")
    claude.enqueue(*[model_planner] * 12)
    params = {"email": "alice@example.com"}
    secrets = {"password": "hunter2"}
    first = await runtime.cache.run(GOAL, start_url=f"{site_url}/login.html", params=params, secrets=secrets)
    calls_after_recording = len(claude.calls)
    quota_after_recording = runtime.quota.status("claude_pro").windows[0].used

    second = await runtime.cache.run(
        GOAL, start_url=f"{site_url}/login.html", params={"email": "carol@example.com"}, secrets=secrets
    )
    assert second.source == "cache"
    assert second.success
    assert second.llm_calls == 0
    assert second.outputs["greeting"] == "Welcome, carol@example.com"
    assert len(claude.calls) == calls_after_recording  # zero model calls
    assert runtime.quota.status("claude_pro").windows[0].used == quota_after_recording  # zero quota
    stored = runtime.workflows.get(first.workflow or "")
    assert stored is not None
    assert stored.runs == 1
    assert stored.llm_calls_saved == first.llm_calls
    hits = [e for e in runtime.bus.history([EventKind.WORKFLOW]) if e.name == "workflow.cache_hit"]
    assert hits
    assert hits[0].data["llm_calls_saved"] == first.llm_calls


async def test_stale_workflow_falls_back_to_the_agent_and_recompiles(
    runtime_factory: RuntimeFactory, site_url: str
) -> None:
    runtime = runtime_factory()
    claude = mock(runtime, "claude_pro")
    claude.enqueue(*[model_planner] * 30)
    secrets = {"password": "hunter2"}
    params = {"email": "alice@example.com"}
    first = await runtime.cache.run(GOAL, start_url=f"{site_url}/login.html", params=params, secrets=secrets)
    assert first.compiled
    # The site is redesigned (same host => same task signature): new ids, test ids and button label.
    redesigned = await runtime.cache.run(GOAL, start_url=f"{site_url}/login_v2.html", params=params, secrets=secrets)
    assert redesigned.source == "agent"
    assert redesigned.success
    assert redesigned.compiled
    assert redesigned.fallback_reason is not None
    assert "compiled workflow failed" in redesigned.fallback_reason
    names = [e.name for e in runtime.bus.history([EventKind.WORKFLOW])]
    assert "workflow.cache_stale" in names
    assert names.count("workflow.compiled") == 2
    refreshed = runtime.workflows.get(first.workflow or "")
    assert refreshed is not None
    assert not refreshed.stale
    third = await runtime.cache.run(GOAL, start_url=f"{site_url}/login_v2.html", params=params, secrets=secrets)
    assert third.source == "cache"
    assert third.success


async def test_recipe_browser_step_uses_the_cache(runtime_factory: RuntimeFactory, site_url: str) -> None:
    from sub_agent_os.orchestrator.recipes import parse_recipe

    runtime = runtime_factory()
    mock(runtime, "claude_pro").enqueue(*[model_planner] * 12)
    recipe = parse_recipe(
        f"""
name: portal
steps:
  - id: login
    kind: browser
    start_url: "{site_url}/login.html"
    goal: "Sign in as {{{{ email }}}} with password {{{{ password }}}} and read the greeting"
    params: {{email: alice@example.com}}
    secrets: {{password: hunter2}}
"""
    )
    first = await runtime.recipes.run(recipe)
    second = await runtime.recipes.run(recipe)
    assert first.ok, first.steps
    assert second.ok, second.steps
    assert first.steps["login"].detail["source"] == "agent"
    assert second.steps["login"].detail["source"] == "cache"
    assert second.steps["login"].detail["llm_calls"] == 0
    assert first.steps["login"].output == second.steps["login"].output
