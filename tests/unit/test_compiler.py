"""Recorder -> codegen -> store, without a browser."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from sub_agent_os.browser_agent.actions import (
    ActionResult,
    ClickAction,
    DoneAction,
    ExtractAction,
    NavigateAction,
    TypeAction,
)
from sub_agent_os.browser_agent.snapshot import ElementDescriptor
from sub_agent_os.compiler import WorkflowCompiler, WorkflowRecorder, WorkflowStore, locator_candidates, task_signature
from sub_agent_os.compiler.trace import StepKind, WorkflowTrace, fill_placeholders, path_url
from sub_agent_os.core.errors import CompilerError
from sub_agent_os.core.models import ActionLevel
from sub_agent_os.desktop_mcp.registry import ToolResult

BASE = "http://127.0.0.1:9/login.html"


def element(ref: str, role: str, name: str, **attrs: str) -> ElementDescriptor:
    return ElementDescriptor(
        ref=ref,
        role=role,
        name=name,
        raw_name=name,
        tag=attrs.pop("tag", "input"),
        attributes=attrs,
        css=f"#{attrs.get('id', ref)}",
    )


def ok(
    action: object,
    el: ElementDescriptor | None = None,
    before: str = BASE,
    after: str = BASE,
    output: str | None = None,
) -> ActionResult:
    return ActionResult.model_validate(
        {"action": action, "ok": True, "element": el, "url_before": before, "url_after": after, "output": output}
    )


def recorded_trace() -> tuple[WorkflowRecorder, WorkflowTrace]:
    recorder = WorkflowRecorder()
    recorder.start(
        name="login flow",
        goal="Sign in and read the greeting",
        start_url=BASE,
        params={"email": "alice@example.com", "password": "hunter2"},
        secret_names=["password"],
    )
    email = element("e1", "textbox", "Email", id="email", placeholder="you@example.com")
    password = element("e2", "textbox", "Password", id="password")
    button = element("e3", "button", 'Sign "in"', id="go", tag="button")
    greeting = element("e4", "heading", "Welcome", tag="h1")
    recorder.record_action(ok(NavigateAction(url=BASE)))
    recorder.record_action(ok(TypeAction(ref="e1", text="alice@example.com"), email))
    recorder.record_action(ok(TypeAction(ref="e2", text="{{password}}", sensitive=True), password))
    recorder.record_action(ActionResult(action=ClickAction(ref="e9"), ok=False, error="stale"))  # dropped
    recorder.record_action(ok(ClickAction(ref="e3"), button, after="http://127.0.0.1:9/dashboard.html?user=x"))
    recorder.record_action(ok(ExtractAction(ref="e4", name="greeting"), greeting, output="Welcome, alice"))
    recorder.record_action(ok(DoneAction(result="done")))
    recorder.record_tool(
        "fs_write",
        {"path": "out/{x}.txt", "content": "alice@example.com"},
        ToolResult(content=[]),
        ActionLevel.LOCAL_WRITE,
    )
    trace = recorder.finish(success=True, llm_calls=6)
    assert trace is not None
    return recorder, trace


def test_recorder_keeps_successful_steps_and_parameterises() -> None:
    recorder, trace = recorded_trace()
    assert trace is not None
    assert not recorder.active
    kinds = [step.kind for step in trace.steps]
    assert kinds == [StepKind.NAVIGATE, StepKind.TYPE, StepKind.TYPE, StepKind.CLICK, StepKind.EXTRACT, StepKind.TOOL]
    steps = trace.steps
    assert steps[0].value == "{{start_url}}"  # the start URL is a parameter of every recording
    assert steps[1].value == "{{email}}"
    assert steps[2].value == "{{password}}"
    assert steps[3].expect_url == "http://127.0.0.1:9/dashboard.html"
    assert steps[5].tool_args["content"] == "{{email}}"
    params = {p.name: p for p in trace.params}
    assert params["email"].default == "alice@example.com"
    assert not params["email"].secret
    assert params["password"].secret
    assert params["password"].default is None
    assert trace.outputs == ["greeting"]
    assert trace.llm_calls == 6


def test_literal_secrets_are_never_recorded() -> None:
    recorder = WorkflowRecorder()
    recorder.start(name="n", goal="g")
    recorder.record_action(ok(TypeAction(ref="e1", text="s3cr3t!", sensitive=True), element("e1", "textbox", "Pin")))
    trace = recorder.finish(success=True)
    assert trace is not None
    assert trace.steps[0].value == "{{secret_1}}"
    assert trace.params[0].secret
    assert "s3cr3t" not in trace.model_dump_json()


def test_failed_runs_produce_no_trace() -> None:
    recorder = WorkflowRecorder()
    recorder.start(name="n", goal="g")
    recorder.record_action(ok(NavigateAction(url=BASE)))
    assert recorder.finish(success=False) is None


def test_locator_chain_prefers_semantic_then_structural() -> None:
    el = element("e1", "button", "Save", id="save-btn", tag="button", **{"data-testid": "save"})
    chain = [(c.by, c.value) for c in locator_candidates(el)]
    assert chain[0] == ("test_id", "save")
    assert chain[1] == ("role", "Save")
    assert ("css", "#save-btn") in chain
    upload = [c.by for c in locator_candidates(element("e2", "button", "Resume", id="resume"), prefer_css=True)]
    assert upload[0] == "css"
    weird = locator_candidates(element("e3", "textbox", "x", id='1 odd"id'))
    assert any(c.value == '[id="1 odd\\"id"]' for c in weird)


def test_codegen_produces_valid_safe_python() -> None:
    _, trace = recorded_trace()
    source = WorkflowCompiler().compile(trace)
    ast.parse(source)
    assert "async def run_steps(" in source
    assert "def main(" in source
    assert "hunter2" not in source  # secrets never compiled in
    assert "params['email']" not in source
    assert "_fill('{{email}}', params)" in source
    assert "from sub_agent_os.desktop_mcp.standalone import call_tool" in source


def test_codegen_neutralises_hostile_page_text() -> None:
    recorder = WorkflowRecorder()
    hostile = 'Pay"""\n__import__("os").system("rm -rf ~")  #   bye'
    recorder.start(name='evil"""\nname', goal="goal\nwith newline ")
    recorder.record_action(ok(ClickAction(ref="e1"), element("e1", "button", hostile, tag="button", id="x")))
    trace = recorder.finish(success=True)
    assert trace is not None
    source = WorkflowCompiler().compile(trace)
    tree = ast.parse(source)
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "__import__"
    ]
    assert calls == []  # the payload stayed inside a string literal
    assert repr(hostile) in source


def test_compiler_rejects_empty_trace() -> None:
    with pytest.raises(CompilerError):
        WorkflowCompiler().compile(WorkflowTrace(name="n", goal="g"))


def test_store_index_lookup_runs_and_staleness(tmp_path: Path) -> None:
    _, trace = recorded_trace()
    store = WorkflowStore(tmp_path / "wf")
    saved = store.save(trace, WorkflowCompiler().compile(trace))
    assert Path(saved.script_path).exists()
    assert saved.slug == "login-flow"
    assert store.find(goal="  sign IN and read the greeting ", start_url="http://127.0.0.1:9/other") is not None
    assert store.find(goal="something else", start_url=BASE) is None
    assert store.record_run("login flow", ok=True).llm_calls_saved == 6
    assert store.record_run("login-flow", ok=False).failures == 1
    store.mark_stale("login flow", "site changed")
    assert store.find(goal="Sign in and read the greeting", start_url=BASE) is None
    assert store.load_trace("login flow").name == "login flow"
    resaved = store.save(trace, "print('x')\n")
    assert not resaved.stale
    assert len(store.list()) == 1
    assert store.delete("login flow")
    assert store.list() == []


def test_signatures_and_placeholders() -> None:
    assert task_signature("Do  THE thing", "https://a.com/x") == task_signature("do the thing", "https://a.com/y")
    assert task_signature("do it", "https://a.com") != task_signature("do it", "https://b.com")
    assert fill_placeholders("hi {{ name }} {{other}}", {"name": "bo"}) == "hi bo {{other}}"
    assert path_url("https://h.com/p/q?x=1#f") == "https://h.com/p/q"
