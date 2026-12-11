"""Web-UI provider driving a (fake) chat site, and the subagent CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from sub_agent_os.cli import main
from sub_agent_os.core.config import ProviderConfig, WebUIAdapterConfig
from sub_agent_os.core.errors import QuotaExhaustedError
from sub_agent_os.core.models import ChatRequest, Message, ToolSpec
from sub_agent_os.gateway.providers.web_ui import WebUIProvider
from sub_agent_os.runtime import Runtime
from tests.conftest import RuntimeFactory, make_settings

RECIPES = Path(__file__).parents[2] / "recipes"


def chat_config(url: str) -> dict[str, Any]:
    return {
        "kind": "web_ui",
        "url": url,
        "timeout_s": 20,
        "settle_ms": 200,
        "selectors": {"limit_banner": ".limit-banner"},
    }


@pytest.mark.browser
@pytest.mark.usefixtures("require_browser")
async def test_web_ui_driver_streams_and_parses_replies(runtime_factory: RuntimeFactory, site_url: str) -> None:
    runtime = runtime_factory()
    session = await runtime.browser_session()
    config = ProviderConfig.model_validate({"display_name": "Chat", "adapter": chat_config(f"{site_url}/chat.html")})
    provider = WebUIProvider("chatgpt_free", config, page_factory=session.new_page)
    reply = await provider.complete(ChatRequest(messages=[Message.user("hello from the test")]))
    assert reply.text() == "Echo: hello from the test"
    tool = await provider.complete(
        ChatRequest(messages=[Message.user("please emit a tool_call")], tools=[ToolSpec(name="lookup")])
    )
    assert tool.tool_calls()[0].arguments == {"q": "weather"}
    await provider.aclose()


@pytest.mark.browser
@pytest.mark.usefixtures("require_browser")
async def test_web_ui_limit_banner_spills_over_to_gemini(tmp_path: Path, site_url: str) -> None:
    settings = make_settings(tmp_path)
    settings.providers["chatgpt_free"].adapter = WebUIAdapterConfig.model_validate(
        chat_config(f"{site_url}/chat.html?limit_after=0")
    )
    runtime = Runtime(settings)  # ChatGPT Free is driven through the shared browser session
    try:
        await _assert_limit_spillover(runtime)
    finally:
        await runtime.aclose()


async def _assert_limit_spillover(runtime: Runtime) -> None:
    assert runtime.providers["chatgpt_free"].transport == "web_ui"
    response = await runtime.router.complete(ChatRequest(messages=[Message.user("Brainstorm names for a bakery")]))
    assert response.provider == "gemini_pro"
    assert response.route is not None
    assert response.route.spillover
    status = runtime.quota.status("chatgpt_free")
    assert status.state.value == "cooldown"
    assert status.cooldown_until is not None
    assert 7000 < status.cooldown_until - runtime.clock.now() <= 7200  # "Try again in 2 hours"
    with pytest.raises(QuotaExhaustedError):
        await runtime.providers["chatgpt_free"].complete(ChatRequest(messages=[Message.user("again")]))


# --------------------------------------------------------------------------- CLI


@pytest.fixture
def cli_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        f"storage: {{data_dir: {tmp_path / 'data'}}}\n"
        f"guardrails: {{workspace_dir: {tmp_path / 'ws'}}}\n"
        "providers: {chatgpt_free: {rate_limit: {min_interval_s: 0}}}\n"
    )
    return path


def run_cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = main(list(args))
    return code, capsys.readouterr().out


def test_cli_route_ask_and_quota(capsys: pytest.CaptureFixture[str], cli_config: Path) -> None:
    code, out = run_cli(capsys, "route", "Refactor the parser and add tests", "--mock", "--config", str(cli_config))
    assert code == 0
    assert out.startswith("coding -> claude_pro")
    assert "* claude_pro" in out
    code, out = run_cli(capsys, "ask", "Brainstorm names for a robot", "--mock", "--json", "--config", str(cli_config))
    assert code == 0
    assert json.loads(out)["provider"] == "chatgpt_free"
    code, out = run_cli(capsys, "quota", "--mock", "--json", "--config", str(cli_config))
    assert code == 0
    assert set(json.loads(out)) == {"claude_pro", "gemini_pro", "chatgpt_free"}


def test_cli_recipes_and_delegation(capsys: pytest.CaptureFixture[str], cli_config: Path, tmp_path: Path) -> None:
    code, out = run_cli(capsys, "recipe", "validate", str(RECIPES / "research_then_build.yaml"))
    assert code == 0
    assert "OK (research-then-build" in out
    code, out = run_cli(
        capsys,
        "recipe",
        "run",
        str(RECIPES / "research_then_build.yaml"),
        "--mock",
        "--json",
        "--config",
        str(cli_config),
        "--input",
        "topic=retry budgets",
    )
    result = json.loads(out)
    assert code == 0
    assert result["status"] == "succeeded"
    assert result["steps"]["research"]["provider"] == "gemini_pro"
    assert result["steps"]["implement"]["provider"] == "claude_pro"
    assert (tmp_path / "ws" / "builds" / "retry_budgets.md").exists()
    code, out = run_cli(capsys, "delegate", "Write a tiny URL shortener", "--mock", "--config", str(cli_config))
    assert code == 0
    assert "synthesis" in out
    code, out = run_cli(capsys, "workflow", "list", "--mock", "--config", str(cli_config))
    assert code == 0
    assert "no compiled workflows" in out


def test_cli_reports_errors_cleanly(capsys: pytest.CaptureFixture[str], tmp_path: Path, cli_config: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nsteps: [{id: a, kind: llm, prompt: '{{ steps.ghost.output }}'}]")
    code = main(["recipe", "validate", str(bad)])
    captured = capsys.readouterr()
    assert code == 1
    assert "does not depend on it" in captured.err
    with pytest.raises(SystemExit, match="key=value"):
        main(
            [
                "recipe",
                "run",
                str(RECIPES / "research_then_build.yaml"),
                "--mock",
                "--config",
                str(cli_config),
                "--input",
                "novalue",
            ]
        )


def test_module_entry_points_exist() -> None:
    import subprocess

    out = subprocess.run(
        [sys.executable, "-m", "sub_agent_os", "--version"], capture_output=True, text=True, check=True
    )
    assert out.stdout.startswith("subagent 0.1.0")
    help_text = subprocess.run(
        [sys.executable, "-m", "sub_agent_os.desktop_mcp", "--help"], capture_output=True, text=True, check=True
    )
    assert "--allow-external" in help_text.stdout
