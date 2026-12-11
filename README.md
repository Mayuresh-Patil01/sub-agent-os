# sub-agent-os

**A local orchestrator that makes three AI subscriptions work as one team.** It routes every
request to the subscription best at it (Claude Pro for code and precise planning, Gemini Pro for
research and anything multimodal or huge, ChatGPT Free for quick tasks and second opinions),
tracks each plan's quota, and spills over before you hit a wall. Around that router sit a
CDP / accessibility-tree browser agent, a guarded desktop + MCP tool bridge, a compiler that turns
successful agent runs into deterministic scripts (so repeated tasks cost zero quota), and a live
dark-mode control room.

![Dashboard](docs/dashboard.png)

- [What you get](#what-you-get)
- [Architecture](#architecture)
- [Quickstart (offline, mock providers)](#quickstart-offline-mock-providers)
- [Connect your real subscriptions](#connect-your-real-subscriptions)
- [Routing, quotas and spillover](#routing-quotas-and-spillover)
- [Browser agent](#browser-agent)
- [Desktop tools and MCP](#desktop-tools-and-mcp)
- [Workflow compiler](#workflow-compiler)
- [Recipes (YAML / JSON)](#recipes-yaml--json)
- [Dashboard](#dashboard)
- [Security model](#security-model)
- [Development](#development)

## What you get

| Module | What it does |
| --- | --- |
| `gateway/` | Tier-aware async router + local proxy speaking **OpenAI** (`/v1/chat/completions`) and **Anthropic** (`/v1/messages`, `count_tokens`) with SSE streaming. Quota windows that match each plan (5-hour sessions, daily resets, per-minute guards), reservations, provider-reported cooldowns, circuit breakers, SQLite persistence. Adapters: subscription **CLIs** (Claude Code, Gemini CLI, ...), **HTTP APIs** (Anthropic, any OpenAI-compatible endpoint), a **Playwright web-UI driver** on a persistent logged-in profile, and realistic **mocks**. |
| `browser_agent/` | Playwright/CDP controller with persistent profiles or attach-to-running-Chrome, **compact accessibility snapshots with element refs** (a few % of the HTML), actions (`click`, `type`, `select`, `press`, `scroll`, `extract`, `upload`, `navigate`, `wait`), retries, **self-healing** of stale refs, **automatic reconnect**, and **prompt-injection sanitisation** of all page text. |
| `desktop_mcp/` | MCP tool registry with a **three-tier guardrail policy** (`READ_ONLY`, `LOCAL_WRITE`, `EXTERNAL_ACTION`) and confirmation hooks (dashboard, console, MCP elicitation). Workspace-confined file tools, a sandboxed shell (no shell, allow-listed binaries, rlimits), an allow-listed app launcher, an MCP **stdio server** and **client**. |
| `compiler/` | Records the successful steps of an agent run, compiles them into a **standalone Playwright script** (also importable), and caches it by task signature so the next identical task replays with **zero LLM calls**. Stale scripts fall back to the agent and are re-recorded. |
| `orchestrator/` | Async **DAG executor**, a validated **YAML/JSON recipe** language for multi-AI workflows, and automatic **delegation** (plan a goal into typed subtasks, route each to the right subscription). |
| `dashboard/` | FastAPI + WebSocket control room: live quota meters, routing rules, the live delegation graph, routing log, browser/tool actions, compiled workflows and approvals. |

Everything is typed (`mypy --strict`), linted (`ruff`) and covered by **283 tests** that run offline:
mocked providers, a fake subscription CLI, a local website for Playwright, real Chromium
crash/restart scenarios and a real MCP subprocess.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        SDK["OpenAI / Anthropic SDKs<br/>Claude Code, scripts"]
        CLI["subagent CLI"]
        UI["Dashboard (browser)"]
        MCPC["MCP clients<br/>(Claude Desktop, IDEs)"]
    end

    subgraph Core["sub-agent-os (one process)"]
        PROXY["Proxy<br/>/v1/chat/completions<br/>/v1/messages"]
        ROUTER["Tier-aware router<br/>classifier, rules, spillover"]
        QUOTA[("Quota manager<br/>windows, reservations,<br/>cooldowns, SQLite")]
        ORCH["Orchestrator<br/>DAG, recipes, delegation"]
        AGENT["Browser agent<br/>AX snapshots, self-heal,<br/>reconnect, sanitiser"]
        TOOLS["Tool registry<br/>+ guardrails"]
        COMP["Workflow compiler<br/>recorder, codegen, cache"]
        BUS(("Event bus"))
    end

    subgraph Providers["Subscriptions"]
        CLAUDE["Claude Pro<br/>(claude CLI / API)"]
        GEMINI["Gemini Pro<br/>(gemini CLI / API)"]
        GPT["ChatGPT Free<br/>(web UI driver)"]
    end

    SDK --> PROXY --> ROUTER
    CLI --> ORCH
    UI <-- WebSocket --> BUS
    MCPC <-- stdio --> TOOLS
    ORCH --> ROUTER
    ORCH --> AGENT
    ORCH --> TOOLS
    AGENT -- "plans via" --> ROUTER
    AGENT -- "successful steps" --> COMP
    COMP -- "replay, zero LLM" --> AGENT
    ROUTER <--> QUOTA
    ROUTER --> CLAUDE & GEMINI & GPT
    ROUTER & QUOTA & ORCH & AGENT & TOOLS & COMP --> BUS
```

A request's path through the router, including a provider-reported limit:

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Router
    participant Q as Quota manager
    participant CL as Claude Pro
    participant GE as Gemini Pro
    C->>R: POST /v1/chat/completions (model "auto")
    R->>R: classify: coding (code fence, "refactor")
    R->>Q: evaluate candidates [claude, gemini, chatgpt]
    Q-->>R: claude available, gemini available, chatgpt near limit
    R->>Q: reserve 1 request on claude
    R->>CL: complete()
    CL-->>R: "usage limit reached, resets 3:00 PM"
    R->>Q: release reservation, cooldown claude until 15:00
    R->>Q: reserve on gemini
    R->>GE: complete()
    GE-->>R: answer
    R->>Q: commit usage
    R-->>C: 200, x-subagent-provider: gemini_pro, x-subagent-spillover: true
```

Repeated browser tasks stop costing quota:

```mermaid
flowchart LR
    G["Goal + params"] --> S{"Compiled workflow<br/>for this task?"}
    S -- "yes" --> REPLAY["Replay script<br/>(0 LLM calls)"]
    REPLAY -- "ok" --> DONE["Result"]
    REPLAY -- "site changed" --> STALE["Mark stale"]
    S -- "no" --> RUN["LLM agent run<br/>(recording)"]
    STALE --> RUN
    RUN -- "success" --> COMPILE["Compile steps to<br/>Playwright script"] --> DONE
```

## Quickstart (offline, mock providers)

Requires Python 3.11+.

```bash
git clone https://github.com/mayuresh-patil01/sub-agent-os && cd sub-agent-os
```

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[dev]"
```

```bash
playwright install chromium
```

Start the proxy and dashboard with offline mock providers (persona-flavoured, quota-aware, no
network), then open <http://127.0.0.1:8787/> and press **Run demo recipe**:

```bash
subagent serve --mock
```

Talk to it like any OpenAI or Anthropic endpoint:

```bash
curl -s http://127.0.0.1:8787/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Refactor this function and add tests"}]}'
```

```bash
curl -s http://127.0.0.1:8787/v1/messages -H 'content-type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model": "auto", "max_tokens": 512, "messages": [{"role": "user", "content": "Research solid-state batteries with sources"}]}'
```

The response headers say what happened: `x-subagent-provider`, `x-subagent-task`,
`x-subagent-spillover`, `x-subagent-route-reason`.

From code:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="unused")
reply = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Brainstorm names for a cafe"}])
```

Point Claude Code (or any Anthropic SDK) at it so its requests are routed across your plans:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

Other entry points:

```bash
subagent route "Summarise this 300-page PDF" --mock
```

```bash
subagent recipe run recipes/research_then_build.yaml --mock --input topic="retry budgets"
```

```bash
subagent delegate "Build a CLI that summarises PDFs" --mock
```

## Connect your real subscriptions

The default configuration (`src/sub_agent_os/core/default_config.yaml`) uses each plan's own
official tooling. Copy the parts you want to change into your own file and point
`SUBAGENT_CONFIG` (or `--config`) at it; your file is deep-merged over the defaults.

| Subscription | Default adapter | One-time setup |
| --- | --- | --- |
| Claude Pro | `cli`: `claude -p --output-format json` (Claude Code headless mode) | Install Claude Code and log in with your Claude account. |
| Gemini Pro | `cli`: `gemini --output-format json -p "{prompt}"` (Gemini CLI) | Install Gemini CLI and sign in with the Google account that has the plan. |
| ChatGPT Free | `web_ui`: drives chatgpt.com in the persistent browser profile | Run `subagent browser open https://chatgpt.com` once and log in. |

API keys work too (billed separately from consumer plans):

```yaml
providers:
  gemini_pro:
    adapter:
      kind: openai_api
      base_url: https://generativelanguage.googleapis.com/v1beta/openai
      model: gemini-2.5-pro
      api_key_env: GEMINI_API_KEY
  claude_pro:
    adapter: {kind: anthropic_api, model: claude-sonnet-4-5, api_key_env: ANTHROPIC_API_KEY}
```

> **Terms of service.** Automating a consumer chat web UI can conflict with a provider's terms.
> The web-UI driver is selector-configured and off the critical path; prefer the official CLIs or
> APIs where your plan allows them, and check each provider's current terms.

Set `SUBAGENT_PROXY_TOKEN` to require a bearer token (or `x-api-key`) on the proxy and dashboard.

## Routing, quotas and spillover

**Task classification.** Hard signals first: attachments (images, PDFs, video, audio) mean
`multimodal`; more than ~100k tokens means `long_context`; offered tools mean `tool_calling`;
a JSON schema means `structured_output`. Then keyword scoring separates `coding`,
`action_planning`, `research`, `cross_check`, `brainstorm` and `short_utility`. Override it with
`model: "auto:<task>"`, the `x-subagent-task` header, or pin a provider with `claude-pro`,
`gemini-pro` or `chatgpt-free`. Vendor model ids (what SDKs send) are routed automatically.

**Default preferences**

| Task | Order |
| --- | --- |
| coding, structured output, tool calling, action planning, general | Claude Pro, Gemini Pro (ChatGPT Free where capable) |
| research, long context, multimodal | Gemini Pro, Claude Pro (ChatGPT Free for short multimodal) |
| brainstorm, short utility, cross-check | ChatGPT Free, Gemini Pro, Claude Pro |

**Quota windows** model how each plan actually meters usage:

| Kind | Meaning | Example |
| --- | --- | --- |
| `session` | opens at your first request, lasts N seconds | Claude Pro's 5-hour session, ChatGPT Free's message cap |
| `daily` | resets at a local time | Gemini's midnight (Pacific) reset |
| `rolling` | sliding window | 3 requests per minute on ChatGPT Free |

Windows count `requests` or `tokens`. Before dispatch the router **reserves** capacity (a burst of
concurrent requests can never overshoot), then commits the real usage. Candidates are evaluated
for capability (vision, documents, tools, context window), circuit state and quota:

- **near limit** (the request would push usage past `spillover_threshold`, 90% by default): the
  provider moves to the back of the line. Its last bit of headroom stays available for pinned
  requests and for when nothing else can serve. `spillover_threshold: 1.0` means no reserve.
- **exhausted / cooling down**: skipped. When a provider *says* it is out ("usage limit
  reached, resets 3:00 PM", `|1749924000`, "try again in 2 hours", HTTP 429 quota errors), the
  router believes it over its own counters and cools that provider down until the stated time.
- `routing.defer_if_reset_within_s`: wait for an imminent reset instead of spilling to a weaker model.
- Short throttles (`retry-after` within `max_retry_after_s`) are retried on the same provider;
  transient errors retry with backoff and feed a per-provider circuit breaker.
- If nothing can serve, the proxy returns **429** with `retry-after` set to the earliest reset.

ChatGPT Free also gets conservative guards: one request at a time, at least 8 s apart.

### Calibrating quotas

Providers don't publish every limit and change them often, so the defaults are deliberately
conservative estimates. Tune them to what your plans really allow:

```yaml
providers:
  claude_pro:
    spillover_threshold: 0.85
    quotas:
      - {name: session_5h, kind: session, window_s: 18000, limit: 60, unit: requests}
  gemini_pro:
    quotas:
      - {name: daily, kind: daily, reset_time: "00:00", reset_timezone: America/Los_Angeles, limit: 150}
```

Usage persists in `~/.sub-agent-os/quota.sqlite3` (mock runs never touch it). `subagent quota`
prints the live state.

## Browser agent

```text
Page: Sign in - Example Portal - https://portal.example.com/login
- navigation "Main":
  - link "Home" [ref=e1] -> /index.html
- main:
  - heading "Welcome back" [ref=e2] [level=1]
  - form "Sign in":
    - textbox "Email" [ref=e3]
    - textbox "Password" [ref=e4]
    - checkbox "Remember me" [ref=e5] [checked=false]
    - combobox "Plan" [ref=e6] value="Free" options=[Free*, Pro, Team]
    - button "Sign in" [ref=e7]
```

- **Sessions**: a persistent profile (`browser.profile_dir`, logins survive restarts), attach to
  your running Chrome (`browser.cdp_url`, started with `--remote-debugging-port=9222`), or ephemeral.
- **Snapshots**: `cdp` mode reads Chromium's real accessibility tree (`Accessibility.getFullAXTree`)
  and tags elements through `DOM.resolveNode`; `dom` mode is an in-page walker for any engine;
  `auto` picks CDP. Refs live on the elements under a per-session random attribute (pages cannot
  forge them) and stay stable across snapshots of the same document.
- **Self-healing**: if a ref goes stale (re-render), times out, or the browser reconnects, the
  agent re-snapshots and re-finds the element by role, accessible-name similarity and stable
  attributes (`data-testid`, `id`, `name`...). It refuses to "heal" onto an unrelated element.
- **Reconnect**: crashes, closed windows, closed tabs and restarted DevTools endpoints are
  detected, reconnected with backoff, the last URL is restored, and concurrent recoveries
  collapse into one reconnect.
- **Secrets**: pass them as `secrets={"password": ...}` and reference `{{password}}` in goals.
  The planner only ever sees the placeholder; the value is typed at the last moment and is
  masked in snapshots, events, audit logs and recordings.

### Prompt-injection defenses

All page text goes through `PromptInjectionSanitizer` before a model sees it:

1. **Normalisation**: NFKC (fullwidth tricks), stripping of zero-width, bidi and control
   characters, and decoding of Unicode **tag-character "ASCII smuggling"**.
2. **Detection** on a confusable-folded skeleton (Cyrillic/Greek look-alikes): instruction
   overrides, role hijacks, chat-template tokens, forged tool calls, exfiltration requests
   (sentence-bounded, with an explicit destination), local secret files, data-carrying URLs,
   delimiter escapes and encoded blobs. Findings combine into a risk score.
3. **Policy**: `redact` (default), `annotate` or `block`.
4. **Isolation**: page content reaches the planner wrapped as
   `<untrusted_web_content boundary="<random nonce>">`, alongside a safety preamble.
5. **Hidden text**: content a sighted user can't see (off-screen, clipped, transparent) is
   left out of snapshots in both modes.

Detection lowers risk but can't eliminate it. Guardrails on *actions* are the real safety net:
pay, send and delete controls and uploads need confirmation, and there's an optional
`allowed_domains` list for navigation.

## Desktop tools and MCP

| Tool | Level |
| --- | --- |
| `fs_read`, `fs_list`, `fs_search`, `fs_stat` | READ_ONLY |
| `fs_write`, `fs_append`, `fs_mkdir`, `fs_move`, `fs_copy`, `fs_delete` (to `.trash`) | LOCAL_WRITE |
| `shell_run` | per command: `ls`/`git status` read-only, `mkdir`/`git commit` local, `curl`/`git push`/`pip install`/interpreters external |
| `app_launch`, `app_list` | LOCAL_WRITE / READ_ONLY |
| `browser_*` | per action, with sensitive-control escalation |

Levels up to `guardrails.auto_approve_up_to` (default `LOCAL_WRITE`) run immediately; higher
levels wait for a **confirmation hook**: the dashboard's approval queue, a console prompt, or
**MCP elicitation** (the MCP client asks its user). No hook, a timeout, or a crashing hook all
mean *deny*.

Serve the tools to any MCP client over stdio:

```bash
subagent mcp serve --workspace ~/agent-workspace
```

```json
{
  "mcpServers": {
    "sub-agent-os": {"command": "subagent", "args": ["mcp", "serve", "--workspace", "/home/me/agent-workspace"]}
  }
}
```

`import_remote_tools()` does the reverse: it mounts another MCP server's tools into the local
registry under local guardrails. Remote tools default to `EXTERNAL_ACTION` unless you classify them.

## Workflow compiler

A successful agent run is recorded (failed attempts and healing detours dropped, secrets kept as
placeholders), compiled and stored under `~/.sub-agent-os/workflows/`:

```bash
subagent workflow list
```

```bash
SUBAGENT_SECRET_PASSWORD=... python ~/.sub-agent-os/workflows/<slug>/workflow.py --email bob@example.com
```

The generated file is a standalone program (Playwright only; `--help`, `--headed`,
`--user-data-dir`, `--cdp-url`) and an importable module (`run_steps(page, params)`). Each step
uses a fallback chain of locators (test id, role + accessible name, id, placeholder, CSS, text),
waits for the recorded navigation, and fails loudly when the site no longer matches. Every
dynamic value is emitted through `repr()`, so page text can't inject code. The cache keys
workflows by the normalised goal template plus the start host; put variable data in `params`.

## Recipes (YAML / JSON)

```yaml
name: research-then-build
inputs:
  topic: {type: string, default: rate limiting for an LLM proxy}
steps:
  - {id: research, kind: llm, task: research, prompt: "Research {{ inputs.topic }} with sources."}   # Gemini
  - {id: ideas, kind: llm, task: brainstorm, prompt: "Brainstorm angles on {{ inputs.topic }}."}    # ChatGPT, in parallel
  - id: implement                                                                                    # Claude
    kind: llm
    task: coding
    needs: [research, ideas]
    prompt: "Implement {{ inputs.topic }} using {{ steps.research.output }} and {{ steps.ideas.output }}"
  - {id: review, kind: cross_check, target: implement, needs: [implement]}                          # a *different* provider
  - id: save
    kind: tool
    tool: fs_write
    needs: [implement, review]
    args: {path: "builds/out.md", content: "{{ steps.implement.output }}", overwrite: true}
outputs:
  code: "{{ steps.implement.output }}"
```

Step kinds: `llm` (with `task`, `provider`, `output: json` + `json_schema`), `cross_check`,
`tool`, `browser` (goal, start URL, params, secrets; cached), and `workflow`. Every step supports
`needs`, `when`, `retry`, `on_error: continue` and `timeout_s`. Recipes are validated when they
load: ids, dependencies and cycles, plus **template references** (a step can only read
`steps.X` for steps it depends on). Templates render in Jinja's sandbox with strict undefined
variables, and model output is never re-rendered as a template. See `recipes/` for YAML and JSON
examples.

## Dashboard

`subagent serve` hosts it at `/`:

- **Subscription lines**: quota meters per window, with the spillover threshold marked.
- **Delegation graph**: the live DAG, with edges coloured by the provider that produced each
  result, plus a table view.
- **Routing**: the routing rules and a routing log that shows spillovers.
- **Actions and workflows**: browser and tool actions (healing, reconnects, denials) and
  compiled workflows with the LLM calls they saved.
- **Approvals**: waiting approvals for guarded actions.

It works offline, renders all event data as text (never HTML), and rejects requests with a
foreign `Host` (DNS rebinding) or a cross-site `Origin`.

## Security model

- Binds to `127.0.0.1` by default, with an optional bearer token. Host and Origin checks cover
  both HTTP and WebSocket.
- The shell sandbox is **defense in depth, not a hard boundary**: there's no shell, only
  allow-listed executables, refused exec-escape flags (`find -exec`, `git -c`,
  `sort --compress-program`...), workspace-confined path arguments and working directory, a
  scrubbed environment, CPU/memory/file-size limits, and timeouts that kill the process group.
  Run untrusted workloads in a container or VM.
- File tools resolve symlinks and refuse anything outside the workspace; writes are atomic;
  deletes go to `.trash`.
- Uploads are confined to the workspace and always need confirmation.

## Development

```bash
pytest
```

```bash
mypy
```

```bash
ruff check src tests && ruff format --check src tests
```

Browser tests use Playwright's Chromium and skip cleanly where it isn't installed.

```text
src/sub_agent_os/
  core/           models, errors, config (+ default_config.yaml), events, clocks, tokens
  gateway/        classifier, quota, resilience, router, server, translate/, providers/
  browser_agent/  session, snapshot, sanitize, actions, agent, planner, tools
  desktop_mcp/    guardrails, registry, fs_tools, shell, apps, mcp_server, mcp_client
  compiler/       trace, recorder, codegen, store (+ cache executor)
  orchestrator/   dag, templating, recipes, runner, delegate
  dashboard/      state, server, security, static/
  runtime.py      composition root shared by CLI, app and tests
  app.py, cli.py
tests/            unit/ + integration/ + fixtures/ (local site, fake CLI)
recipes/          example YAML/JSON recipes
```
