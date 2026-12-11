// sub-agent-os control room. Plain ES module, no dependencies, works offline.
// Every piece of event data is written with textContent (never innerHTML):
// page text and model output are untrusted.

const params = new URLSearchParams(location.search);
const token = params.get("token");
const authHeaders = token ? { Authorization: `Bearer ${token}` } : {};
const tokenQuery = token ? `?token=${encodeURIComponent(token)}` : "";
const ROUTE_EVENTS = new Set(["route.completed", "route.failed", "route.deferred"]);
const ACTION_EVENTS = new Set(["browser.action", "browser.heal", "browser.reconnected", "browser.disconnected",
  "browser.run_finished", "tool.completed", "tool.denied", "tool.rejected"]);
const MAX_LOG = 120;
const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  meta: {}, providers: [], quotas: {}, rules: [], runs: [], routes: [], actions: [],
  workflows: [], confirmations: [], totals: { requests: 0, spillovers: 0, llm_calls_saved: 0 },
  selectedRun: null, clockOffset: 0,
};

// ------------------------------------------------------------------ helpers

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "style") {
      // custom properties (--meter, --swatch) need setProperty; plain assignment ignores them
      for (const [prop, val] of Object.entries(value)) {
        if (prop.startsWith("--")) node.style.setProperty(prop, val);
        else node.style[prop] = val;
      }
    }
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null) continue;
    if (key === "text") node.textContent = value;
    else if (key === "class") node.setAttribute("class", value);
    else node.setAttribute(key, String(value));
  }
  for (const child of children.flat()) if (child) node.append(child);
  return node;
}

// Static, trusted icon geometry (no data flows into these strings).
const ICONS = {
  check: "M3.5 8.5l3 3 6-7",
  warn: "M8 2.5l6 11H2l6-11zM8 6.5v3.2M8 11.6v.4",
  cross: "M4 4l8 8M12 4l-8 8",
  clock: "M8 2.5a5.5 5.5 0 1 1 0 11 5.5 5.5 0 0 1 0-11zM8 5v3.3l2.2 1.4",
  dot: "M8 5a3 3 0 1 1 0 6 3 3 0 0 1 0-6z",
  ring: "M8 3.5a4.5 4.5 0 1 1 0 9 4.5 4.5 0 0 1 0-9z",
  dash: "M4 8h8",
  heal: "M3 8a5 5 0 0 1 9-3M13 8a5 5 0 0 1-9 3M12 2v3H9M4 14v-3h3",
};

function icon(name, extraClass = "") {
  const node = svg("svg", { viewBox: "0 0 16 16", "aria-hidden": "true", class: extraClass });
  node.append(svg("path", {
    d: ICONS[name], fill: name === "dot" ? "currentColor" : "none", stroke: "currentColor",
    "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round",
  }));
  return node;
}

function providerColor(name) {
  const key = String(name || "").toLowerCase();
  if (key.includes("claude") || key.includes("anthropic")) return "var(--claude)";
  if (key.includes("gemini") || key.includes("google")) return "var(--gemini)";
  if (key.includes("chatgpt") || key.includes("openai") || key.includes("gpt")) return "var(--chatgpt)";
  return "var(--other)";
}

function providerName(name) {
  const provider = state.providers.find((p) => p.name === name);
  return provider ? provider.display_name : name || "local";
}

function swatch(name) {
  return el("span", { class: "swatch", style: { "--swatch": providerColor(name) }, "aria-hidden": "true" });
}

function now() { return Date.now() / 1000 + state.clockOffset; }

function formatDuration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h} h ${m % 60} min`;
  return `${Math.floor(h / 24)} d ${h % 24} h`;
}

function formatClock(ts) {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" });
}

function formatNumber(value) {
  return new Intl.NumberFormat(undefined, { notation: value >= 10000 ? "compact" : "standard" }).format(value);
}

function windowLabel(w) {
  if (w.kind === "daily") return `Daily, resets ${w.reset_time} ${w.reset_timezone || ""}`.trim();
  const s = Number(w.window_s || 0);
  if (w.kind === "session") {
    if (s === 604800) return "Weekly session";
    if (s % 3600 === 0) return `${s / 3600}-hour session`;
    return `${Math.round(s / 60)}-minute session`;
  }
  if (s === 60) return "Per minute";
  if (s === 3600) return "Per hour";
  if (s === 86400) return "Rolling day";
  return `Rolling ${formatDuration(s)}`;
}

const STATE_LABELS = {
  available: ["check", "Available"],
  near_limit: ["warn", "Near limit, spilling over"],
  exhausted: ["cross", "Exhausted"],
  cooldown: ["clock", "Cooling down"],
  circuit_open: ["cross", "Circuit open"],
};

// ------------------------------------------------------------------ rendering

let pending = new Set();
function schedule(...parts) {
  const first = pending.size === 0;
  parts.forEach((p) => pending.add(p));
  if (first) requestAnimationFrame(flush);
}
function flush() {
  const parts = pending;
  pending = new Set();
  if (parts.has("meta")) renderMeta();
  if (parts.has("providers")) renderProviders();
  if (parts.has("confirmations")) renderConfirmations();
  if (parts.has("graph")) renderGraph();
  if (parts.has("rules")) renderRules();
  if (parts.has("routes")) renderRoutes();
  if (parts.has("actions")) renderActions();
  if (parts.has("workflows")) renderWorkflows();
  if (parts.has("totals")) renderTotals();
}

function renderMeta() {
  document.getElementById("proxy-url").textContent = state.meta.proxy_url || "";
  document.getElementById("demo-button").hidden = !state.meta.mock;
}

function renderTotals() {
  const t = state.totals;
  const node = document.getElementById("totals");
  node.replaceChildren(
    el("span", {}, el("strong", { text: formatNumber(t.requests) }), " routed"),
    el("span", {}, el("strong", { text: formatNumber(t.spillovers) }), " spilled over"),
    el("span", {}, el("strong", { text: formatNumber(t.llm_calls_saved) }), " LLM calls saved by compiled workflows"),
  );
}

function meter(provider, status, window) {
  const consumed = window.used + window.reserved;
  const ratio = window.limit ? consumed / window.limit : 0;
  const threshold = status.spillover_threshold;
  const severity = ratio >= 1 ? "critical" : ratio >= threshold ? "warning" : "normal";
  const percent = Math.min(100, ratio * 100);
  const reset = window.resets_at && consumed > 0 ? window.resets_at : null;
  const label = windowLabel(window);
  const unit = window.unit === "tokens" ? " tokens" : "";
  return el("li", {
    class: "meter", "data-severity": severity, role: "meter", "aria-label": label,
    "aria-valuemin": 0, "aria-valuemax": window.limit, "aria-valuenow": consumed,
    "aria-valuetext": `${consumed} of ${window.limit}${unit} used`,
    title: `${label}: ${consumed} of ${window.limit}${unit} used; spillover at ${Math.round(threshold * 100)}%`,
  },
    el("div", { class: "meter-row" },
      el("span", { class: "meter-name", text: label }),
      el("span", { class: "meter-figure", text: `${formatNumber(consumed)} / ${formatNumber(window.limit)}${unit}` })),
    el("div", { class: "meter-track", style: { "--meter": providerColor(provider) } },
      el("div", { class: "meter-fill", "data-full": percent >= 99.5 ? "true" : "false", style: { width: `${percent}%` } }),
      el("div", { class: "meter-threshold", style: { left: `${threshold * 100}%` }, "aria-hidden": "true" })),
    el("div", { class: "meter-foot", "data-reset": reset ?? "",
      text: reset ? `Frees up in ${formatDuration(reset - now())}` : "Idle" }),
  );
}

function renderProviders() {
  const container = document.getElementById("providers");
  const lines = state.providers.map((provider) => {
    const status = state.quotas[provider.name];
    const circuitOpen = provider.circuit && provider.circuit !== "closed";
    const key = circuitOpen ? "circuit_open" : status ? status.state : "available";
    const [iconName, label] = STATE_LABELS[key] || STATE_LABELS.available;
    let stateText = label;
    if (key === "cooldown" && status && status.cooldown_until) {
      stateText = `Cooling down, back in ${formatDuration(status.cooldown_until - now())}`;
    }
    const meters = status ? status.windows.map((w) => meter(provider.name, status, w)) : [];
    return el("article", { class: "line", "aria-label": provider.display_name },
      el("div", { class: "line-head" },
        swatch(provider.name),
        el("h3", { class: "line-name", text: provider.display_name }),
        el("span", { class: "line-role", text: provider.description || "" })),
      el("div", { class: "line-meta" },
        el("span", { class: "state", "data-state": key }, icon(iconName), stateText),
        el("span", { text: `via ${provider.transport}` }),
        el("span", { text: `${formatNumber(provider.context_window)}-token context` })),
      status && status.cooldown_reason && key === "cooldown"
        ? el("p", { class: "meter-foot", text: status.cooldown_reason }) : null,
      el("ul", { class: "meters" }, meters),
    );
  });
  container.replaceChildren(...lines);
}

function renderConfirmations() {
  const section = document.getElementById("confirmations");
  section.hidden = state.confirmations.length === 0;
  section.replaceChildren(...state.confirmations.map((request) => {
    const decide = (approved) => () => sendDecision(request.id, approved);
    return el("div", { class: "approval", role: "alert" },
      icon("warn", "approval-icon"),
      el("div", {},
        el("p", { text: `Approval needed: ${request.summary}` }),
        el("p", { class: "detail", text: `${request.tool} is an ${String(request.level).toLowerCase().replace("_", " ")} requested by ${request.source}.` })),
      el("div", { class: "approval-actions" },
        el("button", { class: "button primary", type: "button", text: "Approve", onclick: decide(true) }),
        el("button", { class: "button", type: "button", text: "Deny", onclick: decide(false) })),
    );
  }));
}

function renderRules() {
  const rows = state.rules.map((rule) => el("tr", {},
    el("th", { scope: "row", text: rule.task.replace(/_/g, " ") }),
    el("td", {}, el("div", { class: "chain" },
      rule.prefer.map((name) => el("span", { class: "chain-item" }, swatch(name), providerName(name))))),
  ));
  document.getElementById("rules").replaceChildren(
    el("thead", {}, el("tr", {}, el("th", { scope: "col", text: "Task" }), el("th", { scope: "col", text: "Preference order" }))),
    el("tbody", {}, rows),
  );
}

function logItem(ts, what, detail) {
  return el("li", {}, el("time", { datetime: new Date(ts * 1000).toISOString(), text: formatClock(ts) }),
    el("div", { class: "what" }, what), detail ? el("div", { class: "detail", text: detail }) : null);
}

function renderRoutes() {
  const list = document.getElementById("routes");
  if (!state.routes.length) {
    list.replaceChildren(el("li", { class: "empty" }, "No requests yet. Point any OpenAI or Anthropic client at the proxy URL above."));
    return;
  }
  list.replaceChildren(...state.routes.slice(-MAX_LOG).reverse().map((r) => {
    if (r.name === "route.failed") {
      return logItem(r.ts, [el("span", { class: "tag bad" }, icon("cross"), "Failed"), el("span", { text: r.task })], r.reason);
    }
    if (r.name === "route.deferred") {
      return logItem(r.ts, [el("span", { class: "tag warn" }, icon("clock"), "Waiting for reset"),
        el("span", { text: `${r.task} on ${providerName(r.provider)}` })], `Wait ${formatDuration(r.wait_s)}`);
    }
    const tokens = (r.input_tokens || 0) + (r.output_tokens || 0);
    const what = [swatch(r.provider), el("strong", { text: providerName(r.provider) }), el("span", { text: r.task.replace(/_/g, " ") })];
    if (r.spillover) what.push(el("span", { class: "tag warn" }, icon("warn"), `Spillover from ${providerName(r.primary)}`));
    what.push(el("span", { class: "muted", text: `${Math.round(r.latency_ms || 0)} ms, ${formatNumber(tokens)} tokens` }));
    return logItem(r.ts, what, r.reason);
  }));
}

function renderActions() {
  const list = document.getElementById("actions");
  if (!state.actions.length) {
    list.replaceChildren(el("li", { class: "empty" }, "No browser or tool actions yet."));
    return;
  }
  list.replaceChildren(...state.actions.slice(-MAX_LOG).reverse().map((a) => {
    if (a.name === "browser.action") {
      const outcome = a.ok ? el("span", { class: "tag ok" }, icon("check"), "Done")
        : el("span", { class: a.denied ? "tag warn" : "tag bad" }, icon(a.denied ? "warn" : "cross"), a.denied ? "Denied" : "Failed");
      const what = [el("strong", { text: a.action }), el("span", { text: a.target || "" }), outcome];
      if (a.healed) what.push(el("span", { class: "tag ok" }, icon("heal"), "Self-healed"));
      if (a.reconnected) what.push(el("span", { class: "tag warn" }, icon("heal"), "Reconnected"));
      return logItem(a.ts, what, a.ok ? a.url : a.error);
    }
    if (a.name === "browser.heal") {
      return logItem(a.ts, [el("span", { class: a.success ? "tag ok" : "tag bad" }, icon("heal"), a.success ? "Healed ref" : "Heal failed"),
        el("span", { text: a.target })], a.success ? `${a.ref} is now ${a.healed_ref}` : null);
    }
    if (a.name === "browser.reconnected" || a.name === "browser.disconnected") {
      return logItem(a.ts, [el("span", { class: a.name === "browser.reconnected" ? "tag ok" : "tag bad" },
        icon(a.name === "browser.reconnected" ? "check" : "cross"), a.name === "browser.reconnected" ? "Browser reconnected" : "Browser disconnected")],
        a.restore_url ? `Restored ${a.restore_url}` : null);
    }
    if (a.name === "browser.run_finished") {
      return logItem(a.ts, [el("span", { class: a.success ? "tag ok" : "tag bad" }, icon(a.success ? "check" : "cross"),
        a.success ? "Browser goal reached" : "Browser goal failed"), el("span", { text: a.goal })],
        `${a.steps} steps, ${a.llm_calls} LLM calls${a.error ? `: ${a.error}` : ""}`);
    }
    const ok = a.name === "tool.completed" && a.ok;
    return logItem(a.ts, [el("strong", { text: a.tool }),
      el("span", { class: ok ? "tag ok" : "tag bad" }, icon(ok ? "check" : "cross"),
        a.name === "tool.denied" ? "Denied" : a.name === "tool.rejected" ? "Not allowed" : ok ? "Done" : "Failed")],
      a.summary || a.reason || a.error);
  }));
}

function renderWorkflows() {
  const table = document.getElementById("workflows");
  if (!state.workflows.length) {
    table.replaceChildren(el("caption", { class: "empty" },
      "Nothing compiled yet. Successful browser runs compile here and replay without spending quota."));
    return;
  }
  const rows = state.workflows.map((w) => el("tr", {},
    el("th", { scope: "row" }, el("div", { text: w.name }), el("div", { class: "meter-foot", text: w.goal })),
    el("td", { class: "num", text: String(w.steps) }),
    el("td", { class: "num", text: String(w.runs) }),
    el("td", { class: "num", text: String(w.llm_calls_saved) }),
    el("td", {}, el("span", { class: w.stale ? "tag bad" : w.last_status === "failed" ? "tag warn" : "tag ok" },
      icon(w.stale ? "cross" : w.last_status === "failed" ? "warn" : "check"),
      w.stale ? "Needs re-recording" : w.last_status ? `Last run ${w.last_status}` : "Ready")),
  ));
  table.replaceChildren(
    el("thead", {}, el("tr", {}, ...["Workflow", "Steps", "Replays", "LLM calls saved", "Status"].map((h, i) =>
      el("th", { scope: "col", class: i && i < 4 ? "num" : null, text: h })))),
    el("tbody", {}, rows),
  );
}

// ------------------------------------------------------------------ delegation graph

const NODE_W = 176, NODE_H = 66, GAP_X = 72, GAP_Y = 18, PAD = 8;
const NODE_STATUS = {
  pending: ["ring", "neutral", "Waiting"],
  running: ["dot", "active", "Running"],
  succeeded: ["check", "good", "Done"],
  failed: ["cross", "critical", "Failed"],
  skipped: ["dash", "neutral", "Skipped"],
};

function layout(nodes) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const depth = new Map();
  const visit = (id, trail = new Set()) => {
    if (depth.has(id)) return depth.get(id);
    if (trail.has(id)) return 0;
    trail.add(id);
    const deps = (byId.get(id)?.needs || []).filter((d) => byId.has(d));
    const value = deps.length ? 1 + Math.max(...deps.map((d) => visit(d, trail))) : 0;
    depth.set(id, value);
    return value;
  };
  nodes.forEach((n) => visit(n.id));
  const columns = [];
  nodes.forEach((n) => { (columns[depth.get(n.id)] ||= []).push(n); });
  const tallest = Math.max(1, ...columns.map((c) => c.length));
  const height = PAD * 2 + tallest * NODE_H + (tallest - 1) * GAP_Y;
  const positions = new Map();
  columns.forEach((column, col) => {
    const used = column.length * NODE_H + (column.length - 1) * GAP_Y;
    const top = PAD + (height - PAD * 2 - used) / 2;
    column.forEach((node, row) => positions.set(node.id, { x: PAD + col * (NODE_W + GAP_X), y: top + row * (NODE_H + GAP_Y) }));
  });
  return { positions, width: PAD * 2 + columns.length * NODE_W + (columns.length - 1) * GAP_X, height };
}

function renderGraph() {
  const container = document.getElementById("graph");
  const tabs = document.getElementById("run-tabs");
  const table = document.getElementById("graph-table");
  if (!state.runs.length) {
    tabs.replaceChildren();
    table.replaceChildren();
    const hint = state.meta.mock
      ? [" or press ", el("strong", { text: "Run demo recipe" }), "."]
      : ["."];
    container.replaceChildren(el("p", { class: "empty" }, "No runs yet. Start one with ",
      el("code", { text: "subagent recipe run recipes/research_then_build.yaml" }), ...hint));
    return;
  }
  if (!state.runs.some((r) => r.run_id === state.selectedRun)) state.selectedRun = state.runs[0].run_id;
  const run = state.runs.find((r) => r.run_id === state.selectedRun);
  tabs.replaceChildren(...state.runs.slice(0, 6).map((r) => {
    const [iconName, cls] = r.status === "running" ? ["dot", "active"] : r.status === "succeeded" ? ["check", "good"] : ["cross", "critical"];
    return el("button", { class: "run-tab", role: "tab", type: "button", "aria-selected": r.run_id === state.selectedRun ? "true" : "false",
      onclick: () => { state.selectedRun = r.run_id; schedule("graph"); } }, icon(iconName, `node-icon ${cls}`), r.name);
  }));

  const nodes = run.nodes;
  const { positions, width, height } = layout(nodes);
  const counts = {};
  nodes.forEach((n) => { counts[n.status] = (counts[n.status] || 0) + 1; });
  const summary = Object.entries(counts).map(([k, v]) => `${v} ${NODE_STATUS[k]?.[2].toLowerCase() || k}`).join(", ");
  const canvas = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `${run.name}: ${nodes.length} steps, ${summary}` });

  const edges = svg("g");
  nodes.forEach((node) => {
    const to = positions.get(node.id);
    (node.needs || []).forEach((dep) => {
      const from = positions.get(dep);
      if (!from || !to) return;
      const source = nodes.find((n) => n.id === dep);
      const x1 = from.x + NODE_W, y1 = from.y + NODE_H / 2, x2 = to.x, y2 = to.y + NODE_H / 2;
      const bend = GAP_X / 2;
      const handled = source && source.provider && source.status === "succeeded";
      const flowing = node.status === "running";
      edges.append(svg("path", {
        d: `M${x1} ${y1} C${x1 + bend} ${y1} ${x2 - bend} ${y2} ${x2} ${y2}`,
        class: `edge ${handled ? "" : "idle"} ${flowing ? "flowing" : ""}`.trim(),
        stroke: handled ? providerColor(source.provider) : null,
      }));
    });
  });
  canvas.append(edges);

  nodes.forEach((node) => {
    const pos = positions.get(node.id);
    const [iconName, cls, label] = NODE_STATUS[node.status] || NODE_STATUS.pending;
    const who = node.provider ? providerName(node.provider)
      : node.meta && node.meta.task ? `auto (${node.meta.task.replace(/_/g, " ")})` : node.kind;
    const statusText = node.duration_ms != null && node.status !== "pending" && node.status !== "running"
      ? `${label}, ${(node.duration_ms / 1000).toFixed(1)} s` : label;
    const group = svg("g", { class: "node", "data-status": node.status, transform: `translate(${pos.x} ${pos.y})` });
    group.append(
      svg("title", { text: node.error || node.skip_reason || node.preview || node.label }),
      svg("rect", { class: "node-box", width: NODE_W, height: NODE_H, rx: 6 }),
      svg("rect", { x: 0, y: 0, width: 4, height: NODE_H, rx: 2, fill: node.provider ? providerColor(node.provider) : "var(--baseline)" }),
      svg("text", { class: "node-label", x: 14, y: 21, text: node.label.length > 20 ? `${node.label.slice(0, 19)}…` : node.label }),
      svg("text", { class: "node-sub", x: 14, y: 38, text: who.length > 24 ? `${who.slice(0, 23)}…` : who }),
    );
    const statusIcon = icon(iconName, `node-icon ${cls}`);
    statusIcon.setAttribute("x", 13); statusIcon.setAttribute("y", 46);
    statusIcon.setAttribute("width", 12); statusIcon.setAttribute("height", 12);
    group.append(statusIcon, svg("text", { class: "node-status", x: 30, y: 56, text: statusText }));
    canvas.append(group);
  });
  const verb = { running: "is running", succeeded: "succeeded", failed: "failed" }[run.status] || run.status;
  container.replaceChildren(canvas, el("p", { class: "run-summary",
    text: `${run.name} ${verb}: ${nodes.length} steps, ${summary}.` }));

  table.replaceChildren(
    el("thead", {}, el("tr", {}, ...["Step", "Needs", "Status", "Handled by", "Result"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, nodes.map((n) => el("tr", {},
      el("th", { scope: "row", text: n.label }),
      el("td", { text: (n.needs || []).join(", ") || "none" }),
      el("td", { text: NODE_STATUS[n.status]?.[2] || n.status }),
      el("td", { text: n.provider ? providerName(n.provider) : "" }),
      el("td", { text: n.error || n.skip_reason || n.preview || "" }))),
    ),
  );
}

// ------------------------------------------------------------------ state reduction

function applyState(snapshot) {
  state.meta = snapshot.meta;
  state.clockOffset = snapshot.meta.server_time - Date.now() / 1000;
  state.providers = snapshot.providers;
  state.quotas = snapshot.quotas;
  state.rules = snapshot.rules;
  state.runs = snapshot.runs;
  state.routes = snapshot.routes;
  state.actions = [...snapshot.browser, ...snapshot.tools].filter((a) => ACTION_EVENTS.has(a.name)).sort((a, b) => a.seq - b.seq);
  state.workflows = snapshot.workflows;
  state.confirmations = snapshot.confirmations;
  state.totals = snapshot.totals;
  schedule("meta", "providers", "confirmations", "graph", "rules", "routes", "actions", "workflows", "totals");
}

function applyDag(event) {
  const data = event.data;
  if (event.name === "dag.run_started") {
    state.runs.unshift({ run_id: data.run_id, name: data.name, meta: data.meta || {}, status: "running", started_at: event.ts,
      nodes: (data.nodes || []).map((n) => ({ ...n, status: "pending", provider: null, preview: null, error: null })) });
    state.runs = state.runs.slice(0, 8);
    state.selectedRun = data.run_id;
  } else {
    const run = state.runs.find((r) => r.run_id === data.run_id);
    if (!run) return;
    if (event.name === "dag.node_updated") {
      const node = run.nodes.find((n) => n.id === data.node_id);
      if (node) Object.assign(node, { status: data.status, provider: data.provider, error: data.error,
        skip_reason: data.skip_reason, preview: data.preview, duration_ms: data.duration_ms, detail: data.detail });
    } else if (event.name === "dag.run_finished") {
      run.status = data.status;
    }
  }
  schedule("graph");
}

let workflowRefresh = null;
function applyEvent(event) {
  const flat = { seq: event.seq, name: event.name, ts: event.ts, ...event.data };
  switch (event.kind) {
    case "quota":
      state.quotas[event.data.provider] = event.data.status;
      schedule("providers");
      break;
    case "route":
      if (ROUTE_EVENTS.has(event.name)) {
        state.routes.push(flat);
        state.routes = state.routes.slice(-MAX_LOG);
        if (event.name === "route.completed") {
          state.totals.requests += 1;
          if (event.data.spillover) state.totals.spillovers += 1;
        }
        schedule("routes", "totals");
      }
      break;
    case "dag":
      applyDag(event);
      break;
    case "browser":
    case "tool":
      if (ACTION_EVENTS.has(event.name)) {
        state.actions.push(flat);
        state.actions = state.actions.slice(-MAX_LOG);
        schedule("actions");
      }
      break;
    case "workflow":
      clearTimeout(workflowRefresh);
      workflowRefresh = setTimeout(refreshState, 250);
      break;
    case "confirmation":
      if (event.name === "confirmation.requested") state.confirmations.push(event.data.request);
      else state.confirmations = state.confirmations.filter((c) => c.id !== event.data.id);
      schedule("confirmations");
      break;
    default:
      break;
  }
}

// ------------------------------------------------------------------ transport

let socket = null;
let retryDelay = 1000;

function setConnection(kind, text) {
  const node = document.getElementById("connection");
  node.dataset.state = kind;
  node.querySelector(".connection-text").textContent = text;
}

async function refreshState() {
  try {
    const response = await fetch(`/api/state${tokenQuery}`, { headers: authHeaders });
    if (response.ok) applyState(await response.json());
  } catch (error) {
    console.warn("state refresh failed", error);
  }
}

function sendDecision(id, approved) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "confirm", id, approved }));
  } else {
    fetch(`/api/confirmations/${encodeURIComponent(id)}${tokenQuery}`, {
      method: "POST", headers: { "Content-Type": "application/json", ...authHeaders }, body: JSON.stringify({ approved }),
    });
  }
  state.confirmations = state.confirmations.filter((c) => c.id !== id);
  schedule("confirmations");
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/ws${tokenQuery}`);
  socket.addEventListener("open", () => { retryDelay = 1000; setConnection("live", "Live"); });
  socket.addEventListener("message", (message) => {
    const payload = JSON.parse(message.data);
    if (payload.type === "state") applyState(payload.state);
    else if (payload.type === "event") applyEvent(payload.event);
    else if (payload.type === "quotas") {
      state.quotas = payload.quotas;
      state.clockOffset = payload.server_time - Date.now() / 1000;
      schedule("providers");
    }
  });
  socket.addEventListener("close", () => {
    setConnection("offline", `Reconnecting in ${Math.round(retryDelay / 1000)} s`);
    setTimeout(connect, retryDelay);
    retryDelay = Math.min(retryDelay * 2, 15000);
  });
}

document.getElementById("demo-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    await fetch(`/api/demo${tokenQuery}`, { method: "POST", headers: authHeaders });
  } finally {
    setTimeout(() => { button.disabled = false; }, 1500);
  }
});

// Countdowns tick locally between quota refreshes.
setInterval(() => {
  document.querySelectorAll(".meter-foot[data-reset]").forEach((node) => {
    const reset = Number(node.dataset.reset);
    if (reset) node.textContent = `Frees up in ${formatDuration(reset - now())}`;
  });
}, 1000);

refreshState().then(connect);
