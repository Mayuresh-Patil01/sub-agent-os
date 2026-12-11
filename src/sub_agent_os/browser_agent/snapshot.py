"""Compact accessibility-tree snapshots with element reference IDs.

A snapshot is a YAML-like outline of what a screen-reader user would perceive,
restricted to interactive elements plus enough context (headings, landmarks,
short text) to plan with - typically a few percent of the page's HTML size::

    Page: Sign in - http://127.0.0.1:8000/login.html
    - heading "Welcome back" [level=1]
    - form "Sign in":
      - textbox "Email" [ref=e1]
      - textbox "Password" [ref=e2]
      - checkbox "Remember me" [ref=e3] [checked=false]
      - button "Sign in" [ref=e4]

Two extraction modes:

* ``cdp`` (Chromium): ``Accessibility.getFullAXTree`` gives the browser's own
  computed roles/names/states; interactive nodes are resolved through
  ``DOM.resolveNode`` and tagged in place.
* ``dom`` (any engine, fallback): an in-page walker computes roles/names with
  ARIA-in-HTML rules and skips visually hidden content.

Refs are stored on the elements themselves under a per-session random attribute
(so pages cannot forge them) and stay stable for an element across snapshots of
the same document. Every page-controlled string is passed through the
prompt-injection sanitizer before it is rendered.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page
from pydantic import BaseModel, Field

from sub_agent_os.browser_agent.sanitize import (
    PromptInjectionSanitizer,
    SanitizationReport,
    truncate_keeping_markers,
)
from sub_agent_os.core.tokens import estimate_text_tokens

SnapshotMode = Literal["auto", "cdp", "dom"]

INTERACTIVE_ROLES = frozenset(
    {
        "button",
        "link",
        "textbox",
        "searchbox",
        "combobox",
        "listbox",
        "option",
        "checkbox",
        "radio",
        "switch",
        "slider",
        "spinbutton",
        "tab",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "treeitem",
    }
)
CONTEXT_ROLES = frozenset(
    {
        "heading",
        "img",
        "navigation",
        "main",
        "form",
        "dialog",
        "alertdialog",
        "alert",
        "status",
        "banner",
        "contentinfo",
        "region",
        "table",
        "list",
        "listitem",
        "row",
        "cell",
        "columnheader",
        "rowheader",
        "paragraph",
        "tabpanel",
        "search",
        "article",
        "complementary",
        "figure",
        "menu",
        "menubar",
        "tablist",
        "toolbar",
        "tree",
        "grid",
    }
)
# Non-interactive nodes that still get refs so their text can be extracted precisely.
EXTRACTABLE_ROLES = frozenset(
    {"heading", "paragraph", "cell", "rowheader", "columnheader", "listitem", "status", "alert", "img"}
)
ADDRESSABLE_ROLES = INTERACTIVE_ROLES | EXTRACTABLE_ROLES
NAME_FROM_CONTENT = frozenset(
    {"heading", "paragraph", "listitem", "cell", "columnheader", "rowheader", "img", "alert", "status"}
)
ROLE_ALIASES = {
    "image": "img",
    "DisclosureTriangle": "button",
    "PopUpButton": "combobox",
    "MenuListOption": "option",
    "ListBoxOption": "option",
}
RENDERED_PROPS = ("checked", "selected", "expanded", "disabled", "required", "invalid", "level")
PROSE_ROLES = frozenset({"text", "paragraph", "heading", "listitem", "cell", "alert", "status"})

HELPERS_JS = r"""
(cfg) => {
  if (window[cfg.ns] && window[cfg.ns].v === 1) return true;
  const ATTRS = ['id','name','type','placeholder','aria-label','data-testid','data-test','data-qa',
                 'href','title','alt','role','for'];
  const esc = (s) => (window.CSS && CSS.escape) ? CSS.escape(s) : String(s).replace(/[^a-zA-Z0-9_-]/g, c => '\\' + c);
  const unique = (sel) => { try { return document.querySelectorAll(sel).length === 1; } catch (e) { return false; } };
  function cssPath(el) {
    if (el.id && unique('#' + esc(el.id))) return '#' + esc(el.id);
    for (const a of ['data-testid','data-test','data-qa','name','aria-label','placeholder']) {
      const v = el.getAttribute(a);
      if (v) {
        const sel = el.tagName.toLowerCase() + '[' + a + '="' + v.replace(/(["\\])/g, '\\$1') + '"]';
        if (unique(sel)) return sel;
      }
    }
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && node !== document.documentElement && parts.length < 8) {
      if (node.id && unique('#' + esc(node.id))) { parts.unshift('#' + esc(node.id)); break; }
      let part = node.tagName.toLowerCase();
      const parent = node.parentElement;
      if (parent) {
        const same = Array.from(parent.children).filter(c => c.tagName === node.tagName);
        if (same.length > 1) part += ':nth-of-type(' + (same.indexOf(node) + 1) + ')';
      }
      parts.unshift(part);
      node = parent;
    }
    return parts.join(' > ');
  }
  function describe(el) {
    const attrs = {};
    for (const a of ATTRS) {
      const v = el.getAttribute(a);
      if (v !== null && v !== '') attrs[a] = String(v).slice(0, 200);
    }
    const text = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 200);
    return { tag: el.tagName.toLowerCase(), attrs, css: cssPath(el), text };
  }
  const state = { v: 1, counter: 0, attr: cfg.attr, describe, cssPath };
  state.tag = (el) => {
    let ref = el.getAttribute(cfg.attr);
    if (!ref) { state.counter += 1; ref = 'e' + state.counter; el.setAttribute(cfg.attr, ref); }
    return ref;
  };
  Object.defineProperty(window, cfg.ns, { value: state, writable: false, configurable: false, enumerable: false });
  return true;
}
"""

TAG_FN = "function(ns) { const H = window[ns]; const d = H.describe(this); d.ref = H.tag(this); return d; }"

# Styled uploaders hide the real <input type=file> (display:none) behind a visible label,
# which removes the input from the accessibility tree. Offer the label as the upload target.
FILE_PROXY_JS = r"""
(cfg) => {
  const H = window[cfg.ns];
  const out = [];
  for (const input of document.querySelectorAll('input[type=file]')) {
    const st = getComputedStyle(input);
    const box = input.getBoundingClientRect();
    if (!(st.display === 'none' || st.visibility === 'hidden' || box.width < 1 || box.height < 1)) continue;
    const label = input.labels && input.labels[0];
    if (!label) continue;
    const lb = label.getBoundingClientRect();
    if (lb.width < 1 || lb.height < 1) continue;
    const d = H.describe(label);
    d.ref = H.tag(label);
    d.name = (label.innerText || label.textContent || '').replace(/\s+/g, ' ').trim() || input.name || 'Upload file';
    out.push(d);
  }
  return out;
}
"""

# Text a sighted user cannot see (off-document, clipped, transparent, microscopic). The AX
# tree exposes it to screen readers, which makes it a favourite prompt-injection hiding place;
# CDP snapshots drop it so they match what the DOM walker (and the user) sees.
HIDDEN_TEXT_JS = r"""
() => {
  const out = new Set();
  const squash = (s) => (s || '').replace(/\s+/g, ' ').trim();
  const nodes = document.body ? document.body.querySelectorAll('*') : [];
  for (const el of nodes) {
    if (out.size > 500) break;
    if (el.querySelector('a,button,input,select,textarea,[role],[tabindex]')) continue;
    const st = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const offDocument = r.right + window.scrollX <= 0 || r.bottom + window.scrollY <= 0;
    const clipped = st.clip === 'rect(0px, 0px, 0px, 0px)' || st.clipPath === 'inset(50%)';
    const invisible = parseFloat(st.opacity) === 0 || (parseFloat(st.fontSize) < 2 && squash(el.textContent));
    if (offDocument || clipped || invisible) {
      const text = squash(el.textContent);
      if (text) out.add(text);
    }
  }
  return Array.from(out);
}
"""

DOM_WALKER_JS = r"""
(opts) => {
  const H = window[opts.ns];
  const INTERACTIVE = new Set(opts.interactive);
  const CONTEXT = new Set(opts.context);
  const FROM_CONTENT = new Set(opts.fromContent);
  const EXTRACTABLE = new Set(opts.extractable);
  let count = 0, truncated = false;
  const squash = (s) => (s || '').replace(/\s+/g, ' ').trim();
  const textOf = (el) => squash(el.innerText || el.textContent || '');
  function implicitRole(el) {
    const t = el.tagName.toLowerCase();
    switch (t) {
      case 'a': return el.hasAttribute('href') ? 'link' : null;
      case 'button': case 'summary': return 'button';
      case 'input': {
        const ty = (el.getAttribute('type') || 'text').toLowerCase();
        if (ty === 'hidden') return null;
        if (['button','submit','reset','image','file'].includes(ty)) return 'button';
        if (ty === 'checkbox') return 'checkbox';
        if (ty === 'radio') return 'radio';
        if (ty === 'range') return 'slider';
        if (ty === 'number') return 'spinbutton';
        if (ty === 'search') return el.hasAttribute('list') ? 'combobox' : 'searchbox';
        return el.hasAttribute('list') ? 'combobox' : 'textbox';
      }
      case 'textarea': return 'textbox';
      case 'select': return (el.multiple || el.size > 1) ? 'listbox' : 'combobox';
      case 'option': return 'option';
      case 'h1': case 'h2': case 'h3': case 'h4': case 'h5': case 'h6': return 'heading';
      case 'img': return el.getAttribute('alt') === '' ? null : 'img';
      case 'nav': return 'navigation';
      case 'main': return 'main';
      case 'form': return 'form';
      case 'dialog': return 'dialog';
      case 'ul': case 'ol': return 'list';
      case 'li': return 'listitem';
      case 'table': return 'table';
      case 'tr': return 'row';
      case 'td': return 'cell';
      case 'th': return 'columnheader';
      case 'p': return 'paragraph';
      case 'header': return 'banner';
      case 'footer': return 'contentinfo';
      case 'aside': return 'complementary';
      case 'article': return 'article';
      case 'section': return (el.hasAttribute('aria-label') || el.hasAttribute('aria-labelledby')) ? 'region' : null;
    }
    if (el.isContentEditable && el.hasAttribute('contenteditable')) return 'textbox';
    return null;
  }
  const roleOf = (el) => (el.getAttribute('role') || '').trim().split(/\s+/)[0] || implicitRole(el);
  function labelText(el) {
    const by = el.getAttribute('aria-labelledby');
    if (by) {
      const t = squash(by.split(/\s+/).map(id => document.getElementById(id)).filter(Boolean).map(textOf).join(' '));
      if (t) return t;
    }
    const al = el.getAttribute('aria-label');
    if (al && al.trim()) return squash(al);
    if (el.labels && el.labels.length) {
      const t = squash(Array.from(el.labels).map(l => {
        const clone = l.cloneNode(true);
        clone.querySelectorAll('input,select,textarea').forEach(n => n.remove());
        return clone.textContent;
      }).join(' '));
      if (t) return t;
    }
    return '';
  }
  function nameOf(el, role) {
    const n = labelText(el);
    if (n) return n;
    const t = el.tagName.toLowerCase();
    if (t === 'input') {
      const ty = (el.type || '').toLowerCase();
      if (['button','submit','reset'].includes(ty)) return el.value || (ty === 'reset' ? 'Reset' : 'Submit');
      if (ty === 'image') return el.alt || 'Submit';
    }
    if (t === 'img') return el.getAttribute('alt') || '';
    if (['button','link','tab','menuitem','option','treeitem','checkbox','radio','switch'].includes(role)) {
      const tx = textOf(el);
      if (tx) return tx;
    }
    return el.getAttribute('title') || el.getAttribute('placeholder') || '';
  }
  function hidden(el) {
    if (el.hidden || el.getAttribute('aria-hidden') === 'true') return true;
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.visibility === 'collapse') return true;
    if (parseFloat(st.opacity) === 0) return true;
    const r = el.getBoundingClientRect();
    if (r.right + window.scrollX <= 0 || r.bottom + window.scrollY <= 0) return true;
    if (st.clip === 'rect(0px, 0px, 0px, 0px)' || st.clipPath === 'inset(50%)') return true;
    if (parseFloat(st.fontSize) < 2 && textOf(el)) return true;
    return false;
  }
  function props(el, role) {
    const p = {};
    if (['checkbox','radio','switch','menuitemcheckbox','menuitemradio'].includes(role)) {
      const aria = el.getAttribute('aria-checked');
      p.checked = aria !== null ? aria : String(!!el.checked);
    }
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') p.disabled = true;
    const exp = el.getAttribute('aria-expanded');
    if (exp !== null) p.expanded = exp === 'true';
    if (el.required || el.getAttribute('aria-required') === 'true') p.required = true;
    if (role === 'heading') {
      const m = /^h([1-6])$/i.exec(el.tagName);
      p.level = m ? Number(m[1]) : Number(el.getAttribute('aria-level') || 2);
    }
    if (el.getAttribute('aria-selected') === 'true' || (role === 'option' && el.selected)) p.selected = true;
    return p;
  }
  function valueOf(el) {
    const t = el.tagName.toLowerCase();
    if (t === 'input') {
      const ty = (el.type || '').toLowerCase();
      if (ty === 'password') return el.value ? '********' : '';
      if (['checkbox','radio','button','submit','reset','image'].includes(ty)) return null;
      if (ty === 'file') return el.files && el.files.length ? Array.from(el.files).map(f => f.name).join(', ') : '';
      return el.value;
    }
    if (t === 'textarea') return el.value;
    if (t === 'select') { const o = el.options[el.selectedIndex]; return o ? o.text : ''; }
    if (el.isContentEditable) return textOf(el);
    return null;
  }
  const SKIP = new Set(['script','style','noscript','template','head','meta','link','svg','canvas','iframe']);
  function walk(el, out, emitText) {
    for (const child of [...el.childNodes, ...(el.shadowRoot ? el.shadowRoot.childNodes : [])]) {
      if (count >= opts.maxNodes) { truncated = true; return; }
      if (child.nodeType === 3) {
        const text = squash(child.textContent);
        if (emitText && opts.includeText && text) { out.push({ role: 'text', name: text }); count++; }
        continue;
      }
      if (child.nodeType !== 1) continue;
      const tag = child.tagName.toLowerCase();
      if (SKIP.has(tag)) continue;
      const isFile = tag === 'input' && (child.type || '').toLowerCase() === 'file';
      if (hidden(child) && !isFile) continue;
      const role = roleOf(child);
      if (role && INTERACTIVE.has(role)) {
        const node = { role, name: nameOf(child, role), ref: H.tag(child), props: props(child, role),
                       value: valueOf(child), desc: H.describe(child), children: [] };
        if (tag === 'select') {
          node.options = Array.from(child.options).slice(0, 30).map(o => [squash(o.text), o.selected]);
        }
        count++;
        out.push(node);
        walk(child, node.children, false);
      } else if (role && CONTEXT.has(role)) {
        const fromContent = FROM_CONTENT.has(role);
        const name = role === 'img' ? (child.getAttribute('alt') || child.getAttribute('aria-label') || '')
                   : fromContent ? textOf(child) : labelText(child);
        const node = { role, name, props: props(child, role), children: [] };
        if (EXTRACTABLE.has(role)) { node.ref = H.tag(child); node.desc = H.describe(child); }
        count++;
        out.push(node);
        walk(child, node.children, !fromContent);
      } else {
        walk(child, out, emitText);
      }
    }
  }
  const roots = [];
  if (document.body) walk(document.body, roots, true);
  return { roots, truncated };
}
"""


class ElementDescriptor(BaseModel):
    """Everything known about a ref: used for acting, self-healing and compiling."""

    ref: str
    role: str
    name: str  # sanitised accessible name: safe to show to a model
    raw_name: str = ""  # unsanitised name: only for exact locators in generated code (via repr)
    tag: str = ""
    attributes: dict[str, str] = Field(default_factory=dict)
    css: str | None = None
    text: str = ""
    nth: int = 0
    value: str | None = None


class PageSnapshot(BaseModel):
    url: str
    title: str
    text: str
    elements: dict[str, ElementDescriptor]
    mode: Literal["cdp", "dom"]
    node_count: int
    truncated: bool
    token_estimate: int
    report: SanitizationReport
    taken_at: float = Field(default_factory=time.time)

    def find(self, *, name: str, role: str | None = None, exact: bool = False) -> ElementDescriptor | None:
        """First element whose accessible name matches (case-insensitive substring unless ``exact``)."""
        wanted = name.strip().lower()
        for element in self.elements.values():
            if role is not None and element.role != role:
                continue
            candidate = element.name.strip().lower()
            if (candidate == wanted) if exact else (wanted in candidate):
                return element
        return None


@dataclass
class _Node:
    role: str
    name: str = ""
    raw_name: str = ""
    value: str | None = None
    props: dict[str, Any] = field(default_factory=dict)
    children: list[_Node] = field(default_factory=list)
    backend_id: int | None = None
    ref: str | None = None
    desc: dict[str, Any] | None = None
    options: list[tuple[str, bool]] | None = None

    @property
    def interactive(self) -> bool:
        return self.role in INTERACTIVE_ROLES

    @property
    def addressable(self) -> bool:
        return self.role in ADDRESSABLE_ROLES


def _ax_value(node: dict[str, Any], key: str) -> Any:
    entry = node.get(key)
    return entry.get("value") if isinstance(entry, dict) else None


def _ax_props(node: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    for prop in node.get("properties", []):
        name = prop.get("name")
        if name not in RENDERED_PROPS:
            continue
        value = (prop.get("value") or {}).get("value")
        flag = name in ("disabled", "required", "selected") and value in (True, "true")
        if flag or (name == "invalid" and value not in (None, False, "false")):
            props[name] = True
        elif name == "expanded" and value is not None:
            props[name] = bool(value)
        elif name in ("checked", "level") and value is not None:
            props[name] = value
    return props


def _cdp_build(nodes: dict[str, dict[str, Any]], node_id: str, include_text: bool, depth: int = 0) -> list[_Node]:
    raw = nodes.get(node_id)
    if raw is None or depth > 400:
        return []

    def children() -> list[_Node]:
        out: list[_Node] = []
        for child_id in raw.get("childIds", []):
            out.extend(_cdp_build(nodes, str(child_id), include_text, depth + 1))
        return out

    if raw.get("ignored"):
        return children()
    role_raw = str(_ax_value(raw, "role") or "")
    role = ROLE_ALIASES.get(role_raw, role_raw)
    name = str(_ax_value(raw, "name") or "").strip()
    if role in INTERACTIVE_ROLES:
        value = _ax_value(raw, "value")
        node = _Node(
            role=role,
            name=name,
            value=str(value) if value not in (None, "") else None,
            props=_ax_props(raw),
            backend_id=raw.get("backendDOMNodeId"),
        )
        kids = [c for c in children() if c.interactive]
        if role == "combobox":  # native <select>: show options inline, no refs needed
            node.options = [(c.name, bool(c.props.get("selected"))) for c in kids if c.role == "option"]
            kids = [c for c in kids if c.role != "option"]
        node.children = kids
        return [node]
    if role == "StaticText":
        return [_Node(role="text", name=name)] if include_text and name else []
    if role in ("InlineTextBox", "LineBreak", "ListMarker"):
        return []
    if role in CONTEXT_ROLES:
        backend = raw.get("backendDOMNodeId") if role in EXTRACTABLE_ROLES else None
        return [_Node(role=role, name=name, props=_ax_props(raw), children=children(), backend_id=backend)]
    return children()


def _drop_hidden_text(nodes: list[_Node], hidden: set[str]) -> list[_Node]:
    kept: list[_Node] = []
    for node in nodes:
        if node.role == "text" and " ".join(node.name.split()) in hidden:
            continue
        node.children = _drop_hidden_text(node.children, hidden)
        kept.append(node)
    return kept


def _postprocess(nodes: list[_Node], parent_name: str = "") -> list[_Node]:
    """Merge text runs, drop text duplicating a neighbour's name, collapse name-from-content."""
    for node in nodes:
        node.children = _postprocess(node.children, node.name)
        if node.role in NAME_FROM_CONTENT and node.children and all(c.role == "text" for c in node.children):
            if not node.name:
                node.name = " ".join(c.name for c in node.children)
            node.children = []
    merged: list[_Node] = []
    for node in nodes:
        if node.role == "text" and merged and merged[-1].role == "text":
            merged[-1].name = f"{merged[-1].name} {node.name}"
        else:
            merged.append(node)
    result: list[_Node] = []
    names = {n.name.strip().lower() for n in merged if n.role != "text" and n.name}
    for node in merged:
        if node.role == "text":
            key = node.name.strip().lower().rstrip(":")
            if not key or key in names or key == parent_name.strip().lower():
                continue
        elif node.role in CONTEXT_ROLES and not node.name and not node.children and node.role != "img":
            continue
        result.append(node)
    return result


def _flatten(nodes: list[_Node]) -> list[_Node]:
    out: list[_Node] = []
    for node in nodes:
        out.append(node)
        out.extend(_flatten(node.children))
    return out


def _from_dom(raw: dict[str, Any]) -> _Node:
    options = raw.get("options")
    return _Node(
        role=str(raw.get("role", "")),
        name=str(raw.get("name") or ""),
        value=raw.get("value") if isinstance(raw.get("value"), str) else None,
        props=dict(raw.get("props") or {}),
        children=[_from_dom(c) for c in raw.get("children", [])],
        ref=raw.get("ref"),
        desc=raw.get("desc"),
        options=[(str(o[0]), bool(o[1])) for o in options] if isinstance(options, list) else None,
    )


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _short_url(href: str, page_url: str) -> str:
    try:
        target, base = urlsplit(href), urlsplit(page_url)
    except ValueError:
        return href[:80]
    if target.netloc and target.netloc != base.netloc:
        return href[:80]
    path = target.path or "/"
    return (path + (f"?{target.query}" if target.query else ""))[:80]


class SnapshotEngine:
    def __init__(
        self,
        sanitizer: PromptInjectionSanitizer,
        *,
        mode: SnapshotMode = "auto",
        max_nodes: int = 400,
        max_name_chars: int = 100,
        include_text: bool = True,
    ) -> None:
        self.sanitizer = sanitizer
        self.mode: SnapshotMode = mode
        self.max_nodes = max_nodes
        self.max_name_chars = max_name_chars
        self.include_text = include_text
        self.namespace = f"__sa_{secrets.token_hex(6)}"
        self.ref_attribute = f"data-sa-{secrets.token_hex(4)}"

    def locator(self, page: Page, ref: str) -> Locator:
        return page.locator(f'[{self.ref_attribute}="{ref}"]')

    async def capture(self, page: Page) -> PageSnapshot:
        await page.evaluate(HELPERS_JS, {"ns": self.namespace, "attr": self.ref_attribute})
        mode: Literal["cdp", "dom"] = "dom"
        roots: list[_Node] | None = None
        truncated = False
        if self.mode in ("auto", "cdp"):
            try:
                roots = await self._cdp_tree(page)
                mode = "cdp"
            except PlaywrightError:
                if self.mode == "cdp":
                    raise
        if roots is None:
            roots, truncated = await self._dom_tree(page)
        roots = _postprocess(roots)
        flat = _flatten(roots)
        if len(flat) > self.max_nodes:
            truncated = True
            roots = self._truncate(roots, self.max_nodes)
            flat = _flatten(roots)
        report = SanitizationReport()
        for node in flat:
            attrs = (node.desc or {}).get("attrs") or {}
            if node.value and attrs.get("type") == "password":
                node.value = "********"
            node.raw_name = node.name
            node.name, report = self._clean(node.name, report)
            if node.value is not None:
                node.value, report = self._clean(node.value, report)
            if node.options:
                cleaned_options = []
                for option_name, selected in node.options:
                    option_name, report = self._clean(option_name, report)
                    cleaned_options.append((option_name, selected))
                node.options = cleaned_options
        elements = self._descriptors(flat)
        title = await page.title()
        url = page.url
        lines = [f"Page: {self._clean(title, report)[0]} - {url}"]
        self._render(roots, lines, 0, url)
        if truncated:
            lines.append(f"... (snapshot truncated at {self.max_nodes} nodes; scroll or extract for more)")
        # Injections split across separate text nodes: scan the joined prose and *report*
        # (never redact the outline itself - juxtaposed benign labels such as "Email" and
        # "Password" must not be mistaken for an attack).
        prose = " ".join(n.raw_name for n in flat if n.role in PROSE_ROLES and n.raw_name)
        joined = self.sanitizer.sanitize(prose, max_chars=len(prose) + 1) if prose else None
        if joined is not None:
            seen = {(f.rule, f.excerpt) for f in report.findings}
            extra = [f for f in joined.report.findings if (f.rule, f.excerpt) not in seen and f.severity >= 0.5]
            if extra:
                report = report.merge(SanitizationReport(findings=extra))
        text = "\n".join(lines)
        limit = self.sanitizer.config.max_chars
        if len(text) > limit:
            text = truncate_keeping_markers(text, limit)
            truncated = True
        return PageSnapshot(
            url=url,
            title=title,
            text=text,
            elements=elements,
            mode=mode,
            node_count=len(flat),
            truncated=truncated,
            token_estimate=estimate_text_tokens(text),
            report=report,
        )

    def _clean(self, text: str, report: SanitizationReport) -> tuple[str, SanitizationReport]:
        if not text:
            return text, report
        result = self.sanitizer.sanitize(text, max_chars=self.max_name_chars)
        if result.report.findings:
            report = report.merge(result.report)
        return result.text, report

    async def _cdp_tree(self, page: Page) -> list[_Node]:
        client = await page.context.new_cdp_session(page)
        try:
            tree = await client.send("Accessibility.getFullAXTree")
            nodes = {str(n["nodeId"]): n for n in tree.get("nodes", [])}
            if not nodes:
                return []
            root_id = next(
                (nid for nid, n in nodes.items() if _ax_value(n, "role") == "RootWebArea"), next(iter(nodes))
            )
            roots = _cdp_build(nodes, root_id, self.include_text)
            hidden = {" ".join(str(t).split()) for t in await page.evaluate(HIDDEN_TEXT_JS)}
            if hidden:
                roots = _drop_hidden_text(roots, hidden)
            interactive = [n for n in _flatten(roots) if n.addressable and n.backend_id is not None]

            async def tag(node: _Node) -> None:
                try:
                    resolved = await client.send("DOM.resolveNode", {"backendNodeId": node.backend_id})
                    object_id = resolved["object"]["objectId"]
                    described = await client.send(
                        "Runtime.callFunctionOn",
                        {
                            "objectId": object_id,
                            "functionDeclaration": TAG_FN,
                            "arguments": [{"value": self.namespace}],
                            "returnByValue": True,
                        },
                    )
                    value = described.get("result", {}).get("value")
                    if isinstance(value, dict):
                        node.ref = str(value.get("ref"))
                        node.desc = value
                except (PlaywrightError, KeyError):
                    node.ref = None

            await asyncio.gather(*(tag(node) for node in interactive))
            seen: set[str] = set()
            for node in interactive:  # two AX nodes can map to one DOM node: keep the first
                if node.ref is not None:
                    if node.ref in seen:
                        node.ref = None
                    else:
                        seen.add(node.ref)
            roots = self._prune_untagged(roots)
            proxies = await page.evaluate(FILE_PROXY_JS, {"ns": self.namespace})
            for proxy in proxies:  # styled uploaders: the visible label stands in for a hidden input
                roots.append(
                    _Node(
                        role="button", name=str(proxy.get("name") or "Upload file"), ref=str(proxy["ref"]), desc=proxy
                    )
                )
            return roots
        finally:
            with contextlib.suppress(PlaywrightError):
                await client.detach()

    def _prune_untagged(self, nodes: list[_Node]) -> list[_Node]:
        kept: list[_Node] = []
        for node in nodes:
            node.children = self._prune_untagged(node.children)
            if node.interactive and node.ref is None:
                kept.extend(node.children)
            else:
                kept.append(node)
        return kept

    async def _dom_tree(self, page: Page) -> tuple[list[_Node], bool]:
        result = await page.evaluate(
            DOM_WALKER_JS,
            {
                "ns": self.namespace,
                "interactive": sorted(INTERACTIVE_ROLES),
                "context": sorted(CONTEXT_ROLES),
                "fromContent": sorted(NAME_FROM_CONTENT),
                "extractable": sorted(EXTRACTABLE_ROLES),
                "maxNodes": self.max_nodes * 2,
                "includeText": self.include_text,
            },
        )
        roots = [_from_dom(raw) for raw in result.get("roots", [])]
        return roots, bool(result.get("truncated"))

    @staticmethod
    def _truncate(nodes: list[_Node], budget: int) -> list[_Node]:
        remaining = [budget]

        def take(items: list[_Node]) -> list[_Node]:
            kept: list[_Node] = []
            for item in items:
                if remaining[0] <= 0:
                    break
                remaining[0] -= 1
                item.children = take(item.children)
                kept.append(item)
            return kept

        return take(nodes)

    def _descriptors(self, flat: list[_Node]) -> dict[str, ElementDescriptor]:
        elements: dict[str, ElementDescriptor] = {}
        seen: Counter[tuple[str, str]] = Counter()
        for node in flat:
            if not node.addressable or node.ref is None or node.ref in elements:
                continue
            desc = node.desc or {}
            key = (node.role, node.name)
            attributes = desc.get("attrs") if isinstance(desc.get("attrs"), dict) else {}
            elements[node.ref] = ElementDescriptor(
                ref=node.ref,
                role=node.role,
                name=node.name,
                raw_name=node.raw_name,
                tag=str(desc.get("tag") or ""),
                attributes={str(k): str(v) for k, v in (attributes or {}).items()},
                css=str(desc["css"]) if desc.get("css") else None,
                text=str(desc.get("text") or "")[:200],
                nth=seen[key],
                value=node.value,
            )
            seen[key] += 1
        return elements

    def _render(self, nodes: list[_Node], lines: list[str], depth: int, page_url: str) -> None:
        indent = "  " * depth
        for node in nodes:
            if node.role == "text":
                lines.append(f"{indent}- text: {_quote(node.name)}")
                continue
            parts = [f"{indent}- {node.role}"]
            if node.name:
                parts.append(f" {_quote(node.name)}")
            if node.ref:
                parts.append(f" [ref={node.ref}]")
            for key in RENDERED_PROPS:
                if key in node.props:
                    value = node.props[key]
                    if key == "expanded" and value is False and node.role in ("combobox", "listbox"):
                        continue
                    parts.append(f" [{key}]" if value is True else f" [{key}={str(value).lower()}]")
            if node.value:
                parts.append(f" value={_quote(node.value)}")
            href = (node.desc or {}).get("attrs", {}).get("href") if node.role == "link" else None
            if href:
                parts.append(f" -> {_short_url(str(href), page_url)}")
            if node.options:
                rendered = ", ".join(f"{name}{'*' if selected else ''}" for name, selected in node.options[:12])
                more = f", +{len(node.options) - 12} more" if len(node.options) > 12 else ""
                parts.append(f" options=[{rendered}{more}]")
            line = "".join(parts)
            if node.children:
                line += ":"
            lines.append(line)
            # options under a combobox/listbox are shown inline unless they are separately tagged
            visible_children = [c for c in node.children if not (node.options and c.role == "option")]
            self._render(visible_children, lines, depth + 1, page_url)
