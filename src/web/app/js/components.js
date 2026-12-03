// Shared UI components: status pills, tiles, search box, job progress, errors.

import { el, api, debounce, companyHref } from "./util.js";

// ------------------------------------------------------------ status pills
// Status colour always comes with an icon shape and a text label.

const STATUS_ICON = { good: "✓", warning: "!", serious: "!", critical: "!", neutral: "–", info: "i" };

export function statusPill(kind, label, opts = {}) {
  return el("span", { class: `status ${kind}${opts.large ? " large" : ""}`, title: opts.title || null },
    el("span", { class: "ico", "aria-hidden": "true" }, el("span", {}, STATUS_ICON[kind] || "")),
    label);
}

const ATTENTION = {
  low: ["good", "Low attention"], moderate: ["warning", "Moderate attention"],
  elevated: ["serious", "Elevated attention"], high: ["critical", "High attention"],
};
export function attentionPill(level, opts) {
  const [kind, label] = ATTENTION[level] || ["neutral", "Not assessed"];
  return statusPill(kind, opts && opts.short ? level || "n/a" : label, opts);
}

const SEVERITY = { high: "critical", medium: "serious", low: "warning", info: "neutral" };
export function severityPill(severity) {
  return statusPill(SEVERITY[severity] || "neutral", severity);
}

const AGENT_STATUS = { ok: ["good", "ok"], partial: ["warning", "partial"],
  unavailable: ["neutral", "unavailable"], error: ["critical", "error"] };
export function agentStatusPill(status) {
  const [kind, label] = AGENT_STATUS[status] || ["neutral", status || "n/a"];
  return statusPill(kind, label);
}

export const AGENT_LABELS = { quantitative_risk: "Quantitative Risk", market: "Market", news: "News" };

// ------------------------------------------------------------ tiles

export function tile(label, value, note, opts = {}) {
  return el("div", { class: "tile" },
    el("div", { class: "label" }, label),
    el("div", { class: "value" + (opts.medium ? " medium" : "") }, value),
    note ? el("div", { class: "note" }, note) : null);
}

/** Delta text coloured by direction x whether up is good; arrow + sign keep it readable without colour. */
export function delta(value, text, upIsGood = true) {
  if (!Number.isFinite(value) || value === 0) return el("span", { class: "delta flat" }, text);
  const good = (value > 0) === upIsGood;
  return el("span", { class: "delta " + (good ? "good" : "bad") }, (value > 0 ? "▲ " : "▼ ") + text);
}

export function meter(percent, kind) {
  const color = { good: "var(--good)", warning: "var(--warning)", serious: "var(--serious)", critical: "var(--critical)" }[kind] || "var(--accent)";
  return el("div", {},
    el("div", { class: "meter", role: "meter", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": percent },
      el("div", { style: { width: `${Math.max(1, Math.min(100, percent))}%`, background: color } })),
    el("div", { class: "meter-scale" }, el("span", {}, "safer"), el("span", {}, "riskier")));
}

export function emptyState(title, text, action) {
  return el("div", { class: "empty" }, el("h3", {}, title), text ? el("p", {}, text) : null, action || null);
}

export function errorPanel(error, onRetry) {
  const e = error || {};
  const candidates = e.candidates || (e.payload && e.payload.error && e.payload.error.candidates) || [];
  return el("section", { class: "panel error-box" },
    el("h2", {}, TITLES[e.code] || "Something went wrong"),
    el("p", {}, e.message || "Unknown error."),
    e.code ? el("p", { class: "code" }, e.code) : null,
    candidates.length ? el("div", {},
      el("p", { class: "ink-2" }, "Did you mean:"),
      el("div", { class: "row" }, candidates.slice(0, 8).map((c) =>
        el("a", { class: "chip", href: companyHref(c.symbol) },
          `${c.symbol}${c.name ? " · " + c.name : ""}${c.exchange ? " (" + c.exchange + ")" : ""}`)))) : null,
    onRetry ? el("div", { class: "row", style: { marginTop: "12px" } },
      el("button", { class: "btn", type: "button", onclick: onRetry }, "Try again")) : null);
}

const TITLES = {
  empty_input: "Enter a company", unknown_company: "Company not found",
  not_a_company: "Not a company", no_financial_data: "No financial data",
  provider_error: "The data provider did not respond", internal_error: "Internal error",
  network: "Server not reachable", not_found: "Not found",
};

// ------------------------------------------------------------ search box

/**
 * Ticker/company search with suggestions from /api/search.
 * Enter on free text opens the company page with that text (the server resolves names).
 */
export function searchBox({ large = false, placeholder = "Search a company or ticker", onPick } = {}) {
  const wrap = el("div", { class: "search" + (large ? " large" : "") });
  const listId = "sugg-" + Math.random().toString(36).slice(2, 8);
  const input = el("input", { type: "search", placeholder, autocomplete: "off", spellcheck: "false",
    role: "combobox", "aria-expanded": "false", "aria-controls": listId, "aria-autocomplete": "list",
    "aria-label": placeholder });
  const list = el("ul", { class: "suggestions", id: listId, role: "listbox", hidden: true });
  const icon = el("span", { class: "search-icon", "aria-hidden": "true" }, searchIcon(large ? 18 : 15));
  wrap.append(icon, input, list);

  let items = [], active = -1, seq = 0;
  const pick = onPick || ((symbol) => { location.hash = companyHref(symbol); });
  const close = () => { list.hidden = true; input.setAttribute("aria-expanded", "false"); active = -1; };
  const go = (value) => {
    value = value.trim();
    if (!value) return;
    close();
    input.value = "";
    input.blur();
    pick(value);
  };
  const render = (message) => {
    list.replaceChildren();
    if (message) list.append(el("li", { class: "hint", role: "presentation" }, message));
    items.forEach((it, i) => {
      list.append(el("li", { role: "option", id: `${listId}-${i}`, "aria-selected": String(i === active),
        onmousedown: (ev) => { ev.preventDefault(); go(it.symbol); } },
        el("span", { class: "sym" }, it.symbol),
        el("span", { class: "nm" }, it.name || ""),
        el("span", { class: "ex" }, it.exchange || "")));
    });
    list.hidden = !items.length && !message;
    input.setAttribute("aria-expanded", String(!list.hidden));
    input.setAttribute("aria-activedescendant", active >= 0 ? `${listId}-${active}` : "");
  };
  const lookup = debounce(async (q) => {
    const mine = ++seq;
    try {
      const res = await api.get("/api/search", { q });
      if (mine !== seq || input.value.trim() !== q) return;
      items = res.results || [];
      active = -1;
      render(items.length ? null : `No listed company matches "${q}". Press Enter to try it anyway.`);
    } catch (e) {
      if (mine === seq) { items = []; render("Search is unavailable right now. Press Enter to open it directly."); }
    }
  }, 250);

  input.addEventListener("input", () => {
    const q = input.value.trim();
    if (q.length < 1) { items = []; close(); return; }
    lookup(q);
  });
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowDown" && items.length) { active = (active + 1) % items.length; render(); ev.preventDefault(); }
    else if (ev.key === "ArrowUp" && items.length) { active = (active - 1 + items.length) % items.length; render(); ev.preventDefault(); }
    else if (ev.key === "Enter") { ev.preventDefault(); go(active >= 0 ? items[active].symbol : input.value); }
    else if (ev.key === "Escape") close();
  });
  input.addEventListener("blur", () => setTimeout(close, 120));
  wrap.focusInput = () => input.focus();
  return wrap;
}

export function searchIcon(size = 15) {
  const ns = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(ns, "svg");
  s.setAttribute("width", size); s.setAttribute("height", size); s.setAttribute("viewBox", "0 0 24 24");
  s.innerHTML = '<circle cx="11" cy="11" r="7" fill="none" stroke="currentColor" stroke-width="2.2"/><path d="M20 20l-4-4" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>';
  return s;
}

// ------------------------------------------------------------ job progress

const STEP_TEXT = {
  resolve: ["Find the company", "Ticker or name lookup"],
  quantitative_risk: ["Quantitative Risk agent", "Statements, ratios, risk flags, distress model"],
  market: ["Market agent", "Share price, volatility, beta, valuation"],
  news: ["News agent", "Recent headlines and their tone"],
  manager: ["Manager", "Combines the agents into one report"],
};

export function jobSteps(job) {
  return el("ol", { class: "steps" }, Object.entries(job.steps).map(([key, step]) => {
    const [what, sub] = STEP_TEXT[key] || [key, ""];
    const glyph = step.state === "done" ? "✓" : step.state === "error" ? "!" : "";
    return el("li", {},
      el("span", { class: "step-ico " + step.state, "aria-hidden": "true" }, glyph),
      el("span", { class: "what" }, what, el("span", { class: "sub" }, sub)),
      el("span", { class: "time" },
        step.state === "done" && step.seconds != null ? `${step.seconds}s`
          : step.state === "running" ? "running" : step.state === "skipped" ? "skipped" : ""));
  }));
}

/** Start a research job and poll it; calls onUpdate(job) until done/error. */
export async function runResearchJob(company, { onUpdate, alive = () => true, interval = 800 }) {
  let job = await api.post("/api/jobs/research", { company });
  onUpdate && onUpdate(job);
  while (alive() && (job.status === "queued" || job.status === "running")) {
    await new Promise((r) => setTimeout(r, interval));
    if (!alive()) break;
    job = await api.get(`/api/jobs/${job.id}`);
    onUpdate && onUpdate(job);
  }
  return job;
}
