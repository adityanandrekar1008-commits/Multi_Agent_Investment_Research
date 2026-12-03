// Company page: latest saved research report (or a new research job with live
// agent progress), shown in tabs. Also used for saved reports (#/report/<id>).

import {
  el, api, ago, dateTime, shortDate, monthYear, pct, signedPct, pts, times, num, signed, money,
  compact, toast, companyHref, safeUrl, hoursSince, isNum,
} from "../util.js";
import {
  attentionPill, severityPill, agentStatusPill, statusPill, tile, delta, meter, errorPanel,
  emptyState, jobSteps, runResearchJob, AGENT_LABELS,
} from "../components.js";
import { lineChart, columnChart, barRows, chartBlock } from "../charts.js";

const BENCHMARKS = { "^GSPC": "S&P 500", "^NSEI": "Nifty 50", "^BSESN": "Sensex" };
const benchName = (s) => BENCHMARKS[s] || s || "the index";

const RATIOS = [
  ["net_income_margin", "Net margin", "pct", true],
  ["operating_margin", "Operating margin", "pct", true],
  ["debt_to_assets", "Debt / assets", "pct", false],
  ["debt_to_equity", "Debt / equity", "x", false],
  ["current_ratio", "Current ratio", "x", true],
];
const fmtRatio = (v, kind) => (kind === "pct" ? pct(v) : times(v));

// ------------------------------------------------------------ entry points

export async function companyPage(view, ctx, input) {
  const tab = ctx.params.get("tab") || "overview";
  const forceRefresh = ctx.params.get("refresh") === "1";
  ctx.setTitle(input);
  view.append(el("section", { class: "panel progress-panel" },
    el("div", { class: "row" }, el("span", { class: "spinner" }), ` Loading ${input}…`)));
  let latest = null;
  if (!forceRefresh) {
    try {
      latest = await api.get("/api/reports/latest", { symbol: input, kind: "research" });
    } catch (e) {
      if (e.status !== 404 && e.code !== "not_found") console.warn(e);
    }
  }
  if (!ctx.alive()) return;
  if (latest) {
    renderReport(view, ctx, { research: latest.payload, meta: latest, tab });
  } else {
    await runAndRender(view, ctx, input, tab, null);
  }
}

export async function reportPage(view, ctx, id) {
  let found;
  try {
    found = await api.get(`/api/reports/${id}`);
  } catch (e) {
    view.append(errorPanel(e));
    return;
  }
  if (!ctx.alive()) return;
  const tab = ctx.params.get("tab") || (found.kind === "research" ? "overview" : "financials");
  renderReport(view, ctx, {
    research: found.kind === "research" ? found.payload : null,
    analysis: found.kind === "analysis" ? found.payload : null,
    meta: found, tab, saved: true,
  });
}

// ------------------------------------------------------------ research job

async function runAndRender(view, ctx, input, tab, previous) {
  let bar = null, progress = null, stepsBox = null;
  if (previous) {
    bar = el("div", { class: "refresh-bar no-print", role: "status" }, el("span", { class: "spinner" }),
      el("span", {}, "Running the agents again…"));
    view.querySelector(".report-body")?.classList.add("stale");
    view.prepend(bar);
  } else {
    stepsBox = el("div");
    progress = el("section", { class: "panel progress-panel", role: "status", "aria-live": "polite" },
      el("h2", {}, `Researching ${input}`),
      el("p", { class: "lede" }, "Statements, share prices and news are downloaded now; this usually takes 10–40 seconds."),
      stepsBox);
    view.replaceChildren(progress);
  }
  let job;
  try {
    job = await runResearchJob(input, {
      alive: ctx.alive,
      onUpdate: (j) => {
        if (!ctx.alive()) return;
        if (stepsBox) {
          stepsBox.replaceChildren(jobSteps(j),
            el("p", { class: "muted small", style: { marginTop: "10px" } }, `${j.elapsed ?? 0}s elapsed`));
          if (j.name) progress.querySelector("h2").textContent = `Researching ${j.name} (${j.symbol})`;
        } else if (bar) {
          const done = Object.values(j.steps).filter((s) => s.state === "done").length;
          bar.lastChild.textContent = `Running the agents again… ${done} of 5 steps done, ${j.elapsed ?? 0}s`;
        }
      },
    });
  } catch (e) {
    if (!ctx.alive()) return;
    bar?.remove();
    view.querySelector(".report-body")?.classList.remove("stale");
    if (previous) { toast(e.message); return; }
    view.replaceChildren(errorPanel(e, () => runAndRender(view, ctx, input, tab, null)));
    return;
  }
  if (!ctx.alive()) return;
  if (job.status !== "done") {
    bar?.remove();
    view.querySelector(".report-body")?.classList.remove("stale");
    if (previous) { toast(job.error ? job.error.message : "The refresh failed."); return; }
    view.replaceChildren(errorPanel(job.error, () => runAndRender(view, ctx, input, tab, null)));
    return;
  }
  const symbol = job.report.company.symbol;
  if (decodeURIComponent(location.hash).indexOf(`/company/${symbol}`) < 0 || location.hash.includes("refresh=1")) {
    history.replaceState(null, "", companyHref(symbol, tab !== "overview" ? tab : null));
  }
  renderReport(view, ctx, {
    research: job.report,
    meta: { id: job.report_id, created_at: job.report.generated_at },
    tab, fresh: true,
  });
}

// ------------------------------------------------------------ page shell

function renderReport(view, ctx, { research, analysis, meta, tab, saved = false, fresh = false }) {
  const r = research;
  const a = r ? r.analysis : analysis;
  const company = (r && r.company) || (a && a.company) || {};
  const symbol = company.symbol;
  ctx.setTitle(company.name ? `${company.name} (${symbol})` : symbol);

  const tabs = r
    ? [["overview", "Overview"], ["financials", "Financials"], ["risk", "Risk"], ["market", "Market"],
       ["news", "News"], ["quality", "Data quality"]]
    : [["financials", "Financials"], ["risk", "Risk"], ["quality", "Data quality"]];
  if (!tabs.some(([k]) => k === tab)) tab = tabs[0][0];
  const builders = { overview: overviewTab, financials: financialsTab, risk: riskTab, market: marketTab,
    news: newsTab, quality: qualityTab };

  // header
  const watchBtn = el("button", { class: "btn", type: "button", disabled: true }, "☆ Watch");
  const created = meta && meta.created_at;
  const stale = hoursSince(created) > 24;
  const head = el("section", { class: "company-head" },
    el("div", {},
      el("h1", {}, company.name || symbol),
      el("div", { class: "meta" }, [symbol, company.exchange, company.sector, company.industry, company.country]
        .filter(Boolean).join(" · ")),
      el("div", { class: "when" },
        r ? "Full research report" : "Financial analysis",
        created ? ` · generated ${ago(created)} (${dateTime(created)})` : "",
        stale && !fresh ? " · older than a day; refresh for current prices and news" : "")),
    el("div", { class: "company-actions" },
      r ? attentionPill(r.manager.attention_level, { large: true, title: r.manager.attention_rule }) : null,
      watchBtn,
      el("button", { class: "btn", type: "button", title: "Run all agents again with fresh data",
        onclick: () => runAndRender(view, ctx, symbol, currentTab, { r, meta }) }, "↻ Refresh"),
      meta && meta.id ? el("a", { class: "btn", href: `/api/reports/${meta.id}/download?format=md`, download: "" }, "↓ Markdown") : null,
      meta && meta.id ? el("a", { class: "btn", href: `/api/reports/${meta.id}/download?format=json`, download: "" }, "↓ JSON") : null,
      el("button", { class: "btn", type: "button", onclick: () => window.print() }, "Print"),
      el("a", { class: "btn ghost", href: `#/compare?symbols=${encodeURIComponent(symbol)}` }, "Compare…")));

  // tabs (all panels are built up front so print shows everything)
  const tabList = el("div", { class: "tabs", role: "tablist", "aria-label": "Report sections" });
  const panels = {};
  let currentTab = tab;
  const select = (key, focus) => {
    currentTab = key;
    for (const [k] of tabs) {
      const b = tabList.querySelector(`[data-tab="${k}"]`);
      b.setAttribute("aria-selected", String(k === key));
      b.tabIndex = k === key ? 0 : -1;
      panels[k].hidden = k !== key;
    }
    if (focus) tabList.querySelector(`[data-tab="${key}"]`).focus();
    const base = location.hash.split("?")[0];
    history.replaceState(null, "", key === tabs[0][0] ? base : `${base}?tab=${key}`);
  };
  for (const [key, label] of tabs) {
    tabList.append(el("button", { type: "button", role: "tab", id: `tab-${key}`, "data-tab": key,
      "aria-controls": `panel-${key}`, onclick: () => select(key) }, label, tabCount(key, r, a)));
    let content;
    try {
      content = builders[key](r, a, { select, symbol });
    } catch (e) {
      console.error(e);
      content = el("section", { class: "panel error-box" }, el("p", {}, `This section could not be shown: ${e.message}`));
    }
    panels[key] = el("div", { role: "tabpanel", id: `panel-${key}`, "aria-labelledby": `tab-${key}`,
      "data-title": label, hidden: true }, content);
  }
  tabList.addEventListener("keydown", (ev) => {
    const keys = tabs.map(([k]) => k);
    const i = keys.indexOf(currentTab);
    if (ev.key === "ArrowRight") { select(keys[(i + 1) % keys.length], true); ev.preventDefault(); }
    if (ev.key === "ArrowLeft") { select(keys[(i - 1 + keys.length) % keys.length], true); ev.preventDefault(); }
  });

  view.replaceChildren(el("div", { class: "report-body" }, head, tabList, Object.values(panels)));
  select(tab);

  // watchlist state
  api.get("/api/watchlist").then((data) => {
    let on = data.watchlist.some((w) => w.symbol === symbol);
    const paint = () => {
      watchBtn.textContent = on ? "★ Watching" : "☆ Watch";
      watchBtn.title = on ? "Remove from the watchlist" : "Add to the dashboard watchlist";
      watchBtn.setAttribute("aria-pressed", String(on));
    };
    paint();
    watchBtn.disabled = false;
    watchBtn.onclick = async () => {
      watchBtn.disabled = true;
      try {
        if (on) await api.del(`/api/watchlist/${encodeURIComponent(symbol)}`);
        else await api.post("/api/watchlist", { symbol, name: company.name });
        on = !on;
        toast(on ? `${symbol} added to the watchlist` : `${symbol} removed from the watchlist`);
        paint();
      } catch (e) { toast(e.message); }
      watchBtn.disabled = false;
    };
  }).catch(() => { watchBtn.title = "Watchlist unavailable"; });
}

function tabCount(key, r, a) {
  let n = null;
  if (key === "risk" && a) n = a.risk_flags.summary.triggered;
  if (key === "news" && r) n = r.agents.news.data.relevant_articles;
  if (key === "quality" && a) n = a.data_quality.finding_counts.error + a.data_quality.finding_counts.warning;
  return Number.isFinite(n) && n > 0 ? el("span", { class: "count" }, String(n)) : null;
}

function panel(title, lede, ...children) {
  return el("section", { class: "panel" }, title ? el("h2", {}, title) : null,
    lede ? el("p", { class: "lede" }, lede) : null, ...children);
}

// ------------------------------------------------------------ overview

function overviewTab(r, a, { select }) {
  const m = r.manager, ag = r.agents;
  const market = ag.market.data || {}, quant = ag.quantitative_risk.data || {}, news = ag.news.data || {};
  const negative = m.key_findings.filter((f) => f.direction === "negative");
  const count = (sev) => negative.filter((f) => f.severity === sev).length;
  const ratios = (a && a.metrics.latest && a.metrics.latest.ratios) || {};
  const flags = a ? a.risk_flags.summary : null;
  const distress = quant.distress || {};

  const tiles = el("div", { class: "tiles" },
    tile("Attention level", attentionPill(m.attention_level, { large: true }),
      `${count("high")} high, ${count("medium")} medium, ${count("low")} low signals`),
    tile("Share price, 12 months", signedPct(market.return_12m),
      isNum(market.relative_return_12m) ? `${pts(market.relative_return_12m)} vs ${benchName(market.benchmark)}` : "No index comparison"),
    tile("Net margin, latest quarter", pct(ratios.net_income_margin),
      a && a.metrics.latest_period ? `Quarter ending ${shortDate(a.metrics.latest_period)}` : null),
    tile("Rule-based risk flags", flags ? `${flags.triggered} of ${flags.evaluated}` : "n/a",
      flags ? `${flags.not_evaluable} could not be checked` : null),
    tile("Distress model", distress.status === "available" ? `${distress.riskier_than_percent_of_training}%` : "n/a",
      distress.status === "available" ? "riskier than this share of past company-years" : distress.reason),
    tile("News tone", isNum(news.average_sentiment) ? signed(news.average_sentiment) : "n/a",
      isNum(news.relevant_articles) ? `${news.relevant_articles} relevant headlines (−1 to +1)` : ag.news.summary));

  const summary = panel(null, null,
    el("div", { class: "panel-head" }, el("h2", {}, "Manager summary"),
      el("span", { class: "badge" }, m.summary_source === "claude" ? "Written by Claude" : "Template summary")),
    el("p", { class: "summary-text" }, m.summary),
    m.cross_checks.length ? el("div", { style: { marginTop: "12px" } },
      el("h3", { style: { marginBottom: "4px" } }, "Where the agents agree or conflict"),
      el("ul", { class: "notes" }, m.cross_checks.map((n) =>
        el("li", { class: n.type }, el("strong", {}, n.type === "conflict" ? "Conflict: " : "Agreement: "), n.detail)))) : null,
    m.llm_note ? el("p", { class: "muted small" }, `Claude was not used: ${m.llm_note}`) : null);

  const main = m.key_findings.filter((f) => f.direction === "negative" || f.severity !== "info");
  const other = m.key_findings.filter((f) => !main.includes(f));
  const tabFor = { quantitative_risk: "risk", market: "market", news: "news" };
  const findingRows = (list) => el("tbody", {}, list.map((f) => el("tr", {},
    el("td", {}, f.direction === "positive" ? statusPill("good", "positive") : severityPill(f.severity)),
    el("td", { class: "nowrap" }, el("a", { href: "#", onclick: (ev) => { ev.preventDefault(); select(tabFor[f.agent]); } },
      AGENT_LABELS[f.agent] || f.agent)),
    el("td", {}, el("strong", {}, f.title), el("div", { class: "sub" }, f.detail)))));
  const findings = panel(`Key findings (${main.length})`,
    "Signals from all agents, most severe first. Severity describes how much there is to look into, not whether to buy or sell.",
    main.length ? el("div", { class: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "Severity"), el("th", {}, "Agent"), el("th", {}, "Finding"))),
      findingRows(main))) : emptyState("No notable findings", "No agent raised a medium or high signal."),
    other.length ? el("details", { style: { marginTop: "10px" } }, el("summary", {}, `Other notes (${other.length})`),
      el("div", { class: "table-wrap" }, el("table", {}, findingRows(other)))) : null);

  const agents = el("div", { class: "grid-3" }, Object.entries(ag).map(([key, x]) =>
    el("section", { class: "panel agent-card" },
      el("div", { class: "head" }, el("h3", {}, `${AGENT_LABELS[key]} agent`), agentStatusPill(x.status)),
      el("p", {}, x.summary),
      el("div", { class: "row" },
        el("button", { class: "btn small", type: "button", onclick: () => select(tabFor[key]) }, "Details →"),
        el("span", { class: "muted small" }, isNum(x.seconds) ? `${x.seconds}s` : "")),
      x.sources.length ? el("div", { class: "src" }, "Sources: " + x.sources.join("; ")) : null)));

  return el("div", { class: "stack" }, tiles, summary, findings, agents,
    el("p", { class: "muted small" }, "How the attention level is set: " + m.attention_rule));
}

// ------------------------------------------------------------ financials

function financialsTab(r, a) {
  if (!a || a.status !== "ok") return panel("Financials", null, el("p", {}, "No financial analysis is available."));
  const metrics = a.metrics, currency = metrics.currency;
  const periods = metrics.periods;
  const cats = periods.map((p) => monthYear(p.period_end));
  const latest = metrics.latest;
  const prev = periods.length > 1 ? periods[periods.length - 2] : null;

  const ratioTiles = el("div", { class: "tiles" }, RATIOS.map(([key, label, kind, upGood]) => {
    const v = latest ? latest.ratios[key] : null;
    const p = prev ? prev.ratios[key] : null;
    const d = isNum(v) && isNum(p) ? v - p : null;
    const dText = d === null ? null : kind === "pct" ? `${pts(d)} vs previous quarter` : `${signed(d)} vs previous quarter`;
    return tile(label, fmtRatio(v, kind), d === null ? "No previous quarter" : delta(d, dText, upGood));
  }));

  const revenueChart = chartBlock({
    title: `Revenue and net income by quarter (${currency || "reporting currency"})`,
    sub: "Hover a quarter for values; the table below lists every figure.",
    legendItems: [{ name: "Revenue", color: "var(--series-1)", kind: "swatch" },
      { name: "Net income", color: "var(--series-2)", kind: "swatch" }],
    chart: columnChart({ categories: cats, height: 260,
      series: [{ name: "Revenue", color: "var(--series-1)", values: periods.map((p) => p.values.revenue) },
        { name: "Net income", color: "var(--series-2)", values: periods.map((p) => p.values.net_income) }],
      yFormat: (v) => money(v, currency), tickFormat: (v) => compact(v),
      ariaLabel: "Revenue and net income by quarter" }),
  });
  const marginChart = chartBlock({
    title: "Margins by quarter",
    sub: "Share of revenue kept as operating income and as net income.",
    legendItems: [{ name: "Operating margin", color: "var(--series-1)" }, { name: "Net margin", color: "var(--series-2)" }],
    chart: lineChart({ xType: "point", categories: cats, height: 260, endLabels: false,
      series: [{ name: "Operating margin", color: "var(--series-1)", points: periods.map((p, i) => ({ x: i, y: p.ratios.operating_margin })) },
        { name: "Net margin", color: "var(--series-2)", points: periods.map((p, i) => ({ x: i, y: p.ratios.net_income_margin })) }],
      yFormat: (v) => pct(v), tickFormat: (v) => pct(v, 0), ariaLabel: "Operating and net margin by quarter" }),
  });

  const head = ["Quarter end", "Revenue", "QoQ", "YoY", "Net income", "Operating income", "Op. cash flow", "Free cash flow",
    ...RATIOS.map((x) => x[1])];
  const table = el("div", { class: "table-wrap" }, el("table", {},
    el("thead", {}, el("tr", {}, head.map((h, i) => el("th", { class: i ? "num" : null }, h)))),
    el("tbody", {}, [...periods].reverse().map((p) => el("tr", {},
      el("td", { class: "nowrap" }, shortDate(p.period_end)),
      el("td", { class: "num" }, money(p.values.revenue, currency)),
      el("td", { class: "num" }, signedPct(p.changes.revenue_change_qoq)),
      el("td", { class: "num" }, signedPct(p.changes.revenue_change_yoy)),
      el("td", { class: "num" }, money(p.values.net_income, currency)),
      el("td", { class: "num" }, money(p.values.operating_income, currency)),
      el("td", { class: "num" }, money(p.values.operating_cash_flow, currency)),
      el("td", { class: "num" }, money(p.values.free_cash_flow, currency)),
      RATIOS.map(([key, , kind]) => el("td", { class: "num" }, fmtRatio(p.ratios[key], kind))))))));

  const st = a.source.statements;
  const cov = a.coverage;
  return el("div", { class: "stack" },
    panel(`Latest quarter (${shortDate(metrics.latest_period)})`, null, ratioTiles),
    el("div", { class: "grid-2" }, panel(null, null, revenueChart), panel(null, null, marginChart)),
    panel("Quarterly figures", `${cov.usable_quarters} usable quarters, ${shortDate(cov.first_period)} to ${shortDate(cov.latest_period)}. `
      + `Amounts in ${currency || "the reporting currency"}.`, table),
    panel("Source", null,
      el("p", { class: "ink-2" }, `${a.source.provider}, retrieved ${dateTime(a.source.retrieved_at)}. `,
        "Statements: ", Object.entries(st).map(([k, v]) => `${k.replace("_", " ")} ${v.available ? `(${v.periods} periods)` : "(missing)"}`).join(", "), "."),
      el("p", { class: "muted small" }, a.source.note || ""),
      el("details", {}, el("summary", {}, "Ratio definitions"),
        el("ul", { class: "notes" }, Object.entries(metrics.ratio_definitions).map(([k, v]) => el("li", {}, el("strong", {}, k.replaceAll("_", " ") + ": "), v))))));
}

// ------------------------------------------------------------ risk

function flagValue(v, currency) {
  if (!isNum(v)) return "n/a";
  if (v === 0) return "0";
  return Math.abs(v) >= 1e5 ? money(v, currency) : num(v, 2);
}

function riskTab(r, a) {
  const out = el("div", { class: "stack" });
  if (a && a.status === "ok") {
    const order = { triggered: 0, not_triggered: 1, not_evaluable: 2 };
    const sevOrder = { high: 0, medium: 1, low: 2 };
    const flags = [...a.risk_flags.flags].sort((x, y) => order[x.status] - order[y.status] || sevOrder[x.severity] - sevOrder[y.severity]);
    const s = a.risk_flags.summary;
    const statusOf = (f) => f.status === "triggered" ? severityPill(f.severity)
      : f.status === "not_triggered" ? statusPill("good", "clear") : statusPill("neutral", "not checked");
    out.append(panel(`Rule-based risk flags: ${s.triggered} of ${s.evaluated} triggered`,
      `General screening rules with fixed thresholds (rules v${s.rules_version}), not a rating. ${s.not_evaluable} could not be checked because inputs were missing.`,
      el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ["Result", "Flag", "Value", "Threshold", "Quarter", "Explanation"].map((h, i) =>
          el("th", { class: i === 2 || i === 3 ? "num" : null }, h)))),
        el("tbody", {}, flags.map((f) => el("tr", {},
          el("td", {}, statusOf(f)),
          el("td", {}, el("strong", {}, f.title), el("div", { class: "sub" }, `${f.category} · ${f.severity} severity`)),
          el("td", { class: "num" }, flagValue(f.value, a.metrics.currency)),
          el("td", { class: "num" }, flagValue(f.threshold, a.metrics.currency)),
          el("td", { class: "nowrap" }, f.period_end ? shortDate(f.period_end) : "–"),
          el("td", {}, f.explanation, el("div", { class: "sub" }, "Rule: " + f.rule)))))))));
  }

  const d = r && r.agents.quantitative_risk.data.distress;
  if (d) out.append(distressPanel(d));
  if (a && a.ml_signal) out.append(mlSignalPanel(a.ml_signal));
  return out;
}

function distressPanel(d) {
  if (d.status !== "available") {
    return panel("Financial-distress model", null, el("p", { class: "ink-2" }, `Not applied: ${d.reason}`));
  }
  const rank = d.riskier_than_percent_of_training;
  const kind = rank >= 95 ? "critical" : rank >= 90 ? "serious" : rank >= 75 ? "warning" : "good";
  const factors = d.top_factors.map((f) => ({
    label: f.description, sub: `${f.effect}${isNum(f.value) ? ` · value ${num(f.value, 3)}` : ""}`,
    value: f.shap, color: f.shap > 0 ? "var(--neg)" : "var(--pos)", valueText: signed(f.shap, 2),
    tooltip: { head: f.description, rows: [
      { color: f.shap > 0 ? "var(--neg)" : "var(--pos)", value: signed(f.shap, 3), name: f.effect },
      { value: isNum(f.value) ? num(f.value, 3) : "n/a", name: "input value" }] },
  }));
  const q = d.model_quality || {};
  return panel("Financial-distress model",
    `Gradient-boosted model trained on SEC filings of US companies; applied to this company's ${d.fiscal_year_end} annual statements.`,
    el("div", { class: "grid-2" },
      el("div", {},
        el("div", { class: "tiles" },
          tile("Riskier than", `${rank}%`, "of the company-years the model learned from"),
          tile("In distress now", d.in_distress_now ? "Yes" : "No", "losses with cash burn, negative equity or weak interest cover")),
        el("div", { style: { margin: "14px 0 4px" } }, meter(rank, kind)),
        el("p", { class: "muted small" }, `Model quality on unseen companies and later years: ROC AUC ${num(q.roc_auc, 3)}, base rate ${pct(q.base_rate)}. `
          + `${d.inputs_available} inputs available.`),
        d.currency_note ? el("p", { class: "muted small" }, d.currency_note) : null,
        el("ul", { class: "notes" }, d.notes.map((n) => el("li", {}, n)))),
      chartBlock({ title: "What drives this score (SHAP)",
        sub: "Bars to the right push the score towards distress; bars to the left pull it away.",
        legendItems: [{ name: "Raises risk", color: "var(--neg)", kind: "swatch" }, { name: "Lowers risk", color: "var(--pos)", kind: "swatch" }],
        chart: barRows({ items: factors, diverging: true, ariaLabel: "Main drivers of the distress score" }) })));
}

function mlSignalPanel(sig) {
  const box = el("section", { class: "panel experimental" },
    el("div", { class: "panel-head" }, el("h2", {}, "Revenue-decline signal"),
      el("span", { class: "badge" }, "Experimental · not better than chance")));
  if (sig.status !== "available") {
    box.append(el("p", { class: "ink-2" }, `Unavailable: ${sig.reason}`));
    return box;
  }
  box.append(
    el("p", { class: "ink-2" }, `Target: ${sig.target} (${sig.horizon}). Quarter ending ${shortDate(sig.period_end)}.`),
    el("div", { class: "tiles" },
      tile("Score", num(sig.score, 2), "uncalibrated, between 0 and 1; not a probability"),
      tile("Model output", sig.predicted_class.replace("_", " "), sig.model)),
    sig.evaluation && sig.evaluation.verdict ? el("p", { style: { marginTop: "12px" } }, el("strong", {}, "Evaluation: "), sig.evaluation.verdict) : null,
    el("details", {}, el("summary", {}, "Limitations"), el("ul", { class: "notes" }, (sig.limitations || []).map((l) => el("li", {}, l)))));
  return box;
}

// ------------------------------------------------------------ market

function marketTab(r, a, { symbol }) {
  const agent = r.agents.market;
  const m = agent.data || {};
  if (agent.status === "error" || agent.status === "unavailable") {
    return panel("Market", null, el("p", {}, agent.summary));
  }
  const bench = benchName(m.benchmark);
  const currency = (a && a.company && a.company.trading_currency) || null;
  const chartHost = el("div", { style: { minHeight: "300px" } });
  const tableHost = el("div");
  const periods = [["6mo", "6M"], ["1y", "1Y"], ["2y", "2Y"], ["5y", "5Y"]];
  const seg = el("div", { class: "segmented", role: "group", "aria-label": "Chart period" });
  const load = async (period) => {
    seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.p === period)));
    chartHost.style.opacity = chartHost.childElementCount ? "0.5" : "1";
    if (!chartHost.childElementCount) chartHost.append(el("p", { class: "muted small" }, "Loading prices…"));
    let data;
    try {
      data = await api.get("/api/prices", { symbol, period });
    } catch (e) {
      chartHost.style.opacity = "1";
      chartHost.replaceChildren(el("p", { class: "muted" }, `Price chart unavailable: ${e.message}`));
      return;
    }
    chartHost.style.opacity = "1";
    const toPts = (rows) => {
      if (!rows.length) return [];
      const base = rows[0][1];
      return rows.map(([d, c]) => ({ x: Date.parse(d + "T00:00:00Z"), y: (c / base) * 100, close: c }));
    };
    const stock = toPts(data.prices).map((p) => ({ ...p, extra: `close ${money(p.close, currency, false)}` }));
    const index = toPts(data.benchmark_prices).map((p) => ({ ...p, extra: `level ${num(p.close, 0)}` }));
    const series = [{ name: symbol, color: "var(--series-1)", points: stock }];
    if (index.length) series.push({ name: bench, color: "var(--reference)", points: index });
    chartHost.replaceChildren(chartBlock({
      legendItems: series.map((s) => ({ name: s.name, color: s.color })),
      chart: lineChart({ series, height: 300, refY: 100, yFormat: (v) => num(v, 1), tickFormat: (v) => num(v, 0),
        xLabel: (d) => shortDate(d), ariaLabel: `${symbol} share price against ${bench}, indexed to 100` }),
    }));
    // month-end table view
    const monthly = [];
    for (let i = 0; i < data.prices.length; i++) {
      const cur = data.prices[i], next = data.prices[i + 1];
      if (!next || next[0].slice(0, 7) !== cur[0].slice(0, 7)) monthly.push(cur);
    }
    tableHost.replaceChildren(el("details", {}, el("summary", {}, `Month-end closing prices (${monthly.length})`),
      el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "Date"), el("th", { class: "num" }, "Close"), el("th", { class: "num" }, "Indexed"))),
        el("tbody", {}, [...monthly].reverse().map(([d, c]) => el("tr", {},
          el("td", {}, shortDate(d)), el("td", { class: "num" }, money(c, currency, false)),
          el("td", { class: "num" }, num((c / data.prices[0][1]) * 100, 1)))))))));
  };
  periods.forEach(([p, label]) => seg.append(el("button", { type: "button", "data-p": p, "aria-pressed": "false", onclick: () => load(p) }, label)));
  load("1y");

  const v = m.valuation || {};
  const signals = agent.signals;
  return el("div", { class: "stack" },
    panel(null, null,
      el("div", { class: "panel-head" },
        el("div", {}, el("h2", {}, `Share price against the ${bench}`),
          el("p", { class: "lede", style: { margin: 0 } }, "Both lines start at 100, so the gap shows relative performance.")),
        seg),
      chartHost, tableHost),
    panel("Price behaviour", `Last close ${money(m.last_close, currency, false)} on ${shortDate(m.as_of)}.`,
      el("div", { class: "tiles" },
        tile("Return, 3 months", signedPct(m.return_3m)),
        tile("Return, 6 months", signedPct(m.return_6m)),
        tile("Return, 12 months", signedPct(m.return_12m), isNum(m.benchmark_return_12m) ? `${bench}: ${signedPct(m.benchmark_return_12m)}` : null),
        tile(`Versus ${bench}`, pts(m.relative_return_12m), "12-month difference"),
        tile("Volatility", pct(m.volatility_1y, 0), "annualised, last 12 months"),
        tile("Largest fall", pct(m.max_drawdown_1y, 0), "peak to trough, last 12 months"),
        tile("Beta", num(m.beta_1y, 2), isNum(m.correlation_1y) ? `correlation ${num(m.correlation_1y, 2)}` : "to the index"),
        tile("Below 52-week high", pct(m.below_52w_high, 0), isNum(m.above_52w_low) ? `${pct(m.above_52w_low, 0)} above the low` : null))),
    panel("Valuation", "From the data provider's company profile; may lag the latest results.",
      el("div", { class: "tiles" },
        tile("Market cap", money(v.marketCap, currency)),
        tile("P/E, trailing", isNum(v.trailingPE) ? num(v.trailingPE, 1) : "n/a"),
        tile("P/E, forward", isNum(v.forwardPE) ? num(v.forwardPE, 1) : "n/a"),
        tile("Price / book", isNum(v.priceToBook) ? num(v.priceToBook, 1) : "n/a"),
        tile("Dividend yield", isNum(v.dividendYield) ? `${num(v.dividendYield, 2)}%` : "n/a"))),
    panel(`Market signals (${signals.length})`, agent.summary,
      signals.length ? el("ul", { class: "notes" }, signals.map((s) =>
        el("li", {}, severityPill(s.severity), " ", el("strong", {}, s.title), ` — ${s.detail}`)))
        : el("p", { class: "muted" }, "No market signals.")));
}

// ------------------------------------------------------------ news

function sentiment(v) {
  if (!isNum(v)) return el("span", { class: "senti neu" }, "n/a");
  const cls = v > 0.05 ? "pos" : v < -0.05 ? "neg" : "neu";
  const arrow = cls === "pos" ? "▲" : cls === "neg" ? "▼" : "●";
  return el("span", { class: `senti ${cls}`, title: "Headline sentiment from −1 (negative) to +1 (positive)" },
    el("span", { "aria-hidden": "true" }, arrow), signed(v, 2));
}

function newsTab(r) {
  const agent = r.agents.news;
  const d = agent.data || {};
  if (!d.headlines) return panel("News", null, el("p", {}, agent.summary));
  const relevantOnly = el("input", { type: "checkbox", checked: true, id: "rel-only" });
  const list = el("div");
  const paint = () => {
    const rows = d.headlines.filter((h) => !relevantOnly.checked || h.relevant);
    list.replaceChildren(...(rows.length ? rows.map((h) => {
      const href = safeUrl(h.url);
      return el("article", { class: "headline" + (h.relevant ? "" : " irrelevant") },
        el("div", {}, sentiment(h.sentiment)),
        el("div", {},
          href ? el("a", { class: "title", href, target: "_blank", rel: "noopener noreferrer" }, h.title)
            : el("span", { class: "title" }, h.title),
          h.event && h.event !== "other" ? el("span", { class: "event-tag" }, h.event.replaceAll("_", " ")) : null,
          el("div", { class: "by" }, [h.publisher, h.published ? ago(h.published) : null, h.relevant ? null : "not about this company"].filter(Boolean).join(" · "))));
    }) : [el("p", { class: "muted" }, "No headlines.")]));
  };
  relevantOnly.addEventListener("change", paint);
  paint();
  const events = Object.entries(d.event_counts || {}).filter(([k]) => k !== "other");
  return el("div", { class: "stack" },
    el("div", { class: "tiles" },
      tile("Relevant headlines", `${d.relevant_articles} of ${d.articles}`, d.days ? `last ${d.days} days` : "recent"),
      tile("Average tone", isNum(d.average_sentiment) ? signed(d.average_sentiment) : "n/a", "−1 negative … +1 positive"),
      tile("Scored by", d.method === "lexicon" ? "Keyword lexicon" : "Claude", d.method === "lexicon" ? "set ANTHROPIC_API_KEY for Claude scoring" : null, { medium: true })),
    events.length ? panel("Events mentioned", null, el("div", { class: "row" },
      events.map(([k, n]) => el("span", { class: "chip", style: { cursor: "default" } }, `${k.replaceAll("_", " ")} · ${n}`)))) : null,
    agent.signals.length ? panel(`News signals (${agent.signals.length})`, null, el("ul", { class: "notes" }, agent.signals.map((s) =>
      el("li", {}, severityPill(s.severity), " ", el("strong", {}, s.title), ` — ${s.detail}`)))) : null,
    panel(null, null,
      el("div", { class: "panel-head" }, el("h2", {}, "Headlines"),
        el("label", { class: "row small ink-2", for: "rel-only" }, relevantOnly, "Only headlines about this company")),
      list,
      el("p", { class: "muted small", style: { marginTop: "10px" } }, "Sources: " + agent.sources.join("; "))));
}

// ------------------------------------------------------------ data quality

function qualityTab(r, a) {
  if (!a || a.status !== "ok") return panel("Data quality", null, el("p", {}, "No analysis available."));
  const dq = a.data_quality, counts = dq.finding_counts;
  const sevKind = { error: "critical", warning: "warning", info: "neutral" };
  const coverage = Object.entries(a.coverage.key_field_coverage || {});
  return el("div", { class: "stack" },
    el("div", { class: "tiles" },
      tile("Errors", String(counts.error)), tile("Warnings", String(counts.warning)), tile("Notes", String(counts.info)),
      tile("Ratio formula check", Object.values(dq.ratio_formula_check).every((v) => v === "ok") ? "All ok" : "Problems",
        Object.entries(dq.ratio_formula_check).filter(([, v]) => v !== "ok").map(([k, v]) => `${k}: ${v}`).join(", ") || "recomputed from the raw statements", { medium: true })),
    a.warnings.length ? panel("Warnings", null, el("ul", { class: "notes" }, a.warnings.map((w) =>
      el("li", {}, el("code", {}, w.code), " ", w.message)))) : null,
    panel("Checks", "Automatic checks on the downloaded statements.",
      dq.findings.length ? el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ["Severity", "Check", "Quarter", "Detail"].map((h) => el("th", {}, h)))),
        el("tbody", {}, dq.findings.map((f) => el("tr", {},
          el("td", {}, statusPill(sevKind[f.severity] || "neutral", f.severity)),
          el("td", { class: "nowrap" }, f.check.replaceAll("_", " ")),
          el("td", { class: "nowrap" }, f.period ? shortDate(f.period) : "–"),
          el("td", {}, f.message))))))
        : el("p", { class: "muted" }, "No findings.")),
    coverage.length ? panel("Field coverage", "Share of quarters in which each key line item was reported.",
      el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "Line item"), el("th", { class: "num" }, "Coverage"))),
        el("tbody", {}, coverage.map(([k, v]) => el("tr", {}, el("td", {}, k), el("td", { class: "num" }, pct(v, 0)))))))) : null,
    panel(null, null, el("details", {}, el("summary", {}, "Raw JSON"),
      el("pre", { class: "json" }, JSON.stringify(r ? { ...r, analysis: "(shown below)" } : a, null, 2)),
      r ? el("pre", { class: "json" }, JSON.stringify(a, null, 2)) : null)));
}
