// Compare 2-4 companies: latest research reports side by side, plus share
// prices indexed to 100. Companies without a saved report are researched first.

import { el, api, ago, pct, signedPct, pts, times, num, signed, money, shortDate, companyHref, isNum } from "../util.js";
import { attentionPill, searchBox, emptyState, runResearchJob, jobSteps, errorPanel } from "../components.js";
import { lineChart, chartBlock } from "../charts.js";

const MAX = 4;
const COLORS = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];

function parseSymbols(params) {
  const seen = new Set();
  return (params.get("symbols") || "").split(",").map((s) => s.trim()).filter((s) => {
    const k = s.toUpperCase();
    if (!s || seen.has(k)) return false;
    seen.add(k);
    return true;
  }).slice(0, MAX);
}

const go = (list) => { location.hash = "#/compare" + (list.length ? "?symbols=" + list.map(encodeURIComponent).join(",") : ""); };

export async function comparePage(view, ctx) {
  ctx.setTitle("Compare");
  const symbols = parseSymbols(ctx.params);
  const picker = el("section", { class: "panel" },
    el("div", { class: "row" },
      symbols.map((s) => el("span", { class: "chip removable" }, s,
        el("button", { type: "button", "aria-label": `Remove ${s}`, onclick: () => go(symbols.filter((x) => x !== s)) }, "×"))),
      symbols.length < MAX ? el("div", { style: { flex: "1 1 260px" } },
        searchBox({ placeholder: symbols.length ? "Add another company" : "Add a company to compare",
          onPick: (sym) => go([...symbols, sym]) })) : el("span", { class: "muted small" }, `Up to ${MAX} companies.`)));
  view.append(el("div", { class: "page-head" }, el("div", {}, el("h1", {}, "Compare companies"),
    el("p", { class: "sub" }, "Latest research reports side by side. Companies without a report are researched first."))), picker);

  if (!symbols.length) {
    view.append(el("section", { class: "panel" }, emptyState("Pick two to four companies",
      "For example RELIANCE.NS, TCS.NS and INFY.NS, or AAPL and MSFT.",
      el("div", { class: "row", style: { justifyContent: "center" } },
        el("a", { class: "chip", href: "#/compare?symbols=RELIANCE.NS,TCS.NS,INFY.NS" }, "Reliance, TCS, Infosys"),
        el("a", { class: "chip", href: "#/compare?symbols=AAPL,MSFT,NVDA" }, "Apple, Microsoft, Nvidia")))));
    return;
  }

  const statusBox = el("section", { class: "panel" });
  const results = el("div", { class: "stack" });
  view.append(statusBox, results);

  const state = symbols.map((s) => ({ input: s, report: null, meta: null, job: null, error: null }));
  const paintStatus = () => {
    const pending = state.filter((x) => !x.report && !x.error);
    if (!pending.length) { statusBox.hidden = true; return; }
    statusBox.hidden = false;
    statusBox.replaceChildren(el("h2", {}, "Preparing reports"),
      el("div", { class: "grid-2", style: { marginTop: "10px" } }, pending.map((x) => el("div", {},
        el("h3", {}, x.job && x.job.name ? `${x.job.name} (${x.job.symbol})` : x.input),
        x.job ? jobSteps(x.job) : el("p", { class: "muted small" }, "Looking for a saved report…")))));
  };
  paintStatus();

  await Promise.all(state.map(async (x) => {
    try {
      const latest = await api.get("/api/reports/latest", { symbol: x.input, kind: "research" });
      x.report = latest.payload; x.meta = latest;
    } catch (e) {
      if (e.status !== 404) { x.error = e; return; }
      try {
        const job = await runResearchJob(x.input, { alive: ctx.alive, onUpdate: (j) => { x.job = j; if (ctx.alive()) paintStatus(); } });
        if (job.status === "done") { x.report = job.report; x.meta = { id: job.report_id, created_at: job.report.generated_at }; }
        else x.error = job.error;
      } catch (err) { x.error = err; }
    }
    if (ctx.alive()) paintStatus();
  }));
  if (!ctx.alive()) return;

  // swap typed names for resolved symbols in the address bar
  const resolved = state.map((x) => (x.report ? x.report.company.symbol : x.input));
  if (resolved.join(",") !== symbols.join(",")) history.replaceState(null, "", "#/compare?symbols=" + resolved.join(","));

  for (const x of state.filter((s) => s.error)) results.append(errorPanel({ ...x.error, message: `${x.input}: ${x.error.message}` }));
  const ok = state.filter((x) => x.report);
  if (!ok.length) return;
  results.append(compareTable(ok), await priceChart(ok, ctx));
}

function row(label, values, render) {
  return el("tr", {}, el("td", {}, label), values.map((v) => el("td", { class: "num" }, render(v))));
}

function compareTable(items) {
  const cols = items.map(({ report: r, meta }) => {
    const a = r.analysis || {};
    const latest = (a.metrics && a.metrics.latest) || {};
    const market = r.agents.market.data || {};
    const distress = r.agents.quantitative_risk.data.distress || {};
    return {
      r, meta, a, ratios: latest.ratios || {}, changes: latest.changes || {}, market,
      flags: a.risk_flags ? a.risk_flags.summary : null, distress, news: r.agents.news.data || {},
      currency: a.company ? a.company.trading_currency : null,
    };
  });
  const body = [
    row("Attention level", cols, (c) => attentionPill(c.r.manager.attention_level, { short: true })),
    row("Report from", cols, (c) => ago(c.meta.created_at)),
    row("Sector", cols, (c) => c.r.company.sector || "n/a"),
    row("Share price, 12 months", cols, (c) => signedPct(c.market.return_12m)),
    row("Versus its index, 12 months", cols, (c) => pts(c.market.relative_return_12m)),
    row("Volatility (annualised)", cols, (c) => pct(c.market.volatility_1y, 0)),
    row("Largest fall, 12 months", cols, (c) => pct(c.market.max_drawdown_1y, 0)),
    row("Beta", cols, (c) => num(c.market.beta_1y, 2)),
    row("Net margin", cols, (c) => pct(c.ratios.net_income_margin)),
    row("Operating margin", cols, (c) => pct(c.ratios.operating_margin)),
    row("Revenue growth, year on year", cols, (c) => signedPct(c.changes.revenue_change_yoy)),
    row("Debt / equity", cols, (c) => times(c.ratios.debt_to_equity)),
    row("Current ratio", cols, (c) => times(c.ratios.current_ratio)),
    row("Risk flags triggered", cols, (c) => (c.flags ? `${c.flags.triggered} of ${c.flags.evaluated}` : "n/a")),
    row("Distress model rank", cols, (c) => (c.distress.status === "available" ? `${c.distress.riskier_than_percent_of_training}%` : "n/a")),
    row("News tone (−1 to +1)", cols, (c) => (isNum(c.news.average_sentiment) ? signed(c.news.average_sentiment) : "n/a")),
    row("Market cap", cols, (c) => money((c.market.valuation || {}).marketCap, c.currency)),
    row("P/E, trailing", cols, (c) => (isNum((c.market.valuation || {}).trailingPE) ? num(c.market.valuation.trailingPE, 1) : "n/a")),
    row("Latest quarter", cols, (c) => (c.a.metrics ? shortDate(c.a.metrics.latest_period) : "n/a")),
  ];
  return el("section", { class: "panel" }, el("h2", { style: { marginBottom: "12px" } }, "Side by side"),
    el("div", { class: "table-wrap" }, el("table", { class: "compare" },
      el("thead", {}, el("tr", {}, el("th", {}, ""), cols.map((c) => el("th", { class: "num" },
        el("a", { href: companyHref(c.r.company.symbol) }, c.r.company.name || c.r.company.symbol),
        el("div", { class: "sub" }, c.r.company.symbol))))),
      el("tbody", {}, body))),
    el("p", { class: "muted small", style: { marginTop: "10px" } },
      "Ratios are currency-free; market cap is in each company's trading currency. Indian companies are measured against the Nifty 50, US companies against the S&P 500."));
}

async function priceChart(items, ctx) {
  const box = el("section", { class: "panel" }, el("h2", {}, "Share price, last 12 months"),
    el("p", { class: "lede" }, "Each line starts at 100."));
  const data = await Promise.all(items.map((x) => api.get("/api/prices", { symbol: x.report.company.symbol, period: "1y" }).catch(() => null)));
  if (!ctx.alive()) return box;
  const series = [];
  data.forEach((d, i) => {
    if (!d || !d.prices.length) return;
    const base = d.prices[0][1];
    series.push({ name: d.symbol, color: COLORS[i], points: d.prices.map(([dt, c]) => ({ x: Date.parse(dt + "T00:00:00Z"), y: (c / base) * 100 })) });
  });
  if (!series.length) { box.append(el("p", { class: "muted" }, "Prices are unavailable right now.")); return box; }
  box.append(chartBlock({
    legendItems: series.map((s) => ({ name: s.name, color: s.color })),
    chart: lineChart({ series, height: 320, refY: 100, yFormat: (v) => num(v, 1), tickFormat: (v) => num(v, 0),
      xLabel: (d) => shortDate(d), ariaLabel: "Share prices indexed to 100" }),
  }));
  return box;
}
