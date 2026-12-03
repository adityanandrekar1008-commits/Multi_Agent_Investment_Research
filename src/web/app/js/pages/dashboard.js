// Dashboard: search, watchlist cards, recent reports, system status.

import { el, api, ago, pct, signedPct, toast, companyHref, dateTime } from "../util.js";
import { attentionPill, searchBox, emptyState, runResearchJob, statusPill } from "../components.js";

const EXAMPLES = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "AAPL", "MSFT", "NVDA"];

export async function dashboardPage(view, ctx) {
  ctx.setTitle("Dashboard");
  const hero = el("section", { class: "panel hero" },
    el("h1", {}, "Research a company"),
    el("p", { class: "sub" }, "Type a ticker or company name. Four agents check the financial statements, risk rules, "
      + "share price and recent news, and a manager agent combines them into one report."),
    searchBox({ large: true, placeholder: "e.g. Reliance Industries, TCS.NS, AAPL" }),
    el("div", { class: "row", style: { marginTop: "12px" } },
      el("span", { class: "muted small" }, "Try:"),
      EXAMPLES.map((s) => el("a", { class: "chip", href: companyHref(s) }, s))));

  const watchPanel = el("section", { class: "panel" });
  const recentPanel = el("section", { class: "panel" });
  const sysPanel = el("section", { class: "panel" });
  view.append(hero, watchPanel, recentPanel, sysPanel);

  const running = new Map(); // symbol -> job
  async function loadWatchlist() {
    let data;
    try { data = await api.get("/api/watchlist"); } catch (e) {
      watchPanel.replaceChildren(el("h2", {}, "Watchlist"), el("p", { class: "muted" }, e.message));
      return;
    }
    if (!ctx.alive()) return;
    const list = data.watchlist;
    const refreshAll = el("button", { class: "btn small", type: "button", disabled: !list.length || running.size > 0,
      onclick: () => list.forEach((w) => refresh(w.symbol)) }, "Refresh all");
    watchPanel.replaceChildren(
      el("div", { class: "panel-head" },
        el("div", {}, el("h2", {}, "Watchlist"),
          el("p", { class: "lede", style: { margin: 0 } }, "Companies you follow, with their latest report.")),
        refreshAll),
      list.length ? el("div", { class: "watch-grid" }, list.map(watchCard))
        : emptyState("No companies yet", "Open a company and choose ☆ Watch to follow it here."));
  }

  function watchCard(w) {
    const s = (w.latest && w.latest.summary) || {};
    const job = running.get(w.symbol);
    const stat = (k, v) => el("div", {}, el("div", { class: "k" }, k), el("div", { class: "v" }, v));
    return el("article", { class: "watch-card", tabindex: 0, role: "link",
      "aria-label": `${w.name || w.symbol}, open company page`,
      onclick: (ev) => { if (!ev.target.closest("button")) location.hash = companyHref(w.symbol); },
      onkeydown: (ev) => { if (ev.key === "Enter" && ev.target === ev.currentTarget) location.hash = companyHref(w.symbol); } },
      el("div", { class: "top" },
        el("div", {}, el("div", { class: "nm" }, w.name || w.symbol), el("div", { class: "sym" }, w.symbol)),
        w.latest ? attentionPill(s.attention_level, { short: true }) : statusPill("neutral", "no report")),
      el("div", { class: "mini" },
        stat("12-mo return", signedPct(s.return_12m, 0)),
        stat("Net margin", pct(s.net_income_margin)),
        stat("Distress rank", Number.isFinite(s.distress_percentile) ? `${s.distress_percentile}%` : "n/a")),
      el("div", { class: "foot" },
        job ? el("span", { class: "row" }, el("span", { class: "spinner" }), ` Refreshing… ${job.elapsed ?? 0}s`)
          : el("span", { title: w.latest ? dateTime(w.latest.created_at) : "" }, w.latest ? `Updated ${ago(w.latest.created_at)}` : "Not researched yet"),
        el("span", { class: "row" },
          el("button", { class: "btn ghost small", type: "button", disabled: !!job, title: "Run the agents again",
            onclick: () => refresh(w.symbol) }, "Refresh"),
          el("button", { class: "btn ghost small", type: "button", title: "Remove from watchlist",
            "aria-label": `Remove ${w.symbol} from watchlist`, onclick: () => remove(w.symbol) }, "✕"))));
  }

  async function refresh(symbol) {
    if (running.has(symbol)) return;
    running.set(symbol, { elapsed: 0 });
    loadWatchlist();
    try {
      const job = await runResearchJob(symbol, { alive: ctx.alive, interval: 1200,
        onUpdate: (j) => { running.set(symbol, j); } });
      if (job.status === "error") toast(`${symbol}: ${job.error && job.error.message}`);
    } catch (e) {
      toast(`${symbol}: ${e.message}`);
    } finally {
      running.delete(symbol);
      if (ctx.alive()) { loadWatchlist(); loadRecent(); }
    }
  }
  // repaint the elapsed timers while jobs run
  const timer = setInterval(() => {
    if (!ctx.alive()) { clearInterval(timer); return; }
    if (running.size) loadWatchlist();
  }, 2500);

  async function remove(symbol) {
    try {
      await api.del(`/api/watchlist/${encodeURIComponent(symbol)}`);
      toast(`${symbol} removed from the watchlist`);
      loadWatchlist();
    } catch (e) { toast(e.message); }
  }

  async function loadRecent() {
    let data;
    try { data = await api.get("/api/reports", { limit: 8 }); } catch (e) {
      recentPanel.replaceChildren(el("h2", {}, "Recent reports"), el("p", { class: "muted" }, e.message));
      return;
    }
    if (!ctx.alive()) return;
    const rows = data.reports;
    recentPanel.replaceChildren(
      el("div", { class: "panel-head" }, el("h2", {}, "Recent reports"),
        data.total > rows.length ? el("a", { href: "#/history", class: "small" }, `All ${data.total} reports →`) : null),
      rows.length ? el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ["Company", "Type", "Attention", "Net margin", "When"].map((h, i) =>
          el("th", { class: i === 3 ? "num" : null }, h)))),
        el("tbody", {}, rows.map((r) => el("tr", { class: "clickable", onclick: () => { location.hash = `#/report/${r.id}`; } },
          el("td", {}, el("a", { href: `#/report/${r.id}` }, r.name || r.symbol), el("div", { class: "sub" }, r.symbol)),
          el("td", {}, r.kind === "research" ? "Full research" : "Financial analysis"),
          el("td", {}, r.kind === "research" ? attentionPill(r.summary.attention_level, { short: true }) : el("span", { class: "muted" }, "–")),
          el("td", { class: "num" }, pct(r.summary.net_income_margin)),
          el("td", { class: "nowrap", title: dateTime(r.created_at) }, ago(r.created_at)))))))
        : emptyState("No reports yet", "Search for a company above to run the first one."));
  }

  async function loadSystem() {
    let h;
    try { h = await api.get("/health"); } catch (e) {
      sysPanel.replaceChildren(el("h2", {}, "System"), el("p", { class: "muted" }, e.message));
      return;
    }
    if (!ctx.alive()) return;
    const m = h.distress_model;
    sysPanel.replaceChildren(el("h2", { style: { marginBottom: "10px" } }, "System"),
      el("div", { class: "sys" },
        el("span", {}, "Distress model: ", m ? el("b", {}, `${m.model.replace("_", " ")}, ${m.training_rows.toLocaleString()} company-years`) : el("b", {}, "not trained (run python main.py distress)")),
        el("span", {}, "Summaries: ", el("b", {}, h.llm_available ? "Claude" : "template"),
          h.llm_available ? null : el("span", { class: "muted" }, " (set ANTHROPIC_API_KEY for Claude-written summaries)")),
        el("span", {}, "Saved reports: ", el("b", {}, String(h.saved_reports))),
        el("span", {}, "Version ", el("b", {}, h.version)),
        el("a", { href: "/docs" }, "API docs")));
  }

  await Promise.all([loadWatchlist(), loadRecent(), loadSystem()]);
}
