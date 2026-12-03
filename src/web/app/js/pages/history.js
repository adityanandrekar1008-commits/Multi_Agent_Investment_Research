// History: every saved report, with open / download / delete.

import { el, api, ago, dateTime, pct, toast, debounce } from "../util.js";
import { attentionPill, emptyState } from "../components.js";

const PAGE = 25;

export async function historyPage(view, ctx) {
  ctx.setTitle("History");
  const symbolInput = el("input", { type: "search", placeholder: "Filter by ticker, e.g. AAPL", class: "filter",
    "aria-label": "Filter by ticker", style: { font: "inherit", fontSize: "14px", padding: "7px 10px", borderRadius: "9px",
      border: "1px solid var(--border-strong)", background: "var(--surface)", color: "var(--ink)", minWidth: "220px" } });
  const kind = el("div", { class: "segmented", role: "group", "aria-label": "Report type" });
  let currentKind = "";
  [["", "All"], ["research", "Full research"], ["analysis", "Financial analysis"]].forEach(([k, label]) => {
    const button = el("button", { type: "button", "aria-pressed": String(k === "") }, label);
    button.addEventListener("click", () => {
      currentKind = k;
      kind.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      reload();
    });
    kind.append(button);
  });
  const tableBox = el("div");
  const more = el("button", { class: "btn", type: "button", hidden: true, onclick: () => load(offset) }, "Load more");
  view.append(
    el("div", { class: "page-head" }, el("div", {}, el("h1", {}, "History"),
      el("p", { class: "sub" }, "Every report the app has produced, newest first. Stored locally in data/app.db."))),
    el("section", { class: "panel" }, el("div", { class: "row", style: { marginBottom: "12px" } }, symbolInput, kind), tableBox,
      el("div", { class: "row", style: { marginTop: "12px" } }, more)));

  let offset = 0, tbody = null;
  async function load(from) {
    let data;
    try {
      data = await api.get("/api/reports", { symbol: symbolInput.value.trim().toUpperCase(), kind: currentKind, limit: PAGE, offset: from });
    } catch (e) {
      tableBox.replaceChildren(el("p", { class: "muted" }, e.message));
      return;
    }
    if (!ctx.alive()) return;
    if (from === 0) {
      if (!data.reports.length) {
        tableBox.replaceChildren(emptyState("No reports", symbolInput.value || currentKind ? "Nothing matches the filter." : "Research a company from the dashboard to start."));
        more.hidden = true;
        return;
      }
      tbody = el("tbody");
      tableBox.replaceChildren(el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ["When", "Company", "Type", "Attention", "Flags", "Net margin", ""].map((h, i) =>
          el("th", { class: i === 4 || i === 5 ? "num" : null }, h)))), tbody)));
    }
    for (const r of data.reports) tbody.append(reportRow(r));
    offset = from + data.reports.length;
    more.hidden = data.reports.length < PAGE;
  }
  const reload = () => { offset = 0; load(0); };
  symbolInput.addEventListener("input", debounce(reload, 300));

  function reportRow(r) {
    const s = r.summary || {};
    const tr = el("tr", {},
      el("td", { class: "nowrap", title: dateTime(r.created_at) }, ago(r.created_at)),
      el("td", {}, el("a", { href: `#/report/${r.id}` }, r.name || r.symbol), el("div", { class: "sub" }, r.symbol)),
      el("td", { class: "nowrap" }, r.kind === "research" ? "Full research" : "Financial analysis"),
      el("td", {}, r.kind === "research" ? attentionPill(s.attention_level, { short: true }) : el("span", { class: "muted" }, "–")),
      el("td", { class: "num" }, Number.isFinite(s.flags_triggered) ? `${s.flags_triggered} / ${s.flags_evaluated}` : "n/a"),
      el("td", { class: "num" }, pct(s.net_income_margin)),
      el("td", { class: "nowrap" },
        el("a", { class: "btn small ghost", href: `#/report/${r.id}` }, "Open"),
        el("a", { class: "btn small ghost", href: `/api/reports/${r.id}/download?format=md`, download: "" }, "MD"),
        el("a", { class: "btn small ghost", href: `/api/reports/${r.id}/download?format=json`, download: "" }, "JSON"),
        el("button", { class: "btn small ghost danger", type: "button", "aria-label": `Delete report ${r.id}`, onclick: async () => {
          if (!confirm(`Delete the ${r.kind} report for ${r.symbol} from ${dateTime(r.created_at)}? This cannot be undone.`)) return;
          try {
            await api.del(`/api/reports/${r.id}`);
            tr.remove();
            toast("Report deleted");
          } catch (e) { toast(e.message); }
        } }, "Delete")));
    return tr;
  }

  await load(0);
}
