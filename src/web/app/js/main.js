// Router, theme switch and header search.

import { $, el } from "./util.js";
import { searchBox } from "./components.js";
import { drawAllCharts, hideTooltip } from "./charts.js";
import { dashboardPage } from "./pages/dashboard.js";
import { companyPage, reportPage } from "./pages/company.js";
import { comparePage } from "./pages/compare.js";
import { historyPage } from "./pages/history.js";
import { modelPage } from "./pages/model.js";

const ROUTES = [
  [/^\/?$/, "dashboard", () => dashboardPage],
  [/^\/company\/(.+)$/, "company", (m) => (view, ctx) => companyPage(view, ctx, decodeURIComponent(m[1]))],
  [/^\/report\/(\d+)$/, "history", (m) => (view, ctx) => reportPage(view, ctx, Number(m[1]))],
  [/^\/compare$/, "compare", () => comparePage],
  [/^\/history$/, "history", () => historyPage],
  [/^\/model$/, "model", () => modelPage],
];

let generation = 0;

function parseHash() {
  const raw = location.hash.replace(/^#/, "") || "/";
  const [path, query = ""] = raw.split("?");
  return { path, params: new URLSearchParams(query) };
}

async function route() {
  const gen = ++generation;
  const { path, params } = parseHash();
  const view = $("view");
  hideTooltip();
  let page = null, name = "dashboard";
  for (const [re, routeName, factory] of ROUTES) {
    const m = path.match(re);
    if (m) { page = factory(m); name = routeName; break; }
  }
  document.querySelectorAll(".nav a").forEach((a) =>
    a.setAttribute("aria-current", a.dataset.route === name ? "page" : "false"));
  const ctx = { params, alive: () => gen === generation, setTitle: (t) => { document.title = t ? `${t} · Investment Research` : "Investment Research"; } };
  view.replaceChildren();
  ctx.setTitle(null);
  if (!page) {
    view.append(el("section", { class: "panel" }, el("h2", {}, "Page not found"),
      el("p", {}, el("a", { href: "#/" }, "Back to the dashboard"))));
    return;
  }
  try {
    await page(view, ctx);
  } catch (e) {
    console.error(e);
    if (ctx.alive()) {
      view.append(el("section", { class: "panel error-box" }, el("h2", {}, "This page failed to load"),
        el("p", {}, String(e.message || e))));
    }
  }
  if (ctx.alive()) window.scrollTo({ top: 0 });
}

// ------------------------------------------------------------ theme

const THEMES = ["system", "light", "dark"];
function applyTheme(theme) {
  if (theme === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  const btn = $("theme");
  btn.title = `Theme: ${theme}`;
  btn.replaceChildren(document.createTextNode(theme === "dark" ? "☾" : theme === "light" ? "☀" : "◐"));
}
function initTheme() {
  let theme = "system";
  try { theme = localStorage.getItem("theme") || "system"; } catch (e) { /* private mode */ }
  applyTheme(theme);
  $("theme").addEventListener("click", () => {
    const next = THEMES[(THEMES.indexOf(document.documentElement.dataset.theme || "system") + 1) % THEMES.length];
    try { localStorage.setItem("theme", next); } catch (e) { /* ignore */ }
    applyTheme(next);
    // Charts read colours through CSS variables, so they follow without a redraw.
  });
}

// ------------------------------------------------------------ boot

$("top-search").replaceWith(Object.assign(searchBox({ placeholder: "Search company or ticker" }), { id: "top-search" }));
initTheme();
window.addEventListener("hashchange", route);
window.addEventListener("beforeprint", () => drawAllCharts(680));
document.addEventListener("keydown", (ev) => {
  if (ev.key === "/" && !/input|textarea|select/i.test(document.activeElement.tagName)) {
    ev.preventDefault();
    document.querySelector("#top-search input").focus();
  }
});
route();
