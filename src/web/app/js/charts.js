// Small SVG/HTML chart kit: line (crosshair + tooltip), grouped columns,
// horizontal bar rows (incl. diverging) and dot plots.
// Marks: 2px lines, <=24px columns with 4px rounded data-ends, 8px dots with a
// 2px surface ring, hairline solid gridlines, one y-axis only. Text uses ink
// tokens, never the series colour.

import { el, svg, monthYear } from "./util.js";

// ------------------------------------------------------------ tooltip

let tip = null;
function tooltipNode() {
  if (!tip) {
    tip = el("div", { class: "viz-tooltip", role: "tooltip", hidden: true });
    document.body.append(tip);
  }
  return tip;
}

export function showTooltip(clientX, clientY, head, rows) {
  const node = tooltipNode();
  node.replaceChildren(
    head ? el("div", { class: "tt-head" }, head) : null,
    ...rows.map((r) => el("div", { class: "tt-row" },
      r.color ? el("span", { class: "tt-key", style: { borderTopColor: r.color } }) : null,
      el("span", { class: "tt-val" }, r.value),
      r.name ? el("span", { class: "tt-name" }, r.name) : null,
      r.extra ? el("span", { class: "tt-extra" }, r.extra) : null)));
  node.hidden = false;
  const pad = 14, w = node.offsetWidth, h = node.offsetHeight;
  let x = clientX + pad, y = clientY + pad;
  if (x + w > window.innerWidth - 8) x = clientX - w - pad;
  if (y + h > window.innerHeight - 8) y = clientY - h - pad;
  node.style.left = Math.max(8, x) + "px";
  node.style.top = Math.max(8, y) + "px";
}

export function hideTooltip() {
  if (tip) tip.hidden = true;
}

// ------------------------------------------------------------ helpers

export function cssVar(name) {
  return `var(${name})`;
}

function niceStep(range, count) {
  const raw = range / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return step * mag;
}

export function niceTicks(min, max, count = 5) {
  if (!(Number.isFinite(min) && Number.isFinite(max))) return [0, 1];
  if (min === max) { const d = Math.abs(min) * 0.1 || 1; min -= d; max += d; }
  const step = niceStep(max - min, count);
  const lo = Math.floor(min / step) * step, hi = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(Math.abs(v) < step / 1e6 ? 0 : +v.toPrecision(12));
  return ticks;
}

function textWidth(s) {
  return String(s).length * 6.6 + 4;
}

function responsive(container, draw) {
  let last = 0;
  const run = (width) => {
    width = Math.floor(width);
    if (width > 0 && Math.abs(width - last) > 1) { last = width; draw(width); }
  };
  container._draw = (width) => { last = 0; run(width || container.clientWidth || 680); };
  const ro = new ResizeObserver((entries) => run(entries[0].contentRect.width));
  ro.observe(container);
  return container;
}

export function legend(items) {
  return el("div", { class: "legend" }, items.map((it) => el("span", { class: "key" },
    el("span", { class: it.kind || "line", style: it.kind === "line" || !it.kind
      ? { borderTopColor: it.color } : { background: it.color } }),
    it.name)));
}

export function chartBlock({ title, sub, legendItems, chart, extra }) {
  return el("div", { class: "chart-block" },
    title ? el("div", { class: "chart-title" }, title) : null,
    sub ? el("div", { class: "chart-sub" }, sub) : null,
    legendItems && legendItems.length > 1 ? legend(legendItems) : null,
    chart, extra || null);
}

function roundedColumn(x, y0, y1, w, r) {
  // Column from baseline y0 to data end y1 with rounded corners at the data end only.
  const h = Math.abs(y1 - y0);
  r = Math.min(r, w / 2, h);
  if (y1 <= y0) { // upward
    return `M${x},${y0}V${y1 + r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 + r}V${y0}Z`;
  }
  return `M${x},${y0}V${y1 - r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 - r}V${y0}Z`;
}

function bisectNearest(xs, x) {
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < x) lo = mid; else hi = mid;
  }
  return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
}

// ------------------------------------------------------------ line chart

/**
 * series: [{name, color, points: [{x: Date|number, y: number|null, extra?: string}]}]
 * xType: "time" | "point" (points use x = index; pass categories for labels)
 */
export function lineChart({ series, xType = "time", categories = [], height = 260,
                            yFormat = String, tickFormat, xLabel, refY = null,
                            endLabels = true, ariaLabel = "Line chart" }) {
  const container = el("div", { class: "chart", role: "img", "aria-label": ariaLabel });
  tickFormat = tickFormat || yFormat;
  const all = series.flatMap((s) => s.points.filter((p) => Number.isFinite(p.y)));
  if (!all.length) {
    container.append(el("p", { class: "muted small" }, "No data to chart."));
    return container;
  }
  const xv = (p) => (xType === "time" ? +p.x : p.x);
  const xs0 = series[0].points.map(xv);

  responsive(container, (width) => {
    const ys = all.map((p) => p.y).concat(refY !== null ? [refY] : []);
    const ticks = niceTicks(Math.min(...ys), Math.max(...ys), height > 200 ? 5 : 4);
    const yMin = ticks[0], yMax = ticks[ticks.length - 1];
    const left = Math.max(...ticks.map((t) => textWidth(tickFormat(t)))) + 8;
    const labelText = (s) => {
      const last = [...s.points].reverse().find((p) => Number.isFinite(p.y));
      return last ? `${s.name} ${yFormat(last.y)}` : "";
    };
    let right = 12;
    const wantLabels = endLabels && width > 420;
    if (wantLabels) right = Math.min(170, Math.max(...series.map((s) => textWidth(labelText(s))))) + 14;
    const top = 10, bottom = 26;
    const pw = Math.max(40, width - left - right), ph = height - top - bottom;
    const allX = all.map(xv);
    const xMin = xType === "time" ? Math.min(...allX) : 0;
    const xMax = xType === "time" ? Math.max(...allX) : Math.max(1, categories.length - 1);
    const pad = xType === "point" ? Math.min(28, pw / (categories.length * 2 || 2)) : 0;
    const sx = (x) => left + pad + ((x - xMin) / (xMax - xMin || 1)) * (pw - 2 * pad);
    const sy = (y) => top + (1 - (y - yMin) / (yMax - yMin || 1)) * ph;

    const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}` });
    for (const t of ticks) {
      root.append(svg("line", { class: t === yMin ? "baseline" : "gridline", x1: left, x2: left + pw, y1: sy(t), y2: sy(t) }));
      root.append(svg("text", { x: left - 8, y: sy(t) + 4, "text-anchor": "end" }, tickFormat(t)));
    }
    if (refY !== null && refY > yMin && refY < yMax) {
      root.append(svg("line", { class: "baseline", x1: left, x2: left + pw, y1: sy(refY), y2: sy(refY) }));
    }

    // x ticks
    if (xType === "time") {
      const d0 = new Date(xMin), d1 = new Date(xMax);
      const months = (d1.getUTCFullYear() - d0.getUTCFullYear()) * 12 + d1.getUTCMonth() - d0.getUTCMonth();
      const target = Math.max(2, Math.floor(pw / 90));
      const step = [1, 2, 3, 6, 12, 24].find((s) => months / s <= target) || 36;
      const start = new Date(Date.UTC(d0.getUTCFullYear(), d0.getUTCMonth() + 1, 1));
      start.setUTCMonth(Math.ceil(start.getUTCMonth() / step) * step);
      for (let d = start; +d <= xMax; d = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + step, 1))) {
        const x = sx(+d);
        if (x < left + 16 || x > left + pw - 16) continue;
        root.append(svg("text", { x, y: height - 6, "text-anchor": "middle" }, monthYear(d)));
      }
    } else {
      const every = Math.ceil(categories.length / Math.max(1, Math.floor(pw / 74)));
      categories.forEach((c, i) => {
        if (i % every && i !== categories.length - 1) return;
        root.append(svg("text", { x: sx(i), y: height - 6, "text-anchor": "middle" }, c));
      });
    }

    // lines
    for (const s of series) {
      let d = "", pen = false;
      for (const p of s.points) {
        if (!Number.isFinite(p.y)) { pen = false; continue; }
        d += `${pen ? "L" : "M"}${sx(xv(p)).toFixed(1)},${sy(p.y).toFixed(1)}`;
        pen = true;
      }
      root.append(svg("path", { d, fill: "none", stroke: s.color, "stroke-width": 2,
        "stroke-linejoin": "round", "stroke-linecap": "round" }));
      if (xType === "point") {
        for (const p of s.points) {
          if (!Number.isFinite(p.y)) continue;
          root.append(svg("circle", { cx: sx(xv(p)), cy: sy(p.y), r: 4, fill: s.color,
            stroke: "var(--surface)", "stroke-width": 2 }));
        }
      }
    }

    // end dots + labels (skipped, not nudged, when they would collide)
    const ends = series.map((s) => {
      const last = [...s.points].reverse().find((p) => Number.isFinite(p.y));
      return last ? { s, p: last, y: sy(last.y) } : null;
    }).filter(Boolean);
    for (const e of ends) {
      if (xType === "time") {
        root.append(svg("circle", { cx: sx(xv(e.p)), cy: e.y, r: 4, fill: e.s.color,
          stroke: "var(--surface)", "stroke-width": 2 }));
      }
    }
    const sorted = [...ends].sort((a, b) => a.y - b.y);
    const collide = sorted.some((e, i) => i > 0 && e.y - sorted[i - 1].y < 15);
    if (wantLabels && !collide) {
      for (const e of ends) {
        root.append(svg("text", { class: "end-label", x: sx(xv(e.p)) + 9, y: e.y + 4 }, labelText(e.s)));
      }
    }

    // crosshair layer
    const hover = svg("g", { "pointer-events": "none", visibility: "hidden" });
    const cross = svg("line", { class: "crosshair", y1: top, y2: top + ph });
    hover.append(cross);
    const dots = series.map((s) => {
      const c = svg("circle", { r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 });
      hover.append(c);
      return c;
    });
    root.append(hover);
    const overlay = svg("rect", { class: "overlay", x: left, y: top, width: pw, height: ph, tabindex: 0,
      "aria-label": ariaLabel + ". Use the arrow keys to read values." });
    root.append(overlay);

    const seriesX = series.map((s) => s.points.map(xv));
    let current = -1;
    const showAt = (i, clientX, clientY) => {
      current = i = Math.max(0, Math.min(xs0.length - 1, i));
      const x0 = xs0[i];
      cross.setAttribute("x1", sx(x0)); cross.setAttribute("x2", sx(x0));
      const rows = [];
      series.forEach((s, k) => {
        const j = k === 0 ? i : bisectNearest(seriesX[k], x0);
        const p = s.points[j];
        const ok = p && Number.isFinite(p.y) && (xType === "point" || Math.abs(seriesX[k][j] - x0) < 5 * 864e5);
        dots[k].setAttribute("visibility", ok ? "visible" : "hidden");
        if (ok) {
          dots[k].setAttribute("cx", sx(xv(p))); dots[k].setAttribute("cy", sy(p.y));
          rows.push({ color: s.color, value: yFormat(p.y), name: s.name, extra: p.extra });
        }
      });
      hover.setAttribute("visibility", "visible");
      const head = xType === "time" ? xLabel ? xLabel(new Date(x0)) : new Date(x0).toISOString().slice(0, 10)
        : categories[i];
      const box = root.getBoundingClientRect();
      showTooltip(clientX ?? box.left + sx(x0), clientY ?? box.top + top + 20, head, rows);
    };
    const hide = () => { hover.setAttribute("visibility", "hidden"); hideTooltip(); };
    overlay.addEventListener("pointermove", (ev) => {
      const box = root.getBoundingClientRect();
      const px = ev.clientX - box.left;
      const x = xMin + ((px - left - pad) / (pw - 2 * pad)) * (xMax - xMin);
      showAt(xType === "time" ? bisectNearest(xs0, x) : Math.round(x), ev.clientX, ev.clientY);
    });
    overlay.addEventListener("pointerleave", hide);
    overlay.addEventListener("blur", hide);
    overlay.addEventListener("keydown", (ev) => {
      const stepSize = xType === "time" ? Math.max(1, Math.round(xs0.length / 40)) : 1;
      if (ev.key === "ArrowRight") { showAt(current < 0 ? 0 : current + stepSize); ev.preventDefault(); }
      else if (ev.key === "ArrowLeft") { showAt(current < 0 ? xs0.length - 1 : current - stepSize); ev.preventDefault(); }
      else if (ev.key === "Escape") hide();
    });
    container.replaceChildren(root);
  });
  return container;
}

// ------------------------------------------------------------ grouped columns

/** categories: [label]; series: [{name, color, values: [number|null]}] */
export function columnChart({ categories, series, height = 260, yFormat = String,
                              tickFormat, ariaLabel = "Column chart" }) {
  const container = el("div", { class: "chart", role: "img", "aria-label": ariaLabel });
  tickFormat = tickFormat || yFormat;
  const vals = series.flatMap((s) => s.values.filter(Number.isFinite));
  if (!vals.length) {
    container.append(el("p", { class: "muted small" }, "No data to chart."));
    return container;
  }
  responsive(container, (width) => {
    const ticks = niceTicks(Math.min(0, ...vals), Math.max(0, ...vals), 5);
    const yMin = ticks[0], yMax = ticks[ticks.length - 1];
    const left = Math.max(...ticks.map((t) => textWidth(tickFormat(t)))) + 8;
    const top = 10, bottom = 26, right = 8;
    const pw = Math.max(40, width - left - right), ph = height - top - bottom;
    const sy = (y) => top + (1 - (y - yMin) / (yMax - yMin || 1)) * ph;
    const band = pw / categories.length;
    const k = series.length, gap = 2;
    const barW = Math.max(4, Math.min(24, (band * 0.72 - gap * (k - 1)) / k));
    const groupW = barW * k + gap * (k - 1);

    const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}` });
    for (const t of ticks) {
      if (t === 0) continue;
      root.append(svg("line", { class: "gridline", x1: left, x2: left + pw, y1: sy(t), y2: sy(t) }));
    }
    for (const t of ticks) {
      root.append(svg("text", { x: left - 8, y: sy(t) + 4, "text-anchor": "end" }, tickFormat(t)));
    }
    const groups = [];
    categories.forEach((c, i) => {
      const x0 = left + band * i + (band - groupW) / 2;
      const g = svg("g", { class: "bar" });
      series.forEach((s, j) => {
        const v = s.values[i];
        if (!Number.isFinite(v) || v === 0) return;
        g.append(svg("path", { d: roundedColumn(x0 + j * (barW + gap), sy(0), sy(v), barW, 4), fill: s.color }));
      });
      root.append(g);
      groups.push(g);
      const every = Math.ceil(categories.length / Math.max(1, Math.floor(pw / 70)));
      if (i % every === 0 || i === categories.length - 1) {
        root.append(svg("text", { x: left + band * (i + 0.5), y: height - 6, "text-anchor": "middle" }, c));
      }
    });
    root.append(svg("line", { class: "baseline", x1: left, x2: left + pw, y1: sy(0), y2: sy(0) }));

    // per-category hit areas (wider than the bars)
    categories.forEach((c, i) => {
      const hit = svg("rect", { class: "overlay", x: left + band * i, y: top, width: band, height: ph,
        tabindex: 0, "aria-label": `${c}: ` + series.map((s) => `${s.name} ${yFormat(s.values[i])}`).join(", ") });
      const show = (ev) => {
        groups.forEach((g, j) => g.classList.toggle("dim", j !== i));
        const box = hit.getBoundingClientRect();
        showTooltip(ev && ev.clientX ? ev.clientX : box.left + box.width / 2,
          ev && ev.clientY ? ev.clientY : box.top + 20, c,
          series.map((s) => ({ color: s.color, value: Number.isFinite(s.values[i]) ? yFormat(s.values[i]) : "n/a", name: s.name })));
      };
      const hide = () => { groups.forEach((g) => g.classList.remove("dim")); hideTooltip(); };
      hit.addEventListener("pointermove", show);
      hit.addEventListener("focus", () => show());
      hit.addEventListener("pointerleave", hide);
      hit.addEventListener("blur", hide);
      root.append(hit);
    });
    container.replaceChildren(root);
  });
  return container;
}

// ------------------------------------------------------------ horizontal bar rows

/**
 * items: [{label, sub?, value, color, valueText, tooltip?: {head, rows}}]
 * diverging: bars grow left/right from a centre zero line.
 */
export function barRows({ items, diverging = false, ariaLabel = "Bar chart" }) {
  const root = el("div", { class: "hbars", role: "list", "aria-label": ariaLabel });
  const max = Math.max(...items.map((it) => Math.abs(it.value)), 1e-9);
  const span = diverging ? 38 : 78; // % of track for the largest bar (room for the value text)
  const zero = diverging ? 50 : 0;
  for (const it of items) {
    const w = (Math.abs(it.value) / max) * span;
    const negative = it.value < 0;
    const bar = el("div", { class: "hbar " + (negative && diverging ? "neg" : "pos"), style: {
      background: it.color, width: `max(2px, ${w}%)`,
      left: negative && diverging ? `${zero - w}%` : `${zero}%` } });
    const val = el("span", { class: "val", style: negative && diverging
      ? { right: `calc(${100 - zero + w}% + 6px)` } : { left: `calc(${zero + w}% + 6px)` } }, it.valueText);
    const track = el("div", { class: "track" }, diverging ? el("div", { class: "zero", style: { left: "50%" } }) : null, bar, val);
    const label = el("div", { class: "lbl" }, it.label, it.sub ? el("span", { class: "sub" }, it.sub) : null);
    const row = el("div", { class: "row-hit", role: "listitem", tabindex: it.tooltip ? 0 : null,
      "aria-label": `${it.label}: ${it.valueText}` }, label, track);
    if (it.tooltip) {
      const show = (ev) => {
        const box = track.getBoundingClientRect();
        showTooltip(ev && ev.clientX ? ev.clientX : box.left + box.width / 2,
          ev && ev.clientY ? ev.clientY : box.top, it.tooltip.head, it.tooltip.rows);
      };
      for (const n of [label, track]) {
        n.addEventListener("pointermove", show);
        n.addEventListener("pointerleave", hideTooltip);
      }
      row.addEventListener("focus", () => show());
      row.addEventListener("blur", hideTooltip);
    }
    root.append(row);
  }
  return root;
}

// ------------------------------------------------------------ dot plot

/** rows: [{label, value, color, valueText, tooltip?}]; domain [lo, hi]; ticks [] */
export function dotPlot({ rows, domain, ticks, tickFormat = String, ariaLabel = "Dot plot" }) {
  const [lo, hi] = domain;
  const pos = (v) => `${Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100))}%`;
  const root = el("div", { class: "dotplot", role: "list", "aria-label": ariaLabel });
  for (const r of rows) {
    const track = el("div", { class: "track" }, el("span", { class: "dt", style: { left: pos(r.value), background: r.color } }));
    if (r.tooltip) {
      track.addEventListener("pointermove", (ev) => showTooltip(ev.clientX, ev.clientY, r.tooltip.head, r.tooltip.rows));
      track.addEventListener("pointerleave", hideTooltip);
    }
    root.append(el("div", { class: "lbl", role: "listitem" }, r.label), track,
      el("div", { class: "v" }, r.valueText));
  }
  root.append(el("div"), el("div", { class: "axis", "aria-hidden": "true" },
    ticks.map((t) => el("span", { style: { left: pos(t) } }, tickFormat(t)))), el("div"));
  return root;
}

// ------------------------------------------------------------ print support

export function drawAllCharts(width) {
  document.querySelectorAll(".chart").forEach((c) => {
    if (c._draw && !c.querySelector("svg")) c._draw(width);
  });
}
