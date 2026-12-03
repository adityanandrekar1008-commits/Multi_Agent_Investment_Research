// DOM helpers and number formatting. All text goes in through textContent,
// never innerHTML, because company names, headlines and API messages are
// third-party data.

export function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, value);
  }
  append(node, children);
  return node;
}

export function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------ numbers

const MINUS = "−";
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
export { isNum };

export function pct(v, digits = 1) {
  if (!isNum(v)) return "n/a";
  return (v < 0 ? MINUS : "") + Math.abs(v * 100).toFixed(digits) + "%";
}

export function signedPct(v, digits = 1) {
  if (!isNum(v)) return "n/a";
  const s = Math.abs(v * 100).toFixed(digits);
  return (v > 0 ? "+" : v < 0 ? MINUS : "") + s + "%";
}

export function pts(v, digits = 1) {
  if (!isNum(v)) return "n/a";
  const s = Math.abs(v * 100).toFixed(digits);
  return (v > 0 ? "+" : v < 0 ? MINUS : "") + s + " pts";
}

export function times(v, digits = 2) {
  return isNum(v) ? (v < 0 ? MINUS : "") + Math.abs(v).toFixed(digits) + "×" : "n/a";
}

export function num(v, digits = 2) {
  if (!isNum(v)) return "n/a";
  return (v < 0 ? MINUS : "") + Math.abs(v).toLocaleString("en", {
    minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function signed(v, digits = 2) {
  if (!isNum(v)) return "n/a";
  return (v > 0 ? "+" : v < 0 ? MINUS : "") + Math.abs(v).toFixed(digits);
}

const moneyFormats = new Map();
export function money(v, currency, compact = true) {
  if (!isNum(v)) return "n/a";
  const key = `${currency}|${compact}`;
  if (!moneyFormats.has(key)) {
    let f;
    try {
      f = new Intl.NumberFormat("en", currency ? {
        style: "currency", currency, notation: compact ? "compact" : "standard",
        maximumFractionDigits: compact ? 1 : 2 } : {
        notation: compact ? "compact" : "standard", maximumFractionDigits: compact ? 1 : 2 });
    } catch (e) {
      f = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
    }
    moneyFormats.set(key, f);
  }
  return moneyFormats.get(key).format(v).replace("-", MINUS);
}

export function compact(v) {
  if (!isNum(v)) return "n/a";
  return new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 })
    .format(v).replace("-", MINUS);
}

// ------------------------------------------------------------ dates

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function parseDate(s) {
  if (!s) return null;
  const d = new Date(s.length === 10 ? s + "T00:00:00Z" : s);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function monthYear(s) {
  const d = typeof s === "string" ? parseDate(s) : s;
  return d ? `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}` : "";
}

export function shortDate(s) {
  const d = typeof s === "string" ? parseDate(s) : s;
  return d ? `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}` : "";
}

export function dateTime(s) {
  const d = parseDate(s);
  if (!d) return "";
  return d.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric",
    hour: "2-digit", minute: "2-digit" });
}

export function ago(s) {
  const d = parseDate(s);
  if (!d) return "";
  const sec = Math.round((Date.now() - d.getTime()) / 1000);
  if (sec < 45) return "just now";
  const min = Math.round(sec / 60);
  if (min < 60) return `${min} min ago`;
  const h = Math.round(min / 60);
  if (h < 36) return `${h} h ago`;
  const days = Math.round(h / 24);
  if (days < 45) return `${days} days ago`;
  return shortDate(s);
}

export function hoursSince(s) {
  const d = parseDate(s);
  return d ? (Date.now() - d.getTime()) / 3600000 : Infinity;
}

// ------------------------------------------------------------ API

export class ApiError extends Error {
  constructor(status, payload) {
    const error = (payload && payload.error) || {};
    super(error.message || `HTTP ${status}`);
    this.status = status;
    this.code = error.code || "http_error";
    this.payload = payload;
  }
}

async function request(method, url, body) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(url, init);
  } catch (e) {
    throw new ApiError(0, { error: { code: "network", message: "The app server cannot be reached. Is `python main.py api` still running?" } });
  }
  let payload = null;
  try { payload = await response.json(); } catch (e) { /* empty body */ }
  if (!response.ok) throw new ApiError(response.status, payload);
  return payload;
}

export const api = {
  get: (url, params) => {
    const qs = params ? "?" + new URLSearchParams(
      Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "")).toString() : "";
    return request("GET", url + qs);
  },
  post: (url, body) => request("POST", url, body),
  del: (url) => request("DELETE", url),
};

// ------------------------------------------------------------ small UI bits

let toastTimer = null;
export function toast(message) {
  let node = document.querySelector(".toast");
  if (!node) { node = el("div", { class: "toast", role: "status" }); document.body.append(node); }
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 2600);
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function debounce(fn, ms) {
  let t = null;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

export function companyHref(symbol, tab) {
  return "#/company/" + encodeURIComponent(symbol) + (tab ? "?tab=" + tab : "");
}

export function safeUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
  } catch (e) { return null; }
}
