// Model page: how the distress model was evaluated, and the status of the
// experimental revenue-decline model.

import { el, api, num, pct, dateTime } from "../util.js";
import { tile, errorPanel } from "../components.js";
import { dotPlot, barRows, chartBlock } from "../charts.js";

export async function modelPage(view, ctx) {
  ctx.setTitle("Model");
  let m;
  try {
    m = await api.get("/api/model");
  } catch (e) {
    view.append(errorPanel({ ...e, message: e.status === 404 ? "The distress model is not trained yet. Run `python main.py distress`." : e.message }));
    return;
  }
  if (!ctx.alive()) return;
  const ev = m.evaluation;
  const years = m.training_years || [];

  view.append(
    el("div", { class: "page-head" }, el("div", {},
      el("h1", {}, "Financial-distress model"),
      el("p", { class: "sub" }, "Used by the Quantitative Risk agent. Trained on annual SEC filings of US companies; "
        + "tested on later years and on companies it never saw."))),
    el("div", { class: "tiles" },
      tile("ROC AUC", num(ev.roc_auc, 3), ev.roc_auc_95ci ? `95% interval ${num(ev.roc_auc_95ci[0], 3)}–${num(ev.roc_auc_95ci[1], 3)}` : null),
      tile("PR AUC", num(ev.pr_auc, 3), `base rate ${pct(ev.base_rate)}`),
      tile("Precision, top 10%", pct(ev.top10_precision), "of the riskiest-scored company-years"),
      tile("Training data", `${m.training_rows.toLocaleString()} company-years`,
        `${m.training_companies.toLocaleString()} companies${years.length ? `, ${years[0]}–${years[years.length - 1]}` : ""}`, { medium: true }),
      tile("Model", m.model.replace("_", " "), `trained ${dateTime(m.trained_at)}`, { medium: true })));

  if (m.comparison) {
    const ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    const subsets = Object.values(m.comparison.subsets);
    view.append(el("section", { class: "panel", style: { marginTop: "16px" } },
      el("h2", {}, "Does it beat simple rules?"),
      el("p", { class: "lede" }, m.comparison.description),
      el("div", { class: "grid-2" }, subsets.map((s) => chartBlock({
        title: s.label, sub: s.base_rate != null ? `${pct(s.base_rate)} of these company-years fell into distress` : null,
        legendItems: [{ name: "Model", color: "var(--series-1)", kind: "dot" }, { name: "Simple rule (baseline)", color: "var(--reference)", kind: "dot" }],
        chart: dotPlot({
          domain: [0.5, 1.0], ticks, tickFormat: (t) => t.toFixed(1),
          rows: [...s.methods].sort((x, y) => y.auc - x.auc).map((x) => ({
            label: x.label, value: x.auc, valueText: num(x.auc, 3),
            color: x.kind === "model" ? "var(--series-1)" : "var(--reference)",
            tooltip: { head: x.label, rows: [{ value: num(x.auc, 3), name: "ROC AUC" },
              x.ci ? { value: `${num(x.ci[0], 3)}–${num(x.ci[1], 3)}`, name: "95% interval" } : null].filter(Boolean) },
          })),
          ariaLabel: `ROC AUC by method, ${s.label}`,
        }),
      })))));
  }

  const importance = (m.global_importance || []).slice(0, 10);
  view.append(el("div", { class: "grid-2", style: { marginTop: "16px" } },
    el("section", { class: "panel" },
      chartBlock({ title: "What the model relies on most", sub: "Mean absolute SHAP value across the training data.",
        chart: barRows({ items: importance.map((g) => ({ label: g.description, value: g.mean_abs_shap, color: "var(--series-1)",
          valueText: num(g.mean_abs_shap, 3), tooltip: { head: g.description, rows: [{ value: num(g.mean_abs_shap, 3), name: "mean |SHAP|" }] } })),
          ariaLabel: "Feature importance" }) })),
    el("section", { class: "panel" },
      el("h2", {}, "Definition and caveats"),
      el("ul", { class: "notes" },
        el("li", {}, "Distress within the next fiscal year: a loss together with negative operating cash flow, negative equity, or operating income below interest expense."),
        el("li", {}, "Scores are rankings, not calibrated probabilities. The app shows them as “riskier than X% of company-years”."),
        el("li", {}, "Trained on US SEC filers. For other markets the inputs come from Yahoo Finance, whose definitions differ slightly; company size is converted to US dollars."),
        el("li", {}, "Banks and insurers are excluded: their balance sheets do not fit these ratios.")))));

  if (m.conclusions && m.conclusions.length) {
    view.append(el("section", { class: "panel", style: { marginTop: "16px" } },
      el("details", {}, el("summary", {}, `All evaluation results (${m.conclusions.length})`),
        el("ul", { class: "notes" }, m.conclusions.map((c) => el("li", {}, c))))));
  }

  view.append(el("section", { class: "panel experimental" },
    el("div", { class: "panel-head" }, el("h2", {}, "Revenue-decline model"), el("span", { class: "badge" }, "Experimental")),
    el("p", {}, "Predicts whether next quarter's revenue will be lower than this quarter's from five ratios. Evaluation found no evidence that it "
      + "beats chance (also on 429 SEC EDGAR quarters); a simple same-calendar-quarter rule did much better. "
      + "The app shows its score only on the Risk tab, labelled as experimental, and never uses it for signals or the attention level."),
    el("p", { class: "muted small" }, "Details: reports/model_evaluation.md and reports/sec_edgar/ in the repository.")));
}
