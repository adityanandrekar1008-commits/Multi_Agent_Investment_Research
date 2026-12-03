"""Markdown export of saved reports (research_report/1.0 and company_analysis/1.0)."""

from __future__ import annotations

from src.pipeline.report import render_company_report

AGENT_LABELS = {"quantitative_risk": "Quantitative Risk Agent", "market": "Market Agent",
                "news": "News Agent"}


def _cell(text):
    return str("" if text is None else text).replace("|", "/").replace("\n", " ")


def _pct(value, signed=False):
    if value is None:
        return "n/a"
    return f"{value:+.1%}" if signed else f"{value:.1%}"


def _num(value, fmt="{:.2f}"):
    return "n/a" if value is None else fmt.format(value)


def _demote(markdown):
    """Push every heading one level down so a report can be embedded."""
    return "\n".join("#" + line if line.startswith("#") else line
                     for line in markdown.splitlines())


def render_research_report(report):
    company, manager, agents = report["company"], report["manager"], report["agents"]
    out = [
        f"# Research report: {company.get('name') or company['symbol']} ({company['symbol']})",
        "",
        f"Generated {report['generated_at']}. "
        + " · ".join(filter(None, [company.get("exchange"), company.get("sector"),
                                   company.get("industry"), company.get("country")])),
        "",
        f"**Attention level: {manager['attention_level']}.** {manager['attention_rule']}",
        "",
        f"## Summary ({manager['summary_source']})",
        "",
        manager["summary"],
        "",
    ]
    if manager["cross_checks"]:
        out += ["## Where the agents agree or conflict", ""]
        out += [f"- **{n['type']}**: {n['detail']}" for n in manager["cross_checks"]]
        out.append("")

    findings = [f for f in manager["key_findings"]
                if f["direction"] == "negative" or f["severity"] != "info"]
    out += ["## Key findings", ""]
    if findings:
        out += ["| Severity | Agent | Finding | Detail |", "|---|---|---|---|"]
        out += [f"| {f['severity']} | {AGENT_LABELS.get(f['agent'], f['agent'])} | "
                f"{_cell(f['title'])} | {_cell(f['detail'])} |" for f in findings]
    else:
        out.append("No notable findings.")
    out.append("")

    out += ["## Agents", ""]
    for key, agent in agents.items():
        out += [f"### {AGENT_LABELS.get(key, key)} ({agent['status']})", "", agent["summary"], ""]
        if key == "quantitative_risk":
            d = agent["data"].get("distress") or {}
            if d.get("status") == "available":
                out.append(f"Distress model ({d['model']}, {d['fiscal_year_end']} statements): "
                           f"riskier than {d['riskier_than_percent_of_training']}% of training "
                           "company-years. Main drivers:")
                out.append("")
                out += [f"- {f['description']}: {f['effect']} (SHAP {f['shap']:+.3f})"
                        for f in d.get("top_factors", [])]
                out.append("")
            elif d:
                out += [f"Distress model not applied: {d.get('reason')}", ""]
        if key == "market" and agent["data"]:
            m = agent["data"]
            out += ["| Measure | Value |", "|---|---|",
                    f"| Last close ({m.get('as_of')}) | {_num(m.get('last_close'))} |",
                    f"| 12-month return | {_pct(m.get('return_12m'), True)} |",
                    f"| vs {m.get('benchmark')} | {_pct(m.get('relative_return_12m'), True)} |",
                    f"| Volatility (1y, annualised) | {_pct(m.get('volatility_1y'))} |",
                    f"| Largest fall (1y) | {_pct(m.get('max_drawdown_1y'))} |",
                    f"| Beta (1y) | {_num(m.get('beta_1y'))} |", ""]
        if key == "news" and agent["data"].get("headlines"):
            out.append("Recent headlines (sentiment, event):")
            out.append("")
            for h in agent["data"]["headlines"][:15]:
                out.append(f"- {h['sentiment']:+.2f} [{h['event']}] {_cell(h['title'])}"
                           + (f" ({_cell(h['publisher'])})" if h.get("publisher") else ""))
            out.append("")
        if agent.get("sources"):
            out += ["Sources: " + "; ".join(agent["sources"]), ""]

    if report.get("analysis") and report["analysis"].get("status") == "ok":
        out += ["---", "", _demote(render_company_report(report["analysis"])), ""]
    out += ["---", "", f"*{report['disclaimer']}*", ""]
    return "\n".join(out)


def render_markdown(kind, payload):
    if kind == "research":
        return render_research_report(payload)
    return render_company_report(payload)
