"""Agent tools for the idea explorer (exposed through the MCP server; plain functions too).
Every function returns short markdown, never raw rows."""
from __future__ import annotations

import json

import pandas as pd

from lab.alpha import coverage as C
from lab.alpha import dossier as D
from lab.alpha import engine as E


def _as_dict(x):
    if x is None or isinstance(x, dict):
        return x or {}
    return json.loads(x)


def venues() -> str:
    return C.venues_table()


def coverage(idea: str) -> str:
    return C.coverage(idea)


def signals() -> str:
    E.load_ideas()
    if not E.SIGNALS:
        return "(no python signals registered yet; write one in lab/alpha/ideas/<slug>.py or use test_sql_idea)"
    rows = [{"signal": s.name, "story": s.story[:90], "counterparty": s.counterparty[:60], "defaults": json.dumps(s.defaults)}
            for s in E.SIGNALS.values()]
    return pd.DataFrame(rows).to_markdown(index=False)


def preview_sql_events(sql: str, limit: int = 10) -> str:
    """Check an event definition BEFORE testing it (not counted as a test): how many events,
    per year, per asset, and a sample. The query must return asset, ts, direction."""
    from lab.ai import tools
    import re
    if not re.match(r"^\s*(select|with)\b", sql, re.I) or tools.FORBIDDEN.search(sql):
        return "read-only SELECT/WITH only"
    try:
        ev = tools._db().execute(sql).df()
    except Exception as e:
        return f"SQL error: {e}"
    if not {"asset", "ts", "direction"} <= set(ev.columns):
        return f"query must return asset, ts, direction; got {list(ev.columns)}"
    if ev.empty:
        return "0 events"
    t = pd.to_datetime(ev["ts"])
    by_year = t.dt.year.value_counts().sort_index()
    out = [f"{len(ev):,} events, {ev['asset'].nunique()} assets, {t.min()} to {t.max()}, "
           f"long share {(ev['direction'] > 0).mean():.0%}",
           "per year: " + ", ".join(f"{y}: {n}" for y, n in by_year.items()),
           ev["asset"].value_counts().head(10).to_markdown(), "", ev.head(limit).to_markdown(index=False)]
    return "\n".join(out)


def _result_md(r: dict) -> str:
    lines = [f"**{r['verdict']}** — {r['name']} ({r['stage']}; hurdle t {r['required_t']:.2f} after {r['n_tests']} tests; "
             f"deflated Sharpe {r.get('dsr', float('nan')):.2f})",
             *[f"- {'PASS' if v else 'FAIL'} {k}" for k, v in r["checks"].items()]]
    if "summary" in r:
        lines += ["", r["summary"].round(2).to_markdown(index=False)]
    if "perf" in r:
        lines += ["", pd.DataFrame([r["perf"]]).round(2).to_markdown(index=False)]
    lines += ["", f"report: {r['report']}"]
    return "\n".join(lines)


def test_sql_idea(name: str, sql: str, horizon: str = "1d", space: dict | str | None = None,
                  params: dict | str | None = None, extra_horizons: list | None = None, latency: str = "0s",
                  story: str = "", counterparty: str = "", note: str = "", final: bool = False,
                  baseline: str = "time_of_day", placebo: str = "dates") -> str:
    try:
        r = E.evaluate_sql(sql, name, space=_as_dict(space), params=_as_dict(params), horizon=horizon,
                           extra_horizons=tuple(extra_horizons or ()), latency=latency, story=story,
                           counterparty=counterparty, note=note, final=final, baseline=baseline, placebo=placebo)
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
    return _result_md(r)


def test_signal(name: str, horizon: str = "1d", params: dict | str | None = None, space: dict | str | None = None,
                extra_horizons: list | None = None, latency: str = "0s", note: str = "", final: bool = False,
                baseline: str = "time_of_day", placebo: str = "dates") -> str:
    E.load_ideas()
    try:
        r = E.evaluate(name, _as_dict(params), _as_dict(space), horizon=horizon,
                       extra_horizons=tuple(extra_horizons or ()), latency=latency, note=note, final=final,
                       baseline=baseline, placebo=placebo)
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
    return _result_md(r)


def idea_new(idea: str) -> str:
    s = D.new(idea)
    return f"dossier: notes/ideas/{s}.md (slug `{s}`)\n\n" + D.read(s)


def idea_read(slug: str) -> str:
    return D.read(slug)


def idea_note(slug: str, section: str, text: str, replace: bool = False) -> str:
    try:
        return D.note(slug, section, text, replace)
    except Exception as e:
        return f"error: {e}"


def ideas() -> str:
    D.DIR.mkdir(parents=True, exist_ok=True)
    D._index()
    return D.INDEX.read_text()


def test_leadlag(x: str, y: str, lookbacks: list | None = None, horizons: list | None = None,
                 x_sql: str | None = None, x_is_level: bool = False, note: str = "", final: bool = False) -> str:
    """x = 'venue:symbol', or give x_sql returning (ts, value) known at ts (e.g. a wallet's net
    position, funding, attention); y = 'venue:symbol' to predict."""
    from lab.alpha import leadlag as LL
    from lab.ai import tools
    import re
    try:
        if x_sql:
            if not re.match(r"^\s*(select|with)\b", x_sql, re.I) or tools.FORBIDDEN.search(x_sql):
                return "read-only SELECT/WITH only"
            df = tools._db().execute(x_sql).df()
            xs = pd.Series(df["value"].to_numpy(), index=pd.to_datetime(df["ts"]), name=x or "sql")
        else:
            xs = x
        r = LL.leadlag(xs, y, tuple(lookbacks or (1, 5)), tuple(horizons or (1, 5)), name=f"leadlag:{x}->{y}",
                       x_is_level=x_is_level, final=final, note=note)
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
    return (f"**{r['verdict']}** ({r['stage']}, holdout {r['holdout']}; hurdle t {r['required_t']:.2f} after {r['n_tests']} tests)\n\n"
            + r["table"].round(3).to_markdown(index=False)
            + "\n\nbps_per_sd = Y's next-H-session return per 1 sd of X's L-session change; t_nw = Newey-West t; "
              "same_day_corr explains but is not tradable; reverse_t_nw = does Y lead X instead.")
