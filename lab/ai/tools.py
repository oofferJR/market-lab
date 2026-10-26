"""Plain functions an AI agent calls. Each returns compact text (markdown), never raw dumps.
The MCP server exposes these; they also work directly from Python or a notebook."""
from __future__ import annotations

import json
import re

import pandas as pd

from lab import config, lake
from lab.ai import analogs, search as fts

MAX_ROWS = 200
_con = None
FORBIDDEN = re.compile(r"\b(copy|attach|detach|install|load|create|insert|update|delete|drop|alter|export|"
                       r"import|pragma|set|call|checkpoint|vacuum|read_csv|read_json|read_text|read_blob|"
                       r"write|glob|httpfs|s3)\b", re.I)


def _db():
    """Connection for agent-supplied SQL: sandboxed by DuckDB itself, not just the regex.
    File access is limited to the lake folder, then locked, so a query can't read your key
    file or anything else on disk (read_csv_auto, sniff_csv, '...' literals all fail)."""
    global _con
    if _con is None:
        con = lake.connect()
        lake_dir = str(config.LAKE.resolve()).replace("'", "''")
        con.execute(f"SET allowed_directories = ['{lake_dir}']")
        con.execute("SET enable_external_access = false")
        con.execute("SET autoinstall_known_extensions = false")
        con.execute("SET autoload_known_extensions = false")
        con.execute("SET lock_configuration = true")
        _con = con
    return _con


def _md(df: pd.DataFrame, max_rows=MAX_ROWS) -> str:
    if df is None or df.empty:
        return "(no rows)"
    note = f"\n\n({len(df):,} rows; showing first {max_rows})" if len(df) > max_rows else ""
    return df.head(max_rows).to_markdown(index=False, floatfmt=".4g") + note


def catalog() -> str:
    c = lake.catalog(_db())
    if c.empty:
        return "The lake is empty. Run the downloaders, then `python -m lab.lake build`."
    return "\n\n".join(f"### {r['table']}  ({r['rows']:,} rows, {r['from']} → {r['to']})\n{r['about']}\ncolumns: {r['columns']}"
                       for _, r in c.iterrows())


def sql(query: str, max_rows: int = MAX_ROWS) -> str:
    q = query.strip().rstrip(";")
    if ";" in q:
        return "One statement at a time."
    if not re.match(r"^\s*(select|with|describe|summarize|show)\b", q, re.I) or FORBIDDEN.search(q):
        return "Read-only: SELECT / WITH / DESCRIBE / SUMMARIZE only, over the lake views (see catalog)."
    try:
        df = _db().execute(q).df()
    except Exception as e:
        return f"SQL error: {e}"
    return _md(df, max_rows)


def _cards() -> pd.DataFrame:
    c = pd.read_parquet(config.JOURNAL / "cards.parquet")
    c["date"] = pd.to_datetime(c["date"])
    return c.set_index("date").sort_index()


def day_card(date: str) -> str:
    c = _cards()
    d = pd.Timestamp(date)
    prior = c.index[c.index <= d]
    if not len(prior):
        return f"No card on or before {date}; cards start {c.index.min():%Y-%m-%d}."
    hit = prior[-1]
    pre = "" if hit == d else f"(no session on {date}; showing the prior session)\n\n"
    return pre + c.loc[hit, "text"]


def day_cards(start: str, end: str, max_days: int = 15) -> str:
    c = _cards().loc[start:end]
    if c.empty:
        return "(no cards in range)"
    more = f"\n\n…{len(c) - max_days} more days; narrow the range." if len(c) > max_days else ""
    return "\n\n---\n\n".join(c["text"].head(max_days)) + more


def similar_days(date: str, k: int = 10, feature_sets: list[str] | None = None, only_past: bool = True) -> str:
    try:
        sim = analogs.similar_days(date, k=k, sets=feature_sets, only_past=only_past)
    except Exception as e:
        return f"error: {e}. Feature sets: {list(analogs.FEATURE_SETS)}"
    summ = analogs.outcome_summary(sim)
    c = _cards()
    heads = [f"- {d:%Y-%m-%d}: " + " ".join(c.loc[d, "text"].split("\n")[1:3])[:300]
             for d in sim.index if d in c.index]
    return (f"Query day {sim.attrs['query_date']}; features: {', '.join(sim.attrs['features'])}\n\n"
            + sim.reset_index().to_markdown(index=False) + "\n\n**Analogs vs all days (ES):**\n"
            + summ.reset_index().to_markdown(index=False) + "\n\n**Analog snapshots:**\n" + "\n".join(heads))


def search(text: str, kinds: list[str] | None = None, start: str | None = None, end: str | None = None,
           limit: int = 15) -> str:
    try:
        return _md(fts.query(text, kinds, start, end, limit))
    except SystemExit as e:
        return str(e)


def events(start: str, end: str, types: list[str] | None = None) -> str:
    q = f"select date, time, type, name, symbol from calendar where date between '{pd.Timestamp(start).date()}' and '{pd.Timestamp(end).date()}'"
    if types:
        q += " and type in (" + ",".join(f"'{re.sub(r'[^a-z_]', '', t)}'" for t in types) + ")"
    return sql(q + " order by date, time")


def event_reaction(event_type: str, symbol: str = "ES", start: str | None = None, end: str | None = None) -> str:
    """Average move of `symbol` on and after days of a given scheduled event vs all days."""
    P = analogs.load_panel()
    col = f"ret_{symbol}"
    if col not in P:
        return f"{symbol} not in panel; available: {[c[4:] for c in P.columns if c.startswith('ret_')]}"
    et = re.sub(r"[^a-z_]", "", event_type)
    cal = _db().execute(f"select distinct date from calendar where type = '{et}'").df()
    days = pd.to_datetime(cal["date"])
    r = P[col].loc[start:end] if (start or end) else P[col]
    on = r[r.index.isin(days)]
    nxt = r.shift(-1)[r.index.isin(days)]
    tab = pd.DataFrame({
        "group": [f"{et} days", "next day", "all days"],
        "n": [on.count(), nxt.count(), r.count()],
        "mean_%": [on.mean(), nxt.mean(), r.mean()],
        "abs_mean_%": [on.abs().mean(), nxt.abs().mean(), r.abs().mean()],
        "up_share": [(on > 0).mean(), (nxt > 0).mean(), (r > 0).mean()]})
    return _md(tab.round(3))


def fundamentals(symbol: str, date: str) -> str:
    """Latest TTM fundamentals AVAILABLE by `date` (filing acceptance time; filed + 1 session
    for old rows), plus valuation at that day's close."""
    s = re.sub(r"[^A-Z.\-]", "", symbol.upper())
    d = pd.Timestamp(date).date()
    fa = "available" if "available" in {r[0] for r in _db().execute("describe fundamentals").fetchall()} else "filed"
    xa = "available" if "available" in {r[0] for r in _db().execute("describe facts").fetchall()} else "filed"
    q = f"""
    with f as (select metric, "end", value, ttm, filed,
                      row_number() over (partition by metric order by "end" desc) rn
               from fundamentals where symbol = '{s}' and {fa} <= '{d}')
    select metric, "end" as period_end, value as last_quarter, ttm, filed from f where rn = 1 order by metric"""
    out = sql(q)
    try:
        px = _db().execute(f"select close from daily where symbol='{s}' and date <= '{d}' order by date desc limit 1").fetchone()
        sh = _db().execute(f"select value from facts where symbol='{s}' and metric='shares_out' and {xa} <= '{d}' "
                           f"order by \"end\" desc limit 1").fetchone()
        ttm = dict(_db().execute(q.replace("select metric, \"end\" as period_end, value as last_quarter, ttm, filed", "select metric, ttm")).fetchall())
        if px and sh:
            mcap = px[0] * sh[0]
            v = [f"price {px[0]:.2f}", f"market cap ${mcap / 1e9:,.1f}B"]
            if ttm.get("net_income"):
                v.append(f"P/E {mcap / ttm['net_income']:.1f}")
            if ttm.get("revenue"):
                v.append(f"P/S {mcap / ttm['revenue']:.1f}")
            if ttm.get("cfo") and ttm.get("capex"):
                v.append(f"FCF yield {(ttm['cfo'] - ttm['capex']) / mcap:.1%}")
            out += "\n\n**Valuation on " + str(d) + ":** " + ", ".join(v)
    except Exception:
        pass
    return out


def regime(date: str) -> str:
    q = f"select * from regimes where symbol='ES' and date <= '{pd.Timestamp(date).date()}' order by date desc limit 1"
    try:
        df = _db().execute(q).df()
    except Exception as e:
        return f"no regime table yet ({e})"
    if df.empty:
        return "(none)"
    row = df.iloc[0]
    first = [c for c in row.index if c.endswith("_regime") or c == "gap_bucket"]
    skip = {"open", "high", "low", "close", "volume", "symbol"}
    rest = [c for c in row.index if c not in first and c not in skip and not c.startswith("x_")]
    return "\n".join(f"- {k}: {row[k]:.4g}" if isinstance(row[k], float) else f"- {k}: {row[k]}"
                     for k in first + rest if pd.notna(row[k]))


# ---------------------------------------------------------------- v3: chunks, paths, trials
def period(start: str, end: str) -> str:
    from lab.ai import periods
    return periods.card(start, end, "Custom period")


def episodes(kind: str = "episode", contains: str | None = None, limit: int = 40) -> str:
    try:
        p = pd.read_parquet(config.JOURNAL / "periods.parquet")
    except Exception:
        return "periods not built: python -m lab.ai.periods"
    p = p[p["kind"] == kind]
    if contains:
        p = p[p["title"].str.contains(contains, case=False) | p["text"].str.contains(contains, case=False)]
    if kind == "episode":
        return _md(p[["title", "start", "end"]].assign(start=p["start"].astype(str).str[:10], end=p["end"].astype(str).str[:10]), limit)
    return "\n\n---\n\n".join(p["text"].tail(limit))


def episode(title: str) -> str:
    p = pd.read_parquet(config.JOURNAL / "periods.parquet")
    hit = p[(p["kind"] == "episode") & p["title"].str.contains(title, case=False, regex=False)]
    return hit["text"].iloc[0] if len(hit) else f"no episode matching '{title}'; call episodes() to list them"


def similar_paths(date: str, symbol: str = "ES", upto_minute: int | None = None, k: int = 10) -> str:
    from lab.ai import paths
    try:
        out, summ = paths.similar_paths(date, symbol, upto_minute, k)
    except Exception as e:
        return f"error: {e} (build with: python -m lab.ai.paths)"
    head = (f"{symbol} {out.attrs['query']}: matched the first {out.attrs['matched_through_minute']} minutes "
            f"(price vs open so far {out.attrs['so_far']:+.2f} ATR)\n\n")
    return head + out.reset_index().to_markdown(index=False) + "\n\n**Rest of day, matches vs all days:**\n" + summ.to_markdown(index=False)


def list_events() -> str:
    from lab.events import REGISTRY
    import inspect
    rows = []
    for name, fn in REGISTRY.items():
        sig = inspect.signature(fn)
        params = {k: v.default for k, v in sig.parameters.items() if v.kind == v.KEYWORD_ONLY}
        rows.append(f"### {name}\nparams (defaults): {params}\n{(fn.__doc__ or '').strip()[:600]}")
    return "\n\n".join(rows)


def run_study(event: str, symbol: str = "ES", params: dict | None = None, space: dict | None = None,
              horizon: int = 30, pub_date: str | None = None, note: str = "", final: bool = False) -> str:
    from lab import experiments as X
    try:
        rec = X.run_trial(event, symbol, params, space, horizon, pub_date, note, final=final)
    except Exception as e:
        return f"error: {e}"
    checks = json.loads(rec["checks"])
    stage = (f"stage: {rec['stage']} (events before {rec['holdout']} only; holdout untouched)" if rec["stage"] == "dev"
             else f"stage: FINAL, holdout >= {rec['holdout']} viewed" +
                  (f" (WARNING: already viewed {rec['prior_holdout_looks']} time(s) before)" if rec["prior_holdout_looks"] else ""))
    out = [f"**{rec['verdict']}** — {event} on {symbol}, params {rec['params']}, grid {rec['space']}", stage,
           rec["summary_table"], "", *[f"- {'PASS' if v else 'FAIL'} {k}" for k, v in checks.items()],
           f"trade EV {rec['trade_ev_ticks']} ticks, win rate {rec['trade_win_rate']}; prop EV {rec['prop_ev']}",
           f"full report: {rec['report']}", f"tests logged so far (all experiments): {X.total_tests()}"]
    if pub_date:
        d = rec["decay_pct"]
        out.append(f"post-publication decay: {d:.0f}% of the pre-publication excess" if d == d else
                   "post-publication decay: n/a (no positive edge before publication)")
        out.append(f"before/after: {rec['pre_post']}")
    return "\n".join(out)


def experiments(event: str | None = None) -> str:
    from lab import experiments as X
    h = X.history(event)
    if h.empty:
        return "(no experiments yet)"
    cols = [c for c in ["ts", "event", "symbol", "stage", "params", "verdict", "n", "excess_ticks", "excess_bps",
                        "t_stat", "required_t", "trade_ev_ticks", "net_bps", "note"] if c in h]
    return (f"total tests counted toward the hurdle: {X.total_tests()}\n\n"
            + _md(h[cols].sort_values("ts", ascending=False), 50))


def prediction_markets(query: str, limit: int = 15) -> str:
    q = re.sub(r"[^\w\s%.-]", " ", query).strip()
    cols = {r[0] for r in _db().execute("describe predmkt_markets").fetchall()}
    res = "m.final_result, m.settled_date" if "final_result" in cols else "m.result"
    sqlq = f"""
    with m as (select * from predmkt_markets where title ilike '%{q}%' or event ilike '%{q}%' or series ilike '%{q}%'),
    p as (select venue, id, min(date) first_day, max(date) last_day,
                 arg_min(prob, ts) first_prob, arg_max(prob, ts) last_prob, max(prob) max_prob, min(prob) min_prob
          from predmkt_prices group by 1, 2)
    select m.venue, m.title, m.close_time, {res}, m.volume, p.first_day, p.last_day,
           round(p.first_prob, 3) first_prob, round(p.last_prob, 3) last_prob, round(p.min_prob, 3) min_prob, round(p.max_prob, 3) max_prob
    from m left join p using (venue, id) order by m.volume desc nulls last limit {int(limit)}"""
    return sql(sqlq)


def ownership(symbol: str, start: str, end: str) -> str:
    s = re.sub(r"[^A-Z.\-]", "", symbol.upper())
    a, b = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    parts = [f"## {s} ownership & positioning {a} → {b}"]
    parts.append("**Insider open-market buys/sells (Form 4):**\n" + sql(
        f"select trans_code, count(*) n, sum(value_usd) usd, count(distinct owner) insiders from insider_trades "
        f"where symbol='{s}' and trans_date between '{a}' and '{b}' and trans_code in ('P','S') group by 1"))
    parts.append("**Largest insider buys:**\n" + sql(
        f"select trans_date, owner, title, trans_shares, trans_pricepershare, value_usd from insider_trades "
        f"where symbol='{s}' and trans_code='P' and trans_date between '{a}' and '{b}' order by value_usd desc limit 8"))
    parts.append("**Short-sale volume share:**\n" + sql(
        f"select date_trunc('month', date) as mth, avg(short_ratio) avg_short_ratio from short_volume "
        f"where symbol='{s}' and date between '{a}' and '{b}' group by 1 order by 1"))
    return "\n\n".join(parts)


def sectors(date: str, top: int = 8) -> str:
    d = pd.Timestamp(date).date()
    q = f"""
    with w as (select name, date, ret from sector_returns where level = 'industry' and n >= 5
               and date between date '{d}' - interval 40 day and date '{d}'),
    lastd as (select max(date) d from w where date <= '{d}'),
    agg as (select name,
              max(case when date = (select d from lastd) then ret end) as day_pct,
              100 * (exp(sum(case when date > (select d from lastd) - interval 7 day then ln(1 + ret / 100) end)) - 1) as week_pct,
              100 * (exp(sum(case when date > (select d from lastd) - interval 28 day then ln(1 + ret / 100) end)) - 1) as month_pct
            from w group by 1)
    select * from agg where day_pct is not null order by day_pct desc"""
    try:
        df = _db().execute(q).df()
    except Exception as e:
        return f"no sector data yet ({e}). Load stocks daily + `python -m lab.data.sectors_dl`, then rebuild cards."
    if df.empty:
        return "(no sector data for that date)"
    out = ["**Best industries today:**", _md(df.head(top).round(2)), "**Worst industries today:**",
           _md(df.tail(top).iloc[::-1].round(2)), "**Leaders over ~4 weeks:**",
           _md(df.sort_values("month_pct", ascending=False).head(top).round(2))]
    try:
        etfs = ", ".join(f"'{t}'" for t in config.ETF_GROUPS["industries"] + config.ETF_GROUPS["metals_miners"])
        e = _db().execute(f"""
            select symbol, 100 * (close / lag(close) over (partition by symbol order by date) - 1) as pct, date
            from daily where symbol in ({etfs}) and date between date '{d}' - interval 7 day and date '{d}'
            qualify date = max(date) over ()""").df()
        if len(e):
            out += ["**Industry ETFs today:**", _md(e.sort_values("pct", ascending=False)[["symbol", "pct"]].round(2))]
    except Exception:
        pass
    return "\n\n".join(out)


def biotech_catalysts(start: str, end: str, sponsor: str | None = None) -> str:
    a, b = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    sp = re.sub(r"[^\w ]", "", sponsor or "")
    tk = re.sub(r"[^A-Z]", "", (sponsor or "").upper())
    f = f" and (sponsor ilike '%{sp}%' or symbol = '{tk}')" if sponsor else ""
    g = f" and (lead_sponsor ilike '%{sp}%' or sponsor_query ilike '%{sp}%')" if sponsor else ""
    out = ["**FDA approvals (new drugs first):**", sql(
        f"select date, sponsor, symbol, brands, submission_type, priority from fda_approvals "
        f"where date between '{a}' and '{b}'{f} order by original_approval desc, date limit 60")]
    out += ["**Trials completing / posting results in range:**", sql(
        f"select lead_sponsor, nct_id, phase, status, primary_completion, results_posted, left(title, 90) title "
        f"from clinical_trials where (primary_completion between '{a}' and '{b}' or results_posted between '{a}' and '{b}'){g} "
        f"order by coalesce(results_posted, primary_completion) limit 60")]
    return "\n\n".join(out)
