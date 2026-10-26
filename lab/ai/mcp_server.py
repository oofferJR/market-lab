"""MCP tool server: plug the whole lake into Claude (desktop app, Claude Code) or any MCP
client. The agent gets tools, not files: it asks questions and reads short answers.

Run directly:   python -m lab.ai.mcp_server
Claude desktop: see README ("Connect an AI agent").
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:                                     # mcp >= 2
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:                      # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server

from lab.ai import tools as T

INSTRUCTIONS = """You are a market research agent over a local data lake (futures, stocks, crypto,
FX, rates, commodities, options, macro, positioning, dealer gamma, earnings, fundamentals,
world events, headlines, research).
Workflow: catalog() first to see what's loaded and the date ranges. For a day: day_card(date).
For "when has this happened before": similar_days(date) then read the analogs' cards. For
words (a war, a bank failure, a Fed phrase): search(text). For numbers: sql() over the views.
Rules: cards' 'Hindsight' lines are outcomes, not signals. Separate what was known at the
time (ex-ante) from what happened after. Report sample sizes; small samples are anecdotes.
Same-day correlation explains; only lead-lag relationships could be tradable."""

mcp = Server("market-lab", instructions=INSTRUCTIONS)

# Private by design: stdio only (no port), keys from the Keychain, every tool output redacted
# and every call audited locally. Must be installed BEFORE the first @mcp.tool().
from lab.ai import private as _private  # noqa: E402
_private.install(mcp)


@mcp.tool()
def catalog() -> str:
    """List every table in the lake with row counts, date ranges, columns and meaning."""
    return T.catalog()


@mcp.tool()
def sql(query: str, max_rows: int = 200) -> str:
    """Run a read-only DuckDB SQL query over the lake views (bars_1m, daily, fred, positioning,
    gamma, calendar, earnings, fundamentals, facts, world_events, world_top_events, ticker_news,
    research, options_daily, regimes, cards). Aggregate in SQL; don't pull raw minute bars."""
    return T.sql(query, max_rows)


@mcp.tool()
def day_card(date: str) -> str:
    """The journal card for one trading day (YYYY-MM-DD): regime, levels, scheduled events,
    cross-asset moves in sigma, leaders/laggards, world-news spikes, headlines, central-bank items."""
    return T.day_card(date)


@mcp.tool()
def day_cards(start: str, end: str, max_days: int = 15) -> str:
    """Cards for a date range, e.g. a crash or an event week."""
    return T.day_cards(start, end, max_days)


@mcp.tool()
def similar_days(date: str, k: int = 10, feature_sets: list[str] | None = None, only_past: bool = True) -> str:
    """Most similar historical days to `date` and what ES did next, vs all days.
    feature_sets: any of cross_asset, vol, rates_fx, positioning, world, events
    (default cross_asset+vol+rates_fx+world). only_past=True uses only earlier days."""
    return T.similar_days(date, k, feature_sets, only_past)


@mcp.tool()
def search(text: str, kinds: list[str] | None = None, start: str | None = None, end: str | None = None,
           limit: int = 15) -> str:
    """Full-text search over day cards, research papers, Fed/ECB releases, earnings press
    releases, headlines, world events, periods, FDA approvals, clinical trials, prediction markets,
    Reddit and YouTube. kinds: day_card, period, research, earnings, headline, world_event, fda, trial,
    prediction_market, reddit, youtube."""
    return T.search(text, kinds, start, end, limit)


@mcp.tool()
def events(start: str, end: str, types: list[str] | None = None) -> str:
    """Scheduled events in a range. types: fomc, cpi, jobs, ppi, gdp, pce, claims, retail_sales,
    earnings, opex, quad_witching, month_end, quarter_end."""
    return T.events(start, end, types)


@mcp.tool()
def event_reaction(event_type: str, symbol: str = "ES", start: str | None = None, end: str | None = None) -> str:
    """How `symbol` behaves on and after a type of scheduled event vs all days."""
    return T.event_reaction(event_type, symbol, start, end)


@mcp.tool()
def fundamentals(symbol: str, date: str) -> str:
    """Point-in-time TTM fundamentals filed by `date` and valuation (P/E, P/S, FCF yield)."""
    return T.fundamentals(symbol, date)


@mcp.tool()
def regime(date: str) -> str:
    """ES regime and feature row for a day (vol, trend, gamma, VIX curve, positioning, gap)."""
    return T.regime(date)


# ---- timeline chunks
@mcp.tool()
def period(start: str, end: str) -> str:
    """Roll-up card for any date range: cumulative cross-asset moves, ES drawdown, level
    shifts (VIX, 10y, dollar, credit, oil), sigma days, world spikes, scheduled events."""
    return T.period(start, end)


@mcp.tool()
def episodes(kind: str = "episode", contains: str | None = None, limit: int = 40) -> str:
    """List named + auto-detected episodes (drawdowns, VIX spells, crashes), or recent
    week/month cards (kind='week' or 'month')."""
    return T.episodes(kind, contains, limit)


@mcp.tool()
def episode(title: str) -> str:
    """Full card for one episode by (partial) title, e.g. 'COVID', 'drawdown -19%'."""
    return T.episode(title)


# ---- path chunks
@mcp.tool()
def similar_paths(date: str, symbol: str = "ES", upto_minute: int | None = None, k: int = 10) -> str:
    """Days whose intraday SHAPE matched this day's (optionally only the first N minutes,
    e.g. 90), and how those days finished vs all days."""
    return T.similar_paths(date, symbol, upto_minute, k)


# ---- strategy chunks
@mcp.tool()
def list_events() -> str:
    """Strategy events available to test, with parameters and the story behind each."""
    return T.list_events()


@mcp.tool()
def run_study(event: str, symbol: str = "ES", params: dict | None = None, space: dict | None = None,
              horizon: int = 30, pub_date: str | None = None, note: str = "", final: bool = False) -> str:
    """Run the full test battery on an event (baseline, grid, placebo, by-year, validation,
    regimes, trades, prop sim) and log it. space = parameter grid, e.g. {"depth_ticks":[2,4,8]}.
    pub_date = date the idea was published -> adds the post-publication decay test.
    Development runs use only sessions before the holdout date. final=True is the ONE look at
    the holdout; only use it when the user asks and the idea is frozen. Keep grids small:
    every cell ever tried raises the multiple-testing hurdle for all later tests."""
    return T.run_study(event, symbol, params, space, horizon, pub_date, note, final)


# ---- idea explorer: any idea, any market
from lab.ai import explore_tools as X  # noqa: E402


@mcp.tool()
def venues() -> str:
    """Every market the engine can test on (futures, stocks, crypto, Hyperliquid, DEX pools,
    options, FRED...), with how many assets are loaded. Assets are addressed 'venue:symbol'."""
    return X.venues()


@mcp.tool()
def coverage(idea: str) -> str:
    """Map an idea to data: which venues/tables/connectors cover it, rows and date ranges, and
    what is MISSING (with where to get it). Call this before claiming any data exists."""
    return X.coverage(idea)


@mcp.tool()
def preview_sql_events(sql: str, limit: int = 10) -> str:
    """Dry-run an event definition (NOT counted as a test): counts per year/asset and a sample.
    The SELECT must return asset ('venue:symbol'), ts (when it was KNOWN), direction (+1/-1)."""
    return X.preview_sql_events(sql, limit)


@mcp.tool()
def test_sql_idea(name: str, sql: str, horizon: str = "1d", space: dict | None = None, params: dict | None = None,
                  extra_horizons: list | None = None, latency: str = "0s", story: str = "",
                  counterparty: str = "", note: str = "", final: bool = False,
                  baseline: str = "time_of_day", placebo: str = "dates") -> str:
    """Test any idea defined as SQL (asset, ts, direction) on any venue with the full battery
    (past-only baseline, global hurdle, plateau, random-date placebo, by-year, validation,
    costs) and log it. {param} placeholders in the SQL are filled from params/space; every
    grid cell counts toward the global multiple-testing hurdle forever. horizon: '30min',
    '2h' (1m bars) or '1d', '5d' (sessions). final=True = the one look at the holdout; only
    when the user says so. For time-of-day/calendar effects use baseline="any_time" and
    placebo="times" (a same-time baseline would cancel the effect by construction)."""
    return X.test_sql_idea(name, sql, horizon, space, params, extra_horizons, latency, story, counterparty, note,
                           final, baseline, placebo)


@mcp.tool()
def test_leadlag(x: str, y: str, lookbacks: list | None = None, horizons: list | None = None,
                 x_sql: str | None = None, x_is_level: bool = False, note: str = "", final: bool = False) -> str:
    """Does X lead Y? x = 'venue:symbol' or x_sql returning (ts, value) known at ts (wallet net
    position, funding, attention, any series); y = 'venue:symbol'. Predictive slope with
    Newey-West t, same-day correlation, and the reverse direction; cells count toward the hurdle."""
    return X.test_leadlag(x, y, lookbacks, horizons, x_sql, x_is_level, note, final)


from lab.ai import stats_tools as ST  # noqa: E402


@mcp.tool()
def overfit_report(event_name: str, recompute: bool = True, sql: str | None = None) -> str:
    """Overfitting diagnostics for a logged idea: deflated Sharpe vs every test in the log, expected best-of-N t,
    Harvey-Liu haircuts, BHY across the log, and (recompute=True) PBO + bootstrap CI from per-cell daily P&L.
    SQL ideas: pass the same sql (with {param} placeholders) to recompute. Not counted as a test."""
    return ST.overfit_report(event_name, recompute, sql)


@mcp.tool()
def combine_signals(names: list[str], method: str = "all", min_train: int = 252, refit: int = 21,
                    window: str = "expanding", note: str = "", final: bool = False) -> str:
    """Walk-forward combination of registered signals (equal, inverse_vol, ridge; strictly out of sample, embargoed).
    Reports OOS Sharpe/DSR per method vs each single signal. Logged: each method counts as a test."""
    return ST.combine_signals(names, method, min_train, refit, window, note, final)


from lab.ai import lit_tools as LT  # noqa: E402


@mcp.tool()
def papers_find(idea: str, k: int = 10, remote: bool = True) -> str:
    """Papers relevant to an idea: local full-text index, then arXiv, Semantic Scholar, OpenAlex, SSRN (via Crossref),
    NBER. first_seen = the pub_date to use for post-publication decay tests."""
    return LT.papers_find(idea, k, remote)


@mcp.tool()
def paper_read(paper_id: str, query: str = "", max_chars: int = 6000) -> str:
    """Abstract plus the passages of a paper most relevant to `query` (downloads full text once)."""
    return LT.paper_read(paper_id, query, max_chars)


@mcp.tool()
def paper_claims(paper_id: str) -> str:
    """Rule-extracted claims: markets/venues, signal, horizon, sample period, reported Sharpe/t/alpha with their
    source sentences (verify them), cost treatment."""
    return LT.paper_claims(paper_id)


@mcp.tool()
def prior_work(idea: str, k: int = 5) -> str:
    """Markdown for the dossier 'Prior work' section, including the pub_date for the decay test."""
    return LT.prior_work(idea, k)


@mcp.tool()
def paper_replication(paper_id: str) -> str:
    """Replication checklist: the paper's markets/sample/signal vs what the lake has."""
    return LT.paper_replication(paper_id)


@mcp.tool()
def signals() -> str:
    """Python-defined idea signals registered in lab/alpha/ideas/."""
    return X.signals()


@mcp.tool()
def test_signal(name: str, horizon: str = "1d", params: dict | None = None, space: dict | None = None,
                extra_horizons: list | None = None, latency: str = "0s", note: str = "", final: bool = False,
                baseline: str = "time_of_day", placebo: str = "dates") -> str:
    """Run the full battery on a registered Python signal (see signals()). baseline/placebo as in test_sql_idea."""
    return X.test_signal(name, horizon, params, space, extra_horizons, latency, note, final, baseline, placebo)


@mcp.tool()
def idea_new(idea: str) -> str:
    """Open (or reopen) the dossier for an idea in notes/ideas/; returns its slug and template."""
    return X.idea_new(idea)


@mcp.tool()
def idea_read(slug: str) -> str:
    """Read an idea dossier."""
    return X.idea_read(slug)


@mcp.tool()
def idea_note(slug: str, section: str, text: str, replace: bool = False) -> str:
    """Write into a dossier section: Idea, Mechanism and counterparty, Prior work, Data map,
    Description (before testing), Pre-registered tests, Results, Stress tests, Verdict and next
    steps. Pre-register hypotheses BEFORE running tests."""
    return X.idea_note(slug, section, text, replace)


@mcp.tool()
def ideas() -> str:
    """Index of every idea explored so far and its status."""
    return X.ideas()


@mcp.tool()
def experiments(event: str | None = None) -> str:
    """Every strategy test run so far, newest first."""
    return T.experiments(event)


# ---- markets beyond price
@mcp.tool()
def prediction_markets(query: str, limit: int = 15) -> str:
    """Kalshi/Polymarket markets matching a query with implied-probability range over time."""
    return T.prediction_markets(query, limit)


@mcp.tool()
def ownership(symbol: str, start: str, end: str) -> str:
    """Insider buys/sells, biggest insider purchases, and short-sale volume for a stock."""
    return T.ownership(symbol, start, end)


@mcp.tool()
def sectors(date: str, top: int = 8) -> str:
    """Best and worst industries on a day (and over the prior 5 and 20 days), equal-weighted
    across every listed US stock tagged by SEC industry code, plus industry ETFs."""
    return T.sectors(date, top)


@mcp.tool()
def biotech_catalysts(start: str, end: str, sponsor: str | None = None) -> str:
    """FDA drug approvals and clinical-trial completions/results in a range (optionally one company)."""
    return T.biotech_catalysts(start, end, sponsor)


# ---- operations (your machine only)
import subprocess as _sp  # noqa: E402
import uuid as _uuid  # noqa: E402

from lab import config as _config  # noqa: E402

_JOBS_DIR = _config.DATA / "logs" / "jobs"


@mcp.tool()
def keys_status() -> str:
    """Which API keys are set (masked, never the values) and where each comes from, plus what each unlocks."""
    from lab import keys
    rows = []
    for env, ok, src, masked in keys.status():
        k = keys.BY_ENV.get(env, {})
        rows.append(f"| {env} | {'set' if ok else '—'} | {src or ''} | {masked if ok else ''} | {k.get('what_it_unlocks', '')[:70]} |")
    return ("| key | status | source | masked | unlocks |\n|---|---|---|---|---|\n" + "\n".join(rows)
            + "\n\nAdd or change keys only from your own terminal: `.venv312/bin/python scripts/set_keys.py`.")


@mcp.tool()
def data_status() -> str:
    """Lake health at a glance: tables with rows and date ranges, the latest QA summary, recent update jobs."""
    from lab import lake
    cat = lake.catalog()
    out = [f"{len(cat)} tables loaded, {int(cat['rows'].sum()):,} rows", "",
           cat[["table", "rows", "from", "to"]].to_markdown(index=False)]
    qa_sum = _config.OUT / "qa" / "latest" / "summary.md"
    out += ["", qa_sum.read_text() if qa_sum.exists() else "(QA has not run yet: run_update(['qa']))"]
    jobs = sorted(_JOBS_DIR.glob("*.json"))[-5:] if _JOBS_DIR.exists() else []
    if jobs:
        out += ["", "recent update jobs:"] + [f"- {j.stem}: {j.read_text()[:160]}" for j in jobs]
    return "\n".join(out)


@mcp.tool()
def run_update(steps: list[str], since: str | None = None) -> str:
    """Start a data refresh in the background (it can take minutes to hours) and return a job id.
    steps: names from lab/update.py (e.g. ["fred","gdelt","qa","cards"]); since: YYYY-MM-DD or
    omit to continue each source from its last stored row. Check progress with job_status."""
    from lab import update
    bad = [x for x in steps if x not in update.STEPS]
    if bad or not steps:
        return f"unknown steps {bad}; available: {', '.join(update.STEPS)}"
    if since and not __import__("re").fullmatch(r"\d{4}-\d{2}-\d{2}", since):
        return "since must be YYYY-MM-DD"
    _JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jid = f"{__import__('time').strftime('%Y%m%d-%H%M%S')}-{_uuid.uuid4().hex[:6]}"
    log = _JOBS_DIR / f"{jid}.log"
    cmd = [sys.executable, "-m", "lab.update", "--only", *steps] + (["--since", since] if since else [])
    with open(log, "w") as fh:
        proc = _sp.Popen(cmd, cwd=str(_config.ROOT), stdout=fh, stderr=_sp.STDOUT, start_new_session=True)
    (_JOBS_DIR / f"{jid}.json").write_text(__import__("json").dumps({"pid": proc.pid, "steps": steps, "since": since}))
    return f"started job {jid} (pid {proc.pid}): {' '.join(steps)}. Check with job_status('{jid}')."


@mcp.tool()
def job_status(job_id: str, tail: int = 40) -> str:
    """Progress of a run_update job: running/finished and the last lines of its log (with the step summary)."""
    import json as _json
    import os as _os
    if not __import__("re").fullmatch(r"[\w-]+", job_id):
        return "bad job id"
    meta, log = _JOBS_DIR / f"{job_id}.json", _JOBS_DIR / f"{job_id}.log"
    if not meta.exists():
        return f"no job {job_id}"
    pid = _json.loads(meta.read_text())["pid"]
    try:
        _os.kill(pid, 0)
        running = True
    except OSError:
        running = False
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    return f"job {job_id}: {'RUNNING' if running else 'finished'}\n\n```\n" + "\n".join(lines[-int(tail):]) + "\n```"


# ---- prompts (show up as slash commands in MCP clients) and reference resources
_DOCS = _config.ROOT / "docs"


@mcp.prompt()
def explore(idea: str) -> str:
    """Explore any trading idea to its limit with the full honesty battery (the /explore playbook)."""
    text = (_DOCS / "EXPLORE.md").read_text()
    text = text.split("---", 2)[2] if text.startswith("---") else text
    return text.replace("$ARGUMENTS", idea)


@mcp.prompt()
def daily_brief() -> str:
    """One-page brief on today: unusual moves, similar past days and paths, prediction markets, world events."""
    return ("Using only the market-lab tools: read today's day_card, find the 10 most similar past days (similar_days) "
            "and the 10 most similar intraday paths through the first 90 minutes (similar_paths), check sectors, "
            "prediction_markets and world events (search), and write a one-page brief: what is unusual today and what "
            "similar days did next versus normal, with sample sizes. Label anything that is hindsight.")


@mcp.prompt()
def test_idea(idea: str, market: str = "") -> str:
    """Quick path: turn one concrete idea into a pre-registered test and run it (skips the long exploration)."""
    return (f"Idea: {idea}\nMarket: {market or 'pick the best venue'}\n\n"
            "1. coverage() to confirm the data exists. 2. Write the exact event definition, expected sign, horizon and a "
            "grid of at most 6 cells into a dossier (idea_new + idea_note 'Pre-registered tests') BEFORE testing. "
            "3. preview_sql_events, then test_sql_idea / test_signal / test_leadlag. 4. overfit_report. "
            "5. Report the verdict, n, excess, t, deflated Sharpe, net of costs, and what would change the answer.")


@mcp.resource("marketlab://rules")
def house_rules() -> str:
    """The non-negotiable research rules (CLAUDE.md)."""
    return (_config.ROOT / "CLAUDE.md").read_text()


@mcp.resource("marketlab://capabilities")
def capabilities() -> str:
    """What data and tools exist, what is blocked, what needs keys."""
    return (_DOCS / "CAPABILITIES.md").read_text()


@mcp.resource("marketlab://keys-guide")
def keys_guide() -> str:
    """Which API keys exist, what each unlocks, costs, sign-up links (no secrets)."""
    return (_DOCS / "KEYS.md").read_text()


def _selfcheck() -> int:
    import asyncio
    tools = asyncio.run(mcp.list_tools())
    prompts = asyncio.run(mcp.list_prompts())
    res = asyncio.run(mcp.list_resources())
    from lab import keys
    n_set = sum(1 for _, ok, _, _ in keys.status() if ok)
    print(f"market-lab MCP ok: {len(tools)} tools, {len(prompts)} prompts, {len(res)} resources; "
          f"{n_set} keys set; python {sys.version.split()[0]}; lake {_config.LAKE}")
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        raise SystemExit(_selfcheck())
    mcp.run()          # stdio only: no network listener, only the client that launched it can talk to it
