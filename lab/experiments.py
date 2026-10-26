"""Strategy chunks: every idea you (or an agent) test is logged, so nothing gets
re-tested by accident and the multiple-testing count is honest.

Each run stores: when, which event, symbol, params, grid, verdict, every check, the main
stats, trade EV, prop EV, optional pre/post-publication decay. Agents call
`run_trial(...)` through the MCP tool `run_study`, then `experiments()` to review.
"""
from __future__ import annotations

import json

import pandas as pd

from lab import config, regimes, report, robustness as rb, study
from lab.data import store
from lab.events import REGISTRY
from lab.grid import Grid

DIR = config.LAKE / "experiments"
DIR.mkdir(parents=True, exist_ok=True)
LOG = DIR / "experiments.parquet"
_cache: dict[str, tuple] = {}


def _data(sym):
    """(Grid, features) for a futures symbol: in memory, else from the disk cache (keyed by the
    bar files, the macro files the features join, and the code that builds both), else built."""
    if sym not in _cache:
        from lab import grid as grid_mod
        from lab.alpha import cache
        files = sorted(config.bars_dir("futures", sym).glob("*.parquet"))
        files += [config.MACRO / f for f in ("fred.parquet", "dix_gex.parquet", "cot_tff.parquet")]
        fp = cache.fingerprint(files, cache.code_hash(grid_mod, regimes, store, config),
                               config.INSTRUMENTS.get(sym), config.HOLDOUT_START)
        obj = cache.load("harness", ("futures", sym), fp)
        if obj is None:
            bars = store.load(sym)
            obj = (Grid.from_bars(bars, sym), regimes.build(sym, bars))
            cache.save("harness", ("futures", sym), fp, obj)
        _cache[sym] = obj
    return _cache[sym]


def run_trial(event: str, symbol="ES", params: dict | None = None, space: dict | None = None,
              horizon=30, pub_date: str | None = None, note: str = "", final: bool = False) -> dict:
    """Run and log one study. Development runs see only pre-holdout sessions; `final=True`
    is the single look at the holdout (config.HOLDOUT_START), and repeat looks are flagged."""
    if event not in REGISTRY:
        raise ValueError(f"unknown event {event}; available: {list(REGISTRY)}")
    g, f = _data(symbol)
    params = params or {}
    space = space or {}
    if not space:     # one-cell grid: still counted as a test
        k, v = next(iter(params.items())) if params else ("depth_ticks", 4)
        space = {k: [v]}
    looks = holdout_looks(event, symbol)
    res = report.run_study(event, g, f, params, space, h=horizon, tag=f"_{pd.Timestamp.now():%Y%m%d%H%M%S}",
                           n_prior_tests=total_tests(), final=final, holdout_looks=looks)
    s = res["summary"].loc[horizon] if horizon in res["summary"].index else None
    rec = {"ts": pd.Timestamp.now(), "event": event, "symbol": symbol, "params": json.dumps(params),
           "space": json.dumps(space), "horizon": horizon, "verdict": res["verdict"],
           "checks": json.dumps(res["checks"]), "n": None if s is None else int(s["n"]),
           "excess_ticks": None if s is None else float(s["excess_ticks"]),
           "t_stat": None if s is None else float(s["t_stat"]),
           "hit_rate": None if s is None else float(s["hit_rate"]),
           "trade_ev_ticks": res["trades"].get("ev_ticks"), "trade_win_rate": res["trades"].get("win_rate"),
           "prop_ev": json.dumps({p["firm"]: round(p["ev_per_account"], 1) for p in res["prop"]}),
           "report": res["report"], "note": note, "pub_date": pub_date, "decay_pct": None,
           "stage": res["stage"], "n_tests": res["n_tests"], "required_t": res["required_t"],
           "holdout": res["holdout"], "prior_holdout_looks": looks if final else None}
    if pub_date:
        ev = REGISTRY[event](g, f, **params)
        lab = study.label(g, ev, horizons=(horizon,))
        if not final and res["holdout"]:
            lab = rb.in_period(lab, (None, res["holdout"]))
        pp = rb.pre_post(lab, pub_date, horizon)
        rec["decay_pct"] = pp.attrs["decay_pct"]
        rec["pre_post"] = pp.reset_index().to_json(orient="records")
    _append(rec)
    rec["summary_table"] = res["summary"].round(3).reset_index().to_markdown(index=False)
    return rec


def log_record(rec: dict) -> None:
    """Append one study to the global log (used by lab.alpha for every non-futures idea).
    `space` must be a JSON grid: its cells are added to the multiple-testing count."""
    _append(rec)


_LOGC: dict = {}            # the parsed log and its total test count, keyed by (mtime_ns, size)


def _stamp():
    try:
        st = LOG.stat()
        return (str(LOG), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _log() -> pd.DataFrame | None:
    """experiments.parquet, re-read only when the file changed."""
    stamp = _stamp()
    if stamp is None:
        return None
    if _LOGC.get("stamp") != stamp:
        _LOGC.clear()
        _LOGC.update(stamp=stamp, df=pd.read_parquet(LOG))
    return _LOGC["df"]


def _append(rec: dict) -> None:
    df = pd.DataFrame([rec])
    old = _log()
    if old is not None:
        df = pd.concat([old, df], ignore_index=True)
    try:
        df.to_parquet(LOG, index=False)
    except Exception as e:      # pyarrow refuses a column mixing types (futures horizon 30 vs alpha "30min")
        if type(e).__module__.split(".")[0] != "pyarrow":
            raise
        for c in df.columns[df.dtypes == object]:
            kinds = {type(v) for v in df[c] if v is not None and v == v}
            if len(kinds) > 1:
                df[c] = df[c].map(lambda v: v if v is None or v != v else str(v))
        df.to_parquet(LOG, index=False)
    finally:
        _LOGC.clear()           # next read comes from disk, exactly as before


def history(event: str | None = None) -> pd.DataFrame:
    df = _log()
    if df is None:
        return pd.DataFrame()
    df = df.copy()
    return df[df["event"] == event] if event else df


def holdout_looks(event: str, symbol: str) -> int:
    h = history(event)
    if not len(h) or "stage" not in h:
        return 0
    return int(((h["symbol"] == symbol) & (h["stage"] == "final")).sum())


def idea_holdout(event: str) -> str | None:
    """The holdout date first used for this idea, so it stays frozen across runs."""
    h = history(event)
    if not len(h) or "holdout" not in h:
        return None
    v = h.sort_values("ts")["holdout"].dropna()
    return str(v.iat[0])[:10] if len(v) else None


def resolve_holdout(event: str, dates, explicit: str | None = None, min_dev: int = 30) -> tuple[str, bool]:
    """Pick the holdout for an idea: an explicit date wins; else the one frozen on its first
    run; else config.HOLDOUT_START unless the idea's data mostly starts after it (wallets,
    Hyperliquid, recent venues), in which case the holdout is the date splitting the idea's
    own events 70/30, frozen from then on. Returns (date, auto_chosen)."""
    if explicit:
        return str(explicit)[:10], False
    frozen = idea_holdout(event)
    if frozen:
        return frozen, False
    d = pd.to_datetime(pd.Series(dates)).dropna()
    default = pd.Timestamp(config.HOLDOUT_START)
    if len(d) and (d < default).sum() < max(min_dev, 0.3 * len(d)):
        return str(d.quantile(0.7).normalize().date()), True
    return config.HOLDOUT_START, False


def total_tests() -> int:
    """Every grid cell ever tried counts toward the multiple-testing hurdle."""
    df = _log()
    if df is None or not len(df):
        return 0
    if "total" not in _LOGC:
        _LOGC["total"] = int(sum(len(list(__import__('itertools').product(*json.loads(s).values()))) for s in df["space"]))
    return _LOGC["total"]
