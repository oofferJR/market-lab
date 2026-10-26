"""Universal alpha-research engine: any idea, any market, one honest test battery.

An idea becomes EVENTS: rows of (asset, ts, direction), where
  asset      "venue:symbol" (see lab.alpha.venues: fut:ES, stk:NVDA, cry:BTCUSDT, hl:BTC, dex:..., opt:...)
  ts         the moment the information was KNOWN (tz-aware New York). A bare date (00:00) is
             treated as known at 16:00 that day, so the earliest entry is the next session.
  direction  +1 = the story predicts up, -1 = down
Events come from a Python function (`@signal`) or a SQL query over the lake (`evaluate_sql`).

The engine measures what happened next on the asset's own bars, against a baseline that uses
only the PAST (random entry at the same time of day for intraday horizons; any day for daily
ones), then runs the battery and logs it into the same experiment log as the futures harness,
so the multiple-testing count is global across every idea and every market:

  1. |t| (clustered by date) beats the hurdle set by ALL tests ever run
  2. plateau: >= 70% of the parameter grid has the same sign
  3. placebo: real events beat >= 80% of the same events moved to random other dates
  4. >= 60% of years positive
  5. validation split (development) or the holdout (final=True, one look, logged)
  6. positive after the venue's costs
Horizons: "15min", "60min" (1-minute bars) or "1d", "5d", "20d" (sessions, daily bars).

Time-of-day and calendar effects (overnight drift, "buy at 15:00") would be cancelled by a
same-time baseline and a same-time placebo, so choose:
  baseline="time_of_day" (default; intraday) | "any_time" (unconditional drift over the horizon)
  placebo="dates" (default: same time of day, other dates) | "times" (same dates, random time of day)
"""
from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats as st

from lab import config
from lab.alpha import venues as V

MIN_BASE = 60                       # prior observations before a baseline is trusted
N_PLACEBO = 8


# ---------------------------------------------------------------- signal registry
@dataclass
class Signal:
    name: str
    fn: Callable[..., pd.DataFrame]
    story: str = ""
    counterparty: str = ""
    pub_date: str | None = None
    defaults: dict = field(default_factory=dict)


SIGNALS: dict[str, Signal] = {}


def signal(name: str, story: str = "", counterparty: str = "", pub_date: str | None = None, **defaults):
    """Register an idea. The function takes keyword params and returns events
    (asset, ts, direction, + any descriptive columns)."""
    def deco(fn):
        SIGNALS[name] = Signal(name, fn, story or (fn.__doc__ or "").strip(), counterparty, pub_date, defaults)
        return fn
    return deco


def load_ideas() -> dict[str, Signal]:
    """Import every module in lab/alpha/ideas so their @signal registrations exist."""
    import importlib
    import pkgutil
    from lab.alpha import ideas
    for m in pkgutil.iter_modules(ideas.__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"lab.alpha.ideas.{m.name}")
    return SIGNALS


# ---------------------------------------------------------------- bars and horizons
_BARS: dict[tuple[str, str], pd.DataFrame] = {}
_BASE: dict[tuple[str, str], np.ndarray] = {}
_STARTS: dict[tuple[str, str], np.ndarray] = {}
_SPLIT: dict[str, tuple] = {}
# venues whose daily bars are the lake `daily` table (lab.alpha.venues._lake.daily): their bars
# for many assets are read in one query before labelling (see _prefetch)
LAKE_DAILY = {"fut": "futures", "stk": "stocks", "cry": "crypto"}


def clear_cache():
    _BARS.clear(); _BASE.clear(); _STARTS.clear(); _SPLIT.clear()
    from lab.alpha.venues import _lake
    _lake.reset()


def _split(asset: str):
    """V.split, memoised (it re-scans the venue package on every call)."""
    r = _SPLIT.get(asset)
    if r is None:
        r = _SPLIT[asset] = V.split(asset)
    return r


def bars(asset: str, freq: str) -> pd.DataFrame:
    if (asset, freq) not in _BARS:
        v, sym = _split(asset)
        b = v.bars(sym, freq=freq)
        if b is None or b.empty:
            raise ValueError(f"no {freq} bars for {asset} in the lake (venue {v.prefix}: {v.description})")
        b = b[~b.index.duplicated(keep="last")].sort_index()
        b.index = pd.DatetimeIndex(b.index).as_unit("ns")     # pandas 3 may hand back us/ms resolution
        for c in ("open", "high", "low"):
            if c not in b:
                b[c] = b["close"]
        _BARS[(asset, freq)] = b
    return _BARS[(asset, freq)]


def _prefetch(assets, freqs) -> None:
    """Multi-asset studies: read the daily bars of every lake-backed asset in ONE DuckDB query
    instead of one per asset. Purely a speed-up: bars() returns the same frames either way."""
    if "1d" not in freqs:
        return
    todo: dict[str, list[str]] = {}
    for a in assets:
        if (a, "1d") in _BARS or not isinstance(a, str):
            continue
        p, _, sym = a.partition(":")
        if p in LAKE_DAILY and sym:
            todo.setdefault(LAKE_DAILY[p], []).append(sym)
    from lab.alpha.venues import _lake
    for ac, syms in todo.items():
        if len(syms) > 1:
            try:
                _lake.prefetch_daily(ac, syms)
            except Exception:           # never let the shortcut break a study; bars() reads one by one
                _lake.drop_prefetched()


def _days(asset: str, freq: str) -> pd.DatetimeIndex:
    """The asset's distinct session dates (midnight New York)."""
    key = (asset, freq, "days")
    if key not in _STARTS:
        _STARTS[key] = bars(asset, freq).index.normalize().unique()
    return _STARTS[key]


def _starts(asset: str, freq: str) -> np.ndarray:
    """Bar start times (ns): 1m bars as indexed; daily bars at the venue's session open."""
    key = (asset, freq)
    if key not in _STARTS:
        b = bars(asset, freq)
        if freq == "1m":
            _STARTS[key] = _ns(b.index)
        else:
            op, _ = V.session_offsets(_split(asset)[0])
            _STARTS[key] = _ns(b.index + op)
    return _STARTS[key]


def parse_h(h: str) -> tuple[str, object]:
    m = re.fullmatch(r"\s*(\d+)\s*(min|m|h|d)\s*", str(h))
    if not m:
        raise ValueError(f"horizon {h!r}: use like '15min', '2h' (intraday, 1m bars) or '1d', '5d' (sessions)")
    n, u = int(m.group(1)), m.group(2)
    if u == "d":
        return "1d", n
    return "1m", pd.Timedelta(minutes=n) if u in ("min", "m") else pd.Timedelta(hours=n)


def _ns(x) -> np.ndarray:
    return pd.DatetimeIndex(x).as_unit("ns").asi8


def _fwd_all(asset: str, h: str, baseline: str = "time_of_day") -> tuple[np.ndarray, np.ndarray]:
    """Forward log return (bps) from every bar's open, and its past-only baseline."""
    key = (asset, h, baseline)
    if key in _BASE:
        return _BASE[key]
    freq, n = parse_h(h)
    b = bars(asset, freq)
    o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
    if freq == "1m":
        t = _ns(b.index)
        ex = np.searchsorted(t, t + n.value, side="left") - 1
        ok = (ex >= 0) & (t[np.clip(ex, 0, None)] >= t + n.value - 2 * 60 * 10**9)   # no session gap inside
        fwd = np.where(ok, np.log(c[np.clip(ex, 0, None)] / o) * 1e4, np.nan)
        tod = (b.index.hour * 60 + b.index.minute).to_numpy() if baseline == "time_of_day" else np.zeros(len(b), int)
        day = _ns(b.index.normalize())
        df = pd.DataFrame({"tod": tod, "day": day, "f": fwd})
        okf = df["f"].notna()
        df["s"] = df["f"].where(okf, 0.0)
        df["k"] = okf.astype(float)
        if baseline == "time_of_day":
            g = df.groupby("tod")
            s_prev = g["s"].cumsum() - df["s"]          # strictly earlier days at this minute of day
            k_prev = g["k"].cumsum() - df["k"]
        else:                                           # any time: outcomes already finished before this bar
            done = np.searchsorted(t, t - n.value, side="right")
            cs = np.concatenate([[0], np.cumsum(df["s"].to_numpy())])
            ck = np.concatenate([[0], np.cumsum(df["k"].to_numpy())])
            s_prev, k_prev = pd.Series(cs[done]), pd.Series(ck[done])
        base = np.where(k_prev >= MIN_BASE, s_prev / k_prev.replace(0, np.nan), np.nan)
    else:
        ex = np.arange(len(b)) + n - 1
        ok = ex < len(b)
        fwd = np.where(ok, np.log(c[np.clip(ex, None, len(b) - 1)] / o) * 1e4, np.nan)
        # baseline for an entry at bar i uses only outcomes already finished by then (bars < i-n+1)
        f0 = np.nan_to_num(fwd)
        cs, ck = np.concatenate([[0], np.cumsum(f0)]), np.concatenate([[0], np.cumsum(~np.isnan(fwd))])
        lim = np.clip(np.arange(len(b)) - n + 1, 0, None)
        k_prev = ck[lim]
        base = np.where(k_prev >= MIN_BASE, cs[lim] / np.maximum(k_prev, 1), np.nan)
    _BASE[key] = (fwd, np.asarray(base, float))
    return _BASE[key]


def _event_times(ts: pd.Series) -> pd.DatetimeIndex:
    t = pd.to_datetime(ts)
    t = pd.DatetimeIndex(t)
    if t.tz is None:
        t = t.tz_localize(config.TZ)
    else:
        t = t.tz_convert(config.TZ)
    midnight = (t.hour == 0) & (t.minute == 0) & (t.second == 0)
    return t.where(~midnight, t + pd.Timedelta(hours=16))   # a bare date = known at that day's close


def label(events: pd.DataFrame, horizons=("1d",), latency="0s", baseline="time_of_day") -> pd.DataFrame:
    """Attach entry, forward return, baseline, excess and net-of-cost return for each horizon.
    All returns in basis points, direction-adjusted (+ = the story was right)."""
    need = {"asset", "ts", "direction"}
    if events is None or events.empty:
        return pd.DataFrame(columns=list(need))
    miss = need - set(events.columns)
    if miss:
        raise ValueError(f"events need columns {sorted(need)}; missing {sorted(miss)}")
    ev = events.copy().reset_index(drop=True)
    ev["ts"] = _event_times(ev["ts"])
    ev["direction"] = np.sign(ev["direction"].astype(float))
    ev = ev[ev["direction"] != 0].reset_index(drop=True)
    lat = pd.Timedelta(latency)
    # rows grouped by asset in order of first appearance (as groupby(sort=False) + concat did),
    # then every column filled with numpy per asset slice: no per-asset DataFrames
    codes, uniq = pd.factorize(ev["asset"])
    keep = np.flatnonzero(codes >= 0)
    order = keep[np.argsort(codes[keep], kind="stable")]
    if not len(order):
        lab = ev
        lab["date"] = lab["entry_ts"].dt.tz_localize(None).dt.normalize()
        lab["year"] = lab["date"].dt.year
        return lab
    out = ev.take(order).reset_index(drop=True)
    bounds = np.r_[0, np.cumsum(np.bincount(codes[order], minlength=len(uniq)))]
    freqs = {parse_h(h)[0] for h in horizons}
    _prefetch(list(uniq), freqs)
    want_all = _ns(out["ts"] + lat)
    d_all = out["direction"].to_numpy()
    n = len(out)
    res = {h: (np.full(n, np.nan), np.full(n, np.nan)) for h in horizons}
    entry_ns = np.full(n, pd.NaT.value, dtype=np.int64)
    entry_px = np.full(n, np.nan)
    cost = np.full(n, np.nan)
    try:
        for k, asset in enumerate(uniq):
            sl = slice(bounds[k], bounds[k + 1])
            v, sym = _split(asset)
            want, d = want_all[sl], d_all[sl]
            for h in horizons:
                freq, _ = parse_h(h)
                b = bars(asset, freq)
                fwd, base = _fwd_all(asset, h, baseline)
                starts = _starts(asset, freq)
                i = np.searchsorted(starts, want, side="left")
                ok = i < len(b)
                ii = np.clip(i, 0, len(b) - 1)
                res[h][0][sl] = np.where(ok, fwd[ii] * d, np.nan)
                res[h][1][sl] = np.where(ok, base[ii] * d, np.nan)
                if h == horizons[0]:
                    px = np.where(ok, b["open"].to_numpy(float)[ii], np.nan)
                    entry_ns[sl] = np.where(ok, _ns(b.index)[ii], pd.NaT.value)
                    entry_px[sl] = px
                    tradable = v.extra.get("tradable", True)
                    # adjusted stock bars: price costs on the price actually traded that day
                    cpx = np.where(ok, b["raw_open"].to_numpy(float)[ii], np.nan) if "raw_open" in b else px
                    cost[sl] = [v.cost(sym, p) * 1e4 if tradable and p == p else np.nan for p in cpx]
    finally:
        from lab.alpha.venues import _lake
        _lake.drop_prefetched()
    for h in horizons:          # same columns, same order as before
        fwd_h, base_h = res[h]
        out[f"fwd_{h}"] = fwd_h
        out[f"base_{h}"] = base_h
        out[f"excess_{h}"] = out[f"fwd_{h}"] - out[f"base_{h}"]
        if h == horizons[0]:
            out["entry_ts"] = pd.DatetimeIndex(entry_ns.astype("datetime64[ns]")).tz_localize("UTC").tz_convert(config.TZ)
            out["entry_px"] = entry_px
            out["cost_bps"] = cost
        out[f"net_{h}"] = out[f"fwd_{h}"] - out["cost_bps"]
    lab = out
    lab["date"] = lab["entry_ts"].dt.tz_localize(None).dt.normalize()
    lab["year"] = lab["date"].dt.year
    return lab


# ---------------------------------------------------------------- statistics
def required_t(n_tests: int, alpha=0.05) -> float:
    return float(st.norm.ppf(1 - alpha / (2 * max(n_tests, 1))))


def stat(lab: pd.DataFrame, col: str) -> dict:
    """Mean and a t-stat CLUSTERED BY DATE: twenty assets firing on one day are one
    observation, not twenty."""
    if lab is None or not len(lab) or col not in lab:
        return {"n": 0, "n_days": 0, "mean_bps": np.nan, "t_stat": np.nan}
    x = lab[[col, "date"]].dropna()
    if len(x) < 10:
        return {"n": len(x), "n_days": x["date"].nunique(), "mean_bps": x[col].mean() if len(x) else np.nan, "t_stat": np.nan}
    per_day = x.groupby("date")[col].mean()
    t = st.ttest_1samp(per_day, 0).statistic if len(per_day) > 2 else np.nan
    return {"n": len(x), "n_days": len(per_day), "mean_bps": float(x[col].mean()), "t_stat": float(t)}


def in_period(lab, lo=None, hi=None):
    if lab is None or not len(lab):
        return lab
    m = pd.Series(True, index=lab.index)
    if lo is not None:
        m &= lab["date"] >= pd.Timestamp(lo)
    if hi is not None:
        m &= lab["date"] < pd.Timestamp(hi)
    return lab[m]


def placebo_dates(events: pd.DataFrame, horizon: str, hi=None, n=N_PLACEBO, seed=0, latency="0s",
                  mode="dates", baseline="time_of_day") -> list[float]:
    """mode="dates": same assets, time of day and directions on random OTHER dates (before `hi`).
    mode="times": same dates, random time of day (for time-of-day effects)."""
    ev = events.copy()
    ev["ts"] = _event_times(ev["ts"])
    rng = np.random.default_rng(seed)
    freq, _ = parse_h(horizon)
    _prefetch(list(ev["asset"].unique()), {"1d" if freq == "1d" else "1m"})
    # per asset, once: the pool of other days and each event's time of day (ns)
    per = []
    for asset, g in ev.groupby("asset"):
        days = _days(asset, "1d" if freq == "1d" else "1m")
        if hi is not None:
            days = days[days.tz_localize(None) < pd.Timestamp(hi)]
        norm = g["ts"].dt.normalize()
        real = set(norm)
        pool = days[~days.isin(list(real))] if len(days) - len(real) >= 30 else days
        if not len(pool):
            continue
        ts_ns, norm_ns = _ns(g["ts"]), _ns(norm)
        per.append((asset, len(g), _ns(pool), norm_ns, ts_ns - norm_ns, g["direction"].to_numpy()))
    # the same random draws, in the same order, as one label() call for all n copies
    a_parts, t_parts, d_parts, k_parts = [], [], [], []
    for k in range(n):
        for asset, m, pool_ns, norm_ns, tod_ns, dirs in per:
            if mode == "times":
                ts = norm_ns + rng.integers(0, 24 * 60, m).astype(np.int64) * 60_000_000_000
            else:
                ts = pool_ns[rng.integers(0, len(pool_ns), m)] + tod_ns
            a_parts.append(np.full(m, asset, dtype=object)); t_parts.append(ts)
            d_parts.append(dirs); k_parts.append(np.full(m, k))
    if not t_parts:
        return []
    fake = pd.DataFrame({"asset": np.concatenate(a_parts),
                         "ts": pd.DatetimeIndex(np.concatenate(t_parts).astype("datetime64[ns]")).tz_localize("UTC").tz_convert(config.TZ),
                         "direction": np.concatenate(d_parts), "__draw": np.concatenate(k_parts)})
    lab = in_period(label(fake, (horizon,), latency, baseline), None, hi)
    draws = lab["__draw"].to_numpy()
    return [stat(lab[draws == k], f"excess_{horizon}")["mean_bps"] for k in range(n) if per]


# ---------------------------------------------------------------- the battery
def evaluate(name: str, params: dict | None = None, space: dict | None = None, horizon: str = "1d",
             extra_horizons=(), latency: str = "0s", events_fn: Callable | None = None,
             holdout: str | None = None, final: bool = False, note: str = "", log: bool = True,
             story: str = "", counterparty: str = "", pub_date: str | None = None,
             baseline: str = "time_of_day", placebo: str = "dates") -> dict:
    """Run the full battery on one idea and log it. `space` = parameter grid (every cell
    counts toward the global hurdle forever; keep it to values you believe in)."""
    from lab import experiments
    sig = SIGNALS.get(name)
    fn = events_fn or (sig.fn if sig else None)
    if fn is None:
        raise ValueError(f"unknown signal {name!r}; registered: {sorted(SIGNALS)}")
    params = {**(sig.defaults if sig else {}), **(params or {})}
    space = space or {}
    story = story or (sig.story if sig else "")
    counterparty = counterparty or (sig.counterparty if sig else "")
    pub_date = pub_date or (sig.pub_date if sig else None)
    hz = (horizon, *[h for h in extra_horizons if h != horizon])
    col = f"excess_{horizon}"

    events = fn(**params)
    lab_all = label(events, hz, latency, baseline)
    holdout, auto_hold = experiments.resolve_holdout(f"signal:{name}", lab_all["date"] if len(lab_all) else [], holdout)
    dev = in_period(lab_all, None, holdout)
    hold = in_period(lab_all, holdout, None) if final else lab_all.iloc[0:0]

    summary = pd.DataFrame([{"horizon": h, **stat(dev, f"excess_{h}"),
                             "fwd_bps": dev[f"fwd_{h}"].mean() if len(dev) else np.nan,
                             "base_bps": dev[f"base_{h}"].mean() if len(dev) else np.nan,
                             "net_bps": dev[f"net_{h}"].mean() if len(dev) else np.nan,
                             "hit_rate": (dev[f"fwd_{h}"] > 0).mean() if len(dev) else np.nan} for h in hz])

    rows = []
    combos = list(itertools.product(*space.values())) if space else [()]
    for combo in combos:
        p = {**params, **dict(zip(space.keys(), combo))}
        lab = dev if p == params else in_period(label(fn(**p), (horizon,), latency, baseline), None, holdout)
        rows.append({**dict(zip(space.keys(), combo)), **stat(lab, col)})
    grid = pd.DataFrame(rows)
    n_prior = experiments.total_tests()
    n_tests = n_prior + len(grid)
    req_t = required_t(n_tests)
    g = grid.dropna(subset=["t_stat"])
    plateau = float((np.sign(g["mean_bps"]) == np.sign(g.loc[g["t_stat"].abs().idxmax(), "mean_bps"])).mean()) if len(g) else np.nan

    main = stat(dev, col)
    fakes = [m for m in placebo_dates(events, horizon, holdout, latency=latency, mode=placebo, baseline=baseline) if m == m]
    beats = float(np.mean([main["mean_bps"] > f for f in fakes])) if fakes and main["mean_bps"] == main["mean_bps"] else np.nan

    by_year = dev.groupby("year")[col].agg(["count", "mean"]) if len(dev) else pd.DataFrame()
    share_pos = float((by_year["mean"] > 0).mean()) if len(by_year) else np.nan
    if final:
        oos, oos_label = stat(hold, col), f"holdout (>= {holdout}) excess > 0 with t > 1.5"
    else:
        cut = dev["date"].quantile(0.65) if len(dev) else None
        oos, oos_label = stat(in_period(dev, cut, None), col), "validation (latest 35% of pre-holdout events) excess > 0 with t > 1.5"
    if len(dev):            # one stat per asset; many assets -> worker processes (same code, same order)
        from lab.alpha import cache
        parts = list(dev[["asset", col, "date"]].groupby("asset"))
        rows = cache.pmap(lambda ax: {"asset": ax[0], **stat(ax[1], col)}, parts) if len(parts) >= 64 \
            else [{"asset": a, **stat(x, col)} for a, x in parts]
        by_asset = pd.DataFrame(rows)
    else:
        by_asset = pd.DataFrame()
    net = stat(dev, f"net_{horizon}")
    dsr = _dsr(dev, f"net_{horizon}", n_tests)

    checks = {
        f"|t| at {horizon} >= {req_t:.2f} (date-clustered; hurdle after {n_tests} tests: {n_prior} earlier + {len(grid)} here)":
            bool(main["t_stat"] == main["t_stat"] and abs(main["t_stat"]) >= req_t and main["mean_bps"] > 0),
        "plateau: >= 70% of grid has the same sign": bool(plateau >= 0.7) if plateau == plateau else False,
        f"placebo: real beats >= 80% of random-{placebo} copies": bool(beats >= 0.8) if beats == beats else False,
        ">= 60% of years positive": bool(share_pos >= 0.6) if share_pos == share_pos else False,
        oos_label: bool(oos["mean_bps"] == oos["mean_bps"] and oos["mean_bps"] > 0 and (oos["t_stat"] or 0) > 1.5),
        "positive after costs": bool(net["mean_bps"] == net["mean_bps"] and net["mean_bps"] > 0),
    }
    passed = sum(checks.values())
    verdict = "KEEP" if passed == len(checks) else "INVESTIGATE" if passed >= 4 else "KILL"
    if main["n"] < 30:
        verdict += " (anecdote: n < 30)"

    looks = experiments.holdout_looks(f"signal:{name}", _sym(events)) if final else 0
    decay = None
    if pub_date and len(dev):
        pre, post = stat(in_period(dev, None, pub_date), col), stat(in_period(dev, pub_date, None), col)
        decay = {"before": pre, "after": post}

    res = {"name": name, "verdict": verdict, "checks": checks, "summary": summary, "grid": grid,
           "placebo_means": fakes, "by_year": by_year, "by_asset": by_asset, "oos": oos,
           "decay": decay, "n_tests": n_tests, "required_t": req_t, "stage": "final" if final else "dev",
           "holdout": holdout, "holdout_auto": auto_hold, "prior_holdout_looks": looks, "events": lab_all,
           "dsr": dsr}
    res["report"] = _report(res, params, space, story, counterparty, note)
    if log:
        experiments.log_record({
            "ts": pd.Timestamp.now(), "event": f"signal:{name}", "symbol": _sym(events),
            "params": json.dumps(params, default=str), "space": json.dumps(space or {"_": [0]}, default=str),
            "horizon": horizon, "verdict": verdict, "checks": json.dumps(checks), "n": main["n"],
            "excess_bps": main["mean_bps"], "t_stat": main["t_stat"], "hit_rate": float(summary["hit_rate"].iat[0]),
            "net_bps": net["mean_bps"], "unit": "bps", "report": res["report"], "note": note, "pub_date": pub_date,
            "stage": res["stage"], "n_tests": n_tests, "required_t": req_t, "holdout": holdout,
            "prior_holdout_looks": looks if final else None, "story": story, "counterparty": counterparty,
            "baseline": baseline, "placebo": placebo, "dsr": dsr})
    return res


def _dsr(lab, col, n_tests) -> float:
    """Deflated Sharpe of the daily net P&L (0 on days without events): the probability the
    true Sharpe beats the best of `n_tests` noise trials. Informational, not a seventh check."""
    try:
        from lab.alpha import stats as S
        from lab.alpha.combine import daily_pnl
        d = daily_pnl(lab, col)
        if not len(d):
            return float("nan")
        d = d.reindex(pd.bdate_range(d.index.min(), d.index.max()), fill_value=0.0)
        m = S.moments(d)
        return float(S.deflated_sharpe(m["sr"], m["n"], m["skew"], m["kurt"], n_tests)) if m["sr"] == m["sr"] else float("nan")
    except Exception:
        return float("nan")


def _sym(events) -> str:
    a = sorted(events["asset"].unique()) if len(events) else []
    return ",".join(a) if len(a) <= 5 else f"{len(a)} assets"


def evaluate_sql(sql: str, name: str, space: dict | None = None, params: dict | None = None, **kw) -> dict:
    """Define an idea as SQL over the lake: the query must return asset, ts, direction.
    Use {param} placeholders for the grid, e.g. "... where gap_atr > {min_gap}"."""
    from lab.ai import tools
    def fn(**p):
        q = sql.format(**p) if p else sql
        if not re.match(r"^\s*(select|with)\b", q, re.I) or tools.FORBIDDEN.search(q):
            raise ValueError("signal SQL must be a single read-only SELECT/WITH")
        return tools._db().execute(q).df()
    return evaluate(name, params or {}, space, events_fn=fn, **kw)


def _md(df, r=2):
    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        return "_n/a_"
    return df.round(r).to_markdown(index=not isinstance(df.index, pd.RangeIndex))


def _report(res, params, space, story, counterparty, note) -> str:
    out = config.OUT / "alpha"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{res['name']}_{pd.Timestamp.now():%Y%m%d_%H%M%S}.md"
    passed = sum(res["checks"].values())
    lines = [f"# {res['name']}: {res['verdict']} ({passed}/6)", "",
             f"Stage: **{res['stage']}**. " + ("Holdout chosen from this idea's own data (it starts after the global holdout) and frozen. " if res.get("holdout_auto") else "")
             + (f"Events before {res['holdout']} only; holdout untouched." if res["stage"] == "dev"
                                               else f"One look at the holdout (>= {res['holdout']})." +
                                               (f" WARNING: viewed {res['prior_holdout_looks']} time(s) before." if res["prior_holdout_looks"] else "")),
             "", f"**Story:** {story or '_not stated_'}", "", f"**Who is on the other side:** {counterparty or '_not stated (probably noise)_'}",
             "", f"Params: `{json.dumps(params, default=str)}`  Grid: `{json.dumps(space or {}, default=str)}`", ""]
    if note:
        lines += [f"Note: {note}", ""]
    lines += ["## Checks", *[f"- {'PASS' if v else 'FAIL'} {k}" for k, v in res["checks"].items()], "",
              f"Deflated Sharpe {res.get('dsr', float('nan')):.2f}: probability the true Sharpe beats the best of "
              f"{res['n_tests']} noise trials (want >= 0.95; informational).", "",
              "## Outcome vs past-only baseline (bps, direction-adjusted, pre-holdout)", _md(res["summary"]), "",
              "## Grid", _md(res["grid"]), "",
              f"## Placebo (random dates): real {res['summary']['mean_bps'].iat[0]:.2f} bps vs fakes "
              + ", ".join(f"{m:.2f}" for m in res["placebo_means"]), "",
              "## By year", _md(res["by_year"]), "", "## By asset", _md(res["by_asset"]), "",
              "## Out-of-sample part", _md(pd.DataFrame([res["oos"]]))]
    if res["decay"]:
        lines += ["", "## Before / after publication", _md(pd.DataFrame(res["decay"]).T)]
    path.write_text("\n".join(lines) + "\n")
    return str(path)
