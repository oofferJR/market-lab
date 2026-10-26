"""Speed-ups must not change a single result.

  * vectorised helpers == the loops they replaced (expanding rank, excursions, row ffill,
    per-day realised vol / path length, engine.label, engine.placebo_dates)
  * one batched DuckDB read of many symbols == one query per symbol (incl. NULL-able ints)
  * studies give identical verdicts, checks and numbers with 1 or 4 workers, and with the
    disk cache cold or warm; the cache is invalidated when a source parquet changes
  * the experiment log cache sees external writes; mixed horizon types no longer crash
Run:  python tests/test_perf.py
"""
import bisect
import os
import pathlib
import sys
import tempfile
import time

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_perf_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ["MARKET_LAB_HOLDOUT"] = "2022-01-01"
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from lab import config, experiments, regimes, report, robustness as rb, study
from lab.alpha import cache, engine as E
from lab.alpha import venues as V
from lab.alpha.venues import _lake
from lab.data import store, synthetic
from lab.events import event, prev_day_sweep_fail
from lab.grid import Grid

PARAMS = dict(depth_ticks=4, window=15, start_min=0, end_min=90, side="both")
SPACE = {"depth_ticks": [2, 4, 8], "window": [15, 30]}
rng = np.random.default_rng(3)


@event("_perf_sweep_nolevel")
def _sweep_nolevel(grid, feats, *, depth_ticks=4, window=15):
    """No level parameter, so run_study uses the random-date placebo."""
    return prev_day_sweep_fail(grid, feats, depth_ticks=depth_ticks, window=window)


def same(a, b, path="", rtol=1e-12):
    """Recursive equality: exact for strings/bools/keys, rtol for floats, NaN == NaN."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), (path, list(a), list(b))
        for k in a:
            same(a[k], b[k], f"{path}/{k}", rtol)
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=rtol, atol=0, obj=path)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]", rtol)
    elif isinstance(a, (float, np.floating)) and not isinstance(a, bool):
        assert np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True), (path, a, b)
    else:
        assert a == b, (path, a, b)


# ---------------------------------------------------------------- reference (pre-optimisation) code
def ref_rank(s, min_periods=250):
    vals = s.astype(float).to_numpy()
    out = np.full(len(vals), np.nan)
    hist = []
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        if len(hist) >= min_periods:
            out[i] = bisect.bisect_left(hist, v) / len(hist)
        bisect.insort(hist, v)
    return out


def ref_excursions(grid, ev, excursion_h=60):
    rows, mins, d = ev["row"].to_numpy(), ev["minute"].to_numpy(), ev["direction"].to_numpy()
    entry = grid.open[rows, np.minimum(mins + 1, grid.n_min - 1)]
    mae, mfe = np.full(len(ev), np.nan), np.full(len(ev), np.nan)
    for k, (r, m, dd) in enumerate(zip(rows, mins, d)):
        a, b = m + 1, min(m + 1 + excursion_h, grid.n_min)
        if a >= grid.n_min:
            continue
        hi, lo = grid.high[r, a:b].max(), grid.low[r, a:b].min()
        up, dn = (hi - entry[k]) / grid.tick, (entry[k] - lo) / grid.tick
        mfe[k], mae[k] = (up, dn) if dd > 0 else (dn, up)
    return mfe, mae


def ref_label(events, horizons=("1d",), latency="0s", baseline="time_of_day"):
    ev = events.copy().reset_index(drop=True)
    ev["ts"] = E._event_times(ev["ts"])
    ev["direction"] = np.sign(ev["direction"].astype(float))
    ev = ev[ev["direction"] != 0].reset_index(drop=True)
    lat = pd.Timedelta(latency)
    out = []
    for asset, g in ev.groupby("asset", sort=False):
        v, sym = V.split(asset)
        g = g.copy()
        for h in horizons:
            freq, n = E.parse_h(h)
            b = E.bars(asset, freq)
            fwd, base = E._fwd_all(asset, h, baseline)
            starts = E._ns(b.index) if freq == "1m" else E._ns(b.index + V.session_offsets(v)[0])
            want = E._ns(g["ts"] + lat)
            i = np.searchsorted(starts, want, side="left")
            ok = i < len(b)
            ii = np.clip(i, 0, len(b) - 1)
            d = g["direction"].to_numpy()
            g[f"fwd_{h}"] = np.where(ok, fwd[ii] * d, np.nan)
            g[f"base_{h}"] = np.where(ok, base[ii] * d, np.nan)
            g[f"excess_{h}"] = g[f"fwd_{h}"] - g[f"base_{h}"]
            if h == horizons[0]:
                px = np.where(ok, b["open"].to_numpy(float)[ii], np.nan)
                g["entry_ts"] = pd.DatetimeIndex(np.where(ok, E._ns(b.index)[ii], pd.NaT.value).astype("datetime64[ns]")).tz_localize("UTC").tz_convert(config.TZ)
                g["entry_px"] = px
                tradable = v.extra.get("tradable", True)
                g["cost_bps"] = [v.cost(sym, p) * 1e4 if tradable and p == p else np.nan for p in px]
            g[f"net_{h}"] = g[f"fwd_{h}"] - g["cost_bps"]
        out.append(g)
    lab = pd.concat(out, ignore_index=True)
    lab["date"] = lab["entry_ts"].dt.tz_localize(None).dt.normalize()
    lab["year"] = lab["date"].dt.year
    return lab


def ref_placebo(events, horizon, hi=None, n=8, seed=0, latency="0s", mode="dates", baseline="time_of_day"):
    ev = events.copy()
    ev["ts"] = E._event_times(ev["ts"])
    r = np.random.default_rng(seed)
    freq, _ = E.parse_h(horizon)
    means = []
    for k in range(n):
        parts = []
        for asset, g in ev.groupby("asset"):
            days = E.bars(asset, "1d" if freq == "1d" else "1m").index.normalize().unique()
            if hi is not None:
                days = days[days.tz_localize(None) < pd.Timestamp(hi)]
            real = set(g["ts"].dt.normalize())
            pool = days[~days.isin(list(real))] if len(days) - len(real) >= 30 else days
            if not len(pool):
                continue
            if mode == "times":
                tod = pd.to_timedelta(r.integers(0, 24 * 60, len(g)), unit="min")
                parts.append(g.assign(ts=g["ts"].dt.normalize() + tod))
                continue
            pick = pool[r.integers(0, len(pool), len(g))]
            tod = g["ts"] - g["ts"].dt.normalize()
            parts.append(g.assign(ts=pick + tod.to_numpy()))
        if parts:
            lab = ref_label(pd.concat(parts), (horizon,), latency, baseline)
            means.append(E.stat(E.in_period(lab, None, hi), f"excess_{horizon}")["mean_bps"])
    return means


# ---------------------------------------------------------------- world
DAYS = pd.bdate_range("2015-01-01", "2023-12-29")
TICKERS = [f"P{i:02d}" for i in range(80)]


def write_stocks():
    rows, sig = [], []
    for j, t in enumerate(TICKERS):
        r_oc = rng.normal(0, 0.012, len(DAYS)); gap = rng.normal(0, 0.005, len(DAYS))
        fire = rng.random(len(DAYS)) < 0.03
        d = np.where(rng.random(len(DAYS)) < 0.5, 1, -1)
        nxt = np.roll(fire, 1); nxt[0] = False
        r_oc = r_oc + np.where(nxt, np.roll(d, 1) * 40.0 / 1e4, 0)
        c = 50.0 * np.exp(np.cumsum(gap + r_oc)); o = c * np.exp(-r_oc)
        vol = pd.array(rng.integers(1_000, 1_000_000, len(DAYS)), dtype="Int64")
        if j == 0:
            vol[5] = pd.NA                     # one NULL volume: batched reads must not change dtypes
        rows.append(pd.DataFrame({"date": DAYS, "symbol": t, "open": o, "high": np.maximum(o, c) * 1.002,
                                  "low": np.minimum(o, c) * 0.998, "close": c, "volume": vol}))
        sig.append(pd.DataFrame({"asset": f"stk:{t}", "ts": DAYS[fire], "direction": d[fire]}))
    df = pd.concat(rows)
    out = config.DAILY / "asset_class=stocks"
    out.mkdir(parents=True, exist_ok=True)
    for y, ch in df.groupby(df["date"].dt.year):
        ch.assign(asset_class="stocks").to_parquet(out / f"{y}.parquet", index=False)
    return pd.concat(sig, ignore_index=True)


def fut_events():
    r = np.random.default_rng(5)
    pick = DAYS[r.integers(0, len(DAYS), 800)]
    mins = r.integers(0, 380, len(pick))
    ts = (pick + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(mins, unit="min")).tz_localize(config.TZ)
    ev = pd.DataFrame({"asset": "fut:ES", "ts": ts, "direction": r.choice([-1, 0, 1], len(pick))})
    return pd.concat([ev, ev.iloc[:50].assign(ts=ev["ts"].iloc[:50].dt.normalize())], ignore_index=True)  # + bare dates


def with_workers(n, fn, *a, **kw):
    old = os.environ.get("MARKET_LAB_WORKERS")
    os.environ["MARKET_LAB_WORKERS"] = str(n)
    try:
        return fn(*a, **kw)
    finally:
        if old is None:
            os.environ.pop("MARKET_LAB_WORKERS", None)
        else:
            os.environ["MARKET_LAB_WORKERS"] = old


def study_core(res):
    return {k: res[k] for k in ("verdict", "checks", "summary", "trades", "n_tests", "required_t")}


def alpha_core(res):
    return {k: res[k] for k in ("verdict", "checks", "summary", "grid", "placebo_means", "by_year",
                                "by_asset", "oos", "n_tests", "events")}


# ---------------------------------------------------------------- tests
def test_helpers(g, f, bars):
    for s in [pd.Series(rng.normal(size=1200)), pd.Series(rng.integers(0, 20, 900).astype(float)),
              pd.Series(np.where(rng.random(1000) < 0.2, np.nan, rng.normal(size=1000))), pd.Series([np.nan] * 10)]:
        assert np.array_equal(regimes._expanding_rank(s).to_numpy(), ref_rank(s), equal_nan=True)
    ev = prev_day_sweep_fail(g, f, **PARAMS)
    ev = pd.concat([ev, ev.iloc[:5].assign(minute=g.n_min - 1), ev.iloc[:5].assign(minute=g.n_min - 30)])
    lab = study.label(g, ev)
    mfe, mae = ref_excursions(g, ev)
    assert np.array_equal(lab["mfe"].to_numpy(), mfe, equal_nan=True) and np.array_equal(lab["mae"].to_numpy(), mae, equal_nan=True)
    a = np.where(rng.random((50, 40)) < 0.3, np.nan, rng.normal(size=(50, 40)))
    from lab.grid import _ffill_rows
    assert np.array_equal(_ffill_rows(a), pd.DataFrame(a).ffill(axis=1).to_numpy(), equal_nan=True)
    r = store.rth(bars, "ES")
    r = r.assign(lr=np.log(r["close"]).groupby(r["date"]).diff())
    gg = r.groupby("date")
    rv = gg["lr"].apply(lambda x: np.sqrt((x ** 2).sum())) * regimes.ANN
    pl = gg["close"].apply(lambda x: x.diff().abs().sum())
    d = store.daily(r)
    assert np.array_equal(f["x_rv"].to_numpy(), rv.reindex(f.index).to_numpy(), equal_nan=True)
    eff = (d["close"] - d["open"]).abs() / pl.replace(0, np.nan)
    assert np.array_equal(f["x_efficiency"].to_numpy(), eff.reindex(f.index).to_numpy(), equal_nan=True)
    print("vectorised helpers == original loops (bit for bit)")


def test_engine_equivalence(sig):
    E.clear_cache()
    for evs, hz, kw in [(sig, ("1d", "5d"), {}), (fut_events(), ("30min", "60min"), {"latency": "1min"}),
                        (fut_events(), ("15min",), {"baseline": "any_time"})]:
        pd.testing.assert_frame_equal(E.label(evs, hz, **kw), ref_label(evs, hz, **kw), check_exact=True)
    for evs, h, kw in [(sig, "1d", {"hi": "2022-01-01"}), (fut_events(), "30min", {"hi": "2022-01-01"}),
                       (fut_events(), "30min", {"mode": "times"}), (sig, "5d", {"seed": 4, "n": 3})]:
        assert E.placebo_dates(evs, h, **kw) == ref_placebo(evs, h, **kw)
    # one query for many symbols == one query per symbol (incl. the NULL-able volume dtype)
    cache.clear()
    _lake.reset()
    syms = TICKERS[:12]
    per = {s: _lake.daily("stocks", s) for s in syms}
    _lake.reset(); cache.clear()
    assert _lake.prefetch_daily("stocks", syms) == len(syms)
    for s in syms:
        pd.testing.assert_frame_equal(_lake.daily("stocks", s), per[s], check_exact=True)
    print("engine.label / placebo_dates / batched daily reads == original")


def test_engine_workers_cache(sig):
    runs = []
    for n, cold in [(1, True), (4, True), (4, False), (1, False)]:
        if cold:
            cache.clear()
        E.clear_cache()
        r = with_workers(n, E.evaluate, "perf_stocks", events_fn=lambda frac=1.0: sig if frac == 1.0 else sig.sample(frac=frac, random_state=0),
                         params={"frac": 1.0}, space={"frac": [1.0, 0.6]}, horizon="1d", extra_horizons=("5d",), log=False)
        runs.append(alpha_core(r))
    for r in runs[1:]:
        same(runs[0], r)
    assert runs[0]["verdict"] == "KEEP", runs[0]["checks"]
    # the cache follows the source: rewrite one year file -> fresh bars
    E.clear_cache()
    p = config.DAILY / "asset_class=stocks" / "2023.parquet"
    df = pd.read_parquet(p)
    df.loc[df["symbol"] == TICKERS[3], "close"] *= 2
    time.sleep(0.01)
    df.to_parquet(p, index=False)
    b = E.bars(f"stk:{TICKERS[3]}", "1d")
    assert np.allclose(b.loc[b.index.year == 2023, "close"].to_numpy(), df.loc[df["symbol"] == TICKERS[3], "close"].to_numpy())
    print("engine: identical with 1/4 workers, cache cold/warm; cache invalidated on source change")


def test_harness_workers(g, f):
    out = {}
    for name, params, space in [("prev_day_sweep_fail", PARAMS, SPACE), ("_perf_sweep_nolevel", {}, {"depth_ticks": [4, 8]})]:
        res = [study_core(with_workers(n, report.run_study, name, g, f, params, space, tag="_PERF", holdout="2022-01-01"))
               for n in (1, 4)]
        same(res[0], res[1])
        out[name] = res[0]["verdict"]
    assert out["prev_day_sweep_fail"] == "KEEP" and out["_perf_sweep_nolevel"] == "KEEP", out
    a = with_workers(1, rb.placebo_dates, "_perf_sweep_nolevel", g, f, {}, period=(None, "2022-01-01"))
    b = with_workers(4, rb.placebo_dates, "_perf_sweep_nolevel", g, f, {}, period=(None, "2022-01-01"))
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    print("harness: identical verdicts, checks and numbers with 1 and 4 workers", out)


def test_run_trial_cache():
    synthetic.write("ES", start="2014-01-01", end="2023-12-31", seed=5, plant_ticks=20.0)
    cache.clear()
    keys = ("n", "excess_ticks", "t_stat", "hit_rate", "trade_ev_ticks", "trade_win_rate", "prop_ev")
    recs = []
    for n, clear_mem in [(1, True), (4, True), (4, False)]:       # cold build, disk-cache hit, memory hit
        if clear_mem:
            experiments._cache.clear()
        recs.append(with_workers(n, experiments.run_trial, "prev_day_sweep_fail", "ES", PARAMS, {"depth_ticks": [4, 8]}, note="perf"))
    assert list((cache.root() / "harness").glob("*.pkl")), "harness cache not written"
    for r in recs[1:]:
        same({k: recs[0][k] for k in keys}, {k: r[k] for k in keys})
    # touching a bar file invalidates the harness entry
    f0 = sorted(config.bars_dir("futures", "ES").glob("*.parquet"))[0]
    files = sorted(config.bars_dir("futures", "ES").glob("*.parquet"))
    from lab import grid as grid_mod
    extra = [config.MACRO / x for x in ("fred.parquet", "dix_gex.parquet", "cot_tff.parquet")]
    fp = lambda: cache.fingerprint(files + extra, cache.code_hash(grid_mod, regimes, store, config),
                                   config.INSTRUMENTS.get("ES"), config.HOLDOUT_START)
    assert cache.load("harness", ("futures", "ES"), fp()) is not None
    os.utime(f0, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert cache.load("harness", ("futures", "ES"), fp()) is None
    # experiment log: total count follows external appends; int and str horizons coexist
    n0 = experiments.total_tests()
    E.clear_cache()
    E.evaluate("perf_mixed_horizon", events_fn=lambda: fut_events(), horizon="30min", note="mixed log")
    assert experiments.total_tests() == n0 + 1
    df = pd.read_parquet(experiments.LOG)
    df.iloc[[-1]].assign(space='{"a": [1, 2, 3]}').pipe(lambda x: pd.concat([df, x])).to_parquet(experiments.LOG, index=False)
    assert experiments.total_tests() == n0 + 4
    print("run_trial: identical cold / disk cache / memory; cache invalidated on mtime; log cache coherent")


def main():
    t0 = time.time()
    sig = write_stocks()
    synthetic.write("ES", start="2015-01-01", end="2023-12-29", seed=11, plant_ticks=0.0)
    bars = synthetic.make("ES", start="2014-01-01", end="2023-12-31", seed=1, plant_ticks=20.0).drop(columns="regime_true")
    g, f = Grid.from_bars(bars, "ES"), regimes.build("ES", bars)
    test_helpers(g, f, bars)
    test_engine_equivalence(sig)
    test_engine_workers_cache(sig)
    test_harness_workers(g, f)
    test_run_trial_cache()
    print(f"ok in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
