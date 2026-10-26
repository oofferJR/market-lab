"""Benchmark the research pipeline on a synthetic world (no real data needed).

    python scripts/bench.py                         # build a world in a temp dir, time everything
    python scripts/bench.py --data /tmp/w           # reuse (or create) a world there
    python scripts/bench.py --save before.json      # store timings + results
    python scripts/bench.py --compare before.json   # ... and check every result is identical

World: ES/NQ/RTY 1-min RTH bars 2010-2025 (lab.data.synthetic) and N synthetic stocks with
daily bars 2010-2025 (like tests/test_alpha.py). Timed: Grid.from_bars, regimes.build,
report.run_study (6-cell grids, level and date placebos), experiments.run_trial (cold/warm),
engine.evaluate on 1-min futures (30min) and on the N-stock daily signal, cold (no caches),
disk-warm (new process: bar cache on disk, nothing in memory) and memory-warm, and
streams.evaluate_trades. MARKET_LAB_WORKERS sets the worker count.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None, help="world directory (reused if it exists)")
ap.add_argument("--stocks", type=int, default=500)
ap.add_argument("--save", default=None)
ap.add_argument("--compare", default=None)
ap.add_argument("--workers", default=None, help="sets MARKET_LAB_WORKERS")
ap.add_argument("--quick", action="store_true", help="2018-2024 only, 100 stocks (smoke run)")
a = ap.parse_args()

DATA = pathlib.Path(a.data) if a.data else pathlib.Path(tempfile.mkdtemp(prefix="market_lab_bench_"))
os.environ["MARKET_LAB_DATA"] = str(DATA)
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ["MARKET_LAB_HOLDOUT"] = "2023-01-01"
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
if a.workers:
    os.environ["MARKET_LAB_WORKERS"] = a.workers
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from lab import config, experiments, regimes, report  # noqa: E402
from lab.alpha import engine as E, streams  # noqa: E402
from lab.data import store, synthetic  # noqa: E402
from lab.grid import Grid  # noqa: E402

START, END = ("2018-01-01", "2024-12-31") if a.quick else ("2010-01-01", "2025-12-31")
N_STOCKS = 100 if a.quick else a.stocks
FUTS = {"ES": 8.0, "NQ": 0.0, "RTY": 0.0}          # planted ticks per symbol


# ---------------------------------------------------------------- world
def build_world():
    stamp = DATA / "bench_world.json"
    want = {"start": START, "end": END, "stocks": N_STOCKS, "futs": FUTS, "v": 1}
    if stamp.exists() and json.loads(stamp.read_text()) == want:
        return False
    for i, (sym, plant) in enumerate(FUTS.items()):
        shutil.rmtree(config.BARS / "asset_class=futures" / f"symbol={sym}", ignore_errors=True)
        synthetic.write(sym, start=START, end=END, seed=100 + i, plant_ticks=plant)
    rng = np.random.default_rng(42)
    days = pd.bdate_range(START, END)
    out = config.DAILY / "asset_class=stocks"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    frames, sig = [], []
    for k in range(N_STOCKS):
        t = f"S{k:03d}"
        r_oc = rng.normal(0, 0.012, len(days))
        gap = rng.normal(0, 0.005, len(days))
        fire = rng.random(len(days)) < 0.01
        d = np.where(rng.random(len(days)) < 0.5, 1, -1)
        nxt = np.roll(fire, 1); nxt[0] = False
        r_oc = r_oc + np.where(nxt, np.roll(d, 1) * 15.0 / 1e4, 0)      # small planted edge
        c = 50.0 * np.exp(np.cumsum(gap + r_oc))
        o = c * np.exp(-r_oc)
        frames.append(pd.DataFrame({"date": days, "symbol": t, "open": o, "high": np.maximum(o, c) * 1.002,
                                    "low": np.minimum(o, c) * 0.998, "close": c, "volume": 1e6}))
        sig.append(pd.DataFrame({"asset": f"stk:{t}", "ts": days[fire], "direction": d[fire]}))
    df = pd.concat(frames)
    for y, ch in df.groupby(df["date"].dt.year):
        ch.assign(asset_class="stocks").to_parquet(out / f"{y}.parquet", index=False)
    pd.concat(sig, ignore_index=True).to_parquet(DATA / "bench_signal.parquet", index=False)
    stamp.write_text(json.dumps(want))
    return True


# ---------------------------------------------------------------- helpers
T: dict[str, float] = {}
R: dict[str, object] = {}


def timed(label, fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    T[label] = time.perf_counter() - t0
    print(f"  {label:<48} {T[label]:8.2f}s", flush=True)
    return out


def _num(x):
    if isinstance(x, (float, np.floating)):
        return None if x != x else float(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    return x


def keep_study(key, res):
    R[key] = {"verdict": res["verdict"], "checks": res["checks"], "n_tests": res["n_tests"],
              "summary": {str(k): {c: _num(v) for c, v in row.items()} for k, row in res["summary"].iterrows()},
              "trades": {k: _num(v) for k, v in res["trades"].items() if k != "exit_mix"}}


def keep_alpha(key, res):
    R[key] = {"verdict": res["verdict"], "checks": res["checks"], "n_tests": res["n_tests"],
              "placebo": [_num(m) for m in res["placebo_means"]],
              "grid": json.loads(res["grid"].to_json(orient="records", double_precision=15)),
              **({"summary": json.loads(res["summary"].to_json(orient="records", double_precision=15))} if "summary" in res else {}),
              **({"perf": {k: _num(v) for k, v in res["perf"].items()}} if "perf" in res else {})}


def fresh_memory():
    """Forget everything held in this process (as a new process would)."""
    E.clear_cache()
    experiments._cache.clear()


def clear_disk_cache():
    try:
        from lab.alpha import cache
        cache.clear()
    except ImportError:
        pass


def fut_events(k=1):
    rng = np.random.default_rng(k)
    rows = []
    for sym in FUTS:
        days = pd.bdate_range(START, END)
        pick = days[rng.integers(0, len(days), 1500)]
        mins = rng.integers(5, 330, len(pick))
        ts = (pick + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(mins, unit="min")).tz_localize(config.TZ)
        rows.append(pd.DataFrame({"asset": f"fut:{sym}", "ts": ts, "direction": rng.choice([-1, 1], len(pick))}))
    return pd.concat(rows, ignore_index=True)


SIG = None


def stock_events(frac=1.0):
    return SIG if frac == 1.0 else SIG.sample(frac=frac, random_state=0)


def toy(edge_bps=20.0, placebo_seed=None):
    r = np.random.default_rng(placebo_seed or 0)
    days = pd.bdate_range(START, END)[::2]
    mu = 0.0 if placebo_seed else edge_bps / 1e4
    g = r.normal(mu, 0.01, len(days))
    return pd.DataFrame({"entry_ts": days + pd.Timedelta(hours=10), "exit_ts": days + pd.Timedelta(hours=15),
                         "asset": "fut:ES", "direction": 1, "gross_ret": g + 0.0005, "cost": 0.0005, "ret": g})


# ---------------------------------------------------------------- run
def main():
    global SIG
    t0 = time.perf_counter()
    print(f"world: {DATA}  ({START}..{END}, {N_STOCKS} stocks)  workers={os.environ.get('MARKET_LAB_WORKERS', 'default')}")
    made = build_world()
    print(f"  world {'built' if made else 'reused'} in {time.perf_counter() - t0:.1f}s")
    SIG = pd.read_parquet(DATA / "bench_signal.parquet")
    print(f"  stock signal: {len(SIG):,} events over {SIG['asset'].nunique()} assets")
    if experiments.LOG.exists():
        experiments.LOG.unlink()                       # the bench's own log: deterministic hurdle
    clear_disk_cache()
    fresh_memory()

    print("futures harness")
    bars = timed("store.load ES (16y 1-min)", store.load, "ES")
    g = timed("Grid.from_bars ES", Grid.from_bars, bars, "ES")
    f = timed("regimes.build ES", regimes.build, "ES", bars)
    space = {"depth_ticks": [2, 4, 8], "window": [15, 30]}
    params = dict(depth_ticks=4, window=15, start_min=0, end_min=90, side="both")
    r = timed("report.run_study sweep (6 cells, level placebo)", report.run_study, "prev_day_sweep_fail", g, f,
              params, space, tag="_BENCH")
    keep_study("study_sweep", r)
    r = timed("report.run_study ORB (6 cells, date placebo)", report.run_study, "opening_range_break", g, f,
              {"or_minutes": 30, "end_min": 180}, {"or_minutes": [15, 30, 60], "end_min": [120, 180]}, tag="_BENCH")
    keep_study("study_orb", r)
    fresh_memory()
    r = timed("experiments.run_trial (cold process)", experiments.run_trial, "prev_day_sweep_fail", "ES", params,
              {"depth_ticks": [4, 8]}, note="bench")
    R["trial_cold"] = {k: _num(r[k]) for k in ("verdict", "checks", "n", "excess_ticks", "t_stat", "trade_ev_ticks", "n_tests")}
    fresh_memory()
    r = timed("experiments.run_trial (new process, disk cache)", experiments.run_trial, "prev_day_sweep_fail", "ES",
              params, {"depth_ticks": [4, 8]}, note="bench")
    R["trial_disk"] = {k: _num(r[k]) for k in ("verdict", "checks", "n", "excess_ticks", "t_stat", "trade_ev_ticks", "n_tests")}
    r = timed("experiments.run_trial (warm)", experiments.run_trial, "prev_day_sweep_fail", "ES", params,
              {"depth_ticks": [4, 8]}, note="bench")
    R["trial_warm"] = {k: _num(r[k]) for k in ("verdict", "checks", "n", "excess_ticks", "t_stat", "trade_ev_ticks", "n_tests")}

    print("universal engine")
    if experiments.LOG.exists():      # fresh log: the original code could not mix int and str horizons in one log
        experiments.LOG.unlink()
    for phase in ("cold", "disk", "warm"):
        if phase == "cold":
            clear_disk_cache()
        if phase != "warm":
            fresh_memory()
        r = timed(f"engine.evaluate fut 1m 30min, 3 assets ({phase})", E.evaluate, f"bench_fut_{phase}",
                  events_fn=fut_events, params={"k": 1}, space={"k": [1, 2]}, horizon="30min", note="bench")
        keep_alpha(f"engine_fut_{phase}", r)
    for phase in ("cold", "disk", "warm"):
        if phase == "cold":
            clear_disk_cache()
        if phase != "warm":
            fresh_memory()
        r = timed(f"engine.evaluate {N_STOCKS} stocks 1d ({phase})", E.evaluate, f"bench_stk_{phase}",
                  events_fn=stock_events, params={"frac": 1.0}, space={"frac": [1.0, 0.5]}, horizon="1d",
                  extra_horizons=("5d",), note="bench")
        keep_alpha(f"engine_stk_{phase}", r)
    r = timed("streams.evaluate_trades toy (8 placebos, 2 cells)", streams.evaluate_trades, "bench_toy", toy,
              {"edge_bps": 20.0}, {"edge_bps": [10.0, 20.0]})
    keep_alpha("streams_toy", r)
    T["TOTAL"] = time.perf_counter() - t0
    print(f"  {'TOTAL':<48} {T['TOTAL']:8.2f}s")
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        T["peak_rss_mb"] = rss / (1024 * 1024 if sys.platform == "darwin" else 1024)
        print(f"  peak RSS {T['peak_rss_mb']:.0f} MB")
    except Exception:
        pass

    if a.compare:
        old = json.loads(pathlib.Path(a.compare).read_text())
        bad = compare(old["results"], json.loads(json.dumps(R, default=str)))
        print("\nresults vs", a.compare, ":", "IDENTICAL" if not bad else f"{len(bad)} DIFFERENCES")
        for b in bad[:40]:
            print("   ", b)
        print(f"\n{'step':<50} {'before':>9} {'after':>9} {'speedup':>8}")
        for k, v in T.items():
            if k in old["timings"]:
                o = old["timings"][k]
                print(f"{k:<50} {o:9.2f} {v:9.2f} {o / v if v else float('nan'):7.1f}x")
    if a.save:
        pathlib.Path(a.save).write_text(json.dumps({"timings": T, "results": R}, default=str, indent=1))
        print("saved", a.save)


def compare(old, new, path="", rtol=1e-9):
    """Every verdict/check must match exactly; numbers within rtol (float summation order)."""
    bad = []
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            if k not in old or k not in new:
                bad.append(f"{path}/{k}: only in {'new' if k in new else 'old'}")
            else:
                bad += compare(old[k], new[k], f"{path}/{k}", rtol)
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: length {len(old)} != {len(new)}"]
        for i, (x, y) in enumerate(zip(old, new)):
            bad += compare(x, y, f"{path}[{i}]", rtol)
    elif isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
        if not np.isclose(old, new, rtol=rtol, atol=0, equal_nan=True):
            bad.append(f"{path}: {old} != {new}")
    elif old != new:
        bad.append(f"{path}: {old!r} != {new!r}")
    return bad


if __name__ == "__main__":
    main()
