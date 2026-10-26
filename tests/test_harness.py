"""Guards for the anti-self-deception rules, on synthetic data in a temp folder.

1. The time-of-day baseline uses only earlier sessions (changing the future can't move it).
2. The t hurdle rises with every test ever logged, not just the current grid.
3. Development runs never see the holdout; a final run is logged and a second look is flagged.
4. Events with no price level get a random-date placebo that a real edge beats and noise doesn't.
Run:  python tests/test_harness.py
"""
import os
import pathlib
import sys
import tempfile
import time

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_harness_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ["MARKET_LAB_HOLDOUT"] = "2022-01-01"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from lab import config, experiments, regimes, report, robustness as rb
from lab.data import synthetic
from lab.events import REGISTRY, event, prev_day_sweep_fail
from lab.grid import Grid

PARAMS = dict(depth_ticks=4, window=15, start_min=0, end_min=90, side="both")
HOLDOUT = "2022-01-01"


@event("_test_sweep_nolevel")
def _sweep_nolevel(grid, feats, *, depth_ticks=4, window=15):
    """Same planted mechanism, but with no level parameter, so the date placebo is used."""
    return prev_day_sweep_fail(grid, feats, depth_ticks=depth_ticks, window=window)


def world(plant, seed, start="2014-01-01", end="2023-12-31"):
    bars = synthetic.make("ES", start=start, end=end, seed=seed, plant_ticks=plant).drop(columns="regime_true")
    return bars, Grid.from_bars(bars, "ES"), regimes.build("ES", bars)


def test_baseline_past(g):
    b = g.baseline_past(30)
    assert np.isnan(b[:59]).all(), "baseline must be NaN until 60 prior sessions exist"
    k = len(g.dates) // 2
    g2 = Grid(g.sym, g.dates, g.open.copy(), g.high.copy(), g.low.copy(), g.close.copy(), g.volume, g.tick)
    g2.close[k:] += 50.0                                   # rewrite the future
    b2 = g2.baseline_past(30)
    assert np.allclose(b[:k + 1], b2[:k + 1], equal_nan=True), "baseline for day k moved when days > k changed"
    assert not np.allclose(b[k + 1:], b2[k + 1:], equal_nan=True)
    print("baseline is past-only")


def test_global_hurdle(g, f):
    small = report.run_study("prev_day_sweep_fail", g, f, PARAMS, {"depth_ticks": [4]}, tag="_H0", holdout=HOLDOUT)
    big = report.run_study("prev_day_sweep_fail", g, f, PARAMS, {"depth_ticks": [4]}, tag="_H1",
                           n_prior_tests=500, holdout=HOLDOUT)
    assert big["n_tests"] == 501 and big["required_t"] > small["required_t"] + 1.0
    assert any("500 earlier" in k for k in big["checks"])
    print(f"hurdle: t {small['required_t']:.2f} after 1 test -> {big['required_t']:.2f} after 501")


def test_holdout(g, f):
    dev = report.run_study("prev_day_sweep_fail", g, f, PARAMS, {"depth_ticks": [4]}, tag="_DEV", holdout=HOLDOUT)
    ev = REGISTRY["prev_day_sweep_fail"](g, f, **PARAMS)
    n_pre = int((g.dates[ev["row"].to_numpy()] < pd.Timestamp(HOLDOUT)).sum())
    assert dev["summary"]["n"].max() <= n_pre, "development summary includes holdout events"
    assert dev["stage"] == "dev"
    fin = report.run_study("prev_day_sweep_fail", g, f, PARAMS, {"depth_ticks": [4]}, tag="_FIN",
                           holdout=HOLDOUT, final=True)
    assert fin["stage"] == "final" and any(HOLDOUT in k for k in fin["checks"])
    print("holdout stays out of development runs")


def test_date_placebo(g_planted, f_planted, g_null, f_null):
    real = rb.placebo_dates("_test_sweep_nolevel", g_planted, f_planted, {}, period=(None, HOLDOUT))
    noise = rb.placebo_dates("_test_sweep_nolevel", g_null, f_null, {}, period=(None, HOLDOUT))
    assert real.attrs["real_beats_share"] >= 0.8, real
    print(f"date placebo: planted beats {real.attrs['real_beats_share']:.0%} of random days, "
          f"noise beats {noise.attrs['real_beats_share']:.0%}")
    res = report.run_study("_test_sweep_nolevel", g_planted, f_planted, {}, {"depth_ticks": [4, 8]},
                           tag="_NOLEVEL", holdout=HOLDOUT)
    assert any("random other days" in k for k in res["checks"]) and res["verdict"] == "KEEP", res["checks"]
    nres = report.run_study("_test_sweep_nolevel", g_null, f_null, {}, {"depth_ticks": [4, 8]},
                            tag="_NOLEVEL_NULL", holdout=HOLDOUT)
    assert nres["verdict"] != "KEEP"


def test_experiment_log():
    synthetic.write("ES", start="2014-01-01", end="2023-12-31", seed=5, plant_ticks=20.0)
    assert config.HOLDOUT_START == HOLDOUT
    assert experiments.total_tests() == 0
    r1 = experiments.run_trial("prev_day_sweep_fail", "ES", PARAMS, {"depth_ticks": [4, 8]}, note="t1")
    assert r1["n_tests"] == 2 and experiments.total_tests() == 2
    r2 = experiments.run_trial("prev_day_sweep_fail", "ES", PARAMS, {"depth_ticks": [4, 8, 12]}, note="t2")
    assert r2["n_tests"] == 5, "second study must count the first study's cells"
    f1 = experiments.run_trial("prev_day_sweep_fail", "ES", PARAMS, {"depth_ticks": [4]}, final=True, note="f1")
    f2 = experiments.run_trial("prev_day_sweep_fail", "ES", PARAMS, {"depth_ticks": [4]}, final=True, note="f2")
    assert f1["prior_holdout_looks"] == 0 and f2["prior_holdout_looks"] == 1
    assert experiments.holdout_looks("prev_day_sweep_fail", "ES") == 2
    print(f"experiment log: {experiments.total_tests()} tests, holdout looks counted")


def main():
    t0 = time.time()
    _, gp, fp = world(20.0, seed=1)
    _, gn, fn = world(0.0, seed=1)
    test_baseline_past(gn)
    test_global_hurdle(gp, fp)
    test_holdout(gp, fp)
    test_date_placebo(gp, fp, gn, fn)
    test_experiment_log()
    print(f"ok in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
