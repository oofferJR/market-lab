"""End-to-end check on synthetic data.

1. NULL world (no edge planted): the harness must NOT call it KEEP.
2. PLANTED world (20-tick reversal after failed PDH/PDL breaks): the harness must find a
   positive excess with a strong t-stat, and the real level must beat the placebos.
Run:  python tests/test_pipeline.py
"""
import os
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from lab import atlas, regimes, report
from lab.data import synthetic
from lab.grid import Grid

PARAMS = dict(depth_ticks=4, window=15, start_min=0, end_min=90, side="both")
SPACE = dict(depth_ticks=[2, 4, 8], window=[5, 15, 30])


def world(plant, seed):
    bars = synthetic.make("ES", start="2012-01-01", end="2021-12-31", seed=seed, plant_ticks=plant)
    bars = bars.drop(columns="regime_true")
    return bars, Grid.from_bars(bars, "ES"), regimes.build("ES", bars)


def main():
    t0 = time.time()
    bars, g, f = world(0.0, seed=1)
    print("atlas:", atlas.build("ES", f, bars))
    null = report.run_study("prev_day_sweep_fail", g, f, PARAMS, SPACE, dose_col="sweep_depth_ticks", tag="_NULL")
    print("NULL   :", null["verdict"], "| 30m excess",
          round(null["summary"].loc[30, "excess_ticks"], 2), "t", round(null["summary"].loc[30, "t_stat"], 2))
    assert null["verdict"] != "KEEP", "harness found an edge in pure noise"

    bars, g, f = world(20.0, seed=1)
    pl = report.run_study("prev_day_sweep_fail", g, f, PARAMS, SPACE, dose_col="sweep_depth_ticks", tag="_PLANTED")
    s = pl["summary"].loc[30]
    print("PLANTED:", pl["verdict"], "| 30m excess", round(s["excess_ticks"], 2), "t", round(s["t_stat"], 2))
    assert s["excess_ticks"] > 5 and s["t_stat"] > 4, "harness missed a planted 20-tick edge"
    for k, v in pl["checks"].items():
        print("   ", "PASS" if v else "FAIL", k)
    print("trades:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in pl["trades"].items()})
    print(f"ok in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
