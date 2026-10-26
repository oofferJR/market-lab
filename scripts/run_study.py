"""Step 2: test one mechanism with the full robustness battery.
    python scripts/run_study.py --sym ES --cross NQ YM RTY
"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lab import config, regimes, report, robustness as rb
from lab.data import store
from lab.grid import Grid

ap = argparse.ArgumentParser()
ap.add_argument("--sym", default="ES")
ap.add_argument("--event", default="prev_day_sweep_fail")
ap.add_argument("--cross", nargs="*", default=[])
ap.add_argument("--horizon", type=int, default=30)
ap.add_argument("--final", action="store_true", help="the ONE look at the holdout years (logged)")
a = ap.parse_args()

# Edit these to test a different variant. Every combo in SPACE counts toward the
# multiple-testing hurdle, so don't pad it with values you don't believe in.
PARAMS = dict(depth_ticks=4, window=15, start_min=0, end_min=90, side="both")
SPACE = dict(depth_ticks=[2, 4, 6, 8, 12], window=[5, 10, 15, 30])


def load(sym):
    bars = store.load(sym)
    return Grid.from_bars(bars, sym), regimes.build(sym, bars)

grid, feats = load(a.sym)
cross = None
if a.cross:
    gs, fs = {a.sym: grid}, {a.sym: feats}
    for s in a.cross:
        gs[s], fs[s] = load(s)
    cross = rb.cross_market(a.event, gs, fs, PARAMS, a.horizon,
                             period=None if a.final else (None, config.HOLDOUT_START))
# Through the experiment log, so this run counts toward the global hurdle.
from lab import experiments
rec = experiments.run_trial(a.event, a.sym, PARAMS, SPACE, a.horizon, note="scripts/run_study.py", final=a.final)
print(rec["verdict"], f"(stage {rec['stage']}, hurdle t {rec['required_t']:.2f} after {rec['n_tests']} tests)")
print(rec["summary_table"]); print("report ->", rec["report"])
if cross is not None:
    print("cross-market (pre-holdout):"); print(cross.round(3))
