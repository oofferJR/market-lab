"""Every idea-factory event builds valid, non-lookahead events on synthetic data, and the
level-based ones support the level placebo.
Run:  python tests/test_events.py
"""
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_events_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from lab import events as EV, regimes, study
from lab.alpha import engine as E
from lab.data import synthetic
from lab.grid import Grid

GRID_EVENTS = ["gap_fill_then_pdh_sweep", "opening_range_fade", "prior_week_high_fail", "opex_pin",
               "cpi_day_reversal", "month_end_flow"]
LEVEL = {"gap_fill_then_pdh_sweep", "opening_range_fade", "prior_week_high_fail", "opex_pin"}


def main():
    bars = synthetic.make("ES", start="2018-01-01", end="2020-12-31", seed=4).drop(columns="regime_true")
    g, f = Grid.from_bars(bars, "ES"), regimes.build("ES", bars)
    for name in GRID_EVENTS:
        fn = EV.REGISTRY[name]
        assert fn.__doc__ and "Other side" in fn.__doc__ or "other side" in fn.__doc__.lower(), f"{name}: docstring must name the other side"
        ev = fn(g, f)
        assert {"row", "minute", "direction"} <= set(ev.columns), name
        if len(ev):
            assert ev["direction"].isin([-1, 1]).all() and (ev["minute"] < g.n_min - 1).all(), name
            lab = study.label(g, ev)
            assert (lab["entry"].notna()).all(), name
        if name in LEVEL:
            shifted = fn(g, f, level_offset_ticks=20)
            assert isinstance(shifted, pd.DataFrame), name
        print(f"{name:26s} {len(ev):5d} events")
    # calendar-free synthetic world: cpi events must be empty, not wrong
    assert len(EV.REGISTRY["cpi_day_reversal"](g, f)) == 0

    synthetic.write("ES", start="2018-01-01", end="2020-12-31", seed=4)
    from lab import lake
    lake.build_daily_futures()
    E.clear_cache()
    E.load_ideas()
    for name in ["overnight_drift", "pre_fomc_drift", "vix_inversion_reversal"]:
        sig = E.SIGNALS[name]
        assert sig.counterparty, name
        ev = sig.fn(**{**sig.defaults, "assets": ["fut:ES"]})
        assert {"asset", "ts", "direction"} <= set(ev.columns), name
        print(f"{name:26s} {len(ev):5d} events")
    assert "miners_lead_gold" in E.SIGNALS
    print("ok")


if __name__ == "__main__":
    main()
