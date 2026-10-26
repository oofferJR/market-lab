"""Label events with what happened next, and measure it against a fair baseline.

Every number is in TICKS and direction-adjusted: +3 means price moved 3 ticks the way
the story predicted. `excess` = event outcome minus what a random entry at the same
minute of the day earned (time-of-day baseline), so the open's natural drift/volatility
can't masquerade as an edge.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from lab.grid import Grid

HORIZONS = (5, 15, 30, 60)


def label(grid: Grid, ev: pd.DataFrame, horizons=HORIZONS, excursion_h=60) -> pd.DataFrame:
    if ev.empty:
        return ev
    ev = ev.copy().reset_index(drop=True)
    rows, mins, d = ev["row"].to_numpy(), ev["minute"].to_numpy(), ev["direction"].to_numpy()
    ev["date"] = grid.dates[rows]
    ev["year"] = ev["date"].dt.year
    for h in horizons:
        base = grid.baseline_past(h)          # only sessions before each event day
        fwd = grid.forward(mins, rows, h) * d
        b = base[rows, np.minimum(mins, grid.n_min - 1)] * d
        ev[f"fwd_{h}"], ev[f"base_{h}"], ev[f"excess_{h}"] = fwd, b, fwd - b
    entry = grid.open[rows, np.minimum(mins + 1, grid.n_min - 1)]
    ev["entry"] = entry
    ev["mfe"], ev["mae"] = _excursions(grid, rows, mins, d, entry, excursion_h)
    return ev


def _excursions(grid: Grid, rows, mins, d, entry, excursion_h, chunk=200_000):
    """Max favourable / adverse move (ticks) over bars m+1 .. m+excursion_h of each event's
    session, vectorised (max/min are exact, so this equals the per-event loop bit for bit)."""
    n = len(rows)
    mae, mfe = np.full(n, np.nan), np.full(n, np.nan)
    a = np.asarray(mins) + 1
    live = np.flatnonzero(a < grid.n_min)
    w = max(int(min(excursion_h, grid.n_min)), 1)
    step = max(chunk // w, 1)
    for s in range(0, len(live), step):
        k = live[s:s + step]
        r, a0 = np.asarray(rows)[k], a[k]
        cols = a0[:, None] + np.arange(w)[None, :]
        inside = cols < np.minimum(a0 + excursion_h, grid.n_min)[:, None]
        cols = np.minimum(cols, grid.n_min - 1)
        hi = np.where(inside, grid.high[r[:, None], cols], -np.inf).max(axis=1)
        lo = np.where(inside, grid.low[r[:, None], cols], np.inf).min(axis=1)
        e = entry[k]
        up, dn = (hi - e) / grid.tick, (e - lo) / grid.tick
        pos = np.asarray(d)[k] > 0
        mfe[k], mae[k] = np.where(pos, up, dn), np.where(pos, dn, up)
    return mfe, mae


def _boot_ci(x: np.ndarray, n=2000, seed=0):
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def summary(lab: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    out = []
    for h in horizons:
        x = lab[f"excess_{h}"].dropna().to_numpy()
        if len(x) < 2:
            continue
        t, p = st.ttest_1samp(x, 0.0)
        lo, hi = _boot_ci(x)
        out.append({"horizon_min": h, "n": len(x),
                    "mean_fwd_ticks": lab[f"fwd_{h}"].mean(),
                    "baseline_ticks": lab[f"base_{h}"].mean(),
                    "excess_ticks": x.mean(), "ci95_lo": lo, "ci95_hi": hi,
                    "t_stat": t, "p_value": p,
                    "hit_rate": (lab[f"fwd_{h}"] > 0).mean()})
    return pd.DataFrame(out).set_index("horizon_min")


def dose_response(lab: pd.DataFrame, col: str, h=30, q=5) -> pd.DataFrame:
    """If the story is real, more of the cause should mean more of the effect
    (deeper sweep -> bigger reversal). A flat or random profile is a red flag."""
    d = lab.dropna(subset=[col, f"excess_{h}"])
    if len(d) < q * 10:
        return pd.DataFrame()
    d = d.assign(bucket=pd.qcut(d[col], q, duplicates="drop"))
    return d.groupby("bucket", observed=True)[f"excess_{h}"].agg(["count", "mean", "std"])


def excursions(lab: pd.DataFrame) -> pd.DataFrame:
    """MAE/MFE quantiles: where stops and targets belong, from data instead of guesses."""
    qs = [0.25, 0.5, 0.75, 0.9]
    return pd.DataFrame({"MAE_ticks": lab["mae"].quantile(qs), "MFE_ticks": lab["mfe"].quantile(qs)})
