"""Event library. Each event turns a market story into an exact, testable definition.

An event function takes (grid, feats, **params) and returns a DataFrame with one row per
event: row (session index), minute (signal bar; entry is the NEXT bar's open), direction
(+1 = story predicts up, -1 = down), plus any descriptive columns (e.g. sweep depth) used
for dose-response checks.

Add a new idea = write one function and decorate it with @event("name"). Everything
downstream (labeling, stats, robustness, report) runs on it unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab.grid import Grid

REGISTRY: dict[str, callable] = {}


def event(name):
    def deco(fn):
        REGISTRY[name] = fn
        fn.event_name = name
        return fn
    return deco


def _aligned(grid: Grid, feats: pd.DataFrame) -> pd.DataFrame:
    f = feats.copy()
    f.index = pd.to_datetime(f.index)
    return f.reindex(grid.dates)


@event("prev_day_sweep_fail")
def prev_day_sweep_fail(grid: Grid, feats: pd.DataFrame, *, depth_ticks=4, window=15,
                        start_min=0, end_min=90, side="both", level_offset_ticks=0,
                        require_gap_fill=False, max_depth_ticks=None) -> pd.DataFrame:
    """Story: breakout traders buy above yesterday's high, the move fails, they get trapped
    and their stops fuel a move back down (mirror for yesterday's low).

    Definition: between start_min and end_min after the open, price trades at least
    `depth_ticks` beyond PDH, then a bar CLOSES back below PDH within `window` minutes.
    Signal = that close. Direction = -1 at PDH (short), +1 at PDL (long).

    level_offset_ticks shifts the level away from the real PDH/PDL: that's the PLACEBO.
    If shifted levels work as well as the real one, the edge isn't about PDH.
    require_gap_fill: the sweep only counts after the overnight gap has been filled
    (your original setup).
    """
    f = _aligned(grid, feats)
    tk = grid.tick
    rows = []
    sides = {"both": ("high", "low"), "high": ("high",), "low": ("low",)}[side]
    roll = f["roll"].fillna(True).astype(bool).to_numpy() if "roll" in f else np.zeros(len(f), bool)
    for i in range(len(grid.dates)):
        if roll[i]:          # PDH from the old contract isn't a real level on roll day
            continue
        pdh, pdl, pdc = f["pdh"].iat[i], f["pdl"].iat[i], f["pdc"].iat[i]
        if np.isnan(pdh):
            continue
        H, L, C = grid.high[i], grid.low[i], grid.close[i]
        lo_m, hi_m = start_min, min(end_min, grid.n_min - 2)
        fill_m = 0
        if require_gap_fill:
            hit = np.where((L <= pdc) & (H >= pdc))[0]
            if not len(hit) or hit[0] >= hi_m:
                continue
            fill_m = hit[0]
        for s in sides:
            lvl = pdh + level_offset_ticks * tk if s == "high" else pdl - level_offset_ticks * tk
            sign = 1 if s == "high" else -1
            beyond = sign * ((H if s == "high" else L) - lvl) >= depth_ticks * tk
            cand = np.where(beyond[lo_m:hi_m])[0]
            cand = cand[cand + lo_m >= fill_m]
            if not len(cand):
                continue
            m0 = cand[0] + lo_m
            seg = slice(m0, min(m0 + window + 1, grid.n_min - 1))
            back = np.where(sign * (C[seg] - lvl) < 0)[0]
            if not len(back):
                continue
            m1 = m0 + back[0]
            ext = (H[m0:m1 + 1].max() - lvl) if s == "high" else (lvl - L[m0:m1 + 1].min())
            if max_depth_ticks is not None and ext / tk > max_depth_ticks:
                continue
            rows.append({"row": i, "minute": m1, "direction": -sign, "side": s,
                         "sweep_depth_ticks": ext / tk, "sweep_minutes": m1 - m0,
                         "sweep_volume": grid.volume[i, m0:m1 + 1].sum()})
    return pd.DataFrame(rows, columns=["row", "minute", "direction", "side",
                                       "sweep_depth_ticks", "sweep_minutes", "sweep_volume"])


@event("opening_range_break")
def opening_range_break(grid: Grid, feats: pd.DataFrame, *, or_minutes=30, follow=True,
                        end_min=180) -> pd.DataFrame:
    """Story: the first N minutes set the day's battle lines; a break of the opening range
    shows who won (follow=True) or traps breakout traders (follow=False)."""
    rows = []
    for i in range(len(grid.dates)):
        H, L, C = grid.high[i], grid.low[i], grid.close[i]
        if np.isnan(C[:or_minutes]).any():
            continue
        orh, orl = H[:or_minutes].max(), L[:or_minutes].min()
        seg = C[or_minutes:end_min]
        up, dn = np.where(seg > orh)[0], np.where(seg < orl)[0]
        firsts = [(up[0], 1) if len(up) else None, (dn[0], -1) if len(dn) else None]
        firsts = [x for x in firsts if x]
        if not firsts:
            continue
        m, d = min(firsts)
        rows.append({"row": i, "minute": m + or_minutes, "direction": d if follow else -d,
                     "or_width_ticks": (orh - orl) / grid.tick})
    return pd.DataFrame(rows)


# ================================================================ idea factory (roadmap step 6)
# Each event: docstring = the story, who is on the other side, and the source if published.
# PUB_DATES feeds the post-publication decay test (run_study(..., pub_date=PUB_DATES[name])).
PUB_DATES = {
    "opening_range_fade": "2023-02-01",   # Zarattini, Barbon & Aziz, "A Profitable Day Trading Strategy for the US Equity Market" (ORB, SSRN 2023); the fade is its mirror
    "opex_pin": "2005-01-01",             # Ni, Pearson & Poteshman, "Stock price clustering on option expiration dates", JFE 2005
    "month_end_flow": "2015-01-01",       # Etula, Rinne, Suominen & Vaittinen, "Dash for Cash" (SSRN ~2015; RFS 2020): approximate
}


def _calendar_days(kind: str) -> set:
    """Dates of a scheduled event type from the lake calendar (fomc, cpi, jobs...). Empty if absent."""
    if kind in _CAL:
        return _CAL[kind]
    days = set()
    try:
        from lab import lake
        con = lake.connect()
        if "calendar" in lake.available_views(con):
            days = {pd.Timestamp(d).normalize() for (d,) in
                    con.execute("select distinct cast(date as date) from calendar where type = ?", [kind]).fetchall()}
    except Exception:
        pass
    _CAL[kind] = days
    return days


_CAL: dict[str, set] = {}


def _level_sweep(grid: Grid, hi: np.ndarray, lo: np.ndarray, *, depth_ticks, window, start_min, end_min,
                 level_offset_ticks=0, skip: np.ndarray | None = None, start_from: np.ndarray | None = None,
                 tag="level") -> pd.DataFrame:
    """Shared 'sweep and fail' detector: price trades `depth_ticks` beyond a level, then a bar
    CLOSES back inside within `window` minutes. Short at the high level, long at the low.
    level_offset_ticks moves both levels outward (the placebo)."""
    tk = grid.tick
    rows = []
    for i in range(len(grid.dates)):
        if skip is not None and skip[i]:
            continue
        H, L, C = grid.high[i], grid.low[i], grid.close[i]
        lo_m, hi_m = start_min, min(end_min, grid.n_min - 2)
        if start_from is not None:
            lo_m = max(lo_m, int(start_from[i]))
        for side, lvl0, sign in (("high", hi[i], 1), ("low", lo[i], -1)):
            if np.isnan(lvl0):
                continue
            lvl = lvl0 + sign * level_offset_ticks * tk
            beyond = sign * ((H if sign > 0 else L) - lvl) >= depth_ticks * tk
            cand = np.where(beyond[lo_m:hi_m])[0]
            if not len(cand):
                continue
            m0 = cand[0] + lo_m
            seg = slice(m0, min(m0 + window + 1, grid.n_min - 1))
            back = np.where(sign * (C[seg] - lvl) < 0)[0]
            if not len(back):
                continue
            m1 = m0 + back[0]
            ext = (H[m0:m1 + 1].max() - lvl) if sign > 0 else (lvl - L[m0:m1 + 1].min())
            rows.append({"row": i, "minute": m1, "direction": -sign, "side": side,
                         f"{tag}_depth_ticks": ext / tk, "sweep_minutes": m1 - m0})
    return pd.DataFrame(rows, columns=["row", "minute", "direction", "side", f"{tag}_depth_ticks", "sweep_minutes"])


@event("gap_fill_then_pdh_sweep")
def gap_fill_then_pdh_sweep(grid: Grid, feats: pd.DataFrame, *, depth_ticks=4, window=15, end_min=120,
                            min_gap_atr=0.1, level_offset_ticks=0) -> pd.DataFrame:
    """Jay's original setup. Story: the overnight gap fills (yesterday's close is retaken),
    then price runs into yesterday's high/low, breakout buyers chase the sweep, it fails, and
    their stops fuel the reversal. Other side: late breakout traders and stop-loss liquidity
    resting just beyond the prior day's extremes. Only counts after a real gap (|gap| >=
    min_gap_atr) has filled; signal = the close back inside the level."""
    f = _aligned(grid, feats)
    roll = f["roll"].fillna(True).astype(bool).to_numpy() if "roll" in f else np.zeros(len(f), bool)
    gap = f["gap_atr"].abs().to_numpy() if "gap_atr" in f else np.full(len(f), np.nan)
    pdc = f["pdc"].to_numpy()
    fill = np.full(len(f), np.inf)
    for i in range(len(f)):
        if np.isnan(pdc[i]):
            continue
        hit = np.where((grid.low[i] <= pdc[i]) & (grid.high[i] >= pdc[i]))[0]
        if len(hit):
            fill[i] = hit[0]
    skip = roll | ~(gap >= min_gap_atr) | ~np.isfinite(fill)
    return _level_sweep(grid, f["pdh"].to_numpy(), f["pdl"].to_numpy(), depth_ticks=depth_ticks, window=window,
                        start_min=0, end_min=end_min, level_offset_ticks=level_offset_ticks, skip=skip,
                        start_from=np.where(np.isfinite(fill), fill, 0), tag="sweep")


@event("opening_range_fade")
def opening_range_fade(grid: Grid, feats: pd.DataFrame, *, or_minutes=30, depth_ticks=4, window=15,
                       end_min=180, level_offset_ticks=0) -> pd.DataFrame:
    """Story: the first N minutes set the battle lines; a poke beyond the opening range that
    closes back inside traps the breakout crowd (the mirror of opening-range breakout, which
    Zarattini et al. 2023 report works on QQQ/TQQQ). Other side: ORB traders and their stops.
    If ORB is a real edge, this fade should LOSE; test both sides honestly."""
    n = len(grid.dates)
    hi = np.array([np.nan if np.isnan(grid.high[i, :or_minutes]).any() else grid.high[i, :or_minutes].max() for i in range(n)])
    lo = np.array([np.nan if np.isnan(grid.low[i, :or_minutes]).any() else grid.low[i, :or_minutes].min() for i in range(n)])
    return _level_sweep(grid, hi, lo, depth_ticks=depth_ticks, window=window, start_min=or_minutes, end_min=end_min,
                        level_offset_ticks=level_offset_ticks, tag="or")


@event("prior_week_high_fail")
def prior_week_high_fail(grid: Grid, feats: pd.DataFrame, *, depth_ticks=6, window=20, end_min=240,
                         level_offset_ticks=0) -> pd.DataFrame:
    """Story: last week's high/low is the most-watched swing level on the weekly chart; a
    sweep that closes back inside traps weekly breakout traders and triggers the stops parked
    beyond it. Other side: swing breakout traders and systematic weekly-channel strategies."""
    d = pd.DatetimeIndex(grid.dates)
    hi_d = np.nanmax(grid.high, axis=1)
    lo_d = np.nanmin(grid.low, axis=1)
    wk = pd.Series(d.to_period("W-FRI"), index=range(len(d)))
    wh = pd.Series(hi_d).groupby(wk.values).max()
    wl = pd.Series(lo_d).groupby(wk.values).min()
    prev = {p: p - 1 for p in wh.index}
    hi = np.array([wh.get(prev[p], np.nan) for p in wk])
    lo = np.array([wl.get(prev[p], np.nan) for p in wk])
    f = _aligned(grid, feats)
    roll = f["roll"].fillna(True).astype(bool).to_numpy() if "roll" in f else np.zeros(len(f), bool)
    return _level_sweep(grid, hi, lo, depth_ticks=depth_ticks, window=window, start_min=0, end_min=end_min,
                        level_offset_ticks=level_offset_ticks, skip=roll, tag="pwh")


@event("opex_pin")
def opex_pin(grid: Grid, feats: pd.DataFrame, *, strike_step=25.0, signal_min=270, min_dist_frac=0.2,
             level_offset_ticks=0) -> pd.DataFrame:
    """Story: on monthly expiration Fridays, dealers long gamma hedge by selling rallies and
    buying dips near big open-interest strikes, pulling price toward the nearest round strike
    into the close (Ni, Pearson & Poteshman 2005, single stocks). Other side: option holders
    whose deltas dealers hedge; the pin is the hedging flow. At signal_min (14:00 by default),
    if price is at least min_dist_frac of a strike step away from the nearest strike, bet on a
    move toward it. Caveats: SPX monthlies settle at the Friday OPEN (AM); the PM-settled
    SPXW/SPY expiries carry the afternoon pin. ES trades at a basis to SPX, so ES round numbers
    are only approximate SPX strikes. level_offset_ticks shifts the strike grid (placebo)."""
    d = pd.DatetimeIndex(grid.dates)
    third_fri = (d.dayofweek == 4) & (d.day >= 15) & (d.day <= 21)
    rows = []
    off = level_offset_ticks * grid.tick
    m = min(signal_min, grid.n_min - 2)
    for i in np.where(third_fri)[0]:
        px = grid.close[i, m]
        if np.isnan(px):
            continue
        k = np.round((px - off) / strike_step) * strike_step + off
        dist = k - px
        if abs(dist) < min_dist_frac * strike_step:
            continue
        rows.append({"row": i, "minute": m, "direction": int(np.sign(dist)), "dist_ticks": abs(dist) / grid.tick})
    return pd.DataFrame(rows, columns=["row", "minute", "direction", "dist_ticks"])


@event("cpi_day_reversal")
def cpi_day_reversal(grid: Grid, feats: pd.DataFrame, *, min_gap_atr=0.4, signal_min=30) -> pd.DataFrame:
    """Story: the 08:30 CPI print triggers a reflex repricing (algos, stops, vol-targeting) that
    overshoots; once the cash session absorbs it, part of the move reverses. Other side: fast
    reaction traders and stops hit at the print. Event: on CPI days with a gap of at least
    min_gap_atr, if by signal_min the price is still on the gap's side of yesterday's close,
    fade the gap. No price level, so the placebo is random other days. Needs the lake calendar."""
    days = _calendar_days("cpi")
    f = _aligned(grid, feats)
    rows = []
    m = min(signal_min, grid.n_min - 2)
    for i, dt in enumerate(grid.dates):
        if pd.Timestamp(dt).normalize() not in days:
            continue
        g, pdc = f["gap_atr"].iat[i], f["pdc"].iat[i]
        if np.isnan(g) or abs(g) < min_gap_atr:
            continue
        if np.sign(grid.close[i, m] - pdc) != np.sign(g):
            continue
        rows.append({"row": i, "minute": m, "direction": -int(np.sign(g)), "gap_atr": g})
    return pd.DataFrame(rows, columns=["row", "minute", "direction", "gap_atr"])


@event("month_end_flow")
def month_end_flow(grid: Grid, feats: pd.DataFrame, *, signal_min=320, min_mtd_pct=1.0) -> pd.DataFrame:
    """Story: on the last trading day of the month, pensions and balanced funds rebalance back
    to target weights and institutions raise cash (Etula et al., 'Dash for Cash'), so equities
    that rallied month-to-date get sold into the close (and bought after a down month).
    Other side: the rebalancers, who trade on the calendar, not on price. Event: at signal_min
    (14:50 by default) on the month's last session, fade the month-to-date move if it exceeds
    min_mtd_pct. No price level: placebo = random other days."""
    d = pd.DatetimeIndex(grid.dates)
    last = np.r_[d.month[1:] != d.month[:-1], False]
    closes = np.array([grid.close[i, ~np.isnan(grid.close[i])][-1] if (~np.isnan(grid.close[i])).any() else np.nan
                       for i in range(len(d))])
    rows = []
    m = min(signal_min, grid.n_min - 2)
    for i in np.where(last)[0]:
        prev_me = np.where((d.month != d.month[i]) & (d < d[i]))[0]
        if not len(prev_me):
            continue
        ref = closes[prev_me[-1]]
        mtd = (grid.close[i, m] / ref - 1) * 100
        if np.isnan(mtd) or abs(mtd) < min_mtd_pct:
            continue
        rows.append({"row": i, "minute": m, "direction": -int(np.sign(mtd)), "mtd_pct": mtd})
    return pd.DataFrame(rows, columns=["row", "minute", "direction", "mtd_pct"])
