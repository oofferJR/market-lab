"""The anti-self-deception layer.

  grid_search    every parameter combo; you want a smooth plateau, not one hot cell
  placebo        same event at fake levels; the real level must beat the fakes
  placebo_dates  same minute/direction on random other days (events with no price level)
  by_year        is it every year or three lucky ones?
  split_test     fit on the early years, check the late years ONCE
  by_regime      where does it work (crisis? low vol? negative gamma?)
  cross_market   same params on other futures; real mechanisms travel
  required_t     the t-stat you need after trying N variations

`period=(start, end)` limits any check to events dated start <= date < end. The study
uses it to keep the holdout years out of everything that informs tuning.

Speed: grid cells and placebo variants are independent, so they run in parallel worker
processes (lab.alpha.cache.pmap, MARKET_LAB_WORKERS); inside `session(...)` (used by
report.run_study) all of them are computed in ONE batch and each event definition runs once
per parameter set. Same code per cell, same order: identical numbers.
"""
from __future__ import annotations

import itertools
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy import stats as st

from lab import study
from lab.events import REGISTRY
from lab.regimes import REGIME_COLS


def required_t(n_tests: int, alpha=0.05) -> float:
    """Bonferroni-style hurdle: with N tries, a t of 2 is luck. Conservative but honest."""
    return float(st.norm.ppf(1 - alpha / (2 * max(n_tests, 1))))


def in_period(lab: pd.DataFrame, period) -> pd.DataFrame:
    if period is None or not len(lab):
        return lab
    lo, hi = period
    m = pd.Series(True, index=lab.index)
    if lo is not None:
        m &= lab["date"] >= pd.Timestamp(lo)
    if hi is not None:
        m &= lab["date"] < pd.Timestamp(hi)
    return lab[m]


_SESSION: dict | None = None        # memo active inside session(): events and cell stats


def _pkey(params: dict) -> str:
    return repr(sorted(params.items(), key=lambda kv: kv[0]))


def events(name, grid, feats, params: dict) -> pd.DataFrame:
    """REGISTRY[name](grid, feats, **params), computed once per session (callers never mutate it)."""
    if _SESSION is None or _SESSION["grid"] is not grid or _SESSION["feats"] is not feats:
        return REGISTRY[name](grid, feats, **params)
    k = (name, _pkey(params))
    if k not in _SESSION["events"]:
        _SESSION["events"][k] = REGISTRY[name](grid, feats, **params)
    return _SESSION["events"][k]


def run(name, grid, feats, h=30, period=None, **params):
    ev = events(name, grid, feats, params)
    return in_period(study.label(grid, ev, horizons=(h,)), period)


def _cells(name, grid, feats, h, period, plist: list[dict]) -> list[dict]:
    """_stat(run(...)) for every parameter set, in parallel worker processes."""
    from lab.alpha import cache
    memo = _SESSION["cells"] if (_SESSION is not None and _SESSION["grid"] is grid
                                 and _SESSION["feats"] is feats) else {}
    keys = [(name, h, repr(period), _pkey(p)) for p in plist]
    todo = list(dict.fromkeys(k for k in keys if k not in memo))
    if todo:
        byk = dict(zip(keys, plist))
        res = cache.pmap(lambda k: _stat(run(name, grid, feats, h, period, **byk[k]), h), todo)
        memo.update(zip(todo, res))
    return [memo[k] for k in keys]


@contextmanager
def session(name, grid, feats, h=30, period=None, plist: list[dict] | None = None, params: dict | None = None):
    """Within the block, event definitions run once per parameter set and the cell stats in
    `plist` (grid cells + placebo variants) are computed up front in one parallel batch.
    `params` (the real definition) is computed first, in this process, so any lazily loaded
    inputs (e.g. the lake calendar) are cached before workers fork."""
    global _SESSION
    prev = _SESSION
    _SESSION = {"grid": grid, "feats": feats, "events": {}, "cells": {}}
    try:
        if params is not None:
            events(name, grid, feats, params)
        if plist:
            _cells(name, grid, feats, h, period, plist)
        yield
    finally:
        _SESSION = prev


def _stat(lab, h):
    x = lab[f"excess_{h}"].dropna() if len(lab) else pd.Series(dtype=float)
    if len(x) < 10:
        return {"n": len(x), "excess_ticks": np.nan, "t_stat": np.nan}
    return {"n": len(x), "excess_ticks": x.mean(), "t_stat": st.ttest_1samp(x, 0).statistic}


def grid_search(name, grid, feats, space: dict, h=30, fixed: dict | None = None,
                period=None, n_prior_tests: int = 0) -> pd.DataFrame:
    """`n_prior_tests`: every grid cell tried before this study (experiments.total_tests()).
    The hurdle is set by ALL tests ever run, not just this grid."""
    keys = list(space)
    combos = list(itertools.product(*space.values()))
    stats = _cells(name, grid, feats, h, period, grid_params(space, fixed))
    rows = [{**dict(zip(keys, combo)), **st_} for combo, st_ in zip(combos, stats)]
    df = pd.DataFrame(rows)
    df.attrs["n_tests"] = n_prior_tests + len(df)
    df.attrs["required_t"] = required_t(df.attrs["n_tests"])
    return df


def grid_params(space: dict, fixed: dict | None = None) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, combo), **(fixed or {})) for combo in itertools.product(*space.values())]


def placebo_params(params: dict, offsets=(-40, -30, -20, -12, 12, 20, 30, 40)) -> list[dict]:
    return [params] + [{**params, "level_offset_ticks": o} for o in offsets]


def plateau_score(gs: pd.DataFrame) -> float:
    """Share of combos with the same sign as the best combo. Near 1 = robust plateau,
    near 0.5 = the best cell is an island of noise."""
    g = gs.dropna(subset=["t_stat"])
    if g.empty:
        return np.nan
    best = g.loc[g["t_stat"].abs().idxmax()]
    return float((np.sign(g["excess_ticks"]) == np.sign(best["excess_ticks"])).mean())


def placebo(name, grid, feats, params: dict, offsets=(-40, -30, -20, -12, 12, 20, 30, 40), h=30, period=None):
    stats = _cells(name, grid, feats, h, period, placebo_params(params, offsets))
    rows = [{"offset_ticks": 0, "real": True, **stats[0]}]
    for o, st_ in zip(offsets, stats[1:]):
        rows.append({"offset_ticks": o, "real": False, **st_})
    df = pd.DataFrame(rows)
    fake = df.loc[~df["real"], "excess_ticks"].dropna()
    real = df.loc[df["real"], "excess_ticks"].iat[0]
    df.attrs["real_beats_share"] = float((real > fake).mean()) if len(fake) else np.nan
    return df


def placebo_dates(name, grid, feats, params: dict, h=30, n=8, period=None, seed=0):
    """Placebo for events with no price level to shift (overnight drift, FOMC, opex...):
    keep each event's minute and direction but move it to a random OTHER session in the
    same period. If random days do as well, the day selection (the story) adds nothing."""
    ev = events(name, grid, feats, params)
    real = in_period(study.label(grid, ev, horizons=(h,)), period)
    rows = [{"draw": 0, "real": True, **_stat(real, h)}]
    if len(real):
        dates = pd.Series(grid.dates)
        pool = np.arange(len(grid.dates))
        if period is not None:
            lo, hi = period
            m = np.ones(len(pool), bool)
            if lo is not None:
                m &= (dates >= pd.Timestamp(lo)).to_numpy()
            if hi is not None:
                m &= (dates < pd.Timestamp(hi)).to_numpy()
            pool = pool[m]
        other = np.setdiff1d(pool, real["row"].unique())
        if len(other) < 30:            # event fires almost every day: draw from all days
            other = pool
        rng = np.random.default_rng(seed)
        base = real[["row", "minute", "direction"]].reset_index(drop=True)
        # the same draws in the same order, labelled in one call (labels are per row)
        fakes = [base.assign(row=rng.choice(other, len(base)), _draw=k) for k in range(1, n + 1)]
        lab = study.label(grid, pd.concat(fakes, ignore_index=True), horizons=(h,))
        draw = lab["_draw"].to_numpy()
        for k in range(1, n + 1):
            rows.append({"draw": k, "real": False, **_stat(lab[draw == k], h)})
    df = pd.DataFrame(rows)
    fake = df.loc[~df["real"], "excess_ticks"].dropna()
    r = df.loc[df["real"], "excess_ticks"].iat[0]
    df.attrs["real_beats_share"] = float((r > fake).mean()) if len(fake) and pd.notna(r) else np.nan
    return df


def by_year(lab: pd.DataFrame, h=30) -> pd.DataFrame:
    g = lab.groupby("year")[f"excess_{h}"]
    out = pd.DataFrame({"n": g.count(), "excess_ticks": g.mean(),
                        "t_stat": g.apply(lambda x: st.ttest_1samp(x.dropna(), 0).statistic
                                          if x.count() > 2 else np.nan)})
    out.attrs["share_years_positive"] = float((out["excess_ticks"] > 0).mean())
    return out


def split_test(lab: pd.DataFrame, h=30, split_year: int | None = None) -> pd.DataFrame:
    years = sorted(lab["year"].unique())
    if split_year is None:
        split_year = years[int(len(years) * 0.65)] if len(years) > 2 else years[-1]
    rows = []
    for nm, part in [("in_sample", lab[lab["year"] < split_year]),
                     ("out_of_sample", lab[lab["year"] >= split_year])]:
        rows.append({"part": nm, "years": f"{part['year'].min()}-{part['year'].max()}" if len(part) else "",
                     **_stat(part, h)})
    return pd.DataFrame(rows).set_index("part")


def by_regime(lab: pd.DataFrame, feats: pd.DataFrame, h=30) -> dict[str, pd.DataFrame]:
    f = feats.copy()
    f.index = pd.to_datetime(f.index)
    j = lab.join(f[[c for c in REGIME_COLS if c in f]], on="date")
    out = {}
    for c in REGIME_COLS:
        if c in j and j[c].notna().any():
            g = j.groupby(c)[f"excess_{h}"]
            out[c] = pd.DataFrame({"n": g.count(), "excess_ticks": g.mean(),
                                   "t_stat": g.apply(lambda x: st.ttest_1samp(x.dropna(), 0).statistic
                                                     if x.count() > 2 else np.nan)})
    return out


def cross_market(name, grids: dict, feats_by: dict, params: dict, h=30, period=None) -> pd.DataFrame:
    from lab.alpha import cache
    syms = list(grids)
    stats = cache.pmap(lambda s: _stat(run(name, grids[s], feats_by[s], h, period, **params), h), syms)
    return pd.DataFrame([{"symbol": s, **st_} for s, st_ in zip(syms, stats)]).set_index("symbol")


def pre_post(lab: pd.DataFrame, pub_date: str, h=30) -> pd.DataFrame:
    """Post-publication decay test: same event, before vs after the paper describing it
    came out. Published anomalies tend to shrink once the crowd trades them; if yours
    only worked before publication, it's probably arbitraged away."""
    d = pd.Timestamp(pub_date)
    rows = []
    for nm, part in [("before_publication", lab[lab["date"] < d]), ("after_publication", lab[lab["date"] >= d])]:
        rows.append({"part": nm, "from": str(part["date"].min())[:10] if len(part) else "",
                     "to": str(part["date"].max())[:10] if len(part) else "", **_stat(part, h)})
    out = pd.DataFrame(rows).set_index("part")
    b, a = out["excess_ticks"]
    # decay only means something if the edge existed before publication
    out.attrs["decay_pct"] = float((1 - a / b) * 100) if pd.notna(b) and pd.notna(a) and b > 0 else np.nan
    return out
