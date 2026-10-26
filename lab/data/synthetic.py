"""Fake 1-min RTH bars for testing the harness end-to-end without real data.

Features that matter for testing: regime-switching volatility (calm / normal / crisis),
U-shaped intraday volatility and volume, overnight gaps, quarterly contract rolls with a
price offset, and an optional PLANTED effect (a reversal after failed PDH breakouts).
A harness that can't find the planted effect, or that "finds" it when it isn't planted,
is broken.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config


def make(sym="ES", start="2015-01-01", end="2025-12-31", seed=0,
         plant_ticks: float = 0.0, plant_horizon: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tk = config.tick(sym)
    days = pd.bdate_range(start, end)
    n_min = 390
    m = np.arange(n_min)
    ushape = 1.0 + 1.6 * np.exp(-m / 25) + 0.7 * np.exp(-(n_min - m) / 30)
    ushape /= np.sqrt((ushape ** 2).mean())

    # Markov regime per day: 0 calm, 1 normal, 2 crisis; annualized vol per regime
    vol_by = np.array([0.10, 0.17, 0.45])
    P = np.array([[0.985, 0.015, 0.0], [0.01, 0.985, 0.005], [0.0, 0.04, 0.96]])
    reg = np.empty(len(days), int); reg[0] = 1
    for i in range(1, len(days)):
        reg[i] = rng.choice(3, p=P[reg[i - 1]])

    price, inst = 2000.0, 1
    frames = []
    for i, d in enumerate(days):
        if i and d.quarter != days[i - 1].quarter:   # roll: new contract trades ~ +5 pts
            inst += 1
            price += 5.0
        sig_min = vol_by[reg[i]] / np.sqrt(252 * n_min)
        price *= np.exp(rng.normal(0, vol_by[reg[i]] / np.sqrt(252) * 0.5))  # overnight gap
        r = rng.standard_t(5, n_min) / np.sqrt(5 / 3) * sig_min * ushape
        frames.append((d, price * np.exp(np.cumsum(r)), reg[i], inst))
        price = frames[-1][1][-1]

    rows = []
    prev_high = prev_low = None
    prev_inst = None
    for d, path, rg, iid in frames:
        close = np.round(path / tk) * tk
        open_ = np.r_[close[0], close[:-1]]
        if plant_ticks and prev_high is not None and iid == prev_inst:
            close, open_ = _plant(close, open_, prev_high, prev_low, tk, plant_ticks, plant_horizon)
        # wicks: 0-2 ticks beyond the body (keeps sweeps body-driven, like real ES bars)
        high = np.maximum(open_, close) + rng.integers(0, 3, n_min) * tk
        low = np.minimum(open_, close) - rng.integers(0, 3, n_min) * tk
        vol = (rng.gamma(2.0, 400, n_min) * ushape ** 2 * (1 + rg)).astype("int64")
        ts = pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=n_min, freq="min", tz=config.TZ)
        rows.append(pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                                  "volume": vol, "instrument_id": iid, "regime_true": rg}, index=ts))
        prev_high, prev_low, prev_inst = high.max(), low.min(), iid
    df = pd.concat(rows)
    df.index.name = "ts"
    return df


def _plant(close, open_, pdh, pdl, tk, ticks, horizon, depth=4, window=15, end_min=90):
    """After the first failed break of yesterday's high (low) in the first 90 minutes,
    drift `ticks` back the other way over `horizon` minutes. Same definition as the
    prev_day_sweep_fail event defaults; this is the fake edge the harness must find."""
    hi_proxy = np.maximum(open_, close) + tk      # rough bar high/low before noise
    lo_proxy = np.minimum(open_, close) - tk
    drift = np.zeros(len(close))
    for lvl, sign, ext in [(pdh, 1, hi_proxy), (pdl, -1, lo_proxy)]:
        cand = np.where(sign * (ext[:end_min] - lvl) >= depth * tk)[0]
        if not len(cand):
            continue
        m0 = cand[0]
        back = np.where(sign * (close[m0:m0 + window + 1] - lvl) < 0)[0]
        if not len(back) or m0 + back[0] + horizon >= len(close):
            continue
        j = m0 + back[0]
        step = np.zeros(len(close))
        step[j + 1:j + 1 + horizon] = -sign * ticks * tk / horizon
        drift += np.cumsum(step)
    close = close + drift
    return close, np.r_[close[0], close[:-1]]


def write(sym="ES", **kw):
    df = make(sym, **kw)
    for y, chunk in df.groupby(df.index.year):
        chunk.drop(columns="regime_true").to_parquet(config.bars_dir("futures", sym) / f"{y}.parquet")
    return df
