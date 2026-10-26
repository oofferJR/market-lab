"""Path chunks: the SHAPE of each trading day, so an agent can ask
"today's first 90 minutes look like what other days, and how did those days finish?"

Each session becomes a 15-minute path of price relative to the open, in units of the
prior 20-day ATR (so a 2010 day and a 2026 day are comparable), plus a label:
trend_up, trend_down, v_reversal_up, v_reversal_down, range, mixed, and whether there was
an open drive. All computed from 1-min bars you already have.

    python -m lab.ai.paths --symbols ES NQ CL GC
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from lab import config
from lab.data import store
from lab.grid import Grid

STEP = 15


def signatures(sym: str) -> pd.DataFrame:
    bars = store.load(sym)
    g = Grid.from_bars(bars, sym)
    d = store.daily(store.rth(bars, sym))
    prev = d.shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - prev["close"]).abs(), (d["low"] - prev["close"]).abs()], axis=1).max(axis=1)
    atr = tr.rolling(20).mean().shift().reindex(g.dates).to_numpy()
    n = g.n_min
    marks = np.arange(STEP - 1, n, STEP)
    o = g.open[:, 0]
    path = (g.close[:, marks] - o[:, None]) / atr[:, None]
    hi, lo, cl = np.nanmax(g.high, axis=1), np.nanmin(g.low, axis=1), g.close[:, -1]
    rng = hi - lo
    hm, lm = np.nanargmax(g.high, axis=1), np.nanargmin(g.low, axis=1)
    loc = (cl - lo) / np.where(rng > 0, rng, np.nan)
    up = (cl - o) / np.where(rng > 0, rng, np.nan)
    drive = (g.close[:, 29] - o) / atr
    labels = []
    for i in range(len(g.dates)):
        if np.isnan(up[i]) or np.isnan(atr[i]):
            labels.append(None); continue
        if up[i] > 0.6 and loc[i] > 0.8:
            lab = "trend_up"
        elif up[i] < -0.6 and loc[i] < 0.2:
            lab = "trend_down"
        elif lm[i] < n * 0.6 and hm[i] > lm[i] and loc[i] > 0.7 and (o[i] - lo[i]) / rng[i] > 0.4:
            lab = "v_reversal_up"
        elif hm[i] < n * 0.6 and lm[i] > hm[i] and loc[i] < 0.3 and (hi[i] - o[i]) / rng[i] > 0.4:
            lab = "v_reversal_down"
        elif abs(up[i]) < 0.25 and rng[i] < 0.8 * atr[i]:
            lab = "range"
        else:
            lab = "mixed"
        labels.append(lab)
    df = pd.DataFrame({"date": g.dates, "symbol": sym, "label": labels, "high_minute": hm, "low_minute": lm,
                       "close_loc": loc, "net_atr": (cl - o) / atr, "range_atr": rng / atr,
                       "open_drive_30m_atr": drive,
                       "open_drive": np.where(np.abs(drive) > 0.3, np.where(np.sign(drive) == np.sign(cl - o), "held", "faded"), "none")})
    for j in range(path.shape[1]):
        df[f"p{(j + 1) * STEP:03d}"] = path[:, j]
    df.to_parquet(config.JOURNAL / f"paths_{sym}.parquet", index=False)
    return df


def load(sym: str) -> pd.DataFrame:
    df = pd.read_parquet(config.JOURNAL / f"paths_{sym}.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def similar_paths(date, sym="ES", upto_minute: int | None = None, k=10, only_past=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match the first `upto_minute` minutes of the day's path (all of it if None)."""
    P = load(sym)
    d = pd.Timestamp(date)
    if d not in P.index:
        raise ValueError(f"no {sym} path for {d:%Y-%m-%d}")
    cols = [c for c in P.columns if c.startswith("p") and c[1:].isdigit()]
    use = cols if upto_minute is None else [c for c in cols if int(c[1:]) <= upto_minute]
    if not use:
        raise ValueError("upto_minute too small (paths are in 15-minute steps)")
    X = P[use]
    dist = np.sqrt(((X - X.loc[d]) ** 2).mean(axis=1))
    cand = dist.drop(index=d).dropna()
    if only_past:
        cand = cand[cand.index < d]
    best = cand.nsmallest(k)
    last = use[-1]
    out = P.loc[best.index, ["label", "net_atr", "range_atr", "close_loc", "open_drive"]].copy()
    out.insert(0, "distance", best.round(3))
    out["rest_of_day_atr"] = (P.loc[best.index, "net_atr"] - P.loc[best.index, last]).round(2)
    allrest = P["net_atr"] - P[last]
    if only_past:                     # the "normal" comparison must also be as known on that day
        allrest = allrest[allrest.index < d]
    summ = pd.DataFrame({
        "group": ["matches", "all days"],
        "n": [len(out), allrest.notna().sum()],
        "rest_of_day_mean_atr": [out["rest_of_day_atr"].mean(), allrest.mean()],
        "rest_of_day_up_share": [(out["rest_of_day_atr"] > 0).mean(), (allrest > 0).mean()],
        "most_common_label": [out["label"].mode().iat[0] if out["label"].notna().any() else None,
                              P["label"].mode().iat[0] if P["label"].notna().any() else None]}).round(3)
    out.attrs.update(query=str(d.date()), so_far=P.loc[d, last], matched_through_minute=int(last[1:]))
    return out.round(3), summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=["ES", "NQ", "RTY", "CL", "GC", "ZN"])
    a = ap.parse_args()
    for s in a.symbols:
        try:
            df = signatures(s)
            print(f"{s}: {len(df):,} days; " + ", ".join(f"{k} {v:.0%}" for k, v in df["label"].value_counts(normalize=True).items()))
        except FileNotFoundError:
            print(f"{s}: no 1-min bars")


if __name__ == "__main__":
    main()
