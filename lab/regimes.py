"""Daily feature table + regime labels.

Two kinds of columns, and the distinction is the whole point:
  * ex-ante  (no prefix): known at the session OPEN. Safe to condition a strategy on.
  * ex-post  (prefix x_): describe what the day DID. Only for understanding the market
    (the atlas). Never condition a trade on an x_ column, that's lookahead.

Regime thresholds use EXPANDING quantiles (only past data), so a "high vol" label in
2012 is high relative to what was known in 2012, not relative to 2020.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config
from lab.data import store

ANN = np.sqrt(252)


def _expanding_rank(s: pd.Series, min_periods=250) -> pd.Series:
    """Percentile of today's value vs everything before it (no lookahead): the share of
    earlier non-NaN values strictly below today's. O(n log^2 n) and vectorised (merge-sort
    counting on integer ranks), identical to the bisect/insort definition."""
    vals = s.astype(float).to_numpy()
    out = np.full(len(vals), np.nan)
    pos = np.flatnonzero(~np.isnan(vals))
    m = len(pos)
    if m > min_periods:
        _, rank = np.unique(vals[pos], return_inverse=True)
        below = _count_smaller_before(rank.astype(np.int64))
        prior = np.arange(m)
        ok = prior >= min_periods
        out[pos[ok]] = below[ok] / prior[ok]
    return pd.Series(out, index=s.index)


def _count_smaller_before(r: np.ndarray) -> np.ndarray:
    """For each i: #{j < i : r[j] < r[i]} for non-negative integer ranks r."""
    n = len(r)
    u = int(r.max()) + 1 if n else 1
    cnt = np.zeros(n, np.int64)
    idx = np.arange(n)
    w = 1
    while w < n:
        blk = idx // (2 * w)
        right = (idx % (2 * w)) >= w             # second half of each 2w block
        lkeys = np.sort(blk[~right] * u + r[~right])
        q = blk[right] * u
        cnt[right] += np.searchsorted(lkeys, q + r[right], "left") - np.searchsorted(lkeys, q, "left")
        w *= 2
    return cnt


def _group_sums(values: np.ndarray, groups: dict) -> np.ndarray:
    """Series.sum() of each group's slice (NaN -> 0, numpy pairwise sum over the group's own
    length), exactly what `groupby(...).apply(lambda x: x.sum())` computes, minus pandas overhead."""
    out = np.empty(len(groups))
    for k, ix in enumerate(groups.values()):
        x = values[ix]
        out[k] = np.where(np.isnan(x), 0.0, x).sum()
    return out


def _third_friday(d: pd.Timestamp) -> pd.Timestamp:
    first = d.replace(day=1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)


def build(sym: str, bars: pd.DataFrame | None = None) -> pd.DataFrame:
    bars = store.load(sym) if bars is None else bars
    r = store.rth(bars, sym)
    d = store.daily(r)
    tk = config.tick(sym)

    # ---- intraday ex-post stats per day
    r = r.assign(lr=np.log(r["close"]).groupby(r["date"]).diff())
    g = r.groupby("date")
    gix = g.indices                                          # date -> row positions (sorted dates)
    keys = pd.DatetimeIndex(list(gix), name="date")
    lr = r["lr"].to_numpy(float)
    d["x_rv"] = pd.Series(np.sqrt(_group_sums(lr ** 2, gix)), index=keys) * ANN
    cl = r["close"].to_numpy(float)
    absdiff = np.abs(np.r_[np.nan, np.diff(cl)])
    starts = np.array([ix[0] for ix in gix.values()], dtype=np.int64) if gix else np.array([], np.int64)
    contiguous = all(len(ix) == ix[-1] - ix[0] + 1 for ix in gix.values())
    if contiguous:
        absdiff[starts] = np.nan                             # diff restarts in every group
        path_len = pd.Series(_group_sums(absdiff, gix), index=keys)
    else:
        path_len = g["close"].apply(lambda x: x.diff().abs().sum())
    d["x_efficiency"] = (d["close"] - d["open"]).abs() / path_len.replace(0, np.nan)
    first30 = r[r["minute"] < 30].groupby("date")
    d["or_high"], d["or_low"] = first30["high"].max(), first30["low"].min()

    prev = d.shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - prev["close"]).abs(),
                    (d["low"] - prev["close"]).abs()], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean().shift()          # known at open

    # ---- ex-ante features
    f = pd.DataFrame(index=d.index)
    f["gap_pts"] = (d["open"] - prev["close"]).where(~d["roll"])
    f["gap_ticks"] = f["gap_pts"] / tk
    f["gap_atr"] = f["gap_pts"] / atr20
    f["atr20"] = atr20
    f["prev_rv"] = d["x_rv"].shift()
    f["rv20"] = d["x_rv"].rolling(20).mean().shift()
    f["prev_efficiency"] = d["x_efficiency"].shift()
    f["prev_range_atr"] = (prev["high"] - prev["low"]) / atr20
    # roll-adjusted index: on roll days drop the overnight move (it's the contract spread)
    daily_ret = np.where(d["roll"], d["close"] / d["open"], d["close"] / prev["close"])
    close_adj = pd.Series(np.nancumprod(np.nan_to_num(daily_ret, nan=1.0)), index=d.index)
    f["ret_5d"] = close_adj.pct_change(5).shift()
    f["dd_252"] = (close_adj / close_adj.rolling(252, min_periods=20).max() - 1).shift()
    f["above_ma50"] = (close_adj > close_adj.rolling(50).mean()).shift().astype(float)
    f["vol_z"] = ((d["volume"] - d["volume"].rolling(60).mean()) / d["volume"].rolling(60).std()).shift()
    f["dow"] = d.index.dayofweek
    tf = pd.Series([_third_friday(x) for x in d.index], index=d.index)
    f["opex_week"] = (tf - d.index.to_series()).dt.days.between(0, 4).astype(int)
    f["pdh"], f["pdl"], f["pdc"] = prev["high"], prev["low"], prev["close"]

    # ---- ex-post (descriptive)
    x = pd.DataFrame(index=d.index)
    x["x_ret_atr"] = (d["close"] - d["open"]) / atr20
    x["x_range_atr"] = (d["high"] - d["low"]) / atr20
    x["x_rv"] = d["x_rv"]
    x["x_efficiency"] = d["x_efficiency"]
    x["x_trend_day"] = (d["x_efficiency"] > 0.35).astype(int)
    x["x_close_loc"] = (d["close"] - d["low"]) / (d["high"] - d["low"]).replace(0, np.nan)
    x["x_vol_z"] = (d["volume"] - d["volume"].rolling(60).mean()) / d["volume"].rolling(60).std()
    up = f["gap_pts"] > 0
    x["x_gap_filled"] = np.where(f["gap_pts"].isna(), np.nan,
                                 np.where(up, d["low"] <= prev["close"], d["high"] >= prev["close"]))
    x["x_pdh_taken"] = (d["high"] > prev["high"]).astype(int)
    x["x_pdl_taken"] = (d["low"] < prev["low"]).astype(int)
    x["x_or_break_up"] = (d["high"] > d["or_high"]).astype(int)
    x["x_or_break_dn"] = (d["low"] < d["or_low"]).astype(int)

    out = pd.concat([d[["open", "high", "low", "close", "volume", "roll"]], f, x], axis=1)
    out = _join_macro(out, sym)
    return _label(out)


def _asof(left: pd.DataFrame, right: pd.DataFrame, cols, prefix=""):
    """Attach the latest `right` row whose `available` date <= each session date."""
    if right is None or right.empty:
        return left
    rr = right.reset_index(drop=True)[["available", *cols]].sort_values("available")
    rr["available"] = pd.to_datetime(rr["available"])
    l = left.reset_index().rename(columns={"index": "date"}).sort_values("date")
    m = pd.merge_asof(l, rr, left_on="date", right_on="available", direction="backward")
    m = m.drop(columns="available").set_index("date")
    return m.rename(columns={c: prefix + c for c in cols})


def _join_macro(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    df.index.name = "date"
    p = config.MACRO
    if (p / "fred.parquet").exists():
        fr = pd.read_parquet(p / "fred.parquet")
        df = _asof(df, fr, ["vix", "vix3m"], prefix="prev_")
        df["vix_term"] = df["prev_vix"] / df["prev_vix3m"]      # >1 = backwardation = stress
    if (p / "dix_gex.parquet").exists():
        dg = pd.read_parquet(p / "dix_gex.parquet")
        df = _asof(df, dg, ["dix", "gex"], prefix="prev_")
    if (p / "cot_tff.parquet").exists():
        cot = pd.read_parquet(p / "cot_tff.parquet")
        cot = cot[cot["symbol"] == (sym if sym in config.EQUITY_INDEX else "ES")].copy()
        for c in ["levfund_net_pct_oi", "assetmgr_net_pct_oi", "dealer_net_pct_oi"]:
            roll = cot[c].rolling(156, min_periods=52)               # ~3y of weekly reports
            cot[c.replace("_net_pct_oi", "_z")] = (cot[c] - roll.mean()) / roll.std()
        df = _asof(df, cot, ["levfund_z", "assetmgr_z", "dealer_z"], prefix="cot_")
    return df


def _label(df: pd.DataFrame) -> pd.DataFrame:
    """Ex-ante regime labels from expanding percentiles."""
    vol_src = df["prev_vix"] if "prev_vix" in df and df["prev_vix"].notna().mean() > 0.5 else df["rv20"]
    vr = _expanding_rank(vol_src)
    df["vol_regime"] = pd.cut(vr, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["low", "mid", "high"]).astype(object)
    crisis = (df["dd_252"] < -0.15) | (df.get("prev_vix", pd.Series(0, index=df.index)) > 30) | (vr > 0.97)
    df.loc[crisis.fillna(False), "vol_regime"] = "crisis"
    df["trend_regime"] = np.where(df["above_ma50"] == 1, "uptrend",
                                  np.where(df["above_ma50"] == 0, "downtrend", None))
    if "prev_gex" in df:
        gr = _expanding_rank(df["prev_gex"])
        df["gamma_regime"] = np.where(df["prev_gex"] < 0, "neg_gamma",
                                      np.where(gr < 0.2, "low_gamma",
                                               np.where(gr.notna(), "pos_gamma", None)))
    if "vix_term" in df:
        df["term_regime"] = np.where(df["vix_term"] > 1, "backwardation",
                                     np.where(df["vix_term"].notna(), "contango", None))
    if "cot_levfund_z" in df:
        z = df["cot_levfund_z"]
        df["hedgefund_regime"] = np.where(z > 1, "funds_crowded_long",
                                          np.where(z < -1, "funds_crowded_short",
                                                   np.where(z.notna(), "funds_neutral", None)))
    gap = df["gap_atr"].abs()
    df["gap_bucket"] = pd.cut(gap, [-0.01, 0.1, 0.25, 0.5, 1.0, 99],
                              labels=["<0.1atr", "0.1-0.25", "0.25-0.5", "0.5-1", ">1atr"]).astype(object)
    return df


REGIME_COLS = ["vol_regime", "trend_regime", "gamma_regime", "term_regime", "hedgefund_regime", "gap_bucket"]
