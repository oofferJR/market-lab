"""Regime atlas: how the market behaves in different conditions, BEFORE any strategy.

Answers questions like:
  * How often do gaps fill in calm vs crisis markets, by gap size?
  * When in the day does volatility happen, and how does that shift in a crash?
  * Are trend days more common when dealers are short gamma?
  * What did hedge funds / asset managers / dealers do with their positioning during
    COVID, the 2022 bear, the 2025 tariff selloff?
Output: output/atlas_<SYM>/atlas.html plus the CSV tables behind it.
"""
from __future__ import annotations

import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lab import config
from lab.data import store
from lab.regimes import REGIME_COLS

EPISODES = {
    "2010 Flash Crash":        ("2010-05-03", "2010-07-02"),
    "2011 US downgrade":       ("2011-07-25", "2011-10-04"),
    "2015 China deval":        ("2015-08-17", "2015-09-30"),
    "2018 Volmageddon":        ("2018-01-26", "2018-02-28"),
    "2018 Q4 selloff":         ("2018-10-01", "2018-12-24"),
    "2020 COVID crash":        ("2020-02-19", "2020-03-23"),
    "2020 COVID rebound":      ("2020-03-24", "2020-06-08"),
    "2021 GME / retail mania": ("2021-01-19", "2021-02-12"),
    "2022 bear market":        ("2022-01-03", "2022-10-12"),
    "2023 SVB":                ("2023-03-08", "2023-03-24"),
    "2024 yen carry unwind":   ("2024-07-16", "2024-08-09"),
    "2025 tariff selloff":     ("2025-04-02", "2025-04-21"),
}

DESC = ["x_ret_atr", "x_range_atr", "x_rv", "x_efficiency", "x_trend_day",
        "x_gap_filled", "x_pdh_taken", "x_pdl_taken", "x_close_loc"]


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'


def summarize(df: pd.DataFrame, by) -> pd.DataFrame:
    cols = [c for c in DESC + ["prev_vix", "prev_gex"] if c in df]
    t = df.groupby(by)[cols].mean()
    t.insert(0, "days", df.groupby(by).size())
    return t


def intraday_profile(bars: pd.DataFrame, feats: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Mean |1-min return| in bps by 15-min bucket, per volatility regime."""
    r = store.rth(bars, sym)
    r["absret_bps"] = np.log(r["close"]).groupby(r["date"]).diff().abs() * 1e4
    r["bucket"] = (r["minute"] // 15) * 15
    r = r.join(feats["vol_regime"], on="date")
    return r.pivot_table(index="bucket", columns="vol_regime", values="absret_bps", aggfunc="mean")


def episodes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (s, e) in EPISODES.items():
        w = df.loc[s:e]
        if len(w) < 3:
            continue
        row = {"episode": name, "days": len(w),
               "return_%": 100 * (w["close"].iloc[-1] / w["open"].iloc[0] - 1),
               "avg_daily_rv": w["x_rv"].mean(), "trend_day_%": 100 * w["x_trend_day"].mean(),
               "gap_fill_%": 100 * w["x_gap_filled"].mean()}
        if "prev_vix" in w:
            row["vix_peak"] = w["prev_vix"].max()
        if "prev_gex" in w:
            row["neg_gamma_days_%"] = 100 * (w["prev_gex"] < 0).mean()
        for who in ["levfund", "assetmgr", "dealer"]:
            c = f"cot_{who}_z"
            if c in w and w[c].notna().any():
                row[f"{who}_z_start"] = w[c].dropna().iloc[0]
                row[f"{who}_z_end"] = w[c].dropna().iloc[-1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("episode") if rows else pd.DataFrame()


def positioning_leadlag(df: pd.DataFrame) -> pd.DataFrame:
    """Weekly: does a change in each group's positioning line up with (same week) or
    lead (next week) the market's return? Same-week correlation explains, next-week
    correlation would be tradable."""
    cols = [c for c in ["cot_levfund_z", "cot_assetmgr_z", "cot_dealer_z"] if c in df]
    if not cols:
        return pd.DataFrame()
    w = df[["close", *cols]].resample("W-FRI").last()
    ret = w["close"].pct_change()
    out = {}
    for c in cols:
        chg = w[c].diff()
        out[c.replace("cot_", "").replace("_z", "")] = {
            "corr_same_week": chg.corr(ret), "corr_next_week": chg.corr(ret.shift(-1)),
            "weeks": int(chg.notna().sum())}
    return pd.DataFrame(out).T


def build(sym: str, feats: pd.DataFrame, bars: pd.DataFrame) -> str:
    out = config.OUT / f"atlas_{sym}"
    out.mkdir(parents=True, exist_ok=True)
    feats = feats.copy()
    feats.index = pd.to_datetime(feats.index)
    sections = []

    yearly = summarize(feats, feats.index.year)
    yearly.to_csv(out / "by_year.csv")
    sections.append(("By year", yearly.round(3).to_html()))

    for col in REGIME_COLS:
        if col in feats and feats[col].notna().any():
            t = summarize(feats.dropna(subset=[col]), col)
            t.to_csv(out / f"by_{col}.csv")
            sections.append((f"By {col}", t.round(3).to_html()))

    gf = feats.pivot_table(index="gap_bucket", columns="vol_regime", values="x_gap_filled", aggfunc="mean")
    gn = feats.pivot_table(index="gap_bucket", columns="vol_regime", values="x_gap_filled", aggfunc="count")
    gf.to_csv(out / "gap_fill_rate.csv")
    sections.append(("Gap fill rate (gap size x vol regime)", (gf * 100).round(1).to_html()
                     + "<p>sample sizes</p>" + gn.to_html()))

    prof = intraday_profile(bars, feats, sym)
    prof.to_csv(out / "intraday_profile.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in prof.columns:
        ax.plot(prof.index, prof[c], label=str(c))
    ax.set_xlabel("minutes after the open"); ax.set_ylabel("mean |1-min return|, bps"); ax.legend()
    ax.set_title(f"{sym}: when in the day volatility happens, by regime")
    sections.append(("Intraday volatility profile", _png(fig)))

    ep = episodes(feats)
    if not ep.empty:
        ep.to_csv(out / "episodes.csv")
        sections.append(("Episodes", ep.round(2).to_html()))

    ll = positioning_leadlag(feats)
    if not ll.empty:
        ll.to_csv(out / "positioning_leadlag.csv")
        sections.append(("Who moved: positioning change vs return (weekly)", ll.round(3).to_html()))

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(feats.index, feats["x_rv"].rolling(20).mean(), lw=0.8)
    ax.set_title("20-day avg realized vol (RTH)"); ax.set_ylabel("annualized")
    sections.append(("Realized vol over time", _png(fig)))

    html = (f"<html><head><meta charset='utf-8'><title>{sym} Regime Atlas</title>"
            "<style>body{font-family:system-ui;margin:16px;max-width:1100px}"
            "table{border-collapse:collapse;font-size:12px;margin-bottom:16px}"
            "td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}"
            "img{max-width:100%}</style></head><body>"
            f"<h1>{sym} Regime Atlas</h1><p>{len(feats):,} sessions, "
            f"{feats.index.min():%Y-%m-%d} to {feats.index.max():%Y-%m-%d}. "
            "Columns starting x_ describe what the day did (ex-post).</p>"
            + "".join(f"<h2>{h}</h2>{b}" for h, b in sections) + "</body></html>")
    (out / "atlas.html").write_text(html)
    return str(out / "atlas.html")
