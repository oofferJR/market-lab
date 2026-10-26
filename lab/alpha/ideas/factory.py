"""Idea-factory signals that don't fit the intraday RTH grid (overnight, multi-day, cross-asset).
Run with lab.alpha.engine.evaluate(name, horizon=..., baseline=..., placebo=...) — each
docstring says which settings make the comparison fair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config
from lab.alpha.engine import bars, signal
from lab.alpha.venues import _lake as L

ASSETS = ("fut:ES", "fut:NQ", "fut:RTY")


def _sessions(asset: str) -> pd.DatetimeIndex:
    return bars(asset, "1d").index


def _cal(kind: str) -> pd.DataFrame:
    if not L.has("calendar"):
        return pd.DataFrame(columns=["date", "time"])
    return L.con().execute("select distinct cast(date as date) as date, any_value(time) as time from calendar "
                           "where type = ? group by 1 order by 1", [kind]).df()


@signal("overnight_drift", pub_date="2020-03-01",
        counterparty="liquidity providers and hedgers who demand immediacy during the US day and are paid back overnight",
        assets=list(ASSETS), weekday_only=True)
def overnight_drift(assets=ASSETS, weekday_only=True):
    """Story: US equity index futures earn most of their return outside the cash session
    (Boyarchenko, Larsen & Whelan, 'The Overnight Drift', NY Fed Staff Report 917, 2020; also
    Lou, Polk & Skouras 2019). Long at 16:00 ET, out at the 09:30 open. Evaluate with
    horizon="1050min", baseline="any_time", placebo="times": the question is whether THIS
    window beats a random 17.5-hour window, not whether it beats itself."""
    rows = []
    for a in assets:
        d = _sessions(a)
        d = d[d.dayofweek < 4] if weekday_only else d         # Friday close -> Monday open is a weekend
        rows.append(pd.DataFrame({"asset": a, "ts": d + pd.Timedelta(hours=16), "direction": 1}))
    return pd.concat(rows, ignore_index=True)


@signal("pre_fomc_drift", pub_date="2011-09-01",
        counterparty="investors who de-risk ahead of policy uncertainty and pay a premium that resolves into the announcement",
        assets=list(ASSETS), hours_before=24)
def pre_fomc_drift(assets=ASSETS, hours_before=24):
    """Story: equities rise in the 24 hours before scheduled FOMC announcements (Lucca &
    Moench, 'The Pre-FOMC Announcement Drift', JF 2015; NY Fed staff report Sept 2011), and
    the effect reportedly weakened after publication. Long from 14:00 ET the day before to the
    14:00 announcement. Evaluate with horizon matching hours_before (e.g. "1440min"), baseline
    "time_of_day" (same clock window on ordinary days) and placebo "dates". Needs FOMC dates
    in the lake calendar (fred_dl calendar with FRED_API_KEY, or computed)."""
    cal = _cal("fomc")
    rows = []
    for a in assets:
        for d in pd.to_datetime(cal["date"]):
            ann = pd.Timestamp(d).tz_localize(config.TZ) + pd.Timedelta(hours=14)
            rows.append({"asset": a, "ts": ann - pd.Timedelta(hours=hours_before), "direction": 1})
    return pd.DataFrame(rows, columns=["asset", "ts", "direction"])


@signal("vix_inversion_reversal", pub_date="2017-01-01",
        counterparty="forced de-risking (vol targeting, margin calls, hedgers paying up for front-month protection)",
        assets=list(ASSETS), threshold=1.0, source="fred")
def vix_inversion_reversal(assets=ASSETS, threshold=1.0, source="fred"):
    """Story: when the VIX curve inverts (spot or front-month above 3-month), hedging demand is
    at an extreme; forced sellers are done and the variance risk premium is richest, so equity
    index futures tend to rebound over the following days (Johnson, 'Risk Premia and the VIX
    Term Structure', JFQA 2017). Event on each inverted day, known when VIX/VIX3M are AVAILABLE
    (FRED, next business day) or from Cboe VX futures settlements (source="vx": F1 > F2).
    Evaluate with horizon "5d" (daily bars)."""
    if source == "vx" and L.has("vx_curve"):
        df = L.con().execute("select available as ts, f1 / f2 as ratio from vx_curve where f2 > 0").df()
    else:
        if not L.has("fred"):
            return pd.DataFrame(columns=["asset", "ts", "direction"])
        f = L.con().execute("select series, available, value from fred where series in ('VIXCLS', 'VXVCLS') "
                            "and available is not null").df()
        w = f.pivot_table(index="available", columns="series", values="value", aggfunc="last").dropna()
        df = pd.DataFrame({"ts": w.index, "ratio": (w["VIXCLS"] / w["VXVCLS"]).to_numpy()})
    df = df[df["ratio"] > threshold]
    ts = pd.to_datetime(df["ts"]) + pd.Timedelta(hours=9)    # available before that morning's open
    return pd.concat([pd.DataFrame({"asset": a, "ts": ts.to_numpy(), "direction": 1, "ratio": df["ratio"].to_numpy()})
                      for a in assets], ignore_index=True)


@signal("miners_lead_gold",
        counterparty="slower gold traders; equity investors in miners price news about gold first (hypothesis, no paper)",
        miners="GDX", gold="GLD", trade="stk:GLD", min_spread_pct=2.0)
def miners_lead_gold(miners="GDX", gold="GLD", trade="stk:GLD", min_spread_pct=2.0):
    """Story: gold miners are levered on gold and trade in the deeper equity market, so a big
    miners-vs-gold divergence today predicts gold catching up tomorrow. Event at today's close
    when GDX's daily return minus GLD's exceeds min_spread_pct (long gold) or is below
    -min_spread_pct (short). Evaluate with horizon "1d" or "3d"; also try trade="fut:GC"."""
    m = bars(f"stk:{miners}", "1d")["close"]
    g = bars(f"stk:{gold}", "1d")["close"]
    j = pd.concat([m.pct_change(), g.pct_change()], axis=1, keys=["m", "g"]).dropna()
    spread = (j["m"] - j["g"]) * 100
    ev = spread[spread.abs() >= min_spread_pct]
    return pd.DataFrame({"asset": trade, "ts": ev.index + pd.Timedelta(hours=16),
                         "direction": np.sign(ev.to_numpy()).astype(int), "spread_pct": ev.to_numpy()})
