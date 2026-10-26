"""Similar-days search: "what other days looked like this one, and what happened next?"

Each day is a vector of standardized features (cross-asset moves in vol units, VIX level
and curve, dealer gamma, positioning, world-news intensity, scheduled events). Nearest
neighbours by distance. Deterministic and fast: the agent asks, this answers with dates,
then the agent reads those days' cards.

only_past=True (default) only returns days BEFORE the query date, which is the honest
setting for "what would I have concluded at the time".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config

FEATURE_SETS = {
    "cross_asset": ["sig_ES", "sig_NQ", "sig_RTY", "sig_ZN", "sig_6E", "sig_6J", "sig_CL", "sig_GC", "sig_BTCUSDT", "sig_HYG"],
    "vol": ["macro_VIXCLS", "vix_term", "gex"],
    "rates_fx": ["macro_DGS10", "macro_T10Y2Y", "macro_DTWEXBGS", "macro_BAMLH0A0HYM2"],
    "positioning": ["cot_levfund_z", "cot_assetmgr_z", "cot_dealer_z"],
    "world": ["world_z_conflict_share", "world_z_iran_conflict_articles", "world_z_israel_conflict_articles",
              "world_z_russia_conflict_articles", "world_z_china_conflict_articles", "world_z_coerce_sanctions_articles"],
    "sectors": ["sig_sec_technology", "sig_sec_financials", "sig_sec_energy", "sig_sec_health_care",
                "sig_sec_materials", "sig_sec_industrials", "sig_sec_utilities", "sig_sec_real_estate",
                "sig_sec_consumer_staples", "sig_sec_consumer_discretionary", "sig_GDX", "sig_XBI", "sig_ITA"],
    "crypto": ["sig_BTCUSDT", "sig_ETHUSDT", "crypto_funding_z", "stablecoin_growth_z"],
    "attention": ["attn_stock_market_crash_z", "attn_recession_z", "attn_bitcoin_z", "attn_gamestop_z",
                  "attn_short_squeeze_z", "attn_inflation_z"],
    "events": ["evt_fomc", "evt_cpi", "evt_jobs", "evt_opex", "evt_quad_witching"],
}
DEFAULT = ["cross_asset", "vol", "rates_fx", "world"]


def load_panel() -> pd.DataFrame:
    p = pd.read_parquet(config.JOURNAL / "panel.parquet")
    p.index = pd.to_datetime(p.index)
    return p


def similar_days(date, k=10, sets=None, features=None, only_past=True, panel=None, gap=7) -> pd.DataFrame:
    P = load_panel() if panel is None else panel
    date = pd.Timestamp(date)
    if date not in P.index:
        prior = P.index[P.index <= date]
        if not len(prior):
            raise ValueError(f"{date:%Y-%m-%d} is before the data starts")
        date = prior[-1]
    cols = features or [c for s in (sets or DEFAULT) for c in FEATURE_SETS[s]]
    cols = [c for c in cols if c in P and P[c].notna().mean() > 0.3]
    if not cols:
        raise ValueError("none of the requested features are in the panel yet")
    X = P[cols]
    # scale with what was known on `date` only, so the distance itself has no lookahead
    ref = X[X.index <= date] if only_past else X
    Z = (X - ref.mean()) / ref.std().replace(0, 1).fillna(1)
    q = Z.loc[date]
    use = q.notna()
    Zc = Z.loc[:, use].fillna(0.0)
    dist = np.sqrt(((Zc - q[use]) ** 2).sum(axis=1) / use.sum())
    cand = dist.drop(index=date)
    if only_past:
        cand = cand[cand.index < date - pd.Timedelta(days=3)]
    # de-cluster: a crash week shouldn't fill all k slots; keep picks >= `gap` days apart
    best, picked = [], []
    for d0, v in cand.sort_values().items():
        if all(abs((d0 - p).days) >= gap for p in picked):
            picked.append(d0); best.append((d0, v))
        if len(best) == k:
            break
    best = pd.Series(dict(best)).sort_values()
    out = pd.DataFrame({"distance": best.round(3)})
    if "ret_ES" in P:
        r = P["ret_ES"]
        out["ES_that_day_%"] = r.reindex(best.index).round(2)
        for h in (1, 5, 20):
            out[f"ES_next_{h}d_%"] = r.rolling(h, min_periods=max(1, h - 2)).sum().shift(-h).reindex(best.index).round(2)
    out.index.name = "date"
    out.attrs.update(query_date=str(date.date()), features=cols)
    return out


def outcome_summary(sim: pd.DataFrame, panel=None) -> pd.DataFrame:
    """Analog forward returns vs the unconditional average, so 'analogs went up' can be
    judged against 'the market usually goes up'."""
    P = load_panel() if panel is None else panel
    rows = []
    for h in (1, 5, 20):
        c = f"ES_next_{h}d_%"
        if c not in sim:
            continue
        base = P["ret_ES"].rolling(h, min_periods=max(1, h - 2)).sum().shift(-h)
        rows.append({"horizon_days": h, "analog_mean_%": sim[c].mean(), "analog_up_share": (sim[c] > 0).mean(),
                     "all_days_mean_%": base.mean(), "all_days_up_share": (base > 0).mean(), "n_analogs": sim[c].notna().sum()})
    return pd.DataFrame(rows).set_index("horizon_days").round(3)
