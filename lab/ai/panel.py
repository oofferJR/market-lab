"""Daily cross-asset panel: one row per trading day, every dataset lined up.

This is what the day cards and the similar-days search are built from. Columns are
grouped by prefix:
  ret_<SYM>      close-to-close % return          sig_<SYM>  same move in units of its 20d vol
  macro_<ID>     FRED value as known that day      evt_<type> 1 if a scheduled event fell that day
  world_<col>    GDELT intensity / z-scores        cot_* gex  positioning and dealer gamma
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config, lake

PANEL_SYMBOLS = ["ES", "NQ", "RTY", "YM", "ZN", "ZB", "ZT", "6E", "6J", "6B", "CL", "NG", "GC", "SI", "HG",
                 "BTC", "BTCUSDT", "ETHUSDT", "SPY", "QQQ", "IWM", "SMH", "XLF", "XLE", "KRE", "TLT", "HYG", "GLD", "NVDA",
                 "GDX", "XBI", "ITA", "KWEB", "IGV", "URA", "XHB", "JETS", "EEM", "UUP"]
PANEL_MACRO = ["VIXCLS", "VXVCLS", "DGS2", "DGS10", "T10Y2Y", "DTWEXBGS", "DCOILWTICO", "BAMLH0A0HYM2", "DFF"]


def build(con=None, start=None) -> pd.DataFrame:
    con = con or lake.connect()
    views = set(lake.available_views(con))
    if "daily" not in views:
        raise SystemExit("No daily data yet. Load data, then run: python -m lab.lake build")
    syms = ", ".join(f"'{s}'" for s in PANEL_SYMBOLS)
    d = con.execute(f"select date, symbol, close from daily where symbol in ({syms})").df()
    d["date"] = pd.to_datetime(d["date"])
    close = d.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
    # trading-day spine = days the US equity market traded (ES or SPY), else any
    anchor = next((s for s in ["ES", "SPY"] if s in close), close.columns[0])
    close = close[close[anchor].notna()]
    ret = close.pct_change(fill_method=None) * 100
    if "roll" in con.execute("describe daily").df()["column_name"].values:
        rolls = con.execute("select date, symbol from daily where roll").df()
        for s, g in rolls.groupby("symbol"):
            if s in ret:
                ret.loc[ret.index.isin(pd.to_datetime(g["date"])), s] = np.nan   # contract spread, not a move
    vol = ret.rolling(20, min_periods=10).std().shift(1)
    panel = pd.concat([ret.add_prefix("ret_"), (ret / vol).add_prefix("sig_")], axis=1)

    if "fred" in views:
        ids = ", ".join(f"'{s}'" for s in PANEL_MACRO)
        fcols = {r[0] for r in con.execute("describe fred").fetchall()}
        val = "coalesce(value_first, value)" if "value_first" in fcols else "value"   # first release = what was known
        f = con.execute(f"select series, available, {val} as value from fred where series in ({ids})").df()
        f["available"] = pd.to_datetime(f["available"])
        w = f.pivot_table(index="available", columns="series", values="value", aggfunc="last").sort_index()
        panel = panel.join(w.reindex(panel.index, method="ffill").add_prefix("macro_"))
        if {"macro_VIXCLS", "macro_VXVCLS"} <= set(panel):
            panel["vix_term"] = panel["macro_VIXCLS"] / panel["macro_VXVCLS"]

    if "calendar" in views:
        c = con.execute("select date, type from calendar where type != 'earnings'").df()
        c["date"] = pd.to_datetime(c["date"])
        e = pd.crosstab(c["date"], c["type"]).clip(upper=1)
        panel = panel.join(e.add_prefix("evt_")).fillna({f"evt_{t}": 0 for t in e.columns})

    if "world_events" in views:
        w = con.execute("select * from world_events").df()
        w["date"] = pd.to_datetime(w["date"])
        keep = [c for c in w.columns if c.startswith("z_") or c in ("conflict_share", "tone")]
        # Fold weekend/holiday news into the next session (max intensity since the last one),
        # so a Saturday strike shows up on Monday's row. Same-day news = descriptive, not ex-ante.
        ww = w.set_index("date")[keep].sort_index()
        pos = panel.index.searchsorted(ww.index)
        ok = pos < len(panel.index)
        ww = ww[ok].groupby(panel.index[pos[ok]]).max()
        panel = panel.join(ww.add_prefix("world_"))

    if "gamma" in views:
        g = con.execute("select available, gex, dix from gamma").df()
        g["available"] = pd.to_datetime(g["available"])
        panel = panel.join(g.set_index("available").sort_index().reindex(panel.index, method="ffill"))

    if "positioning" in views:
        p = con.execute("select available, symbol, levfund_net_pct_oi, assetmgr_net_pct_oi, dealer_net_pct_oi "
                        "from positioning where symbol = 'ES'").df()
        p["available"] = pd.to_datetime(p["available"])
        p = p.set_index("available").sort_index().drop(columns="symbol")
        z = (p - p.rolling(156, min_periods=52).mean()) / p.rolling(156, min_periods=52).std()
        z.columns = ["cot_levfund_z", "cot_assetmgr_z", "cot_dealer_z"]
        panel = panel.join(z.reindex(panel.index, method="ffill"))

    def _z(s, win=90):
        return (s - s.shift(1).rolling(win, min_periods=20).mean()) / s.shift(1).rolling(win, min_periods=20).std()

    if "crypto_funding" in views:            # avg BTC perp funding across venues, daily
        f = con.execute("select ts, funding_rate from crypto_funding where pair ilike 'BTC%'").df()
        if len(f):
            f["date"] = pd.to_datetime(f["ts"], utc=True).dt.tz_convert(config.TZ).dt.tz_localize(None).dt.normalize()
            fd = f.groupby("date")["funding_rate"].mean()
            panel["crypto_funding_btc"] = fd.reindex(panel.index, method="ffill")
            panel["crypto_funding_z"] = _z(fd).reindex(panel.index, method="ffill")
    if "defi" in views:
        d = con.execute("select available, stablecoin_supply_usd, defi_tvl_usd, dex_volume_usd from defi").df()
        d["available"] = pd.to_datetime(d["available"])
        d = d.set_index("available").sort_index()
        g30 = d["stablecoin_supply_usd"].pct_change(30, fill_method=None)
        panel["stablecoin_growth_30d"] = g30.reindex(panel.index, method="ffill")
        panel["stablecoin_growth_z"] = _z(g30, 250).reindex(panel.index, method="ffill")
    if "wiki_views" in views:                # retail attention spikes
        w = con.execute("select available, topic, views from wiki_views").df()
        w["available"] = pd.to_datetime(w["available"])
        wv = w.pivot_table(index="available", columns="topic", values="views").sort_index()
        z = np.log1p(wv).apply(_z)
        z.columns = ["attn_" + c.lower().replace(",", "").replace(".", "").replace("(", "").replace(")", "")[:30] + "_z" for c in z.columns]
        panel = panel.join(z.reindex(panel.index, method="ffill"))

    sp = config.JOURNAL / "sector_returns.parquet"
    if sp.exists():
        sr = pd.read_parquet(sp)
        sr = sr[sr["level"] == "sector"]
        w = sr.pivot_table(index="date", columns="name", values="ret")
        w.columns = ["sec_" + c.lower().replace(" ", "_") for c in w.columns]
        vol = w.rolling(20, min_periods=10).std().shift(1)
        panel = panel.join(w).join((w / vol).add_prefix("sig_"))

    if start:
        panel = panel[panel.index >= pd.Timestamp(start)]
    panel.index.name = "date"
    return panel


def breadth(con, dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Share of liquid US stocks up on the day (needs the full Massive day files)."""
    if "daily" not in lake.available_views(con):
        return pd.DataFrame()
    q = """
    with s as (
      select date, symbol, close, volume,
             close / lag(close) over (partition by symbol order by date) - 1 as r
      from daily where asset_class = 'stocks')
    select date, avg(case when r > 0 then 1.0 else 0.0 end) as pct_up, count(*) as n
    from s where r is not null and close > 5 and volume > 200000
    group by date having count(*) > 200 order by date"""
    try:
        b = con.execute(q).df()
    except Exception:
        return pd.DataFrame()
    b["date"] = pd.to_datetime(b["date"])
    return b.set_index("date")


def build_sector_returns(con=None, min_price=3.0, min_dollar_vol=2e6) -> pd.DataFrame:
    """Equal-weighted daily return of every industry (SEC SIC tags) across all liquid US
    stocks, plus sector level. Skips penny stocks and illiquid names, and clips single-
    stock moves at +/-50% so one squeeze can't define an industry."""
    con = con or lake.connect()
    v = set(lake.available_views(con))
    if not ({"daily", "sectors"} <= v):
        return pd.DataFrame()
    q = f"""
    with s as (
      select d.date, d.symbol, d.close, d.volume,
             d.close / lag(d.close) over (partition by d.symbol order by d.date) - 1 as r
      from daily d where d.asset_class = 'stocks'),
    j as (select s.date, s.r, t.industry, t.sector from s join sectors t using (symbol)
          where s.r is not null and s.close >= {min_price} and s.close * s.volume >= {min_dollar_vol})
    select date, 'industry' as level, industry as name, 100 * avg(greatest(least(r, 0.5), -0.5)) as ret, count(*) as n
    from j group by 1, 3
    union all
    select date, 'sector', sector, 100 * avg(greatest(least(r, 0.5), -0.5)), count(*) from j group by 1, 3"""
    df = con.execute(q).df()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["n"] >= 3].sort_values(["level", "name", "date"])
    df.to_parquet(config.JOURNAL / "sector_returns.parquet", index=False)
    return df
