"""Day cards: one short markdown page per trading day that an AI agent can read.

A card is what a sharp trader would write in their journal that evening: regime, what
was scheduled, how every asset moved (and how unusual that was), who led and lagged,
what the world was shouting about, what central banks published, earnings, headlines.
About 2 KB per day, so 16 years is ~8 MB of text: an agent can read any day instantly
and the full-text index can search all of them.

The "what happened next" line is HINDSIGHT. It's there so similar-day searches can show
outcomes; never feed it into a signal.

    python -m lab.ai.journal            # build all cards (needs data in the lake)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config, lake, regimes
from lab.ai import panel as panel_mod

NAMES = {"ES": "S&P fut", "NQ": "Nasdaq fut", "RTY": "Russell fut", "YM": "Dow fut", "ZN": "10y note",
         "ZB": "30y bond", "ZT": "2y note", "6E": "EUR", "6J": "JPY", "6B": "GBP", "CL": "WTI oil",
         "NG": "nat gas", "GC": "gold", "SI": "silver", "HG": "copper", "BTC": "CME bitcoin",
         "BTCUSDT": "BTC", "ETHUSDT": "ETH", "SPY": "SPY", "QQQ": "QQQ", "IWM": "IWM", "SMH": "semis",
         "XLF": "financials", "XLE": "energy", "KRE": "regional banks", "TLT": "long bonds",
         "HYG": "junk bonds", "GLD": "GLD", "NVDA": "NVDA", "GDX": "gold miners", "XBI": "biotech",
         "ITA": "defense", "KWEB": "China internet", "IGV": "software", "URA": "uranium", "XHB": "homebuilders",
         "JETS": "airlines", "EEM": "EM stocks", "UUP": "dollar ETF"}
ORDER = ["ES", "NQ", "RTY", "ZN", "ZT", "6E", "6J", "CL", "NG", "GC", "HG", "BTCUSDT", "ETHUSDT",
         "SMH", "IGV", "XLF", "KRE", "XLE", "XBI", "GDX", "ITA", "XHB", "JETS", "KWEB", "EEM", "HYG", "NVDA"]


def _fmt_move(sym, r, s):
    tag = f" ({s:+.1f}σ)" if pd.notna(s) and abs(s) >= 1.5 else ""
    return f"{NAMES.get(sym, sym)} {r:+.2f}%{tag}"


def _regimes(con) -> pd.DataFrame | None:
    try:
        f = regimes.build("ES")
    except Exception:
        return None
    f.index = pd.to_datetime(f.index)
    out = config.JOURNAL / "regimes_ES.parquet"
    f.assign(symbol="ES").reset_index().to_parquet(out, index=False)
    return f


def build(start=None, end=None, force=False) -> pd.DataFrame:
    """Rebuild day cards. Refuses (lab.qa.QAError) when a critical data-quality check fails,
    so bad data never turns into confident-sounding cards; force=True overrides."""
    if not force:
        from lab import qa
        qa.gate()
    con = lake.connect()
    views = set(lake.available_views(con))
    SR = panel_mod.build_sector_returns(con)
    P = panel_mod.build(con)
    R = _regimes(con)
    B = panel_mod.breadth(con)
    cal = con.execute("select * from calendar").df() if "calendar" in views else pd.DataFrame()
    if len(cal):
        cal["date"] = pd.to_datetime(cal["date"])
    top = con.execute("select * from world_top_events").df() if "world_top_events" in views else pd.DataFrame()
    if len(top):
        top["date"] = pd.to_datetime(top["date"])
    news = con.execute("select date, ticker, title, publisher from ticker_news").df() if "ticker_news" in views else pd.DataFrame()
    if len(news):
        news["date"] = pd.to_datetime(news["date"])
    research = con.execute("select date, source, title, url from research").df() if "research" in views else pd.DataFrame()
    if len(research):
        research["date"] = pd.to_datetime(research["date"])
    movers = _movers(con)

    dates = P.index
    if start:
        dates = dates[dates >= pd.Timestamp(start)]
    if end:
        dates = dates[dates <= pd.Timestamp(end)]
    fwd = {h: P["ret_ES"].rolling(h, min_periods=max(1, h - 2)).sum().shift(-h) if "ret_ES" in P else None
           for h in (1, 5, 20)}
    # weekend/holiday items (a Sunday emergency FOMC, Saturday headlines) belong to the next session
    for df in (cal, news, research):
        if len(df):
            df["date"] = _to_session(df["date"], P.index)

    cards = []
    for d in dates:
        p = P.loc[d]
        L = [f"# {d:%Y-%m-%d} ({d:%a})"]
        # regime
        if R is not None and d in R.index:
            r = R.loc[d]
            bits = [f"vol {r.get('vol_regime')}", f"trend {r.get('trend_regime')}"]
            for c, lab in [("gamma_regime", "gamma"), ("term_regime", "VIX curve"), ("hedgefund_regime", "positioning")]:
                if c in R and pd.notna(r.get(c)):
                    bits.append(f"{lab} {r[c]}")
            if pd.notna(r.get("gap_atr")):
                bits.append(f"ES gap {r['gap_atr']:+.2f} ATR")
            L.append("**Regime:** " + ", ".join(str(b) for b in bits))
        lv = []
        for k, lab, fmt in [("macro_VIXCLS", "VIX", "{:.1f}"), ("vix_term", "VIX/VIX3M", "{:.2f}"),
                            ("macro_DGS10", "10y", "{:.2f}%"), ("macro_T10Y2Y", "2s10s", "{:+.2f}"),
                            ("macro_DTWEXBGS", "dollar idx", "{:.1f}"), ("macro_BAMLH0A0HYM2", "HY spread", "{:.2f}"),
                            ("gex", "GEX", "{:.2e}")]:
            if k in P and pd.notna(p.get(k)):
                lv.append(f"{lab} {fmt.format(p[k])}")
        if lv:
            L.append("**Levels (as known at the open):** " + " | ".join(lv))
        # scheduled
        if len(cal):
            today = cal[cal["date"] == d]
            macro = today[today["type"] != "earnings"]
            ern = today[today["type"] == "earnings"]
            if len(macro):
                L.append("**Scheduled:** " + "; ".join(f"{n} {t}" for n, t in zip(macro["name"], macro["time"])))
            if len(ern):
                L.append("**Earnings reaction today:** " + ", ".join(ern["name"].head(25)))
        # moves
        mv = [_fmt_move(s, p[f"ret_{s}"], p.get(f"sig_{s}")) for s in ORDER
              if f"ret_{s}" in P and pd.notna(p.get(f"ret_{s}"))]
        if mv:
            L.append("**Moves:** " + " | ".join(mv))
        big = [(s, p[f"sig_{s}"]) for s in ORDER if f"sig_{s}" in P and pd.notna(p.get(f"sig_{s}")) and abs(p[f"sig_{s}"]) >= 2.5]
        if big:
            L.append("**Unusual (≥2.5σ):** " + ", ".join(f"{NAMES.get(s, s)} {v:+.1f}σ" for s, v in big))
        if len(B) and d in B.index:
            L.append(f"**Breadth:** {B.loc[d, 'pct_up']:.0%} of {int(B.loc[d, 'n']):,} liquid US stocks up")
        if movers is not None and d in movers.index.get_level_values(0):
            m = movers.loc[d]
            up, dn = m.nlargest(5, "r"), m.nsmallest(5, "r")
            L.append("**Leaders:** " + ", ".join(f"{s} {v:+.1f}%" for s, v in zip(up.index, up["r"]))
                     + " | **Laggards:** " + ", ".join(f"{s} {v:+.1f}%" for s, v in zip(dn.index, dn["r"])))
        if len(SR):
            ind = SR[(SR["date"] == d) & (SR["level"] == "industry") & (SR["n"] >= 5)]
            if len(ind) >= 6:
                hi, lo = ind.nlargest(4, "ret"), ind.nsmallest(4, "ret")
                L.append("**Industries (equal-wt, all listed stocks):** best " +
                         ", ".join(f"{a} {b:+.1f}%" for a, b in zip(hi["name"], hi["ret"])) + " | worst " +
                         ", ".join(f"{a} {b:+.1f}%" for a, b in zip(lo["name"], lo["ret"])))
        cx = []
        if pd.notna(p.get("crypto_funding_btc")):
            cx.append(f"BTC perp funding {p['crypto_funding_btc'] * 100:.3f}%/8h (z {p.get('crypto_funding_z', float('nan')):+.1f})")
        if pd.notna(p.get("stablecoin_growth_30d")):
            cx.append(f"stablecoin supply 30d {p['stablecoin_growth_30d']:+.1%}")
        if cx:
            L.append("**Crypto positioning:** " + " | ".join(cx))
        az = {c[5:-2].replace("_", " "): p[c] for c in P.columns if c.startswith("attn_") and pd.notna(p.get(c)) and p[c] >= 3}
        if az:
            L.append("**Attention spikes (Wikipedia views z):** " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(az.items(), key=lambda x: -x[1])[:5]))
        # world
        wz = {c.replace("world_z_", "").replace("_articles", "").replace("_conflict", " conflict"): p[c]
              for c in P.columns if c.startswith("world_z_") and pd.notna(p.get(c)) and p[c] >= 2.5}
        if wz:
            L.append("**World (news intensity, z vs prior 60d):** " +
                     ", ".join(f"{k} z={v:.1f}" for k, v in sorted(wz.items(), key=lambda x: -x[1])[:6]))
        if len(top):
            prev = P.index[P.index.get_loc(d) - 1] if P.index.get_loc(d) > 0 else d - pd.Timedelta(days=1)
            t = top[(top["date"] >= prev) & (top["date"] < d)].nlargest(3, "articles")
            for _, e in t.iterrows():
                L.append(f"- prior-day event: {e['root']} {e['actor1'] or ''} → {e['actor2'] or ''} in {e['where']} "
                         f"({int(e['articles'])} articles) {e['url']}")
        if len(news):
            n = news[news["date"] == d].drop_duplicates("title").head(6)
            for _, x in n.iterrows():
                L.append(f"- headline [{x['ticker']}]: {x['title']}")
        if len(research):
            rs = research[(research["date"] == d) & ~research["source"].str.startswith("arXiv")].head(5)
            for _, x in rs.iterrows():
                L.append(f"- {x['source']}: {x['title']} {x['url']}")
        # hindsight
        if fwd[1] is not None and pd.notna(fwd[1].get(d)):
            L.append(f"_Hindsight, not a signal:_ ES next 1d {fwd[1][d]:+.2f}%, 5d {fwd[5][d]:+.2f}%, "
                     f"20d {fwd[20][d]:+.2f}%" if pd.notna(fwd[20].get(d)) else
                     f"_Hindsight, not a signal:_ ES next 1d {fwd[1][d]:+.2f}%")
        cards.append({"date": d, "text": "\n".join(L),
                      "ret_ES": p.get("ret_ES"), "vix": p.get("macro_VIXCLS")})
    df = pd.DataFrame(cards)
    path = config.JOURNAL / "cards.parquet"
    if path.exists() and (start or end):
        old = pd.read_parquet(path)
        df = pd.concat([old[~old["date"].isin(df["date"])], df]).sort_values("date")
    df.to_parquet(path, index=False)
    P.to_parquet(config.JOURNAL / "panel.parquet")
    print(f"cards: {len(df):,} days -> {path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path}")
    return df


def _to_session(dates: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    pos = sessions.searchsorted(pd.to_datetime(dates).values)
    out = pd.Series(pd.NaT, index=dates.index)
    ok = pos < len(sessions)
    out[ok] = sessions[pos[ok]]
    return out


def _movers(con):
    """Daily % moves for the configured stock universe (not every ticker: cards stay short)."""
    if "daily" not in lake.available_views(con):
        return None
    tick = ", ".join(f"'{t}'" for t in config.STOCKS + config.ETFS)
    try:
        m = con.execute(f"""
            select date, symbol, 100 * (close / lag(close) over (partition by symbol order by date) - 1) as r
            from daily where asset_class = 'stocks' and symbol in ({tick})""").df()
    except Exception:
        return None
    if m.empty:
        return None
    m["date"] = pd.to_datetime(m["date"])
    return m.dropna().set_index(["date", "symbol"]).sort_index()


if __name__ == "__main__":
    build()
