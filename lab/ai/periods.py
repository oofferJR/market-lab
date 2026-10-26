"""Timeline chunks: week, month and episode roll-up cards.

Day cards answer "what happened on X". These answer "what happened over this stretch":
cumulative cross-asset moves, the worst day, the drawdown, how VIX/rates/dollar shifted,
every scheduled event, world-news spikes, central-bank items. Episodes are found
automatically (drawdowns, VIX spikes, shock clusters) plus the named ones in atlas.py,
so an agent can open "2020 COVID crash" or "every >8% drawdown since 2010" directly.

    python -m lab.ai.periods
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config, lake
from lab.ai.journal import NAMES, ORDER
from lab.atlas import EPISODES


def _load():
    P = pd.read_parquet(config.JOURNAL / "panel.parquet")
    P.index = pd.to_datetime(P.index)
    con = lake.connect()
    v = set(lake.available_views(con))
    cal = con.execute("select date, type, name from calendar").df() if "calendar" in v else pd.DataFrame()
    res = con.execute("select date, source, title from research where source not like 'arXiv%' "
                      "and source not like 'OpenAlex%'").df() if "research" in v else pd.DataFrame()
    for d in (cal, res):
        if len(d):
            d["date"] = pd.to_datetime(d["date"])
    return P, cal, res


def card(start, end, title=None, P=None, cal=None, res=None) -> str:
    if P is None:
        P, cal, res = _load()
    w = P.loc[pd.Timestamp(start):pd.Timestamp(end)]
    if w.empty:
        return f"(no sessions between {start} and {end})"
    s, e = w.index[0], w.index[-1]
    L = [f"# {title or 'Period'}: {s:%Y-%m-%d} → {e:%Y-%m-%d} ({len(w)} sessions)"]
    mv = []
    for sym in ORDER:
        c = f"ret_{sym}"
        if c in w and w[c].notna().sum() >= max(1, len(w) // 2):
            tot = (np.prod(1 + w[c].fillna(0) / 100) - 1) * 100
            mv.append(f"{NAMES.get(sym, sym)} {tot:+.1f}%")
    if mv:
        L.append("**Cumulative:** " + " | ".join(mv))
    if "ret_ES" in w and w["ret_ES"].notna().any():
        idx = (1 + w["ret_ES"].fillna(0) / 100).cumprod()
        dd = (idx / idx.cummax() - 1).min() * 100
        worst, best = w["ret_ES"].idxmin(), w["ret_ES"].idxmax()
        L.append(f"**ES path:** max drawdown {dd:.1f}% | worst day {worst:%Y-%m-%d} {w.loc[worst, 'ret_ES']:+.2f}% | "
                 f"best day {best:%Y-%m-%d} {w.loc[best, 'ret_ES']:+.2f}% | up days {(w['ret_ES'] > 0).mean():.0%}")
    lv = []
    for k, lab, f in [("macro_VIXCLS", "VIX", "{:.1f}"), ("macro_DGS10", "10y", "{:.2f}"), ("macro_T10Y2Y", "2s10s", "{:+.2f}"),
                      ("macro_DTWEXBGS", "dollar", "{:.1f}"), ("macro_BAMLH0A0HYM2", "HY spread", "{:.2f}"),
                      ("macro_DCOILWTICO", "WTI", "{:.1f}")]:
        if k in w and w[k].notna().any():
            x = w[k].dropna()
            lv.append(f"{lab} {f.format(x.iloc[0])}→{f.format(x.iloc[-1])} (max {f.format(x.max())})")
    if lv:
        L.append("**Levels:** " + " | ".join(lv))
    unusual = {NAMES.get(c[4:], c[4:].replace("sec_", "sector: ").replace("_", " ")): int((w[c].abs() >= 2.5).sum())
               for c in w.columns if c.startswith("sig_")}
    unusual = {k: v for k, v in unusual.items() if v}
    if unusual:
        L.append("**≥2.5σ days:** " + ", ".join(f"{k} {v}" for k, v in sorted(unusual.items(), key=lambda x: -x[1])[:8]))
    wz = {c.replace("world_z_", "").replace("_articles", ""): w[c].max() for c in w.columns if c.startswith("world_z_")}
    wz = {k: v for k, v in wz.items() if pd.notna(v) and v >= 3}
    if wz:
        L.append("**World spikes (max z):** " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(wz.items(), key=lambda x: -x[1])[:6]))
    if cal is not None and len(cal):
        c = cal[(cal["date"] >= s) & (cal["date"] <= e) & ~cal["type"].isin(["month_end", "earnings", "claims"])]
        if len(c):
            L.append("**Scheduled:** " + "; ".join(f"{d:%m-%d} {n}" for d, n in zip(c["date"], c["name"]))[:900])
    if res is not None and len(res):
        r = res[(res["date"] >= s) & (res["date"] <= e)].head(8)
        for _, x in r.iterrows():
            L.append(f"- {x['date']:%m-%d} {x['source']}: {x['title']}")
    return "\n".join(L)


def auto_episodes(P: pd.DataFrame, dd_threshold=-8.0, vix_level=30) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    eps = []
    if "ret_ES" in P:
        idx = (1 + P["ret_ES"].fillna(0) / 100).cumprod()
        peak = idx.cummax()
        dd = (idx / peak - 1) * 100
        in_dd, start = False, None
        for d, v in dd.items():
            if not in_dd and v <= dd_threshold:
                in_dd = True
                start = idx.loc[:d][idx.loc[:d] == peak.loc[d]].index[-1]
            elif in_dd and v > -1.0:
                trough = dd.loc[start:d].idxmin()
                eps.append((f"ES drawdown {dd.loc[trough]:.0f}%", start, d))
                in_dd = False
        if in_dd:
            eps.append((f"ES drawdown {dd.loc[start:].min():.0f}% (ongoing)", start, dd.index[-1]))
    if "macro_VIXCLS" in P:
        hi = P["macro_VIXCLS"] >= vix_level
        grp = (hi != hi.shift()).cumsum()
        for _, g in P[hi].groupby(grp[hi]):
            if len(g) >= 3:
                eps.append((f"VIX ≥ {vix_level} spell (peak {g['macro_VIXCLS'].max():.0f})", g.index[0], g.index[-1]))
    return eps


def build():
    P, cal, res = _load()
    rows = []
    for kind, freq in [("week", "W-FRI"), ("month", "ME")]:
        for end, g in P.groupby(pd.Grouper(freq=freq)):
            if len(g) < 2:
                continue
            rows.append({"kind": kind, "start": g.index[0], "end": g.index[-1],
                         "title": f"{kind} ending {g.index[-1]:%Y-%m-%d}",
                         "text": card(g.index[0], g.index[-1], f"{kind.title()}", P, cal, res)})
    eps = [(n, pd.Timestamp(s), pd.Timestamp(e)) for n, (s, e) in EPISODES.items()] + auto_episodes(P)
    for name, s, e in eps:
        if s > P.index[-1] or e < P.index[0]:
            continue
        rows.append({"kind": "episode", "start": s, "end": e, "title": name,
                     "text": card(s, e, name, P, cal, res)})
    df = pd.DataFrame(rows)
    df.to_parquet(config.JOURNAL / "periods.parquet", index=False)
    print(f"periods: {(df['kind'] == 'week').sum()} weeks, {(df['kind'] == 'month').sum()} months, "
          f"{(df['kind'] == 'episode').sum()} episodes")
    return df


if __name__ == "__main__":
    build()
