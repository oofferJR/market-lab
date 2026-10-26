"""What data do we have for an idea, and what's missing?

`coverage("hyperliquid whale shorts before tariff news")` searches every lake table's
description, every venue and its assets, every connector, and a catalogue of sources NOT yet
connected, and returns a short markdown map: have (with rows and date range), partial, missing
(with where to get it and what it costs). The explorer reads this first so it never claims
data it doesn't have, and knows exactly which connector to build next.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

from lab import config, lake
from lab.alpha import venues as V

# Sources worth connecting that the lake does NOT have yet (keep this honest and current).
NOT_CONNECTED = [
    ("order book depth (L2/L3, MBP-10/MBO) for CME futures", "Databento mbp-10 / mbo schemas (paid, large)", "order flow, liquidity, spoofing, queue position, absorption"),
    ("options quotes / NBBO and trades per contract (OPRA)", "Databento OPRA, Massive options quotes (paid)", "true bid-ask for option strategies, dealer positioning, 0DTE flow"),
    ("SPX/SPXW options open interest and gamma by strike", "Cboe DataShop (paid), derived from OPRA + OI", "dealer gamma levels, pinning, vol control flows"),
    ("CME futures open interest and volume by contract (daily)", "CME DataMine (paid) or Databento statistics schema", "positioning, roll dynamics, basis"),
    ("X/Twitter posts", "X API (expensive)", "influencer calls, news shocks, sentiment"),
    ("Telegram / Discord memecoin call channels", "Telegram API via a user account", "call-channel front-running, pump timing"),
    ("Polymarket on-chain wallet trades", "Polygon chain via public RPC / Dune", "who moves prediction markets, insider-like bets"),
    ("Binance/Bybit/OKX order books and liquidations", "exchange websockets (live only) or Tardis.dev (paid history)", "liquidation cascades, funding squeezes"),
    ("ETF creations/redemptions and shares outstanding", "issuer sites / ETF.com / Massive reference (partial)", "fund flows, month-end rebalances"),
    ("earnings call transcripts and consensus estimates", "licensed (FactSet, Refinitiv); not free", "surprise vs consensus, tone"),
    ("dark pool prints / block trades", "FINRA ATS weekly (free, lagged) / paid tape", "institutional accumulation"),
    ("sports / esports betting lines", "odds APIs (paid)", "behavioral mispricing outside finance"),
    ("ICI weekly fund flows / money-market assets", "ici.org (blocks scripts: 403)", "flows, risk appetite"),
    ("Investors Intelligence / current NAAIM (subscription since 2026-08)", "paid subscriptions", "sentiment"),
    ("all-exchange put/call and option volume", "OCC / OPRA (paid)", "true market-wide put/call"),
    ("power load and EIA energy fundamentals", "EIA (free key), ISO load data", "nat gas, power"),
    ("shipping and supply chain (AIS, freight rates)", "paid (Kpler, Baltic indices)", "commodities and trade shocks"),
]


def _connectors() -> list[dict]:
    out = []
    for p in sorted((config.ROOT / "lab" / "data").glob("*_dl.py")):
        try:
            doc = ast.get_docstring(ast.parse(p.read_text())) or ""
        except SyntaxError:
            doc = ""
        out.append({"connector": p.stem, "doc": doc.split("\n\n")[0].replace("\n", " ")[:220]})
    return out


def _words(text: str) -> list[str]:
    stop = {"the", "a", "an", "and", "or", "of", "on", "in", "to", "for", "is", "what", "when", "how", "do",
            "does", "with", "like", "my", "it", "that", "this", "by", "at", "from", "before", "after", "be"}
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in stop]


def coverage(text: str, max_rows: int = 12) -> str:
    words = _words(text)
    if not words:
        return "Give a few words describing the idea."
    con = lake.connect()
    loaded = set(lake.available_views(con))
    try:
        cat = lake.catalog(con).set_index("table")
    except Exception:
        cat = pd.DataFrame()

    def score(s: str) -> int:
        s = s.lower()
        return sum(1 for w in words if w in s)

    rows = []
    for name, (_, _, desc) in lake.VIEWS.items():
        sc = score(name + " " + desc)
        if sc:
            have = name in loaded and len(cat) and name in cat.index and cat.loc[name, "rows"] > 0
            rng = f"{cat.loc[name, 'rows']:,} rows, {cat.loc[name, 'from']} to {cat.loc[name, 'to']}" if have else "defined, EMPTY (run its connector)"
            rows.append((sc, f"- table `{name}`: {rng}. {desc[:160]}"))
    V.load_all()
    vrows = []
    for p, v in V.REGISTRY.items():
        sc = score(p + " " + v.description + " " + v.notes)
        try:
            assets = v.assets()
        except Exception:
            assets = []
        hits = [a for a in assets if a.lower() in words]
        if sc or hits:
            vrows.append((sc + 2 * len(hits), f"- venue `{p}:` {v.description} ({len(assets)} assets loaded"
                          + (f"; matches {', '.join(p + ':' + h for h in hits[:8])}" if hits else "") + f"). Costs/caveats: {v.notes[:140]}"))
    crow = [(score(c["connector"] + " " + c["doc"]), f"- connector `lab/data/{c['connector']}.py`: {c['doc']}") for c in _connectors()]
    miss = [(score(a + " " + b + " " + c), f"- MISSING {a}: get it from {b}. Useful for {c}.") for a, b, c in NOT_CONNECTED]

    def top(xs):
        return [s for sc, s in sorted([x for x in xs if x[0] > 0], key=lambda x: -x[0])[:max_rows]]
    parts = [f"## Data coverage for: {text}", "", "### Venues (tradable markets)", *(top(vrows) or ["- none matched; list them all with venues()"]),
             "", "### Lake tables", *(top(rows) or ["- no table description matched these words"]),
             "", "### Connectors", *(top(crow) or ["- none matched"]),
             "", "### Not connected yet (candidates to build)", *(top(miss) or ["- nothing in the catalogue matched; the source may still exist (search the web)"]),
             "", "Rules: if what the idea needs is missing, say so plainly, then either build a connector "
             "(lab/data/<source>_dl.py + lab/alpha/venues/<prefix>.py + VIEWS entry + fixture test) or ask the user for a key."]
    return "\n".join(parts)


def venues_table() -> str:
    V.load_all()
    rows = []
    for p, v in sorted(V.REGISTRY.items()):
        try:
            n = len(v.assets())
        except Exception as e:
            n = f"error: {e}"
        rows.append({"venue": p, "assets_loaded": n, "freqs": ",".join(v.freqs), "hours": v.hours,
                     "tradable": v.extra.get("tradable", True), "description": v.description})
    return pd.DataFrame(rows).to_markdown(index=False)
