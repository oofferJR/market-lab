"""DEX pools (GeckoTerminal bars stored by lab.data.solana_dl): memecoins and other on-chain tokens.

Symbol: "<network>/<pool>" or "<network>/<token mint>" (resolved to the token's most liquid
pool in the latest dex_pools snapshot), e.g. dex:solana/6iep3Egqks..., dex:base/0xabc...
Bars: 1m (sparse: GeckoTerminal has no candle for a minute without trades; only windows around
watched-wallet trades are downloaded) and 1d (16:00-16:00 New York, built from hourly bars).
Prices in USD.

Cost model, ROUND TRIP as a fraction (memecoins are expensive; this is deliberately not optimistic):
  per side = pool fee (by DEX: pump.fun curve 1.25%, PumpSwap 0.30%, Raydium 0.25%, Meteora
             ~1% dynamic, default 0.5%; EVM v2/v3 0.3%)
           + priority fee / MEV / sandwich slippage (Solana 0.5%, EVM 0.3%)
           + fixed gas per tx in USD / notional (Solana $0.20 incl. Jito tip, ETH L1 $5, L2/BSC $0.05-0.10)
           + price impact. Constant product x*y=k: buying notional n against a pool holding
             liquidity L (both sides, USD) moves the average fill by n / (L/2) = 2n/L. The same
             impact is charged on exit (liquidity can only be assumed, not known, at exit).
  Liquidity = latest dex_pools / meme_snapshots snapshot at or before `ts`; if only later
  snapshots exist it uses the earliest one and `liquidity_info(...)["lookahead"]` is True
  (today's survivors look deeper than they were). Unknown pool -> $25k (thin memecoin).
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from lab import config
from lab.alpha.venues import Venue, register

ONCHAIN = config.LAKE / "onchain"
DEFAULT_LIQ = 25_000.0
DEX_FEE = {"pump-fun": 0.0125, "pumpswap": 0.0030, "raydium": 0.0025, "raydium-cpmm": 0.0025,
           "raydium-clmm": 0.0025, "raydium-launchlab": 0.0100, "meteora": 0.0100, "meteora-damm-v2": 0.0100,
           "meteora-dbc": 0.0100, "orca": 0.0030, "uniswap_v2": 0.0030, "uniswap_v3": 0.0030,
           "uniswap-v4-base": 0.0030, "aerodrome-base": 0.0030, "pancakeswap_v2": 0.0025, "pancakeswap-v3-bsc": 0.0025}
DEFAULT_FEE = 0.005
MEV = {"solana": 0.005}
DEFAULT_MEV = 0.003
GAS_USD = {"solana": 0.20, "eth": 5.0, "base": 0.05, "bsc": 0.10, "arbitrum": 0.10, "optimism": 0.05,
           "polygon_pos": 0.05}
MAX_IMPACT = 0.5


def _q(sql: str, params=None) -> pd.DataFrame:
    return duckdb.connect().execute(sql, params or []).df()


def _split(symbol: str) -> tuple[str, str]:
    if "/" in symbol:
        net, x = symbol.split("/", 1)
    elif "_" in symbol:
        net, x = symbol.rsplit("_", 1)
    else:
        net, x = "solana", symbol
    return net, x


def pools() -> pd.DataFrame:
    p = ONCHAIN / "dex_pools.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def resolve(symbol: str) -> tuple[str, str]:
    """(network, pool) for "<net>/<pool>" or "<net>/<mint>"."""
    net, x = _split(symbol)
    if _files(config.BARS, f"{net}_{x}") or _daily_files_have(f"{net}_{x}"):
        return net, x
    p = pools()
    if len(p):
        if ((p["network"] == net) & (p["pool"] == x)).any():
            return net, x
        m = p[(p["network"] == net) & (p["mint"] == x) & (p["pool"].fillna("") != "")]
        if len(m):
            m = m[m["fetched_at"] == m["fetched_at"].max()].sort_values("liquidity_usd", ascending=False, na_position="last")
            return net, m["pool"].iloc[0]
    return net, x


def _files(base, sym):
    d = base / "asset_class=dex" / f"symbol={sym}"
    return sorted(d.glob("*.parquet")) if d.exists() else []


def _daily_glob():
    d = config.DAILY / "asset_class=dex"
    return (d / "*.parquet").as_posix() if d.exists() and list(d.glob("*.parquet")) else None


def _daily_files_have(sym) -> bool:
    g = _daily_glob()
    return bool(g) and _q(f"select count(*) n from read_parquet('{g}', union_by_name=true) where symbol = ?", [sym])["n"].iloc[0] > 0


def minute_bars(net: str, pool: str, start=None, end=None) -> pd.DataFrame:
    files = _files(config.BARS, f"{net}_{pool}")
    if not files:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    w, prm = [], []
    if start is not None:
        w.append("ts >= ?"); prm.append(_ts(start))
    if end is not None:
        w.append("ts < ?"); prm.append(_ts(end))
    paths = ", ".join(f"'{f.as_posix()}'" for f in files)
    df = _q(f"select ts, open, high, low, close, volume from read_parquet([{paths}])"
            f"{' where ' + ' and '.join(w) if w else ''} order by ts", prm)
    return _index(df, "ts")


def daily_bars(net: str, pool: str, start=None, end=None) -> pd.DataFrame:
    g = _daily_glob()
    if not g:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    w, prm = ["symbol = ?"], [f"{net}_{pool}"]
    if start is not None:
        w.append("date >= ?"); prm.append(pd.Timestamp(start).tz_localize(None).normalize() if pd.Timestamp(start).tz else pd.Timestamp(start))
    if end is not None:
        w.append("date < ?"); prm.append(pd.Timestamp(end).tz_localize(None).normalize() if pd.Timestamp(end).tz else pd.Timestamp(end))
    df = _q(f"select date, open, high, low, close, volume from read_parquet('{g}', union_by_name=true) "
            f"where {' and '.join(w)} order by date", prm)
    return _index(df, "date")


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize(config.TZ) if t.tz is None else t.tz_convert(config.TZ)


def _index(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    t = pd.to_datetime(df.pop(col))
    t = t.dt.tz_localize(config.TZ) if t.dt.tz is None else t.dt.tz_convert(config.TZ)
    df.index = pd.DatetimeIndex(t, name="ts")
    return df[~df.index.duplicated(keep="last")].sort_index()


def _bars(symbol, start=None, end=None, freq="1d"):
    net, pool = resolve(symbol)
    return minute_bars(net, pool, start, end) if freq == "1m" else daily_bars(net, pool, start, end)


def _assets() -> list[str]:
    out = set()
    d = config.BARS / "asset_class=dex"
    if d.exists():
        out |= {p.name.split("=", 1)[1] for p in d.glob("symbol=*") if list(p.glob("*.parquet"))}
    g = _daily_glob()
    if g:
        out |= set(_q(f"select distinct symbol from read_parquet('{g}', union_by_name=true)")["symbol"])
    return sorted("/".join(s.rsplit("_", 1)) for s in out)


def liquidity_info(net: str, pool: str, ts=None) -> dict:
    """Point-in-time-ish pool liquidity (USD) and DEX id from stored snapshots."""
    snaps = []
    p = pools()
    if len(p):
        x = p[(p["network"] == net) & (p["pool"] == pool)]
        snaps.append(pd.DataFrame({"t": pd.to_datetime(x["fetched_at"], utc=True), "liq": x["liquidity_usd"], "dex": x["dex"]}))
    m = ONCHAIN / "meme_snapshots.parquet"
    if m.exists():
        x = _q(f"select snapshot, liquidity_usd, dex from read_parquet('{m.as_posix()}') where network = ? and pool = ?", [net, pool])
        snaps.append(pd.DataFrame({"t": pd.to_datetime(x["snapshot"], utc=True), "liq": x["liquidity_usd"], "dex": x["dex"]}))
    s = pd.concat(snaps, ignore_index=True).dropna(subset=["t"]).sort_values("t") if snaps else pd.DataFrame()
    dex = s["dex"].dropna().iloc[-1] if len(s) and s["dex"].notna().any() else None
    s = s.dropna(subset=["liq"]) if len(s) else s
    if s.empty:
        return {"liquidity_usd": DEFAULT_LIQ, "dex": dex, "lookahead": False, "known": False}
    if ts is None:
        return {"liquidity_usd": float(s["liq"].iloc[-1]), "dex": dex, "lookahead": False, "known": True}
    t = pd.Timestamp(ts)
    t = t.tz_localize(config.TZ) if t.tz is None else t
    before = s[s["t"] <= t]
    if len(before):
        return {"liquidity_usd": float(before["liq"].iloc[-1]), "dex": dex, "lookahead": False, "known": True}
    return {"liquidity_usd": float(s["liq"].iloc[0]), "dex": dex, "lookahead": True, "known": True}


def side_cost(net: str, notional_usd: float, liquidity_usd: float, dex: str | None = None) -> float:
    """One-side cost fraction: fee + MEV/priority slippage + gas/notional + impact 2n/L."""
    fee = DEX_FEE.get(dex or "", DEFAULT_FEE if net == "solana" else 0.003)
    mev = MEV.get(net, DEFAULT_MEV)
    gas = GAS_USD.get(net, 0.5) / max(notional_usd, 1.0)
    impact = min(MAX_IMPACT, 2.0 * notional_usd / max(liquidity_usd, 1.0))
    return fee + mev + gas + impact


def _cost(symbol, price=None, side_notional_usd=10_000, ts=None):
    net, pool = resolve(symbol)
    li = liquidity_info(net, pool, ts)
    return 2 * side_cost(net, side_notional_usd, li["liquidity_usd"], li["dex"])


register(Venue(
    prefix="dex",
    description="on-chain DEX pools (GeckoTerminal; Solana memecoins, Base/ETH/BSC tokens): sparse 1m bars around watched-wallet "
                "trades and daily bars 16:00 NY, USD prices; symbol <network>/<pool> or <network>/<token mint>",
    bars=_bars, assets=_assets, cost=_cost, freqs=("1m", "1d"), hours="24/7",
    notes="SURVIVORSHIP: only pools GeckoTerminal still lists, top pool chosen by TODAY's liquidity; public API serves only the "
          "last 180 days. Rugs and liquidity vanishing: a pool with no candles after a time is dead/illiquid (exit at ~0), and "
          "liquidity snapshots dated after a trade understate impact (flagged as lookahead). Minute bars are sparse (no "
          "trades = no candle) and only exist around watched-wallet trades. Costs are large: fee + 0.5% MEV + gas + 2n/L impact "
          "per side; a $1k trade in a $50k pool costs ~10% round trip.",
    extra={"side_cost": side_cost, "liquidity_info": liquidity_info, "resolve": resolve, "minute_bars": minute_bars}))
