"""On-chain: liquidity, DeFi, memecoin cycles, and wallet tracking. Free.

  defillama   stablecoin supply (crypto's money supply: USDT/USDC minted = dry powder),
              TVL by chain, DEX volume. Full daily history. No key.
  memes       snapshot of new + trending DEX pools on Solana, Base, Ethereum, BSC
              (GeckoTerminal, free tier 30 calls/min). Run it daily as a scheduled task:
              launches pile up, and `lifecycle` later measures what happened to each one.
  lifecycle   for pools first seen >= 3 days ago: daily OHLCV, peak multiple from first
              price, drawdown from peak, still trading or dead. This is how you study
              memecoin metas with numbers instead of screenshots.
  wallets     token transfers for EVM addresses in config/wallets.csv (label,chain,address)
              via the Etherscan v2 API (free key: ETHERSCAN_API_KEY). The FREE tier covers
              Ethereum and some L2s but NOT Base/BSC/Optimism any more: those chains print
              a warning and are skipped. Use public, labeled addresses: project treasuries,
              team/unlock wallets, exchange wallets, funds.

    python -m lab.data.onchain_dl defillama
    python -m lab.data.onchain_dl memes
    python -m lab.data.onchain_dl lifecycle
    python -m lab.data.onchain_dl wallets

Point-in-time notes
  defillama_daily: `date` is the naive UTC calendar day DefiLlama labels the point with
  (00:00 UTC). DefiLlama backfills and restates history, so a stored row is the value as of
  `fetched_at`, not necessarily what was visible on `date`. Today's (partial) UTC row is
  dropped. available = date + 1 business day.
  meme_snapshots: `snapshot` is the UTC fetch time; available = first business day whose
  09:30 ET open is after it.
  meme_lifecycle: see `lifecycle()`; every x_* column is an OUTCOME measured up to `as_of`.
  wallet_transfers: available = first business day whose 09:30 ET open is after `ts`.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from lab import config
from lab.data import http, store

OUT = config.LAKE / "onchain"
OUT.mkdir(parents=True, exist_ok=True)
GT = "https://api.geckoterminal.com/api/v2"
NETWORKS = ["solana", "base", "eth", "bsc"]
CHAIN_IDS = {"ethereum": 1, "eth": 1, "base": 8453, "arbitrum": 42161, "bsc": 56, "polygon": 137, "optimism": 10}
WALLETS = config.ROOT / "config" / "wallets.csv"
ETHERSCAN = "https://api.etherscan.io/v2/api"
PAGE = 1000                     # Etherscan rows per request; page*offset must stay <= 10,000
OPEN_ET = pd.Timedelta(hours=9, minutes=30)


def _j(url, params=None, interval=0.3):
    return json.loads(http.get(url, params=params, min_interval=interval, timeout=90))


def _available_from(ts) -> pd.Series:
    """First NY business date whose 09:30 ET open comes after the instant `ts`."""
    x = pd.to_datetime(pd.Series(ts), utc=True).dt.tz_convert(config.TZ).dt.tz_localize(None)
    base = x.dt.normalize()
    return (base + pd.offsets.BDay(0)).where((x - base) < OPEN_ET, base + pd.offsets.BDay(1)).astype("datetime64[ns]")


def _utc_today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()


# ------------------------------------------------------------------ DefiLlama
def _day(ts) -> pd.Series:
    return pd.to_datetime(pd.to_numeric(ts), unit="s").dt.normalize()        # naive UTC day


def defillama():
    fetched = pd.Timestamp.now(tz="UTC")
    # stablecoins: total circulating USD-pegged supply
    s = _j("https://stablecoins.llama.fi/stablecoincharts/all")
    st = pd.DataFrame({"date": _day(pd.Series([r["date"] for r in s])),
                       "stablecoin_supply_usd": [(r.get("totalCirculatingUSD") or {}).get("peggedUSD") for r in s]})
    # TVL total + major chains
    tvl = pd.DataFrame(_j("https://api.llama.fi/v2/historicalChainTvl"))
    tvl = pd.DataFrame({"date": _day(tvl["date"]), "defi_tvl_usd": tvl["tvl"]})
    chains = []
    for c in ["Ethereum", "Solana", "Base", "BSC", "Arbitrum", "Tron"]:
        try:
            x = pd.DataFrame(_j(f"https://api.llama.fi/v2/historicalChainTvl/{c}"))
            chains.append(pd.DataFrame({"date": _day(x["date"]), f"tvl_{c.lower()}": x["tvl"]}))
        except Exception as e:
            print(f"  tvl {c}: {e}")
    dex = _j("https://api.llama.fi/overview/dexs", {"excludeTotalDataChart": "false",
                                                    "excludeTotalDataChartBreakdown": "true", "dataType": "dailyVolume"})
    dv = pd.DataFrame(dex.get("totalDataChart", []), columns=["ts", "dex_volume_usd"])
    dv = pd.DataFrame({"date": _day(dv["ts"]), "dex_volume_usd": dv["dex_volume_usd"]})
    df = st
    for x in [tvl, dv, *chains]:
        df = df.merge(x.drop_duplicates("date", keep="last"), on="date", how="outer")
    df = df[df["date"] < _utc_today()].sort_values("date")     # today's UTC row is still accumulating
    df["available"] = (df["date"] + pd.offsets.BDay(1)).astype("datetime64[ns]")
    df["fetched_at"] = fetched
    out = store.upsert(OUT / "defillama_daily.parquet", df, ["date"], sort=["date"])
    print(f"defillama: {len(df):,} days fetched, {len(out):,} stored")


# ------------------------------------------------------------------ GeckoTerminal memes
def memes(pages=5):
    snap = pd.Timestamp.now(tz="UTC")
    rows = []
    for net in NETWORKS:
        for kind in ("new_pools", "trending_pools"):
            for page in range(1, pages + 1):
                try:
                    res = _j(f"{GT}/networks/{net}/{kind}", {"page": page}, interval=2.1)   # 30 calls/min
                except Exception as e:
                    print(f"  {net} {kind}: {e}")
                    break
                for p in res.get("data", []):
                    a = p["attributes"]
                    rows.append({"snapshot": snap, "network": net, "list": kind, "pool": a.get("address"),
                                 "name": a.get("name"), "created": a.get("pool_created_at"),
                                 "price_usd": pd.to_numeric(a.get("base_token_price_usd"), errors="coerce"),
                                 "fdv_usd": pd.to_numeric(a.get("fdv_usd"), errors="coerce"),
                                 "liquidity_usd": pd.to_numeric(a.get("reserve_in_usd"), errors="coerce"),
                                 "vol_24h_usd": pd.to_numeric((a.get("volume_usd") or {}).get("h24"), errors="coerce"),
                                 "buys_24h": ((a.get("transactions") or {}).get("h24") or {}).get("buys"),
                                 "sells_24h": ((a.get("transactions") or {}).get("h24") or {}).get("sells"),
                                 "dex": ((p.get("relationships") or {}).get("dex") or {}).get("data", {}).get("id")})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    df["created"] = pd.to_datetime(df["created"], utc=True, errors="coerce")
    df["available"] = _available_from(df["snapshot"]).values
    out = store.upsert(OUT / "meme_snapshots.parquet", df, ["snapshot", "network", "list", "pool"])
    print(f"memes: {len(rows)} pools this snapshot, {out['pool'].nunique():,} unique so far")


_OLD_LIFECYCLE = {c: f"x_{c}" for c in ("days_tracked", "peak_multiple", "days_to_peak", "last_vs_peak",
                                         "last_vs_first", "last_day_volume", "dead")}


def lifecycle(min_age_days=3, max_pools=300):
    """Measure what happened to each memecoin pool after it was first seen.

    Each run measures up to `max_pools` pools NOT yet in meme_lifecycle, oldest first-seen
    first, so the backlog drains instead of starving. A pool is measured once, using its
    daily OHLCV up to the run date (`as_of`, UTC date; today's partial candle excluded).

    Columns: first_seen / first_seen_list (when and in which list we first saw the pool),
    created, as_of, age_days_at_as_of, first_price (open of the first daily candle), and
    OUTCOMES (x_*: known only at `as_of`, never a feature for anything dated earlier):
    x_days_tracked, x_peak_multiple, x_days_to_peak, x_last_vs_peak, x_last_vs_first,
    x_last_day_volume, x_dead. Compare pools at similar age_days_at_as_of.

    Selection bias: pools enter only via GeckoTerminal's new/trending lists at snapshot
    time, so trending pools are already winners when first seen, launches that died
    between snapshots are missing, and nothing before the first `memes` run exists.
    Stats here describe "pools that showed up on these lists", not all launches.
    """
    p = OUT / "meme_snapshots.parquet"
    if not p.exists():
        raise SystemExit("run `memes` first (and keep it scheduled daily)")
    s = pd.read_parquet(p)
    first = s.sort_values("snapshot").groupby(["network", "pool"]).first().reset_index()
    first = first[first["created"].notna()
                  & (first["created"] < pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=min_age_days))]
    lp = OUT / "meme_lifecycle.parquet"
    old = pd.read_parquet(lp) if lp.exists() else pd.DataFrame()
    if len(old):
        ren = {k: v for k, v in _OLD_LIFECYCLE.items() if k in old and v not in old}
        if ren:                                                     # one-off migration to x_* names
            old = old.rename(columns=ren)
            lp.unlink()
            store.upsert(lp, old, ["network", "pool"])
        done = set(zip(old["network"], old["pool"]))
        first = first[[(n, q) not in done for n, q in zip(first["network"], first["pool"])]]
    first = first.sort_values("snapshot").head(max_pools)          # filter done FIRST, then cap
    today = _utc_today()
    as_of = today - pd.Timedelta(days=1)                           # last complete UTC day
    rows = []
    for _, r in first.iterrows():
        try:
            res = _j(f"{GT}/networks/{r['network']}/pools/{r['pool']}/ohlcv/day", {"limit": 1000}, interval=2.1)
        except Exception:
            continue
        o = pd.DataFrame(res.get("data", {}).get("attributes", {}).get("ohlcv_list", []),
                         columns=["ts", "open", "high", "low", "close", "volume"])
        o = o[pd.to_datetime(o["ts"], unit="s") < today]             # drop today's partial candle
        if o.empty:
            continue
        o = o.sort_values("ts").reset_index(drop=True)
        p0 = o["open"].iloc[0] or o["close"].iloc[0]
        peak_i = o["high"].idxmax()
        hi = o["high"].max()
        rows.append({"network": r["network"], "pool": r["pool"], "name": r["name"], "created": r["created"],
                     "first_seen": r["snapshot"], "first_seen_list": r["list"],
                     "as_of": as_of, "age_days_at_as_of": int((as_of - r["created"].tz_convert(None)).days),
                     "first_price": p0,
                     "x_days_tracked": len(o), "x_peak_multiple": hi / p0 if p0 else None,
                     "x_days_to_peak": int((o.loc[peak_i, "ts"] - o["ts"].iloc[0]) / 86400),
                     "x_last_vs_peak": o["close"].iloc[-1] / hi if hi else None,
                     "x_last_vs_first": o["close"].iloc[-1] / p0 if p0 else None,
                     "x_last_day_volume": o["volume"].iloc[-1],
                     "x_dead": bool(o["volume"].iloc[-1] < 1000 or o["close"].iloc[-1] < 0.1 * hi)})
    if rows:
        df = store.upsert(lp, pd.DataFrame(rows), ["network", "pool"])
        print(f"lifecycle: +{len(rows)} measured, {len(df):,} pools; median peak x{df['x_peak_multiple'].median():.1f}, "
              f"dead {df['x_dead'].mean():.0%}")


# ------------------------------------------------------------------ Etherscan wallets
def _etherscan_page(cid, address, key, startblock):
    """One page of transfers from `startblock`. Returns (list, error message or None)."""
    res = _j(ETHERSCAN, {"chainid": cid, "module": "account", "action": "tokentx", "address": address,
                         "startblock": startblock, "endblock": 999999999, "page": 1, "offset": PAGE,
                         "sort": "asc", "apikey": key}, interval=0.25)
    txs = res.get("result")
    if str(res.get("status")) == "0":
        if isinstance(txs, list) and "no transactions" in str(res.get("message", "")).lower():
            return [], None
        return [], str(txs or res.get("message"))
    return (txs if isinstance(txs, list) else []), None


def wallets():
    key = os.environ.get("ETHERSCAN_API_KEY")
    if not key:
        raise SystemExit("Set ETHERSCAN_API_KEY (free at etherscan.io)")
    if not WALLETS.exists():
        WALLETS.parent.mkdir(exist_ok=True)
        WALLETS.write_text("label,chain,address\n# example: some fund treasury,ethereum,0x...\n")
        raise SystemExit(f"Add public, labeled addresses to {WALLETS} and rerun.")
    w = pd.read_csv(WALLETS, comment="#")
    path = OUT / "wallet_transfers.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    blocked = {}                                     # chain -> error (e.g. not on the free tier)
    total = 0
    for _, r in w.iterrows():
        chain, addr = str(r["chain"]).lower(), str(r["address"]).lower()
        cid = CHAIN_IDS.get(chain)
        if not cid:
            print(f"  {r['label']}: chain {r['chain']} not supported here (Solana needs a separate RPC)")
            continue
        if chain in blocked:
            print(f"  WARNING {r['label']}: skipped, etherscan refused chain {chain}: {blocked[chain]}")
            continue
        # resume after the newest block we already hold (block-range paging avoids the 10k window)
        start = 0
        if len(old) and "block" in old:
            mine = old[(old["chain"] == chain) & (old["wallet"] == addr)]
            if len(mine):
                start = int(mine["block"].max())
        rows = []
        while True:
            try:
                txs, err = _etherscan_page(cid, addr, key, start)
            except Exception as e:
                txs, err = [], str(e)
            if err:
                low = err.lower()
                if "not supported for this chain" in low or "upgrade your api plan" in low:
                    blocked[chain] = err
                print(f"  WARNING {r['label']} ({chain}): etherscan error, transfers incomplete: {err}")
                break
            for t in txs:
                dec = int(t.get("tokenDecimal") or 0)
                rows.append({"label": r["label"], "chain": chain, "wallet": addr, "block": int(t["blockNumber"]),
                             "ts": pd.to_datetime(int(t["timeStamp"]), unit="s", utc=True), "hash": t["hash"],
                             "log_index": t.get("logIndex"),
                             "token": t.get("tokenSymbol"), "contract": t.get("contractAddress"),
                             "from": t["from"], "to": t["to"], "amount": int(t["value"]) / 10 ** dec,
                             "direction": "in" if t["to"].lower() == addr else "out"})
            if len(txs) < PAGE:
                break
            last = max(int(t["blockNumber"]) for t in txs)
            if last > start:
                start = last          # re-read the last block: a page can end mid-block (dups dropped on upsert)
            else:                     # a single block filled the whole page: move on rather than loop
                print(f"  WARNING {r['label']}: >{PAGE} transfers in block {last}, some may be missing")
                start = last + 1
        print(f"  {r['label']}: {len(rows)} new transfer rows")
        if rows:
            df = pd.DataFrame(rows)
            df["available"] = _available_from(df["ts"]).values
            old = store.upsert(path, df, ["chain", "wallet", "hash", "contract", "log_index", "from", "to", "amount"],
                               sort=["chain", "wallet", "block"])
            total += len(rows)
    for chain, err in blocked.items():
        print(f"WARNING: chain {chain} returned no data: {err}")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["defillama", "memes", "lifecycle", "wallets"])
    a = ap.parse_args()
    {"defillama": defillama, "memes": memes, "lifecycle": lifecycle, "wallets": wallets}[a.what]()


if __name__ == "__main__":
    main()
