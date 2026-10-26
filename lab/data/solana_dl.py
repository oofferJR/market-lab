"""Solana (and EVM) wallet swaps + DEX price bars for traded tokens. Feeds the `dex` venue
and the wallet copy-trade simulator (lab/alpha/copytrade.py).

  swaps    swap history for the public, labeled wallets in config/sol_wallets.csv
           (address,label,source_url). Source:
             * Helius Enhanced Transactions (HELIUS_API_KEY, free tier at helius.dev):
               GET /v0/addresses/{addr}/transactions?type=SWAP, 100 per page, paged forward
               with sort-order=asc + after-signature from the last stored block time.
               (Helius calls this API "legacy, maintenance mode"; it still works. Its successor
               Parsed Events returns the same tokenTransfers/nativeTransfers; `parse_helius`
               accepts both shapes.)
             * keyless fallback: public JSON-RPC (api.mainnet-beta.solana.com, or SOLANA_RPC_URL)
               getSignaturesForAddress + getTransaction(jsonParsed). Slow and rate-limited:
               at most --max-tx transactions per wallet per run, oldest first, so repeated runs
               catch up without gaps.
           Both are reduced to the wallet's own balance deltas (SPL token pre/post balances owned
           by the wallet, native SOL change with the fee and token-account rent added back, wSOL
           counted as SOL), then a token leg against a SOL/USDC/USDT leg = buy or sell.
  evm      same table shape for EVM wallets, derived from onchain_dl's Etherscan
           wallet_transfers (ERC-20 transfers only: a swap is recorded only when the quote leg
           is an ERC-20 such as WETH/USDC; swaps paid in native ETH are invisible there).
  prices   for every traded mint: top pool on GeckoTerminal (most liquid pool containing the
           token) -> dex_pools snapshot; 1-minute bars around the wallet's trades (window from
           30 min before the first trade to 3 days after the last one, clustered) into
           bars_1m/asset_class=dex/symbol=<network>_<pool>/<year>.parquet; hourly bars since
           the first trade into bars_1h/asset_class=dex/... and daily bars (day = 16:00-16:00
           New York, like crypto) into daily/asset_class=dex/<year>.parquet.
  placebo  1-minute bars for random memecoin pools from meme_snapshots seen in the same week
           as each wallet buy (the copy-trade placebo universe). Many calls; run on demand.

    python -m lab.data.solana_dl swaps [--source auto|helius|rpc] [--since 2026-06-01] [--max-tx 300]
    python -m lab.data.solana_dl evm
    python -m lab.data.solana_dl prices [--max-pools 60]
    python -m lab.data.solana_dl placebo --wallet <address|label> [--per-buy 3]

GeckoTerminal public API (no key): ~10-30 calls/min (the docs now say 10; we space calls by
GT_INTERVAL seconds, default 6.1, and back off on 429). OHLCV: max 1000 candles per call,
paged with before_timestamp; the PUBLIC API only serves the past 180 days (older requests get
HTTP 401 "past 180 days"), for minute, hour and day alike. GeckoTerminal omits candles with no
trades, so minute bars are sparse for thin pools: the coverage table records which windows
were fetched, so "no bars" inside a fetched window means "no trades" (dead/illiquid), not
"not downloaded".

Point-in-time notes
  sol_wallet_swaps / evm_wallet_swaps: on-chain, public the moment the block is confirmed, so
  available = block_time as a naive New York timestamp (NOT normalized to a date: a daily
  study must compare `available` < session open). usd_value uses the SOL/USD price of the
  last completed minute before the trade (lake crypto SOLUSDT bars, else the stored
  Raydium SOL/USDC hourly bars); NaN when neither exists yet (refilled on later runs).
  dex_pools: liquidity/fdv/volume are SNAPSHOTS as of fetched_at. Using a snapshot for a trade
  dated before fetched_at is look-ahead (survivors look liquid); the venue flags it.
  bars: OHLCV in USD, index = candle open time (New York), values known at open + 1 bar.
  Survivorship: GeckoTerminal only lists pools that still exist; the "top pool" is chosen by
  TODAY's liquidity, which may not be where the token traded at the time.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

from lab import config
from lab.data import store

OUT = config.LAKE / "onchain"
WALLETS = config.ROOT / "config" / "sol_wallets.csv"
SWAPS = OUT / "sol_wallet_swaps.parquet"
EVM_SWAPS = OUT / "evm_wallet_swaps.parquet"
STATE = OUT / "sol_wallet_state.parquet"
POOLS = OUT / "dex_pools.parquet"
COVER = OUT / "dex_bar_coverage.parquet"
BARS_1H = config.LAKE / "bars_1h"

RPC = os.environ.get("SOLANA_RPC_URL", "https://api.mainnet-beta.solana.com")
HELIUS = os.environ.get("HELIUS_BASE", "https://mainnet.helius-rpc.com")
GT = "https://api.geckoterminal.com/api/v2"
GT_INTERVAL = float(os.environ.get("GT_INTERVAL", "6.1"))
RPC_INTERVAL = float(os.environ.get("SOLANA_RPC_INTERVAL", "0.35"))

SOL = "So11111111111111111111111111111111111111112"          # wrapped SOL mint (= native SOL here)
USDC = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"
QUOTES = {SOL: "SOL", USDC: "USDC", USDT: "USDT"}
STABLES = {USDC, USDT}
SOL_USDC_POOL = "58oQChx4yWmvKdwLLZzBi4ChoCc2fqCUWBkwMihLYQo2"   # Raydium AMM v4 SOL/USDC (SOL/USD fallback)
LAMPORTS = 1e9
MIN_SOL_LEG = 1e-4            # SOL legs smaller than this (tips, dust) are not a quote leg
EVM_NET = {"ethereum": "eth", "eth": "eth", "base": "base", "bsc": "bsc", "arbitrum": "arbitrum",
           "polygon": "polygon_pos", "optimism": "optimism"}
EVM_QUOTES = {   # lowercase ERC-20 quote tokens per GeckoTerminal network
    "eth": {"0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": "WETH", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": "USDC",
            "0xdac17f958d2ee523a2206206994597c13d831ec7": "USDT", "0x6b175474e89094c44da98b954eedeac495271d0f": "DAI"},
    "base": {"0x4200000000000000000000000000000000000006": "WETH", "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913": "USDC"},
    "bsc": {"0xbb4cdb9cbd36b01bd1cbaebf2de08d9173bc095c": "WBNB", "0x55d398326f99059ff775485246999027b3197955": "USDT",
            "0x8ac76a51cc950d9822d68b83fe1ad97b32cd580d": "USDC"},
    "arbitrum": {"0x82af49447d8a07e3bd95bd0d56f35241523fbab1": "WETH", "0xaf88d065e77c8cc2239327c5edb3a432268e5831": "USDC"},
}
SWAP_COLS = ["signature", "block_time", "slot", "network", "wallet", "label", "side", "mint", "token_amount",
             "quote_mint", "quote_symbol", "quote_amount", "price_in_quote", "usd_value", "price_usd",
             "n_tokens", "source", "available"]
SWAP_KEYS = ["signature", "wallet", "mint"]


# ------------------------------------------------------------------ HTTP clients
_last: dict[str, float] = {}


def _redact(s: str) -> str:
    return re.sub(r"api-key=[^&\s]+", "api-key=REDACTED", str(s))


def _request(method: str, url: str, *, params=None, payload=None, min_interval=0.0, retries=5, timeout=60):
    """(status, parsed JSON or text). Spaces calls per host, backs off on 429/5xx. Unlike
    lab.data.http.get it returns 4xx bodies (GeckoTerminal's 180-day 401, Helius errors).
    Tests monkeypatch this function."""
    host = url.split("/")[2]
    err = None
    for attempt in range(retries):
        wait = _last.get(host, 0) + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.time()
        try:
            r = requests.request(method, url, params=params, json=payload, timeout=timeout,
                                 headers={"User-Agent": "market-lab research script", "Accept": "application/json"})
        except requests.RequestException as e:
            err = _redact(e)
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            err = f"HTTP {r.status_code}"
            time.sleep(min(90, 15 * (attempt + 1)) if r.status_code == 429 else min(60, 2 ** attempt * 2))
            continue
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, r.text
    raise RuntimeError(f"{method} {host}: giving up after {retries} tries ({err})")


class RpcError(RuntimeError):
    pass


def _rpc(method: str, params: list):
    st, body = _request("POST", RPC, payload={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
                        min_interval=RPC_INTERVAL)
    if not isinstance(body, dict):
        raise RpcError(f"{method}: HTTP {st} {str(body)[:200]}")
    if body.get("error"):
        raise RpcError(f"{method}: {body['error']}")
    return body.get("result")


def _now() -> pd.Timestamp:
    """Current UTC time (tests pin it)."""
    return pd.Timestamp.now(tz="UTC")


def _gt(path: str, params=None):
    """GeckoTerminal GET -> (status, json). 401 = outside the public API's 180-day window."""
    return _request("GET", f"{GT}{path}", params=params, min_interval=GT_INTERVAL)


# ------------------------------------------------------------------ wallet list
def load_wallets(path=None) -> pd.DataFrame:
    path = path or WALLETS
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("address,label,source_url\n")
    w = pd.read_csv(path, comment="#", dtype=str).dropna(subset=["address"])
    w["address"] = w["address"].str.strip()
    if "chain" not in w:
        w["chain"] = "solana"
    w["chain"] = w["chain"].fillna("solana").str.lower()
    w["label"] = w["label"].fillna(w["address"].str[:8]) if "label" in w else w["address"].str[:8]
    return w


# ------------------------------------------------------------------ parsing: balance deltas -> swaps
def _keys(msg) -> list[str]:
    return [k["pubkey"] if isinstance(k, dict) else k for k in msg.get("accountKeys", [])]


def deltas_rpc(tx: dict, wallet: str):
    """Wallet balance changes in one jsonParsed getTransaction result.
    Returns (signature, block_time, slot, {mint: token delta}, sol delta) or None if failed /
    the wallet isn't in it. SOL delta = native change + fee (if the wallet paid it) + rent
    moved into/out of the wallet's token accounts + wSOL token delta: i.e. what the wallet
    actually spent or received in SOL for the trade (priority fees, tips and protocol fees
    paid in SOL stay in, they are part of the trade's cost)."""
    tx = tx.get("result", tx) if isinstance(tx, dict) else None
    if not tx or tx.get("meta") is None:
        return None
    meta, msg = tx["meta"], tx["transaction"]["message"]
    if meta.get("err") is not None:
        return None
    keys = _keys(msg)
    if wallet not in keys:
        return None
    i = keys.index(wallet)
    pre_b, post_b = meta["preBalances"], meta["postBalances"]
    native = post_b[i] - pre_b[i] + (meta.get("fee", 0) if i == 0 else 0)
    toks: dict[int, dict] = {}
    for side, sign in (("preTokenBalances", -1), ("postTokenBalances", 1)):
        for b in meta.get(side) or []:
            if b.get("owner") != wallet:
                continue
            t = toks.setdefault(b["accountIndex"], {"mint": b["mint"], "raw": 0, "dec": b["uiTokenAmount"]["decimals"]})
            t["raw"] += sign * int(b["uiTokenAmount"]["amount"])
    deltas: dict[str, float] = {}
    rent = 0
    for idx, t in toks.items():
        deltas[t["mint"]] = deltas.get(t["mint"], 0.0) + t["raw"] / 10 ** t["dec"]
        lam = post_b[idx] - pre_b[idx]                       # token account lamports: rent (+ wrapped SOL)
        rent += lam - (t["raw"] if t["mint"] == SOL else 0)
    sol = (native + rent) / LAMPORTS + deltas.pop(SOL, 0.0)
    sig = tx["transaction"]["signatures"][0]
    return sig, tx.get("blockTime"), tx.get("slot"), deltas, sol


def deltas_helius(tx: dict, wallet: str):
    """Same as deltas_rpc for a Helius enhanced transaction (or a Parsed Events envelope)."""
    if "parsed" in tx and isinstance(tx["parsed"], dict):                     # Parsed Events shape
        p = dict(tx["parsed"])
        p.setdefault("signature", tx.get("signature"))
        p.setdefault("timestamp", p.get("blockTime"))
        p.setdefault("transactionError", p.get("error"))
        tx = p
    if tx.get("transactionError"):
        return None
    fee = tx.get("fee", 0) if tx.get("feePayer") == wallet else 0
    deltas: dict[str, float] = {}
    if tx.get("accountData"):
        native, rent, seen = 0, 0, False
        for a in tx["accountData"]:
            if a.get("account") == wallet:
                native += a.get("nativeBalanceChange", 0)
                seen = True
            own = [c for c in a.get("tokenBalanceChanges") or [] if c.get("userAccount") == wallet]
            for c in own:
                r = c["rawTokenAmount"]
                amt = int(r["tokenAmount"]) / 10 ** int(r["decimals"])
                deltas[c["mint"]] = deltas.get(c["mint"], 0.0) + amt
                seen = True
            if own and a.get("account") != wallet:
                wsol = sum(int(c["rawTokenAmount"]["tokenAmount"]) for c in own if c["mint"] == SOL)
                rent += a.get("nativeBalanceChange", 0) - wsol
        if not seen:
            return None
        sol = (native + fee + rent) / LAMPORTS + deltas.pop(SOL, 0.0)
    else:                                                                     # transfers only
        mine = set()
        for t in tx.get("tokenTransfers") or []:
            amt = float(t.get("tokenAmount") or 0)
            if not amt and t.get("rawTokenAmount") is not None:
                amt = int(t["rawTokenAmount"]) / 10 ** int(t.get("decimals") or 0)
            if t.get("toUserAccount") == wallet:
                deltas[t["mint"]] = deltas.get(t["mint"], 0.0) + amt
                mine.add(t.get("toTokenAccount"))
            if t.get("fromUserAccount") == wallet:
                deltas[t["mint"]] = deltas.get(t["mint"], 0.0) - amt
                mine.add(t.get("fromTokenAccount"))
        native = 0
        for n in tx.get("nativeTransfers") or []:
            if n.get("toUserAccount") in mine or n.get("fromUserAccount") in mine:
                continue                                                      # (un)wrapping into own wSOL account
            if n.get("toUserAccount") == wallet:
                native += n["amount"]
            if n.get("fromUserAccount") == wallet:
                native -= n["amount"]
        if not deltas and not native:
            return None
        sol = native / LAMPORTS + deltas.pop(SOL, 0.0)
    return tx.get("signature"), tx.get("timestamp"), tx.get("slot"), deltas, sol


def infer_swaps(sig, block_time, slot, deltas: dict, sol: float, wallet: str, label: str = "",
                network: str = "solana", quotes: dict | None = None, source: str = "") -> list[dict]:
    """Token legs vs one quote leg -> buy/sell rows. Rules:
      * quote = a stable (USDC/USDT) or SOL leg with the opposite sign of the token legs;
        stables win over SOL (a SOL change next to a USDC swap is tips/fees). SOL legs under
        MIN_SOL_LEG are ignored.
      * several tokens on the same side share one quote leg: quote_amount is unknown (NaN).
      * token-for-token swaps (no quote leg): a sell of the outgoing token and a buy of the
        incoming one, each quoted in the other token (no USD value).
      * airdrops / transfers (token in, nothing out) are not swaps and are dropped."""
    quotes = quotes if quotes is not None else QUOTES
    qd = {m: v for m, v in deltas.items() if m in quotes and v}
    if network == "solana" and abs(sol) >= MIN_SOL_LEG:
        qd[SOL] = qd.get(SOL, 0.0) + sol
    toks = {m: v for m, v in deltas.items() if m not in quotes and v}
    if not toks:
        return []
    base = {"signature": sig, "block_time": block_time, "slot": slot, "network": network, "wallet": wallet,
            "label": label, "source": source, "n_tokens": len(toks)}
    rows = []
    ups = {m: v for m, v in toks.items() if v > 0}
    downs = {m: v for m, v in toks.items() if v < 0}
    for side, legs, qsign in (("buy", ups, -1), ("sell", downs, 1)):
        if not legs:
            continue
        cands = {m: v for m, v in qd.items() if np.sign(v) == qsign}
        stable = [m for m in cands if quotes.get(m) in ("USDC", "USDT", "DAI")]
        q = stable[0] if stable else (max(cands, key=lambda m: abs(cands[m])) if cands else None)
        if q is None:
            other = downs if side == "buy" else ups
            if len(legs) == 1 and len(other) == 1:                           # token-for-token
                (m, v), (om, ov) = next(iter(legs.items())), next(iter(other.items()))
                rows.append({**base, "side": side, "mint": m, "token_amount": abs(v), "quote_mint": om,
                             "quote_symbol": None, "quote_amount": abs(ov), "price_in_quote": abs(ov) / abs(v)})
            continue
        qamt = abs(cands[q])
        for m, v in legs.items():
            qa = qamt if len(legs) == 1 else np.nan
            rows.append({**base, "side": side, "mint": m, "token_amount": abs(v), "quote_mint": q,
                         "quote_symbol": quotes[q], "quote_amount": qa, "price_in_quote": qa / abs(v)})
    return rows


def parse_rpc(tx: dict, wallet: str, label: str = "") -> list[dict]:
    d = deltas_rpc(tx, wallet)
    return infer_swaps(*d, wallet=wallet, label=label, source="rpc") if d else []


def parse_helius(tx: dict, wallet: str, label: str = "") -> list[dict]:
    d = deltas_helius(tx, wallet)
    return infer_swaps(*d, wallet=wallet, label=label, source="helius") if d else []


# ------------------------------------------------------------------ SOL/USD and frame finishing
def _bars_files(asset_class, symbol, base=None):
    p = (base or config.BARS) / f"asset_class={asset_class}" / f"symbol={symbol}"
    return sorted(p.glob("*.parquet")) if p.exists() else []


def sol_usd(ts: pd.Series) -> pd.Series:
    """SOL/USD at each ts: close of the last bar that ENDED before ts (no look-ahead).
    Lake Binance SOLUSDT 1m first, else stored Raydium SOL/USDC hourly bars."""
    ts = pd.to_datetime(ts)
    out = pd.Series(np.nan, index=ts.index)
    for files, lag in ((_bars_files("crypto", "SOLUSDT"), "1min"),
                       (_bars_files("dex", f"solana_{SOL_USDC_POOL}", BARS_1H), "1h")):
        need = out.isna() & ts.notna()
        if not files or not need.any():
            continue
        b = pd.concat(pd.read_parquet(f, columns=["close"]) for f in files).sort_index()
        b = b[~b.index.duplicated(keep="last")]
        known = pd.DataFrame({"t": b.index + pd.Timedelta(lag), "px": b["close"].values}).sort_values("t")
        q = pd.DataFrame({"t": ts[need].dt.tz_convert(known["t"].dt.tz), "i": ts[need].index}).sort_values("t")
        m = pd.merge_asof(q, known, on="t", direction="backward", tolerance=pd.Timedelta("1D"))
        out.loc[m["i"].values] = m["px"].values
    return out


def _finish(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=SWAP_COLS)
    df["block_time"] = pd.to_datetime(pd.to_numeric(df["block_time"]), unit="s", utc=True).dt.tz_convert(config.TZ)
    df = _usd(df)
    df["available"] = df["block_time"].dt.tz_localize(None).astype("datetime64[ns]")
    for c in SWAP_COLS:
        if c not in df:
            df[c] = np.nan
    return df[SWAP_COLS]


def _usd(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    qs = df["quote_symbol"].astype(object)
    usd = pd.Series(np.where(qs.isin(["USDC", "USDT", "DAI"]), df["quote_amount"], np.nan), index=df.index, dtype=float)
    is_sol = (qs == "SOL") & df["quote_amount"].notna()
    if is_sol.any():
        usd[is_sol] = df.loc[is_sol, "quote_amount"].astype(float) * sol_usd(df.loc[is_sol, "block_time"]).values
    df["usd_value"] = df.get("usd_value", pd.Series(np.nan, index=df.index)).astype(float).fillna(usd)
    df["price_usd"] = df["usd_value"] / df["token_amount"]
    return df


# ------------------------------------------------------------------ fetchers
def _state() -> pd.DataFrame:
    return pd.read_parquet(STATE) if STATE.exists() else pd.DataFrame(columns=["wallet", "source", "newest_sig", "newest_time"])


def _set_state(wallet, source, sig, t):
    store.upsert(STATE, pd.DataFrame([{"wallet": wallet, "source": source, "newest_sig": sig, "newest_time": int(t),
                                       "updated_at": _now()}]), ["wallet", "source"])


def helius_wallet(address, label, key, since_unix, max_pages=20, tx_type=None) -> list[dict]:
    """Forward (oldest-first) pages from max(since, last stored block time)."""
    tx_type = tx_type if tx_type is not None else os.environ.get("HELIUS_TYPE", "SWAP")
    st = _state()
    mine = st[(st["wallet"] == address) & (st["source"] == "helius")]
    start = max(int(since_unix), int(mine["newest_time"].max()) if len(mine) else 0)
    params = {"api-key": key, "limit": 100, "sort-order": "asc", "gte-time": start,
              "token-accounts": "balanceChanged", "commitment": "finalized"}
    if tx_type:
        params["type"] = tx_type
    rows, newest, after = [], None, None
    for _ in range(max_pages):
        p = dict(params, **({"after-signature": after} if after else {}))
        status, body = _request("GET", f"{HELIUS}/v0/addresses/{address}/transactions", params=p, min_interval=0.2)
        if isinstance(body, dict) and body.get("error"):
            msg = str(body["error"])
            m = re.search(r"([1-9A-HJ-NP-Za-km-z]{80,90})", msg)          # "...continue search ... signature <sig>"
            if m and "search period" in msg.lower():
                after = m.group(1)
                continue
            if status in (401, 403):
                raise SystemExit(f"Helius refused the key: {_redact(msg)[:200]}")
            print(f"  {label}: helius error {status}: {_redact(msg)[:200]}")
            break
        if not isinstance(body, list) or not body:
            break
        for tx in body:
            rows += parse_helius(tx, address, label)
        newest = body[-1]
        after = newest.get("signature")
        if len(body) < 100:
            break
    if newest is not None:
        _set_state(address, "helius", newest.get("signature"), newest.get("timestamp") or start)
    return rows


def rpc_wallet(address, label, since_unix, max_tx=300, max_sig_pages=50) -> list[dict]:
    """Public RPC fallback: list signatures newer than the last processed one (or since),
    then fetch and parse the OLDEST `max_tx` of them, so a capped run leaves no gap."""
    st = _state()
    mine = st[(st["wallet"] == address) & (st["source"] == "rpc")]
    until = mine["newest_sig"].iloc[-1] if len(mine) else None
    sigs, before = [], None
    for _ in range(max_sig_pages):
        opt = {"limit": 1000, "commitment": "finalized"}
        if before:
            opt["before"] = before
        if until:
            opt["until"] = until
        page = _rpc("getSignaturesForAddress", [address, opt]) or []
        sigs += [s for s in page if (s.get("blockTime") or 0) >= since_unix]
        if len(page) < 1000 or (page and (page[-1].get("blockTime") or 0) < since_unix):
            break
        before = page[-1]["signature"]
    else:
        print(f"  WARNING {label}: more than {max_sig_pages * 1000} signatures since start; older ones skipped")
    sigs = sorted(sigs, key=lambda s: (s.get("slot") or 0, s.get("blockTime") or 0))   # oldest first
    todo = sigs[:max_tx]
    if len(sigs) > max_tx:
        print(f"  {label}: {len(sigs)} new signatures, processing the oldest {max_tx} (rerun to continue)")
    rows, last = [], None
    for s in todo:
        last = s
        if s.get("err") is not None:
            continue
        try:
            tx = _rpc("getTransaction", [s["signature"], {"encoding": "jsonParsed", "commitment": "finalized",
                                                          "maxSupportedTransactionVersion": 1}])
        except RpcError as e:
            if "maxSupportedTransactionVersion" in str(e) or "-32602" in str(e):
                tx = _rpc("getTransaction", [s["signature"], {"encoding": "jsonParsed", "commitment": "finalized",
                                                              "maxSupportedTransactionVersion": 0}])
            else:
                print(f"  {label}: {str(e)[:160]}")
                last = None if last is s else last
                break                      # stop here; the next run resumes from the last good one
        if tx:
            rows += parse_rpc(tx, address, label)
    if last is not None:
        _set_state(address, "rpc", last["signature"], last.get("blockTime") or 0)
    return rows


def swaps(source="auto", since=None, max_tx=300, max_pages=20, wallets_csv=None) -> int:
    w = load_wallets(wallets_csv)
    w = w[w["chain"] == "solana"]
    if w.empty:
        raise SystemExit(f"No Solana wallets in {wallets_csv or WALLETS}: add public, labeled addresses "
                         "(address,label,source_url) and rerun.")
    key = os.environ.get("HELIUS_API_KEY")
    if source == "helius" and not key:
        raise SystemExit("Set HELIUS_API_KEY (free tier at https://dashboard.helius.dev) or use --source rpc")
    use = "helius" if (key and source in ("auto", "helius")) else "rpc"
    if use == "rpc" and source == "auto":
        print("  HELIUS_API_KEY not set: using the public Solana RPC fallback (slow, capped per run)")
    since_ts = pd.Timestamp(since or (_now() - pd.Timedelta(days=30 if use == "rpc" else 180)))
    since_unix = int((since_ts.tz_localize("UTC") if since_ts.tz is None else since_ts).timestamp())
    total = 0
    for _, r in w.iterrows():
        rows = (helius_wallet(r["address"], r["label"], key, since_unix, max_pages) if use == "helius"
                else rpc_wallet(r["address"], r["label"], since_unix, max_tx))
        df = _finish(rows)
        if len(df):
            store.upsert(SWAPS, df, SWAP_KEYS, sort=["block_time", "signature"])
        total += len(df)
        print(f"  {r['label']}: {len(df)} swap rows ({use})")
    refill_usd()
    return total


def refill_usd(path=SWAPS):
    """Fill usd_value for SOL-quoted rows once SOL/USD bars exist (rows are rewritten in place)."""
    if not path.exists():
        return
    df = pd.read_parquet(path)
    need = df["usd_value"].isna() & (df["quote_symbol"] == "SOL")
    if need.any():
        fixed = _usd(df[need])
        if fixed["usd_value"].notna().any():
            store.upsert(path, fixed[fixed["usd_value"].notna()], SWAP_KEYS, sort=["block_time", "signature"])


# ------------------------------------------------------------------ EVM swaps from Etherscan transfers
def evm_swaps() -> int:
    src = OUT / "wallet_transfers.parquet"
    if not src.exists():
        raise SystemExit("run `python -m lab.data.onchain_dl wallets` first (ETHERSCAN_API_KEY, config/wallets.csv)")
    t = pd.read_parquet(src)
    rows = []
    for (chain, wallet, h), g in t.groupby(["chain", "wallet", "hash"]):
        net = EVM_NET.get(str(chain).lower())
        if not net:
            continue
        g = g.drop_duplicates(["contract", "log_index", "from", "to", "amount"])
        sign = np.where(g["direction"] == "in", 1.0, -1.0)
        d = (pd.Series(sign * g["amount"].values, index=g["contract"].str.lower().values).groupby(level=0).sum())
        quotes = EVM_QUOTES.get(net, {})
        r = infer_swaps(h, int(g["ts"].iloc[0].timestamp()), int(g["block"].iloc[0]), d[d != 0].to_dict(), 0.0,
                        wallet=wallet, label=g["label"].iloc[0], network=net, quotes=quotes, source="etherscan")
        rows += [x for x in r if x["quote_symbol"]]          # only swaps with a visible ERC-20 quote leg
    df = _finish(rows)
    if len(df):
        df["usd_value"] = np.where(df["quote_symbol"].isin(["USDC", "USDT", "DAI"]), df["quote_amount"], np.nan)
        df["price_usd"] = df["usd_value"] / df["token_amount"]
        store.upsert(EVM_SWAPS, df, SWAP_KEYS, sort=["block_time", "signature"])
    print(f"evm: {len(df)} swap rows (WETH-quoted usd_value left NaN)")
    return len(df)


# ------------------------------------------------------------------ GeckoTerminal pools + bars
def _num(x):
    return pd.to_numeric(x, errors="coerce")


def token_pools(network: str, mint: str) -> pd.DataFrame:
    """All pools GeckoTerminal lists for a token (first page, by liquidity), as a snapshot."""
    st, body = _gt(f"/networks/{network}/tokens/{mint}/pools", {"page": 1})
    if st != 200 or not isinstance(body, dict):
        return pd.DataFrame()
    now = _now()
    rows = []
    for rank, p in enumerate(body.get("data", [])):
        a, rel = p["attributes"], p.get("relationships", {})
        rid = lambda k: ((rel.get(k) or {}).get("data") or {}).get("id") or ""
        base, quote = rid("base_token").split("_", 1)[-1], rid("quote_token").split("_", 1)[-1]
        rows.append({"network": network, "mint": mint, "pool": a.get("address"), "rank": rank, "name": a.get("name"),
                     "symbol": (a.get("name") or "").split(" / ")[0] if base == mint else
                     (a.get("name") or "").split(" / ")[-1],
                     "base_mint": base, "quote_mint": quote, "mint_is_base": base == mint, "dex": rid("dex"),
                     "created": pd.to_datetime(a.get("pool_created_at"), utc=True, errors="coerce"),
                     "liquidity_usd": _num(a.get("reserve_in_usd")), "fdv_usd": _num(a.get("fdv_usd")),
                     "vol_24h_usd": _num((a.get("volume_usd") or {}).get("h24")),
                     "price_usd": _num(a.get("base_token_price_usd") if base == mint else a.get("quote_token_price_usd")),
                     "fetched_at": now})
    return pd.DataFrame(rows)


def pools_table() -> pd.DataFrame:
    return pd.read_parquet(POOLS) if POOLS.exists() else pd.DataFrame()


def top_pool(network: str, mint: str, pools: pd.DataFrame | None = None) -> str | None:
    """Most liquid pool for the token in its latest snapshot (survivorship: today's liquidity)."""
    p = pools if pools is not None else pools_table()
    if p.empty:
        return None
    p = p[(p["network"] == network) & (p["mint"] == mint)]
    if p.empty:
        return None
    p = p[(p["fetched_at"] == p["fetched_at"].max()) & (p["pool"].fillna("") != "")]
    if p.empty:
        return None
    p = p.sort_values("liquidity_usd", ascending=False, na_position="last")
    return p["pool"].iloc[0]


def ensure_pools(pairs, max_age_days=7) -> pd.DataFrame:
    """Snapshot pools for (network, mint) pairs not snapshotted in the last max_age_days."""
    have = pools_table()
    new = []
    for net, mint in pairs:
        if len(have):
            h = have[(have["network"] == net) & (have["mint"] == mint)]
            if len(h) and h["fetched_at"].max() > _now() - pd.Timedelta(days=max_age_days):
                continue
        df = token_pools(net, mint)
        if df.empty:                     # remember "no pool" too, so dead tokens aren't re-queried every run
            df = pd.DataFrame([{"network": net, "mint": mint, "pool": "", "rank": -1, "fetched_at": _now()}])
        new.append(df)
    if new:
        df = pd.concat(new, ignore_index=True)
        df["fetched_date"] = df["fetched_at"].dt.tz_convert(None).dt.normalize()
        have = store.upsert(POOLS, df, ["network", "mint", "pool", "fetched_date"], sort=["network", "mint", "fetched_at"])
    return have


TF_SEC = {"minute": 60, "hour": 3600, "day": 86400}


def gt_ohlcv(network, pool, tf, start: pd.Timestamp, end: pd.Timestamp, token=None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Candles with open time in [start, end), paged backward. Returns (bars, covered_from):
    covered_from > start when the 180-day public limit (HTTP 401) cut the history."""
    before, frames, covered_from = int(end.timestamp()), [], start
    now = _now().timestamp()
    while True:
        params = {"aggregate": 1, "limit": 1000, "before_timestamp": before, "currency": "usd"}
        if token:
            params["token"] = token
        st, body = _gt(f"/networks/{network}/pools/{pool}/ohlcv/{tf}", params)
        if st == 401 or (isinstance(body, dict) and body.get("errors")):
            covered_from = pd.Timestamp(before, unit="s", tz="UTC")       # nothing older is reachable
            break
        if st != 200 or not isinstance(body, dict):
            raise RuntimeError(f"geckoterminal ohlcv {network}/{pool} {tf}: HTTP {st}")
        lst = ((body.get("data") or {}).get("attributes") or {}).get("ohlcv_list") or []
        if not lst:
            break
        o = pd.DataFrame(lst, columns=["t", "open", "high", "low", "close", "volume"])
        frames.append(o)
        oldest = int(o["t"].min())
        if oldest <= start.timestamp() or len(lst) < 1000 or oldest >= before:
            break
        before = oldest
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"]), covered_from
    o = pd.concat(frames).drop_duplicates("t")
    o = o[(o["t"] >= start.timestamp()) & (o["t"] < end.timestamp()) & (o["t"] + TF_SEC[tf] <= now)]   # complete candles
    idx = pd.DatetimeIndex(pd.to_datetime(o["t"].astype("int64"), unit="s", utc=True)).tz_convert(config.TZ)
    out = o[["open", "high", "low", "close", "volume"]].astype(float).set_axis(idx).sort_index()
    out.index.name = "ts"
    return out, covered_from


def _merge_year_files(base, symbol, bars: pd.DataFrame):
    if bars.empty:
        return
    d = base / "asset_class=dex" / f"symbol={symbol}"
    d.mkdir(parents=True, exist_ok=True)
    for y, chunk in bars.groupby(bars.index.year):
        path = d / f"{y}.parquet"
        if path.exists() and path.stat().st_size > 0:
            chunk = pd.concat([pd.read_parquet(path), chunk])
        chunk = chunk[~chunk.index.duplicated(keep="last")].sort_index()
        chunk.to_parquet(path)


def coverage() -> pd.DataFrame:
    return pd.read_parquet(COVER) if COVER.exists() else pd.DataFrame(columns=["network", "pool", "tf", "start", "end"])


def uncovered(cov: pd.DataFrame, network, pool, tf, start, end) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Parts of [start, end) not inside any fetched window and at least one candle long."""
    c = cov[(cov["network"] == network) & (cov["pool"] == pool) & (cov["tf"] == tf)].sort_values("start")
    gaps, cur = [], start
    for s, e in zip(c["start"], c["end"]):
        if e <= cur:
            continue
        if s > cur:
            gaps.append((cur, min(s, end)))
        cur = max(cur, e)
        if cur >= end:
            break
    if cur < end:
        gaps.append((cur, end))
    return [(a, b) for a, b in gaps if b - a >= pd.Timedelta(seconds=TF_SEC.get(tf, 60))]


def fetch_bars(network, pool, tf, start, end, token=None, cov=None) -> int:
    """Fetch and store the uncovered parts of [start, end) for one pool; record coverage."""
    cov = coverage() if cov is None else cov
    now = _now().floor("min")
    utc = lambda x: (pd.Timestamp(x).tz_localize(config.TZ) if pd.Timestamp(x).tz is None else pd.Timestamp(x)).tz_convert("UTC")
    end = min(utc(end), now)
    start = max(utc(start), now - pd.Timedelta(days=180) + pd.Timedelta(hours=1))   # public API limit
    n = 0
    sym = f"{network}_{pool}"
    for a, b in uncovered(cov, network, pool, tf, start, end):
        bars, covered_from = gt_ohlcv(network, pool, tf, a, b, token)
        if tf == "minute":
            _merge_year_files(config.BARS, sym, bars)
        elif tf == "hour":
            _merge_year_files(BARS_1H, sym, bars)
        # coverage ends at the last COMPLETE candle boundary we asked for
        done_to = min(b, now.floor({"minute": "min", "hour": "h", "day": "D"}[tf]))
        lo = max(a, covered_from)
        if done_to > lo:
            store.upsert(COVER, pd.DataFrame([{"network": network, "pool": pool, "tf": tf, "start": lo, "end": done_to,
                                               "n_bars": len(bars), "fetched_at": now}]),
                         ["network", "pool", "tf", "start"])
        n += len(bars)
    if tf == "hour":
        build_daily(network, pool)
    return n


def build_daily(network, pool):
    """Daily bars (day D = 16:00 D-1 .. 16:00 D New York, like crypto) from stored hourly
    bars; only days whose whole window lies inside fetched hourly coverage."""
    files = _bars_files("dex", f"{network}_{pool}", BARS_1H)
    if not files:
        return
    h = pd.concat(pd.read_parquet(f) for f in files).sort_index()
    h = h[~h.index.duplicated(keep="last")]
    key = (h.index - pd.Timedelta(hours=16)).normalize().tz_localize(None) + pd.Timedelta(days=1)
    g = h.groupby(key)
    d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "volume": g["volume"].sum()})
    c = coverage()
    c = c[(c["network"] == network) & (c["pool"] == pool) & (c["tf"] == "hour")]
    ok = []
    for day in d.index:
        w0 = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=16)).tz_localize(config.TZ)
        w1 = w0 + pd.Timedelta(days=1)
        ok.append(bool(((c["start"] <= w0) & (c["end"] >= w1)).any()))
    d = d[ok]
    if d.empty:
        return
    d.index.name = "date"
    d = d.reset_index()
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[ns]")
    d["symbol"] = f"{network}_{pool}"
    d["network"], d["pool"] = network, pool
    out = config.DAILY / "asset_class=dex"
    out.mkdir(parents=True, exist_ok=True)
    for y, chunk in d.groupby(d["date"].dt.year):
        store.upsert(out / f"{y}.parquet", chunk, ["date", "symbol"], sort=["symbol", "date"])


def trade_windows(times: pd.Series, before="30min", after="4D", gap="3D") -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    t = pd.to_datetime(times).sort_values()
    if t.empty:
        return []
    out, s, e = [], t.iloc[0], t.iloc[0]
    for x in t.iloc[1:]:
        if x - e > pd.Timedelta(gap):
            out.append((s, e))
            s = x
        e = x
    out.append((s, e))
    return [(a - pd.Timedelta(before), b + pd.Timedelta(after)) for a, b in out]


def all_swaps() -> pd.DataFrame:
    fr = [pd.read_parquet(p) for p in (SWAPS, EVM_SWAPS) if p.exists()]
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame(columns=SWAP_COLS)


def prices(max_pools=60, minute=True, hour=True) -> int:
    sw = all_swaps()
    if sw.empty:
        raise SystemExit("no wallet swaps yet: run `swaps` (and/or `evm`) first")
    sw = sw[sw["mint"].notna()]
    last = sw.groupby(["network", "mint"])["block_time"].max().sort_values(ascending=False)
    pairs = list(last.index[:max_pools])                                     # most recently traded first
    pools = ensure_pools(pairs)
    cov = coverage()
    n = 0
    for net, mint in pairs:
        pool = top_pool(net, mint, pools)
        if not pool:
            print(f"  {net}/{mint[:8]}: no pool on GeckoTerminal (dead, or never listed)")
            continue
        t = sw[(sw["network"] == net) & (sw["mint"] == mint)]["block_time"]
        try:
            if minute:
                for a, b in trade_windows(t):
                    n += fetch_bars(net, pool, "minute", a, b, token=mint, cov=cov)
            if hour:
                n += fetch_bars(net, pool, "hour", t.min() - pd.Timedelta(days=2), _now(),
                                token=mint, cov=cov)
        except Exception as e:
            print(f"  {net}/{pool[:8]}: {str(e)[:160]}")
        cov = coverage()
    if (sw["network"] == "solana").any() and not _bars_files("crypto", "SOLUSDT"):
        try:
            fetch_bars("solana", SOL_USDC_POOL, "hour", sw["block_time"].min() - pd.Timedelta(days=1),
                       _now(), token=SOL)
        except Exception as e:
            print(f"  SOL/USD hourly: {str(e)[:160]}")
        refill_usd()
    print(f"prices: {len(pairs)} tokens, {n:,} new bars")
    return n


def meme_universe(network="solana") -> pd.DataFrame:
    p = OUT / "meme_snapshots.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["network", "pool", "snapshot", "created", "liquidity_usd", "dex"])
    s = pd.read_parquet(p, columns=["snapshot", "network", "list", "pool", "created", "liquidity_usd", "dex"])
    return s[s["network"] == network]


def placebo_prefetch(wallet, per_buy=3, hold="4D", seed=0) -> int:
    """Fetch minute bars for `per_buy` random meme pools seen in the 7 days before each buy."""
    sw = all_swaps()
    sw = sw[((sw["wallet"] == wallet) | (sw["label"] == wallet)) & (sw["side"] == "buy")]
    if sw.empty:
        raise SystemExit(f"no buys for {wallet}")
    rng = np.random.default_rng(seed)
    cov, n = coverage(), 0
    for net, g in sw.groupby("network"):
        u = meme_universe(net)
        if u.empty:
            raise SystemExit("meme_snapshots is empty: run `python -m lab.data.onchain_dl memes` daily first")
        su = pd.to_datetime(u["snapshot"], utc=True)
        for ts in g["block_time"]:
            t = ts.tz_convert("UTC")
            c = u[(su <= t) & (su > t - pd.Timedelta(days=7))]["pool"].drop_duplicates()
            for pool in rng.permutation(c.values)[:per_buy]:
                try:
                    n += fetch_bars(net, pool, "minute", ts - pd.Timedelta("30min"), ts + pd.Timedelta(hold), cov=cov)
                except Exception as e:
                    print(f"  {pool[:8]}: {str(e)[:120]}")
            cov = coverage()
    print(f"placebo: {n:,} bars")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["swaps", "evm", "prices", "placebo"])
    ap.add_argument("--source", default="auto", choices=["auto", "helius", "rpc"])
    ap.add_argument("--since")
    ap.add_argument("--max-tx", type=int, default=300)
    ap.add_argument("--max-pages", type=int, default=20)
    ap.add_argument("--max-pools", type=int, default=60)
    ap.add_argument("--wallet")
    ap.add_argument("--per-buy", type=int, default=3)
    a = ap.parse_args()
    if a.what == "swaps":
        swaps(a.source, a.since, a.max_tx, a.max_pages)
    elif a.what == "evm":
        evm_swaps()
    elif a.what == "prices":
        prices(a.max_pools)
    else:
        if not a.wallet:
            raise SystemExit("--wallet required")
        placebo_prefetch(a.wallet, a.per_buy)


if __name__ == "__main__":
    main()
