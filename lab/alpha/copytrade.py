"""Copy-trade a public wallet: buy what it buys (late, at a worse price), sell when it sells.

    from lab.alpha import copytrade, streams
    tr = copytrade.copy_trades("orangie", latency_s=5, exit="mirror")
    copytrade.wallet_stats("orangie")["summary"]
    streams.evaluate_trades("copy_orangie", copytrade.copy_trades,
                            params={"wallet": "orangie", "exit": "hold_minutes", "hold_minutes": 60},
                            space={"latency_s": [5, 30]}, holdout="2026-09-01")

Data: lab.data.solana_dl (`swaps`, `prices`, and `placebo` for the placebo universe).

Rules (trade-stream contract of lab.alpha.streams; one row per copied BUY):
  * entry: the open of the first 1-minute bar starting at or after wallet_buy_ts + latency_s.
    Minute bars are sparse; if the next candle is more than `dead_gap_minutes` away and the
    window was downloaded, the token is treated as dead at entry: we bought, nothing to sell
    into -> ret = -1 + dead_recovery. If the window was never downloaded the trade is skipped
    (counted in `.attrs["skipped"]`), never guessed.
  * size: min(max_position_usd, the wallet's own USD size when known).
  * exit="mirror": when the wallet sells a fraction f of its holdings of the token (holdings
    tracked from its recorded buys/sells; sells beyond what we saw it buy count as f = 1), we
    sell f of what is left, at the first bar after wallet_sell_ts + latency_s. Whatever is
    still held after `max_hold_minutes` is sold then (forced_exit). Partial exits are folded
    into one row: gross_ret uses the weighted average exit price.
    exit="hold_minutes": sell everything at the first bar after entry + hold_minutes.
  * dead exits: no candle within dead_gap_minutes after the exit time (inside a downloaded
    window) -> exit at dead_recovery x last close (default 0: total loss).
  * costs (venue dex): per side fee + MEV/priority + gas + impact 2n/L with L = pool liquidity
    snapshot at/before the buy (liq_lookahead=True when only a later snapshot exists).
    ret = (1-c_in) * (exit/entry) * (1-c_out) - 1, cost = gross_ret - ret.
  * placebo_seed (placebo="token", default): same buy times, same count, same holding times,
    random pools from meme_snapshots (new/trending lists) seen in the 7 days before each buy;
    only pools whose minute bars cover the trade window qualify (prefetch them with
    `python -m lab.data.solana_dl placebo --wallet ...`). placebo="time": same tokens at random
    times inside their downloaded windows.

Caveats you must state with any result: a wallet chosen BECAUSE it is famous for profits is
selected on outcomes; only trades after the date it became public (its source_url) are a fair
test (use start=). Survivorship: pools that no longer exist have no bars (their trades are
skipped as no-data unless a window was downloaded while they lived). Rugs, liquidity vanishing
and MEV are why costs are large.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from lab import config
from lab.alpha.venues import dex as V
from lab.data import solana_dl as S


def load_swaps(wallet: str) -> pd.DataFrame:
    sw = S.all_swaps()
    if sw.empty:
        return sw
    sw = sw[((sw["wallet"] == wallet) | (sw["label"] == wallet)) & sw["side"].isin(["buy", "sell"]) & sw["mint"].notna()]
    return sw.sort_values(["block_time", "signature"]).reset_index(drop=True)


class _Pool:
    """Minute bars + downloaded-window coverage for one pool."""

    def __init__(self, net, pool, cov):
        self.net, self.pool = net, pool
        self.bars = V.minute_bars(net, pool)
        c = cov[(cov["network"] == net) & (cov["pool"] == pool) & (cov["tf"] == "minute")] if len(cov) else cov
        iv = sorted((pd.Timestamp(s).tz_convert(config.TZ), pd.Timestamp(e).tz_convert(config.TZ))
                    for s, e in zip(c.get("start", []), c.get("end", [])))
        self.cov = []
        for s, e in iv:                                          # merge touching/overlapping windows
            if self.cov and s <= self.cov[-1][1]:
                self.cov[-1] = (self.cov[-1][0], max(self.cov[-1][1], e))
            else:
                self.cov.append((s, e))
        self.ts = self.bars.index

    def covered(self, a, b) -> bool:
        return any(s <= a and e >= b for s, e in self.cov)

    def first_at_or_after(self, t, gap):
        i = self.ts.searchsorted(t, side="left")
        if i < len(self.ts) and self.ts[i] - t <= gap:
            return self.ts[i], float(self.bars["open"].iloc[i])
        return None

    def last_close_before(self, t):
        i = self.ts.searchsorted(t, side="left") - 1
        return float(self.bars["close"].iloc[i]) if i >= 0 else np.nan


def _price_at(px: _Pool, t, gap, recovery):
    """(fill ts, price, dead) or None when the window was not downloaded."""
    r = px.first_at_or_after(t, gap)
    if r:
        return r[0], r[1], False
    if px.covered(t, t + gap):
        last = px.last_close_before(t)
        return t + gap, (0.0 if np.isnan(last) else last * recovery), True
    return None


def _one(px: _Pool, signal_ts, latency, notional, tranches, gap, recovery, li):
    """Simulate one copied buy. tranches: [(target exit ts, weight)], weights sum to 1.
    Returns (row dict, None) or (None, skip reason)."""
    t0 = signal_ts + latency
    e = px.first_at_or_after(t0, gap)
    if e is None:
        if not px.covered(t0, t0 + gap):
            return None, "entry_no_data"
        entry_ts, entry_px, dead_entry = t0, np.nan, True
    else:
        entry_ts, entry_px, dead_entry = e[0], e[1], False
    c_in = V.side_cost(px.net, notional, li["liquidity_usd"], li["dex"])
    if dead_entry:
        gross, exit_ts, dead, n_exits, forced = -1.0 + 0.0, entry_ts + gap, True, 0, False
        c_out = 0.0
    else:
        val, exit_ts, dead, c_out_w = 0.0, entry_ts, False, 0.0
        forced = any(f for _, _, f in tranches)
        for te, w, _ in tranches:
            te = max(te, entry_ts + pd.Timedelta(minutes=1))          # can't sell in the bar we bought
            r = _price_at(px, te, gap, recovery)
            if r is None:
                return None, "exit_no_data"
            fill_ts, p, d = r
            dead |= d
            val += w * p
            exit_ts = max(exit_ts, fill_ts)
            ex_notional = max(notional * w * p / entry_px, 1.0)
            c_out_w += w * (p / entry_px) * V.side_cost(px.net, ex_notional, li["liquidity_usd"], li["dex"])
        gross = val / entry_px - 1.0
        rel = val / entry_px
        c_out = c_out_w / rel if rel > 0 else 0.0
        n_exits = len(tranches)
    net = (1 - c_in) * (1 + gross) * (1 - c_out) - 1 if gross > -1 else -1.0
    net = max(net, -1.0)
    return {"entry_ts": entry_ts, "exit_ts": exit_ts, "asset": f"dex:{px.net}/{px.pool}", "direction": 1,
            "gross_ret": gross, "cost": gross - net, "ret": net, "signal_ts": signal_ts, "entry_px": entry_px,
            "notional_usd": notional, "liquidity_usd": li["liquidity_usd"], "liq_lookahead": li["lookahead"],
            "dex": li["dex"], "dead": bool(dead), "forced_exit": bool(forced), "n_exits": n_exits,
            "entry_delay_s": (entry_ts - signal_ts).total_seconds(),
            "hold_minutes": (exit_ts - entry_ts).total_seconds() / 60}, None


def _lots(sw_mint: pd.DataFrame, exit, hold_minutes, max_hold, latency):
    """Per wallet buy: (signal ts, wallet usd size, [(exit target, weight, forced)])."""
    lots, holdings = [], 0.0
    for r in sw_mint.itertuples():
        if r.side == "buy":
            holdings += r.token_amount
            lots.append({"ts": r.block_time, "usd": r.usd_value, "rem": 1.0, "tr": []})
        elif exit == "mirror":
            f = 1.0 if holdings <= 0 else min(1.0, r.token_amount / holdings)
            holdings = max(0.0, holdings - r.token_amount)
            for lot in lots:
                if lot["rem"] <= 1e-9:
                    continue
                te = r.block_time + latency
                if te - lot["ts"] > max_hold:
                    continue                                             # forced exit already happened
                w = lot["rem"] * (1.0 if f >= 0.999 else f)
                lot["tr"].append((te, w, False))
                lot["rem"] -= w
    for lot in lots:
        if exit == "hold_minutes":
            lot["tr"] = [(lot["ts"] + latency + pd.Timedelta(minutes=hold_minutes), 1.0, False)]
        elif lot["rem"] > 1e-9:
            lot["tr"].append((lot["ts"] + latency + max_hold, lot["rem"], True))
    return lots


def copy_trades(wallet: str, latency_s: float = 5, exit: str = "mirror", hold_minutes: float | None = None,
                max_position_usd: float = 1_000, placebo_seed: int | None = None, placebo: str = "token",
                max_hold_minutes: float = 2 * 1440, dead_gap_minutes: float = 1440, dead_recovery: float = 0.0,
                start=None, end=None) -> pd.DataFrame:
    if exit not in ("mirror", "hold_minutes"):
        raise ValueError("exit must be 'mirror' or 'hold_minutes'")
    if exit == "hold_minutes" and not hold_minutes:
        raise ValueError("exit='hold_minutes' needs hold_minutes")
    sw = load_swaps(wallet)
    skipped = Counter()
    cols = ["entry_ts", "exit_ts", "asset", "direction", "gross_ret", "cost", "ret"]
    if sw.empty:
        out = pd.DataFrame(columns=cols)
        out.attrs["skipped"] = {"no_swaps": 1}
        return out
    latency, gap = pd.Timedelta(seconds=latency_s), pd.Timedelta(minutes=dead_gap_minutes)
    max_hold = pd.Timedelta(minutes=max_hold_minutes)
    pools, cov = S.pools_table(), S.coverage()
    cache: dict[tuple, _Pool] = {}

    def P(net, pool):
        if (net, pool) not in cache:
            cache[(net, pool)] = _Pool(net, pool, cov)
        return cache[(net, pool)]

    rng = np.random.default_rng(placebo_seed) if placebo_seed is not None else None
    universe = _universe(cov) if rng is not None and placebo == "token" else None
    rows = []
    for (net, mint), g in sw.groupby(["network", "mint"], sort=False):
        pool = S.top_pool(net, mint, pools) if len(pools) else None
        if not pool:
            skipped["no_pool"] += int((g["side"] == "buy").sum())
            continue
        for lot in _lots(g, exit, hold_minutes, max_hold, latency):
            ts = lot["ts"]
            if (start is not None and ts < V._ts(start)) or (end is not None and ts >= V._ts(end)):
                continue
            notional = max_position_usd
            if lot["usd"] == lot["usd"] and lot["usd"] and lot["usd"] > 0:
                notional = min(max_position_usd, float(lot["usd"]))
            tranches = [(te, w / sum(x[1] for x in lot["tr"]), f) for te, w, f in lot["tr"]]
            px, sig_ts = P(net, pool), ts
            if rng is not None:
                hold = max(te for te, _, _ in tranches) - (ts + latency)
                pick = (_pick_token(rng, universe, net, pool, ts, latency, hold, gap, P) if placebo == "token"
                        else _pick_time(rng, px, latency, hold, gap))
                if pick is None:
                    skipped["placebo_unmatched"] += 1
                    continue
                px, sig_ts = pick
                tranches = [(sig_ts + latency + hold, 1.0, False)]
            li = V.liquidity_info(px.net, px.pool, sig_ts)
            row, why = _one(px, sig_ts, latency, notional, tranches, gap, dead_recovery, li)
            if row is None:
                skipped[why] += 1
                continue
            rows.append({**row, "wallet": wallet, "mint": mint if rng is None else None, "real_mint": mint,
                         "placebo": rng is not None})
    out = pd.DataFrame(rows, columns=None if rows else cols)
    if len(out):
        out = out.sort_values("entry_ts").reset_index(drop=True)
    out.attrs["skipped"] = dict(skipped)
    return out


def _universe(cov) -> pd.DataFrame:
    """Memecoin pools the wallet could have seen: meme_snapshots (snapshot time, pool). Falls
    back to every pool with downloaded minute bars (biased: those are other wallets' picks)."""
    frames = []
    for net in ("solana", "base", "eth", "bsc"):
        u = S.meme_universe(net)
        if len(u):
            frames.append(u[["network", "pool", "snapshot", "created"]])
    if frames:
        u = pd.concat(frames, ignore_index=True)
        u["snapshot"] = pd.to_datetime(u["snapshot"], utc=True)
        u["created"] = pd.to_datetime(u["created"], utc=True)
        u.attrs["kind"] = "meme_snapshots"
        return u
    c = cov[cov["tf"] == "minute"] if len(cov) else cov
    u = pd.DataFrame({"network": c.get("network", []), "pool": c.get("pool", []),
                      "snapshot": pd.to_datetime(c.get("start", []), utc=True), "created": pd.NaT})
    u.attrs["kind"] = "lake_pools"
    return u


def _pick_token(rng, u, net, real_pool, ts, latency, hold, gap, P, tries=30):
    if u is None or u.empty:
        return None
    t = ts.tz_convert("UTC")
    if u.attrs.get("kind") == "meme_snapshots":
        c = u[(u["network"] == net) & (u["snapshot"] <= t) & (u["snapshot"] > t - pd.Timedelta(days=7))
              & (u["created"].isna() | (u["created"] <= t)) & (u["pool"] != real_pool)]
    else:
        c = u[(u["network"] == net) & (u["pool"] != real_pool)]
    cands = c["pool"].drop_duplicates().values
    for pool in rng.permutation(cands)[:tries]:
        px = P(net, pool)
        if px.covered(ts + latency, ts + latency + hold + gap):
            return px, ts
    return None


def _pick_time(rng, px, latency, hold, gap):
    need = latency + hold + gap
    iv = [(s, e) for s, e in px.cov if e - s > need]
    if not iv:
        return None
    w = np.array([(e - s - need).total_seconds() for s, e in iv])
    s, e = iv[rng.choice(len(iv), p=w / w.sum())]
    t = s + pd.Timedelta(seconds=float(rng.uniform(0, (e - s - need).total_seconds())))
    return px, t.floor("s")


# ------------------------------------------------------------------ the wallet's own record
def wallet_stats(wallet: str, start=None, end=None) -> dict:
    """The wallet's realized record from its swaps (average-cost per token).
    Returns {"summary": dict, "per_token": DataFrame, "by_month": DataFrame}. Value unit is USD
    when >= 90% of rows have usd_value, else SOL (SOL-quoted rows only). Sells of tokens bought
    before our history starts are only partly matched (unmatched_sell_value)."""
    sw = load_swaps(wallet)
    if start is not None:
        sw = sw[sw["block_time"] >= V._ts(start)]
    if end is not None:
        sw = sw[sw["block_time"] < V._ts(end)]
    if sw.empty:
        return {"summary": {"n_swaps": 0}, "per_token": pd.DataFrame(), "by_month": pd.DataFrame()}
    if sw["usd_value"].notna().mean() >= 0.9:
        unit, sw = "USD", sw.assign(val=sw["usd_value"]).dropna(subset=["val"])
    else:
        unit = "SOL"
        sw = sw[sw["quote_symbol"] == "SOL"].assign(val=lambda d: d["quote_amount"]).dropna(subset=["val"])
    per, real = [], []
    for (net, mint), g in sw.groupby(["network", "mint"]):
        qty = cost = bought_amt = realized = unmatched = 0.0
        first_buy = last_sell = None
        for r in g.itertuples():
            if r.side == "buy":
                qty += r.token_amount
                cost += r.val
                bought_amt += r.token_amount
                first_buy = first_buy or r.block_time
            else:
                q = min(r.token_amount, qty)
                frac = q / r.token_amount if r.token_amount else 0
                basis = cost * q / qty if qty > 0 else 0.0
                pnl = r.val * frac - basis
                realized += pnl
                unmatched += r.val * (1 - frac)
                qty -= q
                cost -= basis
                last_sell = r.block_time
                if q > 0:
                    real.append({"month": r.block_time.tz_localize(None).to_period("M"), "pnl": pnl})
        closed = bought_amt > 0 and qty <= 0.05 * bought_amt
        b = g[g["side"] == "buy"]
        per.append({"network": net, "mint": mint, "n_buys": len(b), "n_sells": int((g["side"] == "sell").sum()),
                    "bought": b["val"].sum(), "sold": g.loc[g["side"] == "sell", "val"].sum(), "realized_pnl": realized,
                    "unmatched_sell_value": unmatched, "first_buy": first_buy, "last_sell": last_sell, "closed": closed,
                    "hold_hours": ((last_sell - first_buy).total_seconds() / 3600
                                   if closed and first_buy is not None and last_sell is not None else np.nan)})
    per = pd.DataFrame(per).sort_values("bought", ascending=False).reset_index(drop=True)
    by_month = (pd.DataFrame(real).groupby("month")["pnl"].agg(realized_pnl="sum", n_sells="count")
                if real else pd.DataFrame(columns=["realized_pnl", "n_sells"]))
    buys = sw[sw["side"] == "buy"]
    by_month = by_month.join(buys.groupby(buys["block_time"].dt.tz_localize(None).dt.to_period("M"))["val"]
                             .sum().rename("buy_volume"), how="outer")
    closed = per[per["closed"]]
    shares = per["bought"] / per["bought"].sum() if per["bought"].sum() > 0 else per["bought"] * 0
    summary = {"unit": unit, "n_swaps": len(sw), "n_buys": len(buys), "n_tokens": len(per),
               "n_closed": len(closed), "win_rate": float((closed["realized_pnl"] > 0).mean()) if len(closed) else np.nan,
               "median_hold_hours": float(closed["hold_hours"].median()) if len(closed) else np.nan,
               "realized_pnl": float(per["realized_pnl"].sum()), "buy_volume": float(per["bought"].sum()),
               "top1_share": float(shares.max()) if len(shares) else np.nan,
               "top5_share": float(shares.nlargest(5).sum()) if len(shares) else np.nan,
               "hhi": float((shares ** 2).sum()) if len(shares) else np.nan,
               "first": sw["block_time"].min(), "last": sw["block_time"].max()}
    return {"summary": summary, "per_token": per, "by_month": by_month}
