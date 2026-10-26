"""Whale wallets on Hyperliquid: do big public position changes lead price, and could you copy them?

Data: hyperliquid/fills.parquet (every fill of the wallets in config/hl_wallets.csv, from
lab.data.hyperliquid_dl), bars of the `hl` venue, hyperliquid/funding.parquet.

    from lab.alpha import whales
    ev = whales.wallet_events("0x2ea18c23f72a4b6172c55b411823cdc5335923f4", min_notional_usd=5e6)
    tr = whales.copy_trades("0x2ea1...", latency_s=10, hold="until_wallet_exits", min_notional_usd=5e6)
    pl = whales.copy_trades("0x2ea1...", latency_s=10, min_notional_usd=5e6, placebo_seed=1)

Definitions
  position      the wallet's signed size in a coin (+ long, - short), from each fill's
                startPosition and side (B adds +sz, A adds -sz). The free-text `dir` is not used.
  direction     sign of the wallet's net position CHANGE: +1 = it bought (opened/added a long, or
                reduced/closed a short), -1 = it sold.
  burst         consecutive fills in one coin with the same change sign, at most `gap_s` apart.
  event         a burst whose cumulative notional reaches `min_notional_usd`. Its `ts` is the time
                of the fill that crossed the threshold (that is when a watcher could KNOW a big move
                is happening), not the burst start and not the burst end.
  kind          classified at the trigger, from the position before the burst vs. after the
                trigger fill: open (from flat), add, reduce, close (to flat), flip (sign change).
  x_*           hindsight columns (only known after ts: total burst notional, final kind, end
                position). Never use them to decide an entry.
  forced        a liquidation / auto-deleverage fill took part before the trigger (not a decision).

Copy-trade simulation (copy_trades) - trade-stream contract of lab.alpha.streams
  * copies only position-INCREASING events (open, add, flip) that are not forced, direction =
    the side the wallet is now on; one copy position per coin at a time (later adds are ignored
    while a copy is open).
  * entry  = open of the first bar starting at or after signal ts + latency_s.
  * exit   = hold="until_wallet_exits": the first later fill where the wallet's position has been
             cut to <= exit_frac of its size at the trigger (or closed / flipped), + latency_s,
             next bar open; capped at max_hold. hold=<int minutes>: fixed holding time.
  * prices: Hyperliquid 1m bars first; if the 1m tape does not cover the trade (1m only exists
    from the first download on), Binance spot 1m (`cry` venue, COINUSDT) as a proxy, then
    Hyperliquid 1h, then 4h candles. `px_source` says which; coarse bars mean a later, cruder
    entry (the whole trade uses one source). Restrict with `sources=`.
  * gross_ret = direction x (exit/entry - 1) + funding_ret, funding_ret = -direction x sum of the
    hourly funding rates settled in (entry, exit] (Hyperliquid funding is per hour, positive =
    longs pay; notional drift during the hold is ignored). funding_n = settlements found;
    funding_missing = fewer than 90% of the held hours (download funding further back). cost = the hl venue round trip for
    `notional_usd` (2 x 0.045% taker + spread/impact). ret = gross_ret - cost.
  * placebo_seed: same number of trades, each with the same asset, direction, hold duration and
    price source as a real trade, entered at a random bar in the real trades' date range.
Latency: fills are timestamped at the exchange match. Realistic copy latency is seconds (public
websocket) plus your own order round trip; test several latency_s values (e.g. 5, 60, 600).
Selection bias: the default wallets are famous for big trades; judge on out-of-sample periods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config
from lab.alpha import venues as V

HL = config.LAKE / "hyperliquid"
SOURCES = ("1m", "binance", "1h", "4h")
BAR_LEN = {"1m": pd.Timedelta("1min"), "binance": pd.Timedelta("1min"), "1h": pd.Timedelta("1h"),
           "4h": pd.Timedelta("4h")}
EVENT_COLS = ["asset", "ts", "direction", "notional_usd", "kind", "coin", "address", "label", "first_ts",
              "fill_px", "position_before", "position_after", "n_fills", "forced", "x_total_notional_usd",
              "x_last_ts", "x_kind", "x_position_end"]
TRADE_COLS = ["entry_ts", "exit_ts", "asset", "direction", "gross_ret", "cost", "ret", "price_ret",
              "funding_ret", "px_source", "entry_px", "exit_px", "signal_ts", "fill_px", "kind",
              "notional_at_signal", "exit_reason", "hold_minutes", "latency_s", "funding_n", "funding_missing",
              "address", "label", "placebo"]


# ------------------------------------------------------------------------------ loading
def load_fills(address: str | None = None, path=None) -> pd.DataFrame:
    p = path or HL / "fills.parquet"
    if not p.exists():
        return pd.DataFrame()
    f = pd.read_parquet(p)
    if address is not None:
        f = f[f["address"] == address.lower()]
    f = f[f["coin"].map(lambda c: isinstance(c, str) and not c.startswith("@") and ":" not in c)]
    return f.sort_values(["time_ms", "tid"]).reset_index(drop=True)


def _kind(before: float, after: float) -> str:
    if before == 0:
        return "open"
    if after == 0:
        return "close"
    if np.sign(before) != np.sign(after):
        return "flip"
    return "add" if abs(after) > abs(before) else "reduce"


# ------------------------------------------------------------------------------ events
def wallet_events(address: str, min_notional_usd: float = 1_000_000, gap_s: float = 300,
                  fills: pd.DataFrame | None = None) -> pd.DataFrame:
    """Big position changes of one wallet as engine-ready events (asset, ts, direction, ...)."""
    f = load_fills(address) if fills is None else fills.sort_values(["time_ms", "tid"]).reset_index(drop=True)
    if f.empty:
        return pd.DataFrame(columns=EVENT_COLS)
    forced_dir = f["dir"].str.contains("Liquidat|Deleverag", case=False, na=False)
    f = f.assign(_forced=f["liquidation"].fillna(False).astype(bool) | forced_dir,
                 _sgn=np.sign(f["signed_sz"]))
    f = f[f["_sgn"] != 0]
    rows = []
    for coin, g in f.groupby("coin", sort=False):
        g = g.reset_index(drop=True)
        t = g["time_ms"].to_numpy()
        s = g["_sgn"].to_numpy()
        new = np.r_[True, (s[1:] != s[:-1]) | (np.diff(t) > gap_s * 1000)]
        for _, b in g.groupby(np.cumsum(new)):
            cum = b["notional_usd"].cumsum().to_numpy()
            hit = np.flatnonzero(cum >= min_notional_usd)
            if not len(hit):
                continue
            k = hit[0]
            trig = b.iloc[k]
            before = float(b["start_position"].iloc[0])
            after = float(trig["end_position"])
            end = float(b["end_position"].iloc[-1])
            rows.append({
                "asset": f"hl:{coin}", "ts": trig["ts"], "direction": int(np.sign(trig["signed_sz"])),
                "notional_usd": float(cum[k]), "kind": _kind(before, after), "coin": coin,
                "address": trig["address"], "label": trig.get("label", ""), "first_ts": b["ts"].iloc[0],
                "fill_px": float(trig["px"]), "position_before": before, "position_after": after,
                "n_fills": int(k + 1), "forced": bool(b["_forced"].iloc[: k + 1].any()),
                "x_total_notional_usd": float(cum[-1]), "x_last_ts": b["ts"].iloc[-1],
                "x_kind": _kind(before, end), "x_position_end": end})
    if not rows:
        return pd.DataFrame(columns=EVENT_COLS)
    return pd.DataFrame(rows)[EVENT_COLS].sort_values("ts").reset_index(drop=True)


# ------------------------------------------------------------------------------ prices
def _load_px(coin: str, source: str, start, end) -> pd.DataFrame:
    try:
        if source == "binance":
            v, sym = V.split(f"cry:{coin}USDT")
            b = v.bars(sym, start, end, freq="1m")
        else:
            v, sym = V.split(f"hl:{coin}")
            b = v.bars(sym, start, end, freq=source)
    except Exception:
        return pd.DataFrame()
    if b is None or b.empty:
        return pd.DataFrame()
    b = b[~b.index.duplicated(keep="last")].sort_index()
    b.index = pd.DatetimeIndex(b.index).tz_convert(config.TZ).as_unit("ns")
    return b[["open", "close"]]


class _Px:
    """Bars of one coin from each source, with 'first bar opening at/after t' lookups."""

    def __init__(self, coin, start, end, sources):
        self.coin, self.data = coin, {}
        s0 = (pd.Timestamp(start) - pd.Timedelta(days=2)).tz_convert(config.TZ).tz_localize(None).normalize()
        e0 = (pd.Timestamp(end) + pd.Timedelta(days=2)).tz_convert(config.TZ).tz_localize(None).normalize()
        for src in sources:
            b = _load_px(coin, src, s0, e0)
            if not b.empty:
                self.data[src] = (b.index.asi8, b["open"].to_numpy(float), b.index)

    def at(self, src, t) -> tuple[pd.Timestamp, float] | None:
        if src not in self.data:
            return None
        ns, op, idx = self.data[src]
        want = pd.Timestamp(t).as_unit("ns").value
        i = np.searchsorted(ns, want, side="left")
        tol = max(BAR_LEN[src] * 2, pd.Timedelta("5min")).value
        if i >= len(ns) or ns[i] - want > tol:
            return None
        return idx[i], float(op[i])

    def last(self, src):
        ns, op, idx = self.data[src]
        return idx[-1], float(op[-1])


def _funding(coin: str) -> pd.DataFrame:
    p = HL / "funding.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["ts", "funding_rate"])
    f = pd.read_parquet(p, columns=["coin", "ts", "funding_rate"])
    f = f[f["coin"] == coin].sort_values("ts")
    f["ts"] = pd.DatetimeIndex(f["ts"]).tz_convert(config.TZ).as_unit("ns")
    return f


def _funding_sum(fund: pd.DataFrame, a, b) -> tuple[float, int]:
    """Sum of hourly rates settled in (a, b] and how many settlements were found."""
    if fund.empty:
        return 0.0, 0
    t = pd.DatetimeIndex(fund["ts"]).asi8
    lo = np.searchsorted(t, pd.Timestamp(a).as_unit("ns").value, side="right")
    hi = np.searchsorted(t, pd.Timestamp(b).as_unit("ns").value, side="right")
    return float(fund["funding_rate"].to_numpy()[lo:hi].sum()), int(hi - lo)


def _price_trade(px: _Px, src, entry_want, exit_want, data_end_ok=True):
    e = px.at(src, entry_want)
    if e is None:
        return None
    x = px.at(src, exit_want)
    reason = None
    if x is None:
        lt, lp = px.last(src)
        if not data_end_ok or lt <= e[0] or pd.Timestamp(exit_want) < lt:
            return None             # a hole inside the trade, or no bar after entry
        x, reason = (lt, lp), "data_end"
    if x[0] <= e[0]:
        return None
    return e, x, reason


# ------------------------------------------------------------------------------ simulator
def copy_trades(address: str, latency_s: float = 5, hold: str | int = "until_wallet_exits",
                min_notional_usd: float = 1_000_000, placebo_seed: int | None = None,
                exit_frac: float = 0.5, max_hold: str = "30D", notional_usd: float = 10_000,
                gap_s: float = 300, sources=SOURCES, fills: pd.DataFrame | None = None,
                start=None, end=None) -> pd.DataFrame:
    """Copy a wallet's big position increases; see the module docstring for every rule.
    start/end (dates, NY) keep only signals in that window, e.g. start = the day the wallet became
    public (its source_url date) for a test free of selection-on-outcome."""
    f = load_fills(address) if fills is None else fills.sort_values(["time_ms", "tid"]).reset_index(drop=True)
    ev = wallet_events(address, min_notional_usd, gap_s, fills=f)
    if ev.empty:
        return pd.DataFrame(columns=TRADE_COLS)
    ev = ev[ev["kind"].isin(["open", "add", "flip"]) & ~ev["forced"]]
    if start is not None:
        ev = ev[ev["ts"] >= pd.Timestamp(start, tz=config.TZ)]
    if end is not None:
        ev = ev[ev["ts"] < pd.Timestamp(end, tz=config.TZ)]
    ev = ev.reset_index(drop=True)
    if ev.empty:
        return pd.DataFrame(columns=TRADE_COLS)
    lat = pd.Timedelta(seconds=latency_s)
    mh = pd.Timedelta(max_hold)
    fixed = None if hold == "until_wallet_exits" else pd.Timedelta(minutes=int(hold))
    trades = []
    for coin, g in ev.groupby("coin", sort=False):
        fc = f[f["coin"] == coin]
        ft, fpos = fc["time_ms"].to_numpy("int64"), fc["end_position"].to_numpy(float)
        px = _Px(coin, g["ts"].min(), g["ts"].max() + mh, sources)
        if not px.data:
            continue
        fund = _funding(coin)
        busy_until = None
        for _, e in g.iterrows():
            if busy_until is not None and e["ts"] <= busy_until:
                continue
            d = int(np.sign(e["position_after"]))
            if fixed is not None:
                exit_signal, reason = None, "hold"
            else:
                size0 = abs(e["position_after"])
                later = np.flatnonzero(ft > pd.Timestamp(e["ts"]).value // 1_000_000)
                cut = later[(fpos[later] * d) <= exit_frac * size0] if len(later) else later
                exit_signal = pd.Timestamp(int(ft[cut[0]]), unit="ms", tz="UTC").tz_convert(config.TZ) if len(cut) else None
                reason = "wallet_exit" if exit_signal is not None else "max_hold"
            entry_want = e["ts"] + lat
            for src in sources:
                ent = px.at(src, entry_want)
                if ent is None:
                    continue
                if fixed is not None:
                    exit_want = ent[0] + fixed
                else:
                    exit_want = exit_signal + lat if exit_signal is not None else ent[0] + mh
                    if exit_want - ent[0] > mh:
                        exit_want, reason = ent[0] + mh, "max_hold"
                got = _price_trade(px, src, entry_want, exit_want)
                if got is None:
                    continue
                (et, ep), (xt, xp), r2 = got
                trades.append(_row(e, coin, d, src, et, ep, xt, xp, r2 or reason, fund, notional_usd, latency_s, False))
                busy_until = max(xt, exit_signal) if exit_signal is not None else xt
                break
    out = pd.DataFrame(trades, columns=TRADE_COLS) if trades else pd.DataFrame(columns=TRADE_COLS)
    if placebo_seed is None or out.empty:
        return out.sort_values("entry_ts").reset_index(drop=True) if len(out) else out
    return _placebo(out, placebo_seed, notional_usd, latency_s)


def _row(e, coin, d, src, et, ep, xt, xp, reason, fund, notional_usd, latency_s, placebo):
    price_ret = d * (xp / ep - 1.0)
    fsum, fn = _funding_sum(fund, et, xt)
    fr = -d * fsum
    hours = (xt - et).total_seconds() / 3600
    v, sym = V.split(f"hl:{coin}")
    cost = float(v.cost(sym, ep, notional_usd))
    gross = price_ret + fr
    return {"entry_ts": et, "exit_ts": xt, "asset": f"hl:{coin}", "direction": d, "gross_ret": gross,
            "cost": cost, "ret": gross - cost, "price_ret": price_ret, "funding_ret": fr,
            "px_source": src, "entry_px": ep, "exit_px": xp, "signal_ts": e["ts"] if e is not None else pd.NaT,
            "fill_px": e["fill_px"] if e is not None else np.nan, "kind": e["kind"] if e is not None else "placebo",
            "notional_at_signal": e["notional_usd"] if e is not None else np.nan, "exit_reason": reason,
            "hold_minutes": (xt - et).total_seconds() / 60, "latency_s": latency_s,
            "funding_n": fn, "funding_missing": fn < 0.9 * np.floor(hours),
            "address": e["address"] if e is not None else "", "label": e["label"] if e is not None else "",
            "placebo": placebo}


def _placebo(real: pd.DataFrame, seed: int, notional_usd: float, latency_s: float) -> pd.DataFrame:
    """Same count / asset / direction / hold / price source; random entry bar in the real date range."""
    rng = np.random.default_rng(seed)
    lo, hi = real["entry_ts"].min(), real["entry_ts"].max()
    if hi <= lo:
        hi = lo + pd.Timedelta(days=1)
    rows = []
    cache: dict[tuple[str, str], _Px] = {}
    for _, r in real.iterrows():
        coin = r["asset"].split(":", 1)[1]
        dur = r["exit_ts"] - r["entry_ts"]
        key = (coin, r["px_source"])
        if key not in cache:
            cache[key] = _Px(coin, lo, hi + real["exit_ts"].sub(real["entry_ts"]).max(), (r["px_source"],))
        px = cache[key]
        if r["px_source"] not in px.data:
            continue
        ns, op, idx = px.data[r["px_source"]]
        cand = np.flatnonzero((idx >= lo) & (idx <= hi))
        fund = _funding(coin)
        for _ in range(50):
            if not len(cand):
                break
            i = int(rng.choice(cand))
            got = _price_trade(px, r["px_source"], idx[i], idx[i] + dur, data_end_ok=False)
            if got is None:
                continue
            (et, ep), (xt, xp), _ = got
            row = _row(None, coin, int(r["direction"]), r["px_source"], et, ep, xt, xp, "placebo", fund,
                       notional_usd, latency_s, True)
            row["address"], row["label"] = r["address"], r["label"]
            rows.append(row)
            break
    out = pd.DataFrame(rows, columns=TRADE_COLS) if rows else pd.DataFrame(columns=TRADE_COLS)
    return out.sort_values("entry_ts").reset_index(drop=True) if len(out) else out


def summary(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {"n": 0}
    r = trades["ret"].astype(float)
    return {"n": len(r), "mean_ret": r.mean(), "median_ret": r.median(), "hit": (r > 0).mean(),
            "t": r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 and r.std(ddof=1) > 0 else np.nan,
            "mean_cost": trades["cost"].mean(), "mean_funding": trades["funding_ret"].mean(),
            "sources": trades["px_source"].value_counts().to_dict()}
