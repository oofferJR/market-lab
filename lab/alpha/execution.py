"""Realistic execution: what a backtest's fills would really have cost.

Three pieces, all estimated from the asset's own bars (no hand-typed spreads):

1. COSTS  `cost_bps(asset, ts, notional, side, urgency)` = one-way slippage in bps:
     half-spread  from 1-min (or daily) high/low/close with the Corwin-Schultz (2012) high-low
                  estimator and the Abdi-Ranaldo (2017) close-high-low estimator, tabulated by
                  minute-of-day bucket x volatility regime (regime of a day = the PREVIOUS day's
                  realized vol vs expanding terciles, so the table is point-in-time), floored at
                  one tick for futures;
     impact       square-root law  k * sigma_daily * sqrt(Q / ADV)  with sigma and ADV trailing
                  20 sessions, known before the day starts.
   Tables are cached per asset in data/lake/execution/<asset>.parquet (+ _days.parquet).
   Fees are separate (`fee_bps_rt`), so venue cost models are not double counted.

2. LATENCY  presets ("retail_api", "manual", "colo", "copytrade_onchain", ...) give
   signal->order and order->fill delays as distributions. `apply_latency` moves each entry to
   the moment ts + delay (inside the 1-min bar, linearly interpolated open->close) and charges
   the drift. `edge_decay(events, horizon)` re-labels an event set with lab.alpha.engine.label
   at 0s, 1s, 5s, 30s, 1m, 5m: "how fast do I need to be?". Note engine.label enters at the
   first bar whose open is >= ts + latency, so on minute-stamped events every sub-minute latency
   already means "next bar"; the `drift_*` columns add an intrabar estimate at sub-minute
   resolution (edge at 0 minus the move you missed while waiting).

3. FILLS  `simulate_order(order, bars, ...)` on 1-min bars: market, limit (fills only when price
   trades THROUGH the limit by >= 1 tick; optional queue haircut), stop and stop-limit (gaps
   through the stop fill at the worse open), partial fills capped at a participation share of
   each bar's volume, each fill carrying its slippage attribution (latency drift / spread /
   impact). `with_execution(trades, ExecModel(...))` re-prices any trade stream that follows the
   lab.alpha.streams contract, so every idea can be re-run under realistic execution.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lab import config

MIN_NS = 60 * 10**9
URGENCY = {"low": 0.5, "normal": 1.0, "high": 1.5, "panic": 2.5}
IMPACT_K = 0.5                  # square-root-law coefficient (literature: ~0.3-1.0)
BUCKET_MIN = 30                 # minute-of-day bucket width for the spread table
MIN_CELL = 30                   # bar pairs needed before a (bucket, regime) cell is trusted
# round-trip fees in bps by venue (spread/impact come from the model, not from here)
FEE_BPS_RT = {"stk": 0.3, "cry": 10.0, "hl": 9.0, "dex": 60.0, "opt": 0.0, "pm": 0.0, "fred": 0.0, "vx": 0.0}


# ============================================================ spread estimators
def corwin_schultz(high, low) -> np.ndarray:
    """Corwin-Schultz (2012) spread (fraction of price) for each pair of consecutive bars
    (t, t+1), stored at t; last element NaN. Raw values (negatives kept: average first,
    clip later, which is less biased than zeroing each pair)."""
    h, l = np.log(np.asarray(high, float)), np.log(np.asarray(low, float))
    k = 3 - 2 * np.sqrt(2)
    hl = (h - l) ** 2
    beta = hl[:-1] + hl[1:]
    gamma = (np.maximum(h[:-1], h[1:]) - np.minimum(l[:-1], l[1:])) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return np.append(s, np.nan)


def abdi_ranaldo(close, high, low) -> np.ndarray:
    """Abdi-Ranaldo (2017) per-pair term 4*(c_t - eta_t)*(c_t - eta_{t+1}) whose MEAN is the
    squared spread (eta = log mid-range). Average over a cell, then sqrt(max(mean, 0))."""
    c = np.log(np.asarray(close, float))
    eta = (np.log(np.asarray(high, float)) + np.log(np.asarray(low, float))) / 2
    v = 4 * (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    return np.append(v, np.nan)


def spread_from_cell(cs_vals, ar_vals) -> tuple[float, float, float]:
    """(cs, ar, combined) full spreads as fractions for one cell of pair values."""
    cs = np.nanmean(cs_vals) if np.isfinite(cs_vals).any() else np.nan
    cs = max(cs, 0.0) if cs == cs else np.nan
    ar = np.nanmean(ar_vals) if np.isfinite(ar_vals).any() else np.nan
    ar = float(np.sqrt(max(ar, 0.0))) if ar == ar else np.nan
    both = [x for x in (cs, ar) if x == x]
    return cs, ar, (float(np.mean(both)) if both else np.nan)


# ============================================================ cost model
def _safe(asset: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", asset)


def _contract(asset: str) -> tuple[float | None, float]:
    """(tick, multiplier) for futures; (None, 1) otherwise."""
    if asset.startswith("fut:"):
        sym = asset.split(":", 1)[1]
        if sym in config.INSTRUMENTS:
            return config.INSTRUMENTS[sym][1], config.INSTRUMENTS[sym][2]
    return None, 1.0


def _idx_ns(b: pd.DataFrame) -> np.ndarray:
    return pd.DatetimeIndex(b.index).as_unit("ns").asi8


def _bar_ns(b: pd.DataFrame) -> int:
    t = _idx_ns(b)
    if len(t) < 2:
        return MIN_NS
    d = np.diff(t)
    return int(np.median(d[d > 0])) if (d > 0).any() else MIN_NS


@dataclass
class CostModel:
    asset: str
    table: pd.DataFrame                     # bucket, regime, n, cs_bps, ar_bps, spread_bps, half_spread_bps
    days: pd.DataFrame                      # date, rv_bps, regime, sigma_daily_bps, adv_units, close
    tick: float | None = None
    mult: float = 1.0
    bucket_min: int = BUCKET_MIN
    impact_k: float = IMPACT_K
    intraday: bool = True

    # ---------------------------------------------------------------- build
    @classmethod
    def from_bars(cls, asset: str, bars: pd.DataFrame, tick: float | None = None, mult: float | None = None,
                  bucket_min: int = BUCKET_MIN, impact_k: float = IMPACT_K) -> "CostModel":
        """Estimate the tables from bars (index = bar open, tz-aware NY; open/high/low/close[/volume])."""
        t0, m0 = _contract(asset)
        tick = t0 if tick is None else tick
        mult = m0 if mult is None else mult
        b = bars.sort_index()
        b = b[~b.index.duplicated(keep="last")]
        bar_ns = _bar_ns(b)
        intraday = bar_ns < 6 * 3600 * 10**9
        idx = pd.DatetimeIndex(b.index)
        h, l, c = (b[k].to_numpy(float) for k in ("high", "low", "close"))
        vol = b["volume"].to_numpy(float) if "volume" in b else np.full(len(b), np.nan)
        date = idx.tz_localize(None).normalize() if idx.tz is not None else idx.normalize()

        # ---- per-day stats, everything usable on day D known before D starts
        ret = np.diff(np.log(c), prepend=np.nan)
        same_day = np.r_[False, date[1:] == date[:-1]]
        d = pd.DataFrame({"date": date, "r2": np.where(same_day, ret, np.nan) ** 2, "close": c, "vol": vol})
        g = d.groupby("date")
        days = pd.DataFrame({"rv_bps": np.sqrt(g["r2"].sum(min_count=1)) * 1e4, "close": g["close"].last(),
                             "volume": g["vol"].sum(min_count=1)})
        if not intraday:
            hl = np.log(np.asarray(h) / np.asarray(l))
            days["rv_bps"] = hl / (2 * np.sqrt(np.log(2))) * 1e4          # Parkinson daily vol
        prev_rv = days["rv_bps"].shift(1)
        q1 = prev_rv.expanding(20).quantile(1 / 3)
        q2 = prev_rv.expanding(20).quantile(2 / 3)
        days["regime"] = np.where(q1.isna() | prev_rv.isna(), -1,
                                  np.where(prev_rv <= q1, 0, np.where(prev_rv <= q2, 1, 2))).astype(int)
        dret = np.log(days["close"]).diff()
        days["sigma_daily_bps"] = (dret.rolling(20, min_periods=5).std().shift(1) * 1e4)
        days["adv_units"] = days["volume"].rolling(20, min_periods=5).median().shift(1)
        days = days.reset_index()

        # ---- pair-level spread terms (pairs must be adjacent bars of the same day, both traded)
        cs, ar = corwin_schultz(h, l), abdi_ranaldo(c, h, l)
        t = _idx_ns(b)
        adj = np.r_[(np.diff(t) <= 2 * bar_ns) & (date[1:] == date[:-1]) if intraday else np.diff(t) <= 5 * 86400 * 10**9, False]
        live = (h > 0) & (l > 0)
        if np.isfinite(vol).any():
            live &= np.nan_to_num(vol) > 0
        ok = adj & live & np.r_[live[1:], False]
        cs, ar = np.where(ok, cs, np.nan), np.where(ok, ar, np.nan)
        bucket = ((idx.hour * 60 + idx.minute) // bucket_min * bucket_min).to_numpy() if intraday else np.full(len(b), -1)
        reg = days.set_index("date")["regime"].reindex(date).to_numpy()
        px = pd.DataFrame({"bucket": bucket, "regime": reg, "cs": cs, "ar": ar})
        px = px[np.isfinite(px["cs"]) | np.isfinite(px["ar"])]
        rows = []
        for (bk, rg), x in list(px.groupby(["bucket", "regime"])) + [((bk, -1), x) for bk, x in px.groupby("bucket")] \
                + [((-1, -1), px)]:
            s_cs, s_ar, s = spread_from_cell(x["cs"].to_numpy(), x["ar"].to_numpy())
            rows.append({"bucket": int(bk), "regime": int(rg), "n": len(x), "cs_bps": s_cs * 1e4, "ar_bps": s_ar * 1e4,
                         "spread_bps": s * 1e4})
        table = pd.DataFrame(rows).drop_duplicates(["bucket", "regime"], keep="last")
        if tick:
            px_ref = float(np.nanmedian(c[-min(len(c), 5000):]))
            floor = tick / px_ref * 1e4
            table["spread_bps"] = np.maximum(table["spread_bps"].fillna(floor), floor)
        table["half_spread_bps"] = table["spread_bps"] / 2
        return cls(asset, table.reset_index(drop=True), days, tick, mult, bucket_min, impact_k, intraday)

    # ---------------------------------------------------------------- persistence
    def save(self, root=None):
        root = root or (config.LAKE / "execution")
        root.mkdir(parents=True, exist_ok=True)
        meta = {"asset": self.asset, "tick": self.tick if self.tick else np.nan, "mult": self.mult,
                "bucket_min": self.bucket_min, "impact_k": self.impact_k, "intraday": self.intraday,
                "built": pd.Timestamp.now()}
        self.table.assign(**meta).to_parquet(root / f"{_safe(self.asset)}.parquet", index=False)
        self.days.assign(asset=self.asset).to_parquet(root / f"{_safe(self.asset)}_days.parquet", index=False)

    @classmethod
    def load(cls, asset: str, root=None) -> "CostModel | None":
        root = root or (config.LAKE / "execution")
        p, q = root / f"{_safe(asset)}.parquet", root / f"{_safe(asset)}_days.parquet"
        if not (p.exists() and q.exists()):
            return None
        t, d = pd.read_parquet(p), pd.read_parquet(q)
        m = t.iloc[0]
        tick = None if pd.isna(m["tick"]) else float(m["tick"])
        return cls(asset, t[["bucket", "regime", "n", "cs_bps", "ar_bps", "spread_bps", "half_spread_bps"]],
                   d.drop(columns="asset"), tick, float(m["mult"]), int(m["bucket_min"]), float(m["impact_k"]),
                   bool(m["intraday"]))

    # ---------------------------------------------------------------- queries
    def _day(self, ts: pd.Timestamp) -> pd.Series | None:
        d = pd.Timestamp(ts)
        d = (d.tz_convert(config.TZ).tz_localize(None) if d.tz is not None else d).normalize()
        i = self.days["date"].searchsorted(d, side="right") - 1
        return self.days.iloc[i] if i >= 0 else None

    def half_spread_bps(self, ts) -> float:
        ts = pd.Timestamp(ts)
        if ts.tz is None:
            ts = ts.tz_localize(config.TZ)
        ts = ts.tz_convert(config.TZ)
        bk = (ts.hour * 60 + ts.minute) // self.bucket_min * self.bucket_min if self.intraday else -1
        day = self._day(ts)
        rg = int(day["regime"]) if day is not None else -1
        tb = self.table
        for key in ((bk, rg), (bk, -1), (-1, -1)):
            r = tb[(tb["bucket"] == key[0]) & (tb["regime"] == key[1])]
            if len(r) and r["n"].iat[0] >= (MIN_CELL if key != (-1, -1) else 1) and r["half_spread_bps"].iat[0] == r["half_spread_bps"].iat[0]:
                return float(r["half_spread_bps"].iat[0])
        return float("nan")

    def impact_bps(self, ts, notional: float) -> float:
        day = self._day(ts)
        if day is None or not notional:
            return 0.0
        sig, adv, px = day["sigma_daily_bps"], day["adv_units"], day["close"]
        if not (sig == sig and adv == adv and adv > 0 and px == px and px > 0):
            return 0.0
        q = abs(notional) / (px * self.mult)
        return float(self.impact_k * sig * np.sqrt(q / adv))

    def cost_bps(self, ts, notional: float = 10_000, side: str | int = "buy", urgency="normal") -> float:
        """One-way slippage in bps (half-spread x urgency + square-root impact). Side does not
        change the size of the cost (symmetric model); it is kept for API symmetry/logging."""
        u = URGENCY.get(urgency, urgency) if isinstance(urgency, str) else float(urgency)
        hs = self.half_spread_bps(ts)
        hs = 0.0 if hs != hs else hs
        return hs * u + self.impact_bps(ts, notional) * max(1.0, u)

    def breakdown(self, ts, notional=10_000, urgency="normal") -> dict:
        u = URGENCY.get(urgency, urgency) if isinstance(urgency, str) else float(urgency)
        hs, im = self.half_spread_bps(ts), self.impact_bps(ts, notional)
        hs = 0.0 if hs != hs else hs
        return {"spread_bps": hs * u, "impact_bps": im * max(1.0, u), "total_bps": hs * u + im * max(1.0, u)}


_MODELS: dict[str, CostModel] = {}


def cost_model(asset: str, rebuild: bool = False, bars: pd.DataFrame | None = None) -> CostModel:
    """Cached per asset: memory -> data/lake/execution/<asset>.parquet -> estimated from the lake's
    1-min bars (daily bars if the venue has no 1m) and saved."""
    if not rebuild and asset in _MODELS:
        return _MODELS[asset]
    m = None if (rebuild or bars is not None) else CostModel.load(asset)
    if m is None:
        if bars is None:
            from lab.alpha import engine
            try:
                bars = engine.bars(asset, "1m")
            except ValueError:
                bars = engine.bars(asset, "1d")
        m = CostModel.from_bars(asset, bars)
        m.save()
    _MODELS[asset] = m
    return m


def cost_bps(asset: str, ts, notional: float = 10_000, side: str | int = "buy", urgency="normal") -> float:
    """One-way slippage (bps) to trade `notional` USD of `asset` at `ts`. See module doc."""
    return cost_model(asset).cost_bps(ts, notional, side, urgency)


def fee_bps_rt(asset: str, price: float | None = None) -> float:
    """Round-trip fees (commission/exchange) in bps; futures from the per-contract commission."""
    p = asset.split(":", 1)[0]
    if p == "fut":
        from lab.alpha.venues import fut
        tick, mult = _contract(asset)
        return fut.COMMISSION_RT_USD / (price * mult) * 1e4 if price else 0.0
    return FEE_BPS_RT.get(p, 0.0)


# ============================================================ latency
@dataclass
class Dist:
    """kind: "uniform"(lo, hi) | "lognormal"(median, sigma, lo, hi) | "fixed"(x) | "blocks"(block_s, lo, hi)
    (a whole number of blocks in [lo, hi] times block_s, plus a uniform position inside the block)."""
    kind: str
    params: tuple

    def sample(self, n: int, rng) -> np.ndarray:
        k, p = self.kind, self.params
        if k == "fixed":
            return np.full(n, float(p[0]))
        if k == "uniform":
            return rng.uniform(p[0], p[1], n)
        if k == "lognormal":
            med, sig, lo, hi = p
            return np.clip(med * np.exp(rng.normal(0, sig, n)), lo, hi)
        if k == "blocks":
            bs, lo, hi = p
            return (rng.integers(int(lo), int(hi) + 1, n) + rng.uniform(0, 1, n)) * bs
        raise ValueError(f"unknown distribution {k!r}")

    def median(self) -> float:
        return float(np.median(self.sample(4001, np.random.default_rng(0))))


@dataclass
class Latency:
    name: str
    signal_to_order: Dist
    order_to_fill: Dist
    note: str = ""

    def sample(self, n: int = 1, rng=None) -> np.ndarray:
        """Total seconds from signal to fill."""
        rng = rng if rng is not None else np.random.default_rng(0)
        return self.signal_to_order.sample(n, rng) + self.order_to_fill.sample(n, rng)

    def median(self) -> float:
        return float(np.median(self.sample(4001)))


PRESETS: dict[str, Latency] = {
    "zero": Latency("zero", Dist("fixed", (0.0,)), Dist("fixed", (0.0,)), "backtest fantasy"),
    "colo": Latency("colo", Dist("uniform", (0.0001, 0.002)), Dist("uniform", (0.0003, 0.003)),
                    "co-located server: < 5 ms total"),
    "retail_api": Latency("retail_api", Dist("uniform", (0.05, 0.30)), Dist("lognormal", (0.25, 0.4, 0.15, 0.5)),
                          "cloud/home script -> broker REST API: ~200-800 ms"),
    "manual": Latency("manual", Dist("uniform", (2.0, 9.5)), Dist("uniform", (0.1, 0.5)),
                      "human sees alert and clicks: 2-10 s"),
    "copytrade_onchain": Latency("copytrade_onchain", Dist("blocks", (12.0, 1, 2)), Dist("blocks", (12.0, 0, 1)),
                                 "Ethereum-style: see the leader's tx 1-2 blocks later, own tx lands 0-1 blocks later"),
    "copytrade_solana": Latency("copytrade_solana", Dist("blocks", (0.4, 2, 6)), Dist("blocks", (0.4, 1, 4)),
                                "Solana-style 400 ms slots"),
    "copytrade_hl": Latency("copytrade_hl", Dist("uniform", (1.0, 5.0)), Dist("uniform", (0.2, 1.0)),
                            "Hyperliquid: poll the leader's fills every few seconds, ~0.2-1 s to land"),
}


def latency(spec) -> Latency:
    """Preset name, a Latency, a number of seconds, or a pandas timedelta string."""
    if isinstance(spec, Latency):
        return spec
    if isinstance(spec, str) and spec in PRESETS:
        return PRESETS[spec]
    s = pd.Timedelta(spec).total_seconds() if isinstance(spec, str) else float(spec)
    return Latency(f"fixed_{s:g}s", Dist("fixed", (s,)), Dist("fixed", (0.0,)))


# ============================================================ prices inside 1-min bars
def _to_ns(ts) -> np.ndarray:
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(ts) if not isinstance(ts, (pd.Series, pd.DatetimeIndex)) else ts))
    t = t.tz_localize(config.TZ) if t.tz is None else t
    return t.as_unit("ns").asi8


def price_at(bars: pd.DataFrame, ts) -> tuple[np.ndarray, np.ndarray]:
    """Best estimate of the traded price at each time: linear open->close inside the bar that
    contains it; inside a gap (no bar), the next bar's open. Returns (price, bar index)."""
    t = _idx_ns(bars)
    bn = _bar_ns(bars)
    o, c = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    x = _to_ns(ts)
    i = np.searchsorted(t, x, side="right") - 1
    inside = (i >= 0) & (x < t[np.clip(i, 0, None)] + bn)
    nxt = np.clip(i + 1, 0, len(t) - 1)
    has_next = (i + 1) < len(t)
    j = np.where(inside, i, np.where(has_next, nxt, -1))
    frac = np.where(inside, (x - t[np.clip(i, 0, None)]) / bn, 0.0)
    jj = np.clip(j, 0, len(t) - 1)
    px = np.where(j >= 0, np.where(inside, o[jj] + frac * (c[jj] - o[jj]), o[jj]), np.nan)
    return px, j


def apply_latency(events: pd.DataFrame, bars: pd.DataFrame, lat="retail_api", seed: int = 0,
                  ts_col="ts", side_col="direction") -> pd.DataFrame:
    """For each event: intended price at ts, fill time ts + sampled latency, fill price there,
    and the drift you paid (bps, + = cost) in the trade's direction."""
    L = latency(lat)
    ev = events.copy()
    rng = np.random.default_rng(seed)
    d = L.sample(len(ev), rng)
    t0 = pd.DatetimeIndex(pd.to_datetime(ev[ts_col]))
    t0 = t0.tz_localize(config.TZ) if t0.tz is None else t0.tz_convert(config.TZ)
    t1 = t0 + pd.to_timedelta(d, unit="s")
    p0, _ = price_at(bars, t0)
    p1, j = price_at(bars, t1)
    side = np.sign(ev[side_col].astype(float).to_numpy()) if side_col in ev else np.ones(len(ev))
    ev["latency_s"] = d
    ev["intended_px"] = p0
    ev["fill_ts"] = t1
    ev["fill_px"] = p1
    ev["drift_bps"] = side * (p1 / p0 - 1) * 1e4
    return ev


DECAY_LATENCIES = ("0s", "1s", "5s", "30s", "1min", "5min")


def edge_decay(events: pd.DataFrame, horizon: str = "15min", latencies=DECAY_LATENCIES,
               baseline: str = "time_of_day", drift: bool = True) -> pd.DataFrame:
    """Edge vs latency: re-label the events with lab.alpha.engine.label at each latency.
    Columns: latency, seconds, n, mean_bps (excess vs baseline), t_stat, fwd_bps, net_bps, hit_rate,
    retained (share of the 0-latency excess), and with drift=True the intrabar estimate
    drift_bps (direction-adjusted move between ts and ts+latency) and edge_after_drift_bps
    (= 0-latency excess - drift), which resolves sub-minute latencies on minute bars."""
    from lab.alpha import engine as E
    col = f"excess_{horizon}"
    rows = []
    base_edge = None
    freq, _ = E.parse_h(horizon)
    for lat in latencies:
        lab = E.label(events, (horizon,), latency=lat, baseline=baseline)
        s = E.stat(lab, col)
        r = {"latency": lat, "seconds": pd.Timedelta(lat).total_seconds(), **s,
             "fwd_bps": float(lab[f"fwd_{horizon}"].mean()) if len(lab) else np.nan,
             "net_bps": float(lab[f"net_{horizon}"].mean()) if len(lab) else np.nan,
             "hit_rate": float((lab[f"fwd_{horizon}"] > 0).mean()) if len(lab) else np.nan}
        if base_edge is None:
            base_edge = r["mean_bps"]
        r["retained"] = r["mean_bps"] / base_edge if base_edge else np.nan
        if drift and freq == "1m":
            ds = []
            ev = events.copy()
            ev["ts"] = E._event_times(ev["ts"])
            for asset, g in ev.groupby("asset"):
                a = apply_latency(g, E.bars(asset, "1m"), lat)
                ds.append(a["drift_bps"])
            dd = pd.concat(ds) if ds else pd.Series(dtype=float)
            r["drift_bps"] = float(dd.mean()) if len(dd) else np.nan
            r["edge_after_drift_bps"] = base_edge - r["drift_bps"] if base_edge == base_edge else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def required_speed(decay: pd.DataFrame, keep: float = 0.5, col: str = "mean_bps") -> str | None:
    """Slowest tested latency that still keeps `keep` of the 0-latency edge (None = not even 0s works)."""
    if decay.empty or not decay[col].iat[0] or decay[col].iat[0] != decay[col].iat[0] or decay[col].iat[0] <= 0:
        return None
    ok = decay[decay[col] >= keep * decay[col].iat[0]]
    return str(ok["latency"].iat[-1]) if len(ok) else None


# ============================================================ order-fill simulator
@dataclass
class Order:
    side: int                      # +1 buy, -1 sell
    qty: float
    type: str = "market"           # market | limit | stop | stop_limit
    ts: pd.Timestamp | None = None # decision time (signal)
    limit: float | None = None
    stop: float | None = None
    tif_minutes: int | None = 390  # cancel after this many minutes (None = until data ends)
    urgency: str | float = "normal"
    tag: str = ""


@dataclass
class Fill:
    ts: pd.Timestamp
    qty: float
    price: float
    ref_price: float               # decision price (at order.ts)
    slippage_bps: float            # side * (price / ref - 1), + = cost
    latency_bps: float
    spread_bps: float
    impact_bps: float
    reason: str
    partial: bool = False


def _bar_ns_safe(bars):
    return _bar_ns(bars) if len(bars) > 1 else MIN_NS


def simulate_order(order: Order, bars: pd.DataFrame, model: CostModel | None = None, tick: float | None = None,
                   lat="zero", participation: float | None = 0.1, queue_haircut: float = 0.0,
                   mult: float | None = None, seed: int = 0) -> pd.DataFrame:
    """Fill one order on 1-min bars. Rules:
      market      at the price at arrival (= ts + latency, interpolated in the bar) +- half-spread and
                  impact; leftovers beyond the participation cap fill at later bars' opens.
      limit       marketable on arrival -> fills at min(limit, arrival ask) as a taker; resting ->
                  fills only in a bar that trades THROUGH the limit by >= 1 tick (buy: low <=
                  limit - tick), at the limit, with fillable size = participation x volume x
                  (1 - queue_haircut). No spread or impact charged (you are the liquidity).
      stop        triggers when the bar trades at/through the stop; fill at the stop, or at the
                  bar's open if it gapped through (worse), + half-spread and impact.
      stop_limit  triggers like a stop, then behaves as a limit at `limit`; a gap beyond the limit
                  leaves it resting (no fill) until price comes back through.
    Returns one row per fill: ts, qty, price, ref_price, slippage_bps (+ = cost), latency_bps,
    spread_bps, impact_bps, reason, partial; plus attrs["unfilled"]."""
    rng = np.random.default_rng(seed)
    L = latency(lat)
    if bars is None or bars.empty:
        out = pd.DataFrame(columns=[f.name for f in Fill.__dataclass_fields__.values()])
        out.attrs["unfilled"] = order.qty
        return out
    b = bars.sort_index()
    t = _idx_ns(b)
    bn = _bar_ns_safe(b)
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = b["volume"].to_numpy(float) if "volume" in b else np.full(len(b), np.nan)
    asset = model.asset if model else ""
    if tick is None:
        tick = (model.tick if model and model.tick else _contract(asset)[0]) or 0.0
    mult = mult if mult is not None else (model.mult if model else 1.0)
    s = 1 if order.side > 0 else -1
    ts0 = pd.Timestamp(order.ts) if order.ts is not None else b.index[0]
    ts0 = ts0.tz_localize(config.TZ) if ts0.tz is None else ts0
    ref, _ = price_at(b, [ts0])
    ref = float(ref[0])
    arr = ts0 + pd.Timedelta(seconds=float(L.sample(1, rng)[0]))
    p_arr, j0 = price_at(b, [arr])
    p_arr, j0 = float(p_arr[0]), int(j0[0])
    if j0 < 0 or ref != ref:
        out = pd.DataFrame(columns=list(Fill.__dataclass_fields__))
        out.attrs["unfilled"] = order.qty
        return out
    end_ns = arr.value + order.tif_minutes * MIN_NS if order.tif_minutes else np.iinfo(np.int64).max
    remaining = float(order.qty)
    fills: list[Fill] = []

    def cap(j):
        if participation is None or not (v[j] == v[j]):
            return np.inf
        return max(participation * v[j], 0.0)

    def costs(ts, px, qty, urgency):
        if model is None:
            return 0.0, 0.0
        u = URGENCY.get(urgency, urgency) if isinstance(urgency, str) else float(urgency)
        hs = model.half_spread_bps(ts)
        hs = 0.0 if hs != hs else hs * u
        im = model.impact_bps(ts, qty * px * mult) * max(1.0, u)
        return hs, im

    def take(j, ts, base_px, qty, reason):
        """Aggressive fill (market/stop): base price + spread + impact against us."""
        nonlocal remaining
        q = min(qty, cap(j)) if j != j0 or participation is not None else qty
        q = min(q, remaining)
        if q <= 0:
            return
        hs, im = costs(ts, base_px, q, order.urgency)
        px = base_px * (1 + s * (hs + im) / 1e4)
        if tick:
            px = (np.ceil(px / tick - 1e-9) if s > 0 else np.floor(px / tick + 1e-9)) * tick
        fills.append(Fill(ts, q, px, ref, s * (px / ref - 1) * 1e4, s * (base_px / ref - 1) * 1e4, hs, im, reason,
                          q < remaining))
        remaining -= q

    def rest(j, ts, px, reason, haircut):
        nonlocal remaining
        q = min(remaining, cap(j) * (1 - haircut))
        if q <= 0:
            return
        fills.append(Fill(ts, q, px, ref, s * (px / ref - 1) * 1e4, 0.0, 0.0, 0.0, reason, q < remaining))
        remaining -= q

    typ = order.type
    triggered = typ in ("market", "limit")
    for j in range(j0, len(b)):
        if remaining <= 1e-12 or t[j] > end_ns:
            break
        first = j == j0
        bar_ts = pd.Timestamp(t[j], tz="UTC").tz_convert(config.TZ)
        start_px = p_arr if first else o[j]
        hi = h[j] if not first else max(p_arr, c[j]) if p_arr == p_arr else h[j]
        lo = l[j] if not first else min(p_arr, c[j]) if p_arr == p_arr else l[j]
        f_ts = arr if first else bar_ts
        if typ == "market":
            take(j, f_ts, start_px, remaining, "market")
            continue
        if not triggered:                                   # stop / stop_limit waiting for trigger
            st = order.stop
            hit_open = (start_px >= st) if s > 0 else (start_px <= st)
            hit_bar = (hi >= st) if s > 0 else (lo <= st)
            if not (hit_open or hit_bar):
                continue
            triggered = True
            trig_px = start_px if hit_open else st                       # gap-through: the worse open
            if typ == "stop":
                take(j, f_ts, trig_px, remaining, "stop_gap" if hit_open and not first else "stop")
                continue
            lim = order.limit
            if (trig_px <= lim) if s > 0 else (trig_px >= lim):
                take(j, f_ts, trig_px, remaining, "stop_limit")
                # cap any spread/impact at the limit price
                if fills and ((fills[-1].price > lim) if s > 0 else (fills[-1].price < lim)):
                    f = fills[-1]
                    f.price = lim
                    f.slippage_bps = s * (lim / ref - 1) * 1e4
            continue
        lim = order.limit
        if first and ((p_arr <= lim) if s > 0 else (p_arr >= lim)) and typ == "limit":
            # marketable on arrival: taker fill, never worse than the limit
            take(j, f_ts, p_arr, remaining, "limit_marketable")
            if fills and ((fills[-1].price > lim) if s > 0 else (fills[-1].price < lim)):
                f = fills[-1]
                f.price = lim
                f.slippage_bps = s * (lim / ref - 1) * 1e4
            continue
        through = (lo <= lim - tick) if s > 0 else (hi >= lim + tick)
        if tick == 0:
            through = (lo < lim) if s > 0 else (hi > lim)
        if through:
            rest(j, bar_ts if not first else arr, lim, "limit" if typ == "limit" else "stop_limit_rest", queue_haircut)
    out = pd.DataFrame([f.__dict__ for f in fills]) if fills else pd.DataFrame(columns=list(Fill.__dataclass_fields__))
    out.attrs["unfilled"] = remaining
    out.attrs["arrival"] = arr
    return out


def vwap(fills: pd.DataFrame) -> float:
    return float((fills["price"] * fills["qty"]).sum() / fills["qty"].sum()) if len(fills) and fills["qty"].sum() else np.nan


# ============================================================ trade-stream adapter
@dataclass
class ExecModel:
    """How to re-price a trade stream. latency: preset/seconds; exit_latency: delay exits too
    (market exits are also orders); notional: USD per trade for impact (or a column name);
    fees: True = add venue round-trip fees; bars_fn(asset) -> 1-min bars (default engine.bars)."""
    latency: object = "retail_api"
    urgency: str | float = "normal"
    notional: float | str = 10_000
    exit_latency: bool = True
    fees: bool = True
    seed: int = 0
    models: dict = field(default_factory=dict)          # asset -> CostModel overrides
    bars_fn: object = None

    def cost_model(self, asset):
        return self.models.get(asset) or cost_model(asset)

    def bars(self, asset):
        if self.bars_fn is not None:
            return self.bars_fn(asset)
        from lab.alpha import engine
        try:
            return engine.bars(asset, "1m")
        except ValueError:
            return None


def with_execution(trades: pd.DataFrame, model: ExecModel | None = None) -> pd.DataFrame:
    """Re-price a stream (entry_ts, exit_ts, asset, direction, gross_ret, cost, ret) under the
    model: entries (and exits) happen ts + latency at the interpolated price, each leg pays the
    modeled half-spread + impact, plus venue fees. Keeps the originals as *_orig and adds
    latency_s, drift_bps, slip_bps, fee_bps, exec_ok (False = no bars, original prices kept and
    only modeled costs charged). The result plugs straight into streams.evaluate_trades."""
    model = model or ExecModel()
    if trades is None or trades.empty:
        return trades
    tr = trades.copy().reset_index(drop=True)
    for c in ("gross_ret", "cost", "ret"):
        if c in tr:
            tr[f"{c}_orig"] = tr[c]
    L = latency(model.latency)
    rng = np.random.default_rng(model.seed)
    n = len(tr)
    lat_in = L.sample(n, rng)
    lat_out = L.sample(n, rng) if model.exit_latency else np.zeros(n)
    tr["latency_s"] = lat_in
    for col in ("drift_bps", "slip_bps", "fee_bps", "gross_ret_exec"):
        tr[col] = np.nan
    tr["exec_ok"] = False
    for asset, g in tr.groupby("asset"):
        b = model.bars(asset)
        cm = None
        try:
            cm = model.cost_model(asset)
        except Exception:
            cm = None
        d = np.sign(g["direction"].astype(float).to_numpy())
        tin = pd.DatetimeIndex(pd.to_datetime(g["entry_ts"]))
        tin = tin.tz_localize(config.TZ) if tin.tz is None else tin.tz_convert(config.TZ)
        tout = pd.DatetimeIndex(pd.to_datetime(g["exit_ts"]))
        tout = tout.tz_localize(config.TZ) if tout.tz is None else tout.tz_convert(config.TZ)
        idx = g.index.to_numpy()
        notional = g[model.notional].to_numpy(float) if isinstance(model.notional, str) else np.full(len(g), float(model.notional))
        if b is not None and len(b):
            p_in0, _ = price_at(b, tin)
            p_in1, _ = price_at(b, tin + pd.to_timedelta(lat_in[idx], unit="s"))
            p_out0, _ = price_at(b, tout)
            p_out1, _ = price_at(b, tout + pd.to_timedelta(lat_out[idx], unit="s"))
            gross = d * np.log(p_out1 / p_in1)
            ok = np.isfinite(gross)
            gross_orig = g["gross_ret"].to_numpy(float) if "gross_ret" in g else d * np.log(p_out0 / p_in0)
            tr.loc[idx, "gross_ret_exec"] = np.where(ok, gross, gross_orig)
            drift = d * (np.log(p_in1 / p_in0) - np.log(p_out1 / p_out0)) * 1e4
            tr.loc[idx, "drift_bps"] = np.where(ok, drift, 0.0)
            tr.loc[idx, "exec_ok"] = ok
            px_ref = p_in0
        else:
            tr.loc[idx, "gross_ret_exec"] = g["gross_ret"].to_numpy(float)
            tr.loc[idx, "drift_bps"] = 0.0
            px_ref = g["entry_px"].to_numpy(float) if "entry_px" in g else np.full(len(g), np.nan)
        slip = np.zeros(len(g))
        if cm is not None:
            slip = np.array([cm.cost_bps(a, nt, side, model.urgency) + cm.cost_bps(z, nt, -side, model.urgency)
                             for a, z, nt, side in zip(tin, tout, notional, d)])
        fee = np.array([fee_bps_rt(asset, p) if model.fees and p == p else (FEE_BPS_RT.get(asset.split(':')[0], 0.0) if model.fees else 0.0)
                        for p in px_ref])
        tr.loc[idx, "slip_bps"] = slip
        tr.loc[idx, "fee_bps"] = fee
    tr["gross_ret"] = tr["gross_ret_exec"].astype(float)
    tr["cost"] = (tr["slip_bps"] + tr["fee_bps"]) / 1e4
    tr["ret"] = tr["gross_ret"] - tr["cost"]
    return tr.drop(columns="gross_ret_exec")


def execution_report(trades_orig: pd.DataFrame, trades_exec: pd.DataFrame) -> dict:
    """Mean per-trade numbers in bps: before vs after realistic execution."""
    r0 = trades_orig["ret"].mean() * 1e4 if len(trades_orig) else np.nan
    r1 = trades_exec["ret"].mean() * 1e4 if len(trades_exec) else np.nan
    return {"n": len(trades_exec), "ret_bps_orig": r0, "ret_bps_exec": r1, "delta_bps": r1 - r0,
            "drift_bps": float(trades_exec["drift_bps"].mean()), "slip_bps": float(trades_exec["slip_bps"].mean()),
            "fee_bps": float(trades_exec["fee_bps"].mean()), "median_latency_s": float(trades_exec["latency_s"].median()),
            "share_exec_ok": float(trades_exec["exec_ok"].mean())}
