"""Option chains and systematic short-premium simulation on the options lake.

    from lab.alpha import options as O
    O.chain("SPXW", "2024-03-15 10:00")                  # strikes, last print <= ts, IV, delta
    t = O.short_premium("SPXW", dte=0, structure="iron_condor", entry_time="10:00",
                        short_delta=0.15, wing_width=25, stop_mult=2.0)
    p = O.short_premium(..., placebo_seed=1)              # same rules, random entry minute 09:45-15:00

Point in time: a 1-min bar (ts = bar open) is known at ts + 1 min, so a decision at time t
sees bars with open <= t - 1 min. Nothing after the entry time picks strikes or sizes.

Pricing model: Black-76 on the forward F (dividends and carry live in F), discounting at r.
  * F: put-call parity on the same expiry at t (K + C - P, median of the three strikes with
    the smallest |C - P|, prints at most 3 min old); fallback S * exp(r T).
  * T: calendar time to the settlement moment (16:00 ET for PM roots like SPXW/SPY; 09:30 on
    expiry day for AM-settled SPX/NDX/RUT monthlies) / 365 days, floor 1 minute.
  * r: FRED DGS3MO (3m T-bill), else DFF (fed funds), from macro/fred_long.parquet with
    available <= the trade date; 0.0 if neither is in the lake (for 0-2 DTE the error is
    negligible: 5% * 1/365 = 0.014% of the strike).

Underlying level S (minute closes, RTH), first source that exists, recorded in `und_source`:
  index family (SPX/SPXW -> SPX, NDX/NDXP -> NDX, RUT/RUTW -> RUT):
    1. bars_1m index/<SPX>     (options_dl index; Massive Indices plan, from 2023-02-14)  exact
    2. bars_1m futures/<ES>    x ratio                                                    proxy
    3. bars_1m stocks/<SPY>    x ratio                                                    proxy
    4. parity path from the option prints themselves (nearest expiry, per minute)
    ratio for 2/3 = median(parity forward / proxy) over 09:30-09:45 of the SAME day (so only
    entries at or after 09:45 use it; earlier entries use the fallback ratio). Fallback ratio:
    futures 1 / (1 + (r - q) * days_to_futures_expiry / 365) with q = DIV_YIELD (cost of carry),
    ETF a fixed multiple (SPX/SPY 10.0, RUT/IWM 10.0). The basis error of a proxy is a few
    index points; on a 0DTE settlement it moves P&L by that many $100s, so prefer source 1.
  other roots (SPY, QQQ, IWM, single names): bars_1m stocks/<root>; else parity path.

Fills (pessimistic, lab.alpha.venues.opt.fill): sell at model bid, buy at model ask from the
last print, plus a staleness penalty when the print is old. Settlement at expiry is at
intrinsic value with no spread or fee: SPXW (PM, cash) = last underlying minute <= 16:00
(the 15:59 bar close); SPX AM monthlies = the 09:30 bar open on expiry day (proxy for the
special opening quotation). ETF options are physically settled; we book intrinsic at the close
and ignore assignment/pin risk.

Return definition (trade stream): ret = pnl_usd / risk_usd, where
  risk_usd = defined-risk max loss for an iron condor: (widest wing - credit) * 100 * contracts;
             Cboe/Reg-T naked short margin for straddles/strangles: for each short leg
             100 * (premium + max(p * S - OTM amount, 10% of S for calls / of K for puts)),
             p = 15% for broad index roots, 20% otherwise; requirement = larger side + the
             other side's premium.  (`risk_basis` says which.)
  gross_ret = P&L at last-print prices (no spread, staleness or fees) / risk_usd,
  cost = (gross_usd - pnl_usd) / risk_usd, ret = gross_ret - cost; direction = -1 (short vol).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from lab import config
from lab.alpha.venues import opt as V

MULT = V.MULT
FAMILY = {"SPX": "SPX", "SPXW": "SPX", "SPXPM": "SPX", "NDX": "NDX", "NDXP": "NDX",
          "RUT": "RUT", "RUTW": "RUT"}
AM_SETTLED = {"SPX", "NDX", "RUT", "VIX"}      # monthly roots: settle on the opening quotation
# family -> (index symbol, futures root, ETF, fallback ETF multiple, dividend yield)
PROXIES = {"SPX": ("SPX", "ES", "SPY", 10.0, 0.013),
           "NDX": ("NDX", "NQ", "QQQ", None, 0.007),
           "RUT": ("RUT", "RTY", "IWM", 10.0, 0.013)}
CALIB_END = "09:45"
PLACEBO_WINDOW = ("09:45", "15:00")
DIV_YIELD = 0.013


# ---------------------------------------------------------------- Black-76
def _arr(*xs):
    return [np.asarray(x, dtype=float) for x in xs]


def _sign(cp):
    cp = np.asarray(cp)
    if cp.dtype.kind in "OUS":
        return np.where(cp == "C", 1.0, -1.0)
    return np.asarray(cp, dtype=float)


def bs_price(F, K, T, r, sigma, cp):
    """Black-76 price of a European option on forward F (cp 'C'/'P' or +1/-1)."""
    F, K, T, r, sigma = _arr(F, K, T, r, sigma)
    w = _sign(cp)
    sT = sigma * np.sqrt(np.maximum(T, 1e-12))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sT ** 2) / sT
    d2 = d1 - sT
    return np.exp(-r * T) * w * (F * norm.cdf(w * d1) - K * norm.cdf(w * d2))


def bs_delta(F, K, T, r, sigma, cp):
    F, K, T, r, sigma = _arr(F, K, T, r, sigma)
    w = _sign(cp)
    sT = sigma * np.sqrt(np.maximum(T, 1e-12))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sT ** 2) / sT
    return np.exp(-r * T) * w * norm.cdf(w * d1)


def implied_vol(price, F, K, T, r, cp, lo=1e-4, hi=8.0, iters=80):
    """Vectorised bisection. NaN when the price is outside the no-arbitrage bounds."""
    price, F, K, T, r = np.broadcast_arrays(*_arr(price, F, K, T, r))
    w = np.broadcast_to(_sign(cp), price.shape)
    disc = np.exp(-r * T)
    intrinsic = disc * np.maximum(w * (F - K), 0.0)
    upper = disc * np.where(w > 0, F, K)
    ok = (price > intrinsic + 1e-10) & (price < upper) & (T > 0)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        hi_side = bs_price(F, K, T, r, m, w) > price
        b = np.where(hi_side, m, b)
        a = np.where(hi_side, a, m)
    return np.where(ok, 0.5 * (a + b), np.nan)


def settle_time(und: str, expiry) -> pd.Timestamp:
    e = pd.Timestamp(expiry).normalize()
    t = "09:30" if und in AM_SETTLED else "16:00"
    return pd.Timestamp(f"{e:%Y-%m-%d} {t}", tz=config.TZ)


def year_frac(ts, und, expiry) -> float:
    return max((settle_time(und, expiry) - pd.Timestamp(ts)).total_seconds(), 60.0) / (365 * 86400)


# ---------------------------------------------------------------- rates
_RATE: dict = {}


def rate(d) -> float:
    """Annual risk-free rate (decimal) known on date d: DGS3MO, else DFF, else 0.0."""
    if "s" not in _RATE:
        p = config.MACRO / "fred_long.parquet"
        s = None
        if p.exists():
            df = pd.read_parquet(p)
            for code in ("DGS3MO", "DFF"):
                x = df[df["series"] == code]
                if len(x):
                    col = "available" if "available" in x and x["available"].notna().any() else "date"
                    s = pd.Series(x["value"].astype(float).values / 100, index=pd.to_datetime(x[col])).sort_index()
                    s = s[~s.index.duplicated(keep="last")].dropna()
                    if col == "date":
                        s.index = s.index + pd.offsets.BDay(1)
                    break
        _RATE["s"] = s
    s = _RATE["s"]
    if s is None or s.empty:
        return 0.0
    s = s[s.index <= pd.Timestamp(d).normalize()]
    return float(s.iloc[-1]) if len(s) else 0.0


# ---------------------------------------------------------------- lake access
def _files(kind: str, und: str) -> list[str]:
    return V._files(kind, und)


def _ny(t: pd.Series) -> pd.Series:
    t = pd.to_datetime(t)
    return (t.dt.tz_localize("UTC") if t.dt.tz is None else t).dt.tz_convert(config.TZ)


def load_minute(und: str, d0, d1=None, tickers=None) -> pd.DataFrame:
    """Option minute rows for und between dates d0..d1 (inclusive)."""
    f = _files("minute", und)
    if not f:
        return pd.DataFrame()
    d1 = d1 or d0
    w, p = ["date >= ?", "date <= ?"], [pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize()]
    if tickers is not None:
        w.append(f"ticker in ({','.join('?' * len(tickers))})"); p += list(tickers)
    df = V._q(f"select ts, date, ticker, expiry, cp, strike, open, high, low, close, volume "
              f"from read_parquet({f!r}) where {' and '.join(w)} order by ts", p)
    if len(df):
        df["ts"] = _ny(df["ts"])
        df["expiry"] = pd.to_datetime(df["expiry"]).dt.normalize()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def trading_days(und: str, start=None, end=None) -> list[pd.Timestamp]:
    f = _files("minute", und)
    if not f:
        return []
    w, p = [], []
    if start is not None:
        w.append("date >= ?"); p.append(pd.Timestamp(start).normalize())
    if end is not None:
        w.append("date <= ?"); p.append(pd.Timestamp(end).normalize())
    q = f"select distinct date from read_parquet({f!r})" + (f" where {' and '.join(w)}" if w else "") + " order by 1"
    return [pd.Timestamp(x).normalize() for x in V._q(q, p)["date"]]


def _bars_close(asset_class: str, symbol: str, d) -> pd.Series:
    """RTH 1-min closes (index = bar open, NY) for one session from bars_1m parquet."""
    files = sorted((config.BARS / f"asset_class={asset_class}" / f"symbol={symbol}").glob("*.parquet"))
    if not files:
        return pd.Series(dtype=float)
    d = pd.Timestamp(d).normalize()
    lo, hi = pd.Timestamp(f"{d:%Y-%m-%d} 09:30", tz=config.TZ), pd.Timestamp(f"{d:%Y-%m-%d} 16:00", tz=config.TZ)
    f = [x for x in files if x.stem.startswith(str(d.year))] or files
    import duckdb
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(f"describe select * from read_parquet({[x.as_posix() for x in f]!r})").fetchall()]
    tcol = "ts" if "ts" in cols else cols[0]
    df = con.execute(f"select {tcol} as ts, open, close from read_parquet({[x.as_posix() for x in f]!r}) "
                     f"where cast({tcol} as timestamptz) >= ? and cast({tcol} as timestamptz) < ? order by 1", [lo, hi]).df()
    if df.empty:
        return pd.Series(dtype=float)
    s = pd.Series(df["close"].values, index=pd.DatetimeIndex(_ny(df["ts"]), name="ts"))
    s.attrs["open"] = pd.Series(df["open"].values, index=s.index)
    return s[~s.index.duplicated(keep="last")]


def minute_grid(d) -> pd.DatetimeIndex:
    d = pd.Timestamp(d).normalize()
    return pd.date_range(f"{d:%Y-%m-%d} 09:30", f"{d:%Y-%m-%d} 15:59", freq="1min", tz=config.TZ)


def parity_path(rows: pd.DataFrame, d, max_age=3) -> pd.Series:
    """Per-minute forward K + C - P (nearest expiry with both legs; median of the three
    strikes with the smallest |C - P|, prints at most max_age minutes old). Index = bar open;
    the value at bar t uses bars with open <= t (known at t + 1 min)."""
    if rows is None or rows.empty:
        return pd.Series(dtype=float)
    r = rows[rows["date"] == pd.Timestamp(d).normalize()]
    r = r[r["expiry"] >= pd.Timestamp(d).normalize()]
    if r.empty:
        return pd.Series(dtype=float)
    exp = r["expiry"].min()
    r = r[r["expiry"] == exp]
    pv = r.pivot_table(index="ts", columns=["cp", "strike"], values="close", aggfunc="last")
    pv = pv.reindex(minute_grid(d)).ffill(limit=max_age)
    if "C" not in pv.columns.get_level_values(0) or "P" not in pv.columns.get_level_values(0):
        return pd.Series(dtype=float)
    C, P = pv["C"], pv["P"]
    ks = C.columns.intersection(P.columns)
    if not len(ks):
        return pd.Series(dtype=float)
    diff = (C[ks] - P[ks]).values
    fk = diff + np.asarray(ks, dtype=float)[None, :]
    a = np.where(np.isnan(diff), np.inf, np.abs(diff))
    idx = np.argsort(a, axis=1)[:, :3]
    pick = np.take_along_axis(fk, idx, axis=1)
    pick = np.where(np.take_along_axis(np.isinf(a), idx, axis=1), np.nan, pick)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = np.nanmedian(pick, axis=1)
    return pd.Series(out, index=pv.index).dropna()


def _fut_expiry_days(d) -> float:
    """Calendar days from d to the next quarterly equity-index futures expiry (3rd Friday)."""
    d = pd.Timestamp(d).normalize()
    for k in range(0, 5):
        m = (d + pd.DateOffset(months=k)).replace(day=1)
        if m.month % 3:
            continue
        fri = pd.date_range(m, m + pd.Timedelta(days=27), freq="W-FRI")[2]
        if fri >= d:
            return float((fri - d).days)
    return 45.0


_UND: dict = {}


def clear_cache():
    """Forget cached underlying paths and rates (call after the lake changes)."""
    _UND.clear(); _RATE.clear()


def underlying(und: str, d, rows: pd.DataFrame | None = None) -> pd.Series:
    """Minute closes of the underlying level for session d (index = bar open). attrs:
    source, open (Series of bar opens)."""
    d = pd.Timestamp(d).normalize()
    ck = (und, d)
    if ck in _UND:
        return _UND[ck]
    fam = FAMILY.get(und)
    s, src = pd.Series(dtype=float), ""
    if fam in PROXIES:
        idx_sym, fut, etf, etf_mult, q = PROXIES[fam]
        s = _bars_close("index", idx_sym, d); src = f"index:{idx_sym}"
        for ac, sym, fallback in (("futures", fut, "carry"), ("stocks", etf, etf_mult)):
            if len(s):
                break
            p = _bars_close(ac, sym, d)
            if p.empty:
                continue
            if rows is None:
                rows = load_minute(und, d)
            par = parity_path(rows, d)
            cal_end = pd.Timestamp(f"{d:%Y-%m-%d} {CALIB_END}", tz=config.TZ)
            win = par[par.index < cal_end - pd.Timedelta(minutes=1)]
            j = pd.concat([win, p.reindex(win.index)], axis=1).dropna()
            if len(j) >= 3:
                ratio, how = float((j.iloc[:, 0] / j.iloc[:, 1]).median()), "parity 09:30-09:45"
            elif fallback == "carry":
                ratio, how = 1 / (1 + (rate(d) - q) * _fut_expiry_days(d) / 365), "carry"
            elif fallback:
                ratio, how = float(fallback), "fixed"
            else:
                continue
            op = p.attrs.get("open")
            s = p * ratio
            s.attrs["open"] = op * ratio if op is not None else None
            s.attrs["ratio"] = ratio
            src = f"{ac}:{sym} x{ratio:.5f} ({how})"
    elif und not in V.INDEX_ROOTS:
        s = _bars_close("stocks", und, d); src = f"stocks:{und}"
    if s.empty:
        if rows is None:
            rows = load_minute(und, d)
        s = parity_path(rows, d)
        s.attrs["open"] = None
        src = "parity"
    s.attrs["source"] = src
    _UND[ck] = s
    return s


def _asof(series: pd.Series, t) -> tuple[float, float]:
    """(value, age_min) of the last bar with open <= t - 1 min (known by t)."""
    s = series[series.index <= pd.Timestamp(t) - pd.Timedelta(minutes=1)]
    if s.empty:
        return np.nan, np.nan
    return float(s.iloc[-1]), (pd.Timestamp(t) - s.index[-1]).total_seconds() / 60 - 1


def underlying_at(und, ts, rows=None) -> tuple[float, str]:
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize(config.TZ) if ts.tzinfo is None else ts.tz_convert(config.TZ)
    s = underlying(und, ts.normalize().tz_localize(None), rows)
    return _asof(s, ts)[0], s.attrs.get("source", "")


def settlement(und, expiry, root=None) -> float:
    """Settlement level: last underlying minute <= 16:00 (15:59 bar close) for PM roots; the
    09:30 bar open for AM-settled roots."""
    s = underlying(und, pd.Timestamp(expiry).normalize())
    if s.empty:
        return np.nan
    if (root or und) in AM_SETTLED:
        op = s.attrs.get("open")
        return float((op if op is not None else s).iloc[0])
    end = pd.Timestamp(f"{pd.Timestamp(expiry):%Y-%m-%d} 16:00", tz=config.TZ)
    return _asof(s, end)[0]


# ---------------------------------------------------------------- chain
def _ts(ts):
    t = pd.Timestamp(ts)
    return t.tz_localize(config.TZ) if t.tzinfo is None else t.tz_convert(config.TZ)


def chain(und: str, ts, expiry=None, dte: int | None = None, rows: pd.DataFrame | None = None,
          max_stale_min: float | None = None) -> pd.DataFrame:
    """Contracts of `und` with their last trade at or before ts (bar open <= ts - 1 min, same
    session), plus S, forward F, T, r, Black-76 implied vol and delta. Filter by expiry (date)
    or dte (business days from ts's date)."""
    ts = _ts(ts)
    d = ts.normalize().tz_localize(None)
    if rows is None:
        rows = load_minute(und, d)
    cols = ["ticker", "expiry", "cp", "strike", "price", "last_ts", "stale_min", "volume",
            "S", "F", "T", "r", "iv", "delta"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    r = rows[(rows["date"] == d) & (rows["ts"] <= ts - pd.Timedelta(minutes=1))]
    if expiry is not None:
        r = r[r["expiry"] == pd.Timestamp(expiry).normalize()]
    elif dte is not None:
        bd = np.busday_count(np.datetime64(d.date()), r["expiry"].values.astype("datetime64[D]"))
        r = r[bd == dte]
    if r.empty:
        return pd.DataFrame(columns=cols)
    vol = r.groupby("ticker")["volume"].sum()
    last = r.sort_values("ts").groupby("ticker").tail(1).set_index("ticker")
    out = last[["expiry", "cp", "strike", "close"]].rename(columns={"close": "price"})
    out["last_ts"] = last["ts"] + pd.Timedelta(minutes=1)              # when the print was known
    out["stale_min"] = (ts - out["last_ts"]).dt.total_seconds() / 60
    out["volume"] = vol.reindex(out.index)
    if max_stale_min is not None:
        out = out[out["stale_min"] <= max_stale_min]
    S, _src = underlying_at(und, ts, rows)
    rr = rate(d)
    out["S"], out["r"] = S, rr
    out["T"] = [year_frac(ts, und, e) for e in out["expiry"]]
    out["F"] = np.nan
    for e, g in out.groupby("expiry"):
        F = _forward_at(g, ts)
        if not np.isfinite(F):
            F = S * math.exp(rr * g["T"].iloc[0]) if np.isfinite(S) else np.nan
        out.loc[g.index, "F"] = F
    out["iv"] = implied_vol(out["price"], out["F"], out["strike"], out["T"], out["r"], out["cp"])
    atm = _atm_iv(out)
    sig = out["iv"].fillna(out["expiry"].map(atm))
    out["delta"] = bs_delta(out["F"], out["strike"], out["T"], out["r"], sig, out["cp"])
    out = out.reset_index().sort_values(["expiry", "strike", "cp"]).reset_index(drop=True)
    out.attrs["und_source"] = _src
    return out[cols]


def _forward_at(g: pd.DataFrame, ts, max_age=3.0) -> float:
    fresh = g[g["stale_min"] <= max_age]
    pv = fresh.pivot_table(index="strike", columns="cp", values="price", aggfunc="last")
    if not {"C", "P"} <= set(pv.columns):
        return np.nan
    pv = pv.dropna()
    if pv.empty:
        return np.nan
    pv = pv.assign(a=(pv["C"] - pv["P"]).abs()).nsmallest(3, "a")
    return float(np.median(pv.index.values + pv["C"].values - pv["P"].values))


def _atm_iv(ch: pd.DataFrame) -> dict:
    out = {}
    for e, g in ch.groupby("expiry"):
        g = g.dropna(subset=["iv"])
        if len(g):
            out[e] = float(g.iloc[(g["strike"] - g["F"]).abs().argsort()[:2]]["iv"].mean())
    return out


# ---------------------------------------------------------------- short premium
def _hhmm(d, s) -> pd.Timestamp:
    return pd.Timestamp(f"{pd.Timestamp(d):%Y-%m-%d} {s}", tz=config.TZ)


def _nearest(df, col, target):
    return df.iloc[(df[col] - target).abs().argsort().iloc[0]] if len(df) else None


def _select_legs(ch: pd.DataFrame, structure, short_delta, moneyness, wing_width, max_stale):
    """[(row, side)] with side -1 short / +1 long, chosen only from prints <= max_stale old."""
    c = ch[ch["stale_min"] <= max_stale]
    calls, puts = c[c["cp"] == "C"], c[c["cp"] == "P"]
    if calls.empty or puts.empty:
        return None, "no fresh calls/puts"
    F = float(c["F"].iloc[0])
    if structure == "straddle":
        both = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
        if both.empty:
            return None, "no strike with both legs"
        k = both.iloc[(both["strike"] - F).abs().argsort().iloc[0]]["strike"]
        return [(calls[calls["strike"] == k].iloc[0], -1), (puts[puts["strike"] == k].iloc[0], -1)], ""
    if moneyness is not None:
        sc = _nearest(calls[calls["strike"] >= F], "strike", F * (1 + moneyness))
        sp = _nearest(puts[puts["strike"] <= F], "strike", F * (1 - moneyness))
    else:
        sc = _nearest(calls[(calls["strike"] >= F) & calls["delta"].notna()], "delta", short_delta)
        sp = _nearest(puts[(puts["strike"] <= F) & puts["delta"].notna()], "delta", -short_delta)
    if sc is None or sp is None:
        return None, "no short strike"
    legs = [(sc, -1), (sp, -1)]
    if structure == "iron_condor":
        w = wing_width if wing_width is not None else 0.01 * F
        lc = _nearest(calls[calls["strike"] > sc["strike"]], "strike", sc["strike"] + w)
        lp = _nearest(puts[puts["strike"] < sp["strike"]], "strike", sp["strike"] - w)
        if lc is None or lp is None:
            return None, "no wing strike"
        legs += [(lc, +1), (lp, +1)]
    elif structure != "strangle":
        raise ValueError("structure must be straddle | strangle | iron_condor")
    return legs, ""


def _margin(und, legs, S, credit_fills):
    pct = 0.15 if und in V.INDEX_ROOTS else 0.20
    reqs = []
    for (row, side), px in zip(legs, credit_fills):
        if side != -1:
            continue
        K = row["strike"]
        otm = max(K - S, 0.0) if row["cp"] == "C" else max(S - K, 0.0)
        floor = 0.10 * (S if row["cp"] == "C" else K)
        reqs.append((MULT * (px + max(pct * S - otm, floor)), MULT * px))
    if not reqs:
        return np.nan
    i = int(np.argmax([a for a, _ in reqs]))
    return reqs[i][0] + sum(p for j, (_, p) in enumerate(reqs) if j != i)


def short_premium(und: str = "SPXW", dte: int = 0, structure: str = "straddle", entry_time: str = "10:00",
                  short_delta: float = 0.15, moneyness: float | None = None, wing_width: float | None = None,
                  stop_mult: float | None = 2.0, exit: str = "close", exit_time: str = "15:50",
                  contracts: int = 1, placebo_seed: int | None = None, start=None, end=None,
                  max_stale_min: float = 30.0, k_spread: float | None = None) -> pd.DataFrame:
    """Sell a straddle / strangle / iron condor every session at entry_time on the expiry that
    is `dte` business days out; buy back when the pessimistic cost to close reaches
    stop_mult x the credit received (None = no stop); otherwise hold to expiry (exit="close":
    cash settle at intrinsic) or buy back at exit_time on expiry day (exit="time").
    Strikes: straddle = strike nearest the forward; strangle/condor shorts = |delta| closest
    to short_delta (or strikes nearest F*(1 +- moneyness) when moneyness is set); condor
    wings = wing_width points beyond the shorts (default 1% of F).
    placebo_seed: same days and rules, entry at a random minute in 09:45-15:00.
    One row per trade (see module doc for ret/risk definitions); df.attrs['skipped'] counts
    days without a trade by reason."""
    if exit not in ("close", "time"):
        raise ValueError("exit must be 'close' or 'time'")
    rng = np.random.default_rng(placebo_seed) if placebo_seed is not None else None
    lo_m = _mins(PLACEBO_WINDOW[0]); hi_m = _mins(PLACEBO_WINDOW[1])
    trades, skipped = [], {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for d in trading_days(und, start, end):
        if rng is not None:
            m = int(rng.integers(lo_m, hi_m + 1))
            t_in = _hhmm(d, f"{m // 60:02d}:{m % 60:02d}")
        else:
            t_in = _hhmm(d, entry_time)
        rows = load_minute(und, d)
        if rows.empty:
            skip("no rows"); continue
        ch = chain(und, t_in, dte=dte, rows=rows)
        if ch.empty or not np.isfinite(ch["F"].iloc[0]):
            skip(f"no {dte}DTE chain at entry"); continue
        expiry = ch["expiry"].iloc[0]
        legs, why = _select_legs(ch, structure, short_delta, moneyness, wing_width, max_stale_min)
        if legs is None:
            skip(why); continue
        S_in = float(ch["S"].iloc[0])
        tr = _run_trade(und, d, t_in, expiry, legs, S_in, ch, stop_mult, exit, exit_time, contracts,
                        k_spread, structure)
        if tr is None:
            skip("no exit data"); continue
        tr.update(dte=dte, placebo=placebo_seed is not None)
        trades.append(tr)
    cols = ["entry_ts", "exit_ts", "asset", "direction", "gross_ret", "cost", "ret", "pnl_usd", "gross_usd",
            "cost_usd", "risk_usd", "risk_basis", "credit", "debit", "exit_reason", "und", "structure",
            "expiry", "dte", "legs", "strikes", "S_entry", "S_exit", "und_source", "iv_atm", "stale_max",
            "contracts", "placebo"]
    out = pd.DataFrame(trades, columns=cols) if trades else pd.DataFrame(columns=cols)
    out.attrs["skipped"] = skipped
    return out


def _mins(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _run_trade(und, d, t_in, expiry, legs, S_in, ch, stop_mult, exit, exit_time, contracts, k, structure):
    tick = [row["ticker"] for row, _ in legs]
    sides = np.array([s for _, s in legs], dtype=float)
    # entry fills
    fills_in, mids_in = [], []
    for row, side in legs:
        mids_in.append(row["price"])
        fills_in.append(V.fill(und, row["price"], "sell" if side < 0 else "buy", row["stale_min"], k))
    credit = float(-(sides * np.array(fills_in)).sum())          # shorts add, longs subtract
    mid_credit = float(-(sides * np.array(mids_in)).sum())
    if credit <= 0:
        return None
    # path of last prints across sessions d .. expiry
    path = load_minute(und, d, expiry, tickers=tick)
    days = pd.bdate_range(d, expiry)
    grid = pd.DatetimeIndex(np.concatenate([minute_grid(x).values for x in days])).tz_localize("UTC").tz_convert(config.TZ)
    pv = path.pivot_table(index="ts", columns="ticker", values="close", aggfunc="last").reindex(columns=tick)
    pv = pv.reindex(pv.index.union(grid)).sort_index()
    last_seen = pd.DataFrame({c: pd.Series(np.where(pv[c].notna(), pv.index.as_unit("ns").asi8, np.nan), index=pv.index)
                              for c in tick}).ffill()
    pv = pv.ffill()
    for i, (row, _) in enumerate(legs):                         # seed with the entry print
        pv[tick[i]] = pv[tick[i]].fillna(row["price"])
    end_t = settle_time(und, expiry) if exit == "close" else _hhmm(expiry, exit_time)
    if end_t <= t_in:                       # e.g. an AM-settled root on its expiry morning
        return None
    # decision times: bar closes after entry, strictly before the exit moment
    dec = grid + pd.Timedelta(minutes=1)
    dec = dec[(dec > t_in) & (dec < end_t)]
    stop_at, debit, mid_debit, stale_max = None, None, None, 0.0
    if len(dec) and stop_mult is not None:
        bar = dec - pd.Timedelta(minutes=1)
        P = pv.reindex(bar).values
        L = last_seen.reindex(bar).values
        age = (bar.as_unit("ns").asi8[:, None] - L) / 6e10                      # minutes since that print's bar open
        age = np.where(np.isnan(age), (bar.as_unit("ns").asi8[:, None] - t_in.value) / 6e10 + 0.0, age)
        cost = np.zeros(len(bar))
        for j in range(len(tick)):
            side = "buy" if sides[j] < 0 else "sell"
            f = np.array([V.fill(und, p, side, a, k) for p, a in zip(P[:, j], age[:, j])])
            cost += -sides[j] * f                                   # buy back shorts, sell longs
        hit = np.nonzero(cost >= stop_mult * credit)[0]
        if len(hit):
            i = hit[0]
            stop_at, debit = dec[i], float(cost[i])
            mid_debit = float(-(sides * P[i]).sum())
            stale_max = float(np.nanmax(age[i]))
    S_out = np.nan
    if stop_at is not None:
        exit_ts, reason, n_sides = stop_at, "stop", 2
        S_out = underlying_at(und, stop_at)[0]
    elif exit == "close":
        S_out = settlement(und, expiry, und)
        if not np.isfinite(S_out):
            return None
        intr = np.array([max(S_out - row["strike"], 0.0) if row["cp"] == "C" else max(row["strike"] - S_out, 0.0)
                         for row, _ in legs])
        debit = mid_debit = float(-(sides * intr).sum()) + 0.0
        exit_ts, reason, n_sides = end_t, "settle", 1
    else:
        bar = end_t - pd.Timedelta(minutes=1)
        if bar not in pv.index:
            return None
        P = pv.loc[bar].values
        L = last_seen.loc[bar].values
        age = np.where(np.isnan(L), (bar.value - t_in.value) / 6e10, (bar.value - L) / 6e10)
        debit = float(sum(-sides[j] * V.fill(und, P[j], "buy" if sides[j] < 0 else "sell", age[j], k)
                          for j in range(len(tick))))
        mid_debit = float(-(sides * P).sum())
        stale_max = float(np.nanmax(age))
        exit_ts, reason, n_sides = end_t, "time", 2
        S_out = underlying_at(und, end_t)[0]
    fees = V.fee(und) * len(legs) * contracts * n_sides
    pnl = (credit - debit) * MULT * contracts - fees
    gross = (mid_credit - mid_debit) * MULT * contracts
    if structure == "iron_condor":
        strikes = {(r["cp"], s): r["strike"] for r, s in legs}
        width = max(strikes[("C", 1)] - strikes[("C", -1)], strikes[("P", -1)] - strikes[("P", 1)])
        risk, basis = (width - credit) * MULT * contracts, "max_loss"
    else:
        risk, basis = _margin(und, legs, S_in, fills_in) * contracts, "regT_margin"
    if not risk or risk <= 0 or not np.isfinite(risk):
        return None
    atm = _atm_iv(ch)
    return {"entry_ts": t_in, "exit_ts": exit_ts, "asset": f"opt:{und}-{structure}",
            "direction": -1, "gross_ret": gross / risk, "cost": (gross - pnl) / risk, "ret": pnl / risk,
            "pnl_usd": pnl, "gross_usd": gross, "cost_usd": gross - pnl, "risk_usd": risk, "risk_basis": basis,
            "credit": credit, "debit": debit, "exit_reason": reason, "und": und, "structure": structure,
            "expiry": expiry, "legs": " ".join(f"{'-' if s < 0 else '+'}{r['ticker']}" for r, s in legs),
            "strikes": "/".join(f"{r['strike']:g}{r['cp']}" for r, _ in legs), "S_entry": S_in, "S_exit": S_out,
            "und_source": ch.attrs.get("und_source", ""), "iv_atm": atm.get(expiry, np.nan),
            "stale_max": stale_max, "contracts": contracts}
