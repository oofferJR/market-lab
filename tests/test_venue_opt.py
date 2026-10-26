"""Options venue: downloader parsing/filtering/idempotency, chain + IV, short-premium P&L.

Offline. A fake S3 serves (a) the real sample rows from Massive's docs (tests/fixtures/opt)
and (b) a synthetic SPXW world priced with Black-76 at a KNOWN vol (r = 0, F = S), so IV,
settlement and P&L can be checked by hand.
Run:  python tests/test_venue_opt.py
"""
import gzip
import io
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab import config  # noqa: E402
from lab.data import options_dl as dl  # noqa: E402
from lab.alpha import options as O  # noqa: E402
from lab.alpha import venues  # noqa: E402
from lab.alpha.venues import opt as V  # noqa: E402

FIX = pathlib.Path(__file__).parent / "fixtures" / "opt"
TZ = config.TZ
SIG = 0.15
DAYS = pd.bdate_range("2024-03-11", "2024-03-13")       # Mon..Wed
STRIKES = np.arange(4800, 5201, 10.0)


def S_path(d):
    """Underlying close per bar open (09:30..15:59). Day 2 rallies 3%, others flat at 5000."""
    g = O.minute_grid(d)
    if d == DAYS[1]:
        return pd.Series(5000 + 150 * np.arange(len(g)) / (len(g) - 1), index=g)
    return pd.Series(5000.0, index=g)


def occ(root, exp, cp, k):
    return f"O:{root}{exp:%y%m%d}{cp}{int(round(k * 1000)):08d}"


def ns(idx):
    return idx.tz_convert("UTC").as_unit("ns").asi8


def synth_minute(d):
    S = S_path(d)
    exps = [d, d + pd.offsets.BDay(1), d + pd.Timedelta(days=30)]
    rows = []
    for e in exps:
        T = np.array([O.year_frac(t + pd.Timedelta(minutes=1), "SPXW", e) for t in S.index])
        for k in list(STRIKES) + [6000.0]:
            for cp in "CP":
                px = np.round(O.bs_price(S.values, k, T, 0.0, SIG, cp), 4)
                rows.append(pd.DataFrame({"ticker": occ("SPXW", e, cp, k), "volume": 10, "open": px,
                                          "close": px, "high": px, "low": px, "window_start": ns(S.index),
                                          "transactions": 1}))
    noise = pd.DataFrame({"ticker": [occ("SPX", d + pd.Timedelta(days=4), "C", 5000), occ("AAPL", d, "C", 170)],
                          "volume": 1, "open": 1.0, "close": 1.0, "high": 1.0, "low": 1.0,
                          "window_start": ns(S.index[:2]), "transactions": 1})
    return pd.concat(rows + [noise], ignore_index=True)


def synth_day(m):
    g = m.sort_values("window_start").groupby("ticker")
    out = pd.DataFrame({"volume": g["volume"].sum(), "open": g["open"].first(), "close": g["close"].last(),
                        "high": g["high"].max(), "low": g["low"].min(), "transactions": g["transactions"].sum()})
    out["window_start"] = int(m["window_start"].min())
    return out.reset_index()


def synth_index(d):
    S = S_path(d)
    a = pd.DataFrame({"ticker": "I:SPX", "open": S.values, "high": S.values, "low": S.values, "close": S.values,
                      "window_start": ns(S.index)})
    b = a.assign(ticker="I:NDX", open=18000.0, high=18000.0, low=18000.0, close=18000.0)
    return pd.concat([a, b], ignore_index=True)


def gz(df):
    return gzip.compress(df.to_csv(index=False).encode())


class NoKey(Exception):
    def __init__(self, k):
        super().__init__(f"NoSuchKey {k}")
        self.response = {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}


class FakeS3:
    def __init__(self, objs):
        self.objs, self.calls = objs, []

    def get_object(self, Bucket, Key):
        self.calls.append(Key)
        if Key not in self.objs:
            raise NoKey(Key)
        return {"Body": io.BytesIO(self.objs[Key])}


def build_s3():
    objs = {}
    for d in DAYS:
        m = synth_minute(d)
        objs[dl.key("minute", d)] = gz(m)
        objs[dl.key("day", d)] = gz(synth_day(m))
        objs[dl.key("index", d)] = gz(synth_index(d))
    return FakeS3(objs)


def q(sql):
    return duckdb.connect().execute(sql).df()


def test_real_sample_shape():
    m = pd.read_csv(FIX / "minute_aggs_sample.csv")
    p = dl.parse(m, "2023-03-13")
    assert list(p["ticker"].unique()) == ["SPY230327P00390000"]
    r = p.iloc[0]
    assert (r["und"], r["cp"], r["strike"], r["expiry"]) == ("SPY", "P", 390.0, pd.Timestamp("2023-03-27"))
    assert r["ts"] == pd.Timestamp("2023-03-13 09:53", tz=TZ), r["ts"]       # ns UTC -> NY (EDT)
    d = dl.parse(pd.read_csv(FIX / "day_aggs_sample.csv"), "2023-03-13", unds=["SPY", "IWM"])
    assert set(d["und"]) == {"SPY", "IWM"} and len(d) == 2                  # NANOS dropped by und filter
    assert d.loc[d["und"] == "IWM", "strike"].item() == 137.0
    # the streaming pre-filter must not confuse SPX with SPXW
    body = gz(pd.DataFrame({"ticker": ["O:SPX240315C05000000", "O:SPXW240315C05000000"], "volume": 1,
                            "open": 1, "close": 1, "high": 1, "low": 1, "window_start": 0, "transactions": 1}))
    got = pd.concat(dl.parse(c, "2024-03-15", ["SPXW"]) for c in dl.stream(io.BytesIO(body), ["SPXW"]))
    assert got["ticker"].tolist() == ["SPXW240315C05000000"]


def test_missing_key():
    for k in ("MASSIVE_S3_KEY", "MASSIVE_S3_SECRET"):
        os.environ.pop(k, None)
    try:
        dl.day(["SPXW"], "2024-03-11", "2024-03-11")
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert "MASSIVE_S3_KEY" in str(e)


def test_download(s3):
    dl._s3 = lambda: s3
    dl.index(["SPX"], "2024-03-11", "2024-03-13")
    ib = pd.read_parquet(config.bars_dir("index", "SPX") / "2024.parquet")
    assert len(ib) == 3 * 390 and ib.index.tz is not None
    assert not (config.BARS / "asset_class=index" / "symbol=NDX").exists() or \
        not list((config.BARS / "asset_class=index" / "symbol=NDX").glob("*.parquet"))

    dl.minute(["SPXW"], "2024-03-11", "2024-03-13", dte_max=1, moneyness=0.02)
    mf = (config.OPTIONS / "minute" / "und=SPXW" / "year=2024.parquet").as_posix()
    df_ = (config.OPTIONS / "day" / "und=SPXW" / "year=2024.parquet").as_posix()
    m = q(f"select * from read_parquet('{mf}')")
    assert set(m["und"]) == {"SPXW"}
    assert m["dte"].between(0, 1).all() and set(m["dte"]) == {0, 1}
    assert m["strike"].min() >= 4900 and m["strike"].max() <= 5100 * 1.02 + 1e-9    # band from the forward
    d1 = m[m["date"] == DAYS[0]]
    assert d1["strike"].min() == 4900 and d1["strike"].max() == 5100                # flat day: 5000 +- 2%
    assert (m["available"] == m["date"] + pd.offsets.BDay(1)).all()
    day = q(f"select * from read_parquet('{df_}')")
    assert 6000.0 in set(day["strike"]) and day["expiry"].max() > DAYS[-1] + pd.Timedelta(days=20)  # day table unfiltered
    assert not day["ticker"].str.startswith("O:").any()
    n_m, n_d = len(m), len(day)
    # overlapping re-run: no duplicates, nothing wiped
    dl.minute(["SPXW"], "2024-03-12", "2024-03-13", dte_max=1, moneyness=0.02)
    m2 = q(f"select count(*) n, count(distinct (ticker, ts)) u from read_parquet('{mf}')")
    assert m2["n"].item() == n_m == m2["u"].item(), (m2, n_m)
    assert q(f"select count(*) n from read_parquet('{df_}')")["n"].item() == n_d
    # incremental default continues after the last stored date -> nothing to do
    s3.calls.clear()
    dl.minute(["SPXW"], None, "2024-03-13")
    assert not s3.calls
    dl.index(["SPX"], "2024-03-12", "2024-03-12")
    assert len(pd.read_parquet(config.bars_dir("index", "SPX") / "2024.parquet")) == 3 * 390


def test_chain():
    ts = pd.Timestamp("2024-03-11 10:00", tz=TZ)
    ch = O.chain("SPXW", ts, dte=0)
    assert len(ch) and (ch["last_ts"] <= ts).all() and (ch["expiry"] == DAYS[0]).all()
    assert abs(ch["F"].iloc[0] - 5000) < 0.05 and abs(ch["S"].iloc[0] - 5000) < 1e-9
    atm = ch[ch["strike"] == 5000]
    assert np.allclose(atm["iv"], SIG, atol=2e-3), atm[["cp", "iv"]]
    c = atm[atm["cp"] == "C"]["delta"].item()
    assert 0.49 < c < 0.51
    near = ch[(ch["strike"] - 5000).abs() <= 50].dropna(subset=["iv"])
    assert np.allclose(near["iv"], SIG, atol=5e-3)
    # no lookahead: a print in the 10:00 bar is not visible at 10:00
    assert (ch["last_ts"] == ts).all()                     # 09:59 bar, known at 10:00
    assert O.chain("SPXW", "2024-03-11 09:30", dte=0).empty


def test_short_premium():
    t = O.short_premium("SPXW", dte=0, structure="straddle", entry_time="10:00", stop_mult=2.0)
    assert len(t) == 3, (t, t.attrs)
    for c in ("entry_ts", "exit_ts", "asset", "direction", "gross_ret", "cost", "ret"):
        assert c in t
    assert (t["direction"] == -1).all() and str(t["entry_ts"].iloc[0].tz) == TZ
    assert np.allclose(t["ret"], t["gross_ret"] - t["cost"])
    assert t["und_source"].str.startswith("index:SPX").all()
    # day 1, flat at 5000: hand-computed settlement P&L
    r = t.iloc[0]
    T = O.year_frac(pd.Timestamp("2024-03-11 10:00", tz=TZ), "SPXW", DAYS[0])
    p = round(float(O.bs_price(5000, 5000, T, 0, SIG, "C")), 4)          # 09:59 bar close
    h = max(0.10, 0.03 * p) / 2
    credit = 2 * (p - h)
    assert r["exit_reason"] == "settle" and r["strikes"] == "5000C/5000P"
    assert abs(r["credit"] - credit) < 1e-9 and r["debit"] == 0 and r["S_exit"] == 5000
    assert abs(r["pnl_usd"] - (credit * 100 - 2 * 1.00)) < 1e-6, (r["pnl_usd"], credit)
    assert abs(r["gross_usd"] - 2 * p * 100) < 1e-6
    margin = 100 * ((p - h) + max(0.15 * 5000, 500)) + 100 * (p - h)    # larger side + other premium (premium = fill)
    assert abs(r["risk_usd"] - margin) < 1e-6 and r["risk_basis"] == "regT_margin"
    assert r["exit_ts"] == pd.Timestamp("2024-03-11 16:00", tz=TZ)
    # day 2 rallies 3%: the straddle gets stopped for a loss at ~2x credit
    r2 = t.iloc[1]
    assert r2["exit_reason"] == "stop" and r2["pnl_usd"] < 0
    assert r2["debit"] >= 2 * r2["credit"] and r2["debit"] < 2.3 * r2["credit"]
    assert r2["exit_ts"] > r2["entry_ts"]
    # no stop -> held to settlement at intrinsic of the 15:59 close
    t_ns = O.short_premium("SPXW", dte=0, structure="straddle", stop_mult=None)
    r3 = t_ns.iloc[1]
    K = float(r3["strikes"].split("C")[0])
    assert r3["exit_reason"] == "settle" and abs(r3["S_exit"] - 5150) < 1e-9
    assert abs(r3["debit"] - (5150 - K)) < 1e-9
    assert abs(r3["pnl_usd"] - ((r3["credit"] - (5150 - K)) * 100 - 2)) < 1e-6
    # iron condor: defined risk, loss bounded by max loss + fees
    ic = O.short_premium("SPXW", dte=0, structure="iron_condor", short_delta=0.15, wing_width=30, stop_mult=None)
    assert len(ic) == 3 and (ic["risk_basis"] == "max_loss").all()
    assert (ic["pnl_usd"] >= -ic["risk_usd"] - 4 * 1.0 - 1e-6).all()
    assert (ic["pnl_usd"] < ic["credit"] * 100).all()
    sc = ic["strikes"].iloc[0].split("/")
    assert float(sc[2][:-1]) - float(sc[0][:-1]) == 30 and sc[2].endswith("C")
    # strangle by moneyness, time exit
    st = O.short_premium("SPXW", dte=0, structure="strangle", moneyness=0.01, exit="time", exit_time="15:30",
                         stop_mult=None)
    assert (st["exit_reason"] == "time").all() and st["strikes"].iloc[0] == "5050C/4950P"
    assert (st["exit_ts"].dt.strftime("%H:%M") == "15:30").all()
    # 1DTE held to the next day's settlement
    one = O.short_premium("SPXW", dte=1, structure="straddle", stop_mult=None, end="2024-03-12")
    assert len(one) == 2 and (one["exit_ts"].dt.normalize().dt.tz_localize(None) == one["expiry"]).all()
    assert abs(one.iloc[0]["S_exit"] - 5150) < 1e-9                      # day-2 close settles day-1's 1DTE
    # placebo: same days, random minute in 09:45-15:00, reproducible
    p1 = O.short_premium("SPXW", dte=0, structure="straddle", placebo_seed=7)
    p2 = O.short_premium("SPXW", dte=0, structure="straddle", placebo_seed=7)
    assert len(p1) == len(t) and p1["entry_ts"].equals(p2["entry_ts"]) and p1["placebo"].all()
    hm = p1["entry_ts"].dt.hour * 60 + p1["entry_ts"].dt.minute
    assert hm.between(585, 900).all()


def test_proxy_underlying():
    """Without index bars, SPY minute bars x a ratio calibrated on 09:30-09:45 parity."""
    import shutil
    shutil.rmtree(config.BARS / "asset_class=index")
    for d in DAYS:
        s = S_path(d) / 10 * 0.998                                        # SPY trades at a discount
        b = pd.DataFrame({"open": s.values, "high": s.values, "low": s.values, "close": s.values,
                          "volume": 1000.0}, index=pd.DatetimeIndex(s.index, name="ts"))
        p = config.bars_dir("stocks", "SPY") / "2024.parquet"
        if p.exists():
            b = pd.concat([pd.read_parquet(p), b])
        b.to_parquet(p)
    O.clear_cache()
    S, src = O.underlying_at("SPXW", "2024-03-11 10:00")
    assert src.startswith("stocks:SPY") and "parity" in src and abs(S - 5000) < 0.5, (S, src)
    assert abs(O.settlement("SPXW", DAYS[1]) - 5150) < 1.0
    t = O.short_premium("SPXW", dte=0, structure="straddle", stop_mult=None)
    assert len(t) == 3 and t["und_source"].str.startswith("stocks:SPY").all()


def test_venue():
    venues.load_all()
    v, sym = venues.split("opt:SPXW240311C05000000")
    assert v.prefix == "opt"
    b = v.bars(sym, freq="1m")
    assert len(b) == 390 and str(b.index.tz) == TZ and b.index.is_monotonic_increasing
    assert b.index[0] == pd.Timestamp("2024-03-11 09:30", tz=TZ)
    b2 = v.bars(sym, start="2024-03-11 12:00", end="2024-03-11 13:00", freq="1m")
    assert len(b2) == 60
    d = v.bars(sym, freq="1d")
    assert len(d) == 1 and d.index[0] == pd.Timestamp("2024-03-11 16:00", tz=TZ)
    assert abs(v.cost(sym, 5.0) - 2 * (0.15 / 2 + 0.01) / 5) < 1e-12          # 3% spread beats 0.10 tick
    assert abs(v.cost(sym, 0.5) - 2 * (0.05 / 2 + 0.01) / 0.5) < 1e-12        # min tick 0.05 under $3
    assert abs(v.cost("SPY240311C00500000", 2.0) - 2 * (0.04 / 2 + 0.0065) / 2) < 1e-12
    assert abs(V.fill("SPXW", 5.0, "sell", 20) - (5.0 - 0.075 - 0.075 * 2)) < 1e-12         # 20 min stale = 2 half-spreads
    assert abs(V.fill("SPXW", 5.0, "buy", 600) - (5.0 + 0.075 * 4)) < 1e-12                 # capped at 3 extra
    a = v.assets()
    assert a and all(V.TICKER.match(x) for x in a) and all(x.startswith("SPXW240313") or x[4:10] > "240313" for x in a)


def main():
    test_real_sample_shape()
    test_missing_key()
    test_download(build_s3())
    test_chain()
    test_short_premium()
    test_venue()
    test_proxy_underlying()
    print("ok")


if __name__ == "__main__":
    main()
