"""Offline tests for data pack 1: cboe_dl (vol indexes, put/call), sentiment_dl (AAII, NAAIM,
FINRA margin, CNN fear & greed), cot_full_dl (CFTC disaggregated + legacy, commodities),
deribit_dl (DVOL, hist vol, funding, option snapshots, expiries) and the `idx` venue.

Every fixture in tests/fixtures/pack1/ is a REAL payload captured 2026-10-25, trimmed (fewer
rows; CFTC zips keep only the parsed columns of our contracts; the AAII .xls is whole, gzipped).

    python tests/test_data_pack1.py
"""
import gzip
import json
import os
import pathlib
import sys
import tempfile
from datetime import date

TMP = tempfile.mkdtemp(prefix="market_lab_pack1_")
os.environ["MARKET_LAB_DATA"] = TMP
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd
import requests

from lab import config
from lab.data import cboe_dl, cot_full_dl, deribit_dl, http, sentiment_dl

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "pack1"
T = pd.Timestamp
OVERRIDE = {}
CALLS = []


def fx(name):
    return (FX / name).read_bytes()


def fake_get(url, params=None, headers=None, ok404=False, **kw):
    params = params or {}
    CALLS.append(url)
    if url in OVERRIDE:
        return OVERRIDE[url]
    if "us_indices/daily_prices/" in url:
        n = url.rsplit("/", 1)[1].replace("_History.csv", "")
        if (FX / f"cboe_{n}.csv").exists():
            return fx(f"cboe_{n}.csv")
        raise requests.HTTPError("403 Client Error: Forbidden")
    if "volume_and_call_put_ratios/" in url:
        n = url.rsplit("/", 1)[1].replace(".csv", "")
        if (FX / f"cboe_{n}.csv").exists():
            return fx(f"cboe_{n}.csv")
        raise requests.HTTPError("404 Client Error")
    if "market_statistics/daily/" in url:
        d = url.rsplit("/", 1)[1][:10]
        if (FX / f"cboe_pc_{d}.json").exists():
            return fx(f"cboe_pc_{d}.json")
        raise requests.HTTPError("403 Client Error: Forbidden")
    if url == sentiment_dl.AAII_URL:
        return gzip.decompress(fx("aaii_sentiment.xls.gz"))
    if url == sentiment_dl.NAAIM_MEDIA:
        return fx(f"naaim_media_p{params['page']}.json")
    if "USE_Data-since-Inception_2026-08-19" in url:
        return fx("naaim_USE_Data-since-Inception_2026-08-19.xlsx")
    if url == sentiment_dl.FINRA_URL:
        return fx("finra_margin.xlsx")
    if url == sentiment_dl.CNN_URL:
        raise requests.HTTPError("418 Client Error: I'm a teapot")
    if url.startswith(cot_full_dl.BASE):
        f = FX / ("cftc_" + url.rsplit("/", 1)[1])
        if f.exists():
            return f.read_bytes()
        return None if ok404 else (_ for _ in ()).throw(requests.HTTPError("404"))
    if url.startswith(deribit_dl.API):
        m = url.rsplit("/", 1)[1]
        cur = params.get("currency", "").lower()
        if m == "get_volatility_index_data":
            res = {"1D": "1d", "3600": "1h"}[params["resolution"]]
            f = FX / f"deribit_dvol_{cur}_{res}.json"
            return f.read_bytes() if f.exists() else json.dumps({"result": {"data": [], "continuation": None}}).encode()
        if m == "get_historical_volatility":
            f = FX / f"deribit_hv_{cur}.json"
            return f.read_bytes() if f.exists() else b'{"result": []}'
        if m == "get_funding_rate_history":
            return fx("deribit_funding_btc.json") if params["instrument_name"].startswith("BTC") else b'{"result": []}'
        if m == "get_book_summary_by_currency":
            return fx(f"deribit_book_{cur}_option.json")
        if m == "get_instruments":
            f = FX / f"deribit_inst_{cur}_{params['kind']}.json"
            return f.read_bytes() if f.exists() else b'{"result": []}'
    raise AssertionError(f"unexpected url in test: {url} {params}")


http.get = fake_get


# ---------------------------------------------------------------- Cboe
idx = cboe_dl.indices(["VIX", "VVIX", "VIX9D", "VXSPX"])          # VXSPX: 403 -> reported, not fatal
assert set(idx["series"]) == {"VIX", "VVIX", "VIX9D"}, set(idx["series"])
v = idx[idx["series"] == "VIX"].set_index("date")
assert v.loc[T("2026-10-23"), "close"] == 19.45 and v.loc[T("2026-10-23"), "high"] == 20.66
assert v.loc[T("2026-10-23"), "available"] == T("2026-10-26")    # Friday close -> Monday
vv = idx[idx["series"] == "VVIX"].set_index("date")
assert vv.loc[T("2026-10-23"), "close"] == vv.loc[T("2026-10-23"), "open"] == 109.7   # single-value file
n_idx = len(idx)
idx2 = cboe_dl.indices(["VIX", "VVIX", "VIX9D"])
assert len(idx2) == n_idx, "re-run duplicated index rows"

pc = cboe_dl.putcall(today="2019-10-11")
assert set(pc["product"]) == {"total", "equity", "spx", "index", "etp", "vix"}
eq = pc[pc["product"] == "equity"].set_index("date")
assert eq.loc[T("2006-11-01"), "pc_ratio"] == 0.64 and eq.loc[T("2006-11-01"), "puts"] == 623929
spx = pc[pc["product"] == "spx"].set_index("date")
assert spx.loc[T("2010-07-06"), "puts"] == 446308 and spx.loc[T("2010-07-06"), "calls"] == 233843   # puts first in that file
d7 = pc[pc["date"] == T("2019-10-07")].set_index("product")
assert d7.loc["spx", "source"] == "cboe_daily" and d7.loc["spx", "call_oi"] == 4868638
assert d7.loc["equity", "available"] == T("2019-10-08")
n_pc = len(pc)
blob = json.loads(fx("cboe_pc_2019-10-07.json"))
blob["ratios"][0]["value"] = "9.99"                                  # revised TOTAL ratio on a re-fetch
OVERRIDE[cboe_dl.PC_DAILY.format(T("2019-10-07"))] = json.dumps(blob).encode()
pc2 = cboe_dl.putcall(since="2019-10-10", today="2019-10-11")
assert len(pc2) == n_pc, (len(pc2), n_pc)                            # archive rows kept, nothing duplicated
assert pc2[(pc2["product"] == "total") & (pc2["date"] == T("2019-10-07"))]["pc_ratio"].iloc[0] == 9.99
OVERRIDE.clear()
cur = cboe_dl.parse_pc_daily(fx("cboe_pc_2026-10-23.json"), "2026-10-23").set_index("product")
assert cur.loc["spx", "pc_ratio"] == 1.25 and cur.loc["total", "total_oi"] == 665746029
assert cur.loc["spx", "available"] == T("2026-10-26")

# ---------------------------------------------------------------- sentiment
sentiment_dl._now_ny = lambda: T("2026-10-25 02:00", tz=config.TZ)
rep = sentiment_dl.run()
assert rep["cnn"].startswith("skipped") and "418" in rep["cnn"], rep["cnn"]   # blocked: no header spoofing
s = pd.read_parquet(config.MACRO / "sentiment.parquet")
a = s[s["series"] == "aaii_bull_bear"].set_index("date")
assert abs(a.loc[T("2026-10-22"), "value"] - (-0.089386)) < 1e-5
assert a.loc[T("2026-10-22"), "available"] == T("2026-10-23")        # Thursday report -> Friday
assert len(a) > 2000 and a.index.min().year == 1987
n_ = s[s["series"] == "naaim_mean"].set_index("date")
assert n_.loc[T("2026-08-19"), "value"] == 94.49
assert n_.loc[T("2026-08-19"), "available"] == T("2026-08-21")       # uploaded Thu 08-20 10:22 ET
assert n_.loc[T("2026-08-12"), "available"] == T("2026-08-21")       # no public file that week: next upload
assert n_.loc[T("2026-07-29"), "available"] == T("2026-07-31")
assert n_.loc[T("2006-07-05"), "available"] == T("2006-07-07")       # before the media library: Wed + 2 bdays
f = s[s["series"] == "finra_debit"].set_index("date")
assert f.loc[T("2026-09-30"), "value"] == 1480054
assert f.loc[T("2026-08-31"), "available"] == T("2026-09-23")        # after the 22nd of the next month
assert f.loc[T("2026-09-30"), "available"] == T("2026-10-26")        # first seen Sun 10-25 -> next session
n_s = len(s)
sentiment_dl._now_ny = lambda: T("2026-11-05 12:00", tz=config.TZ)
sentiment_dl.run(["aaii", "naaim", "finra"])
s2 = pd.read_parquet(config.MACRO / "sentiment.parquet")
assert len(s2) == n_s, "re-run duplicated sentiment rows"
f2 = s2[s2["series"] == "finra_debit"].set_index("date")
assert f2.loc[T("2026-09-30"), "available"] == T("2026-10-26")       # first-seen availability kept
# CNN from a hand-saved browser file
manual = config.RAW / "cnn" / "fear_greed.json"
manual.parent.mkdir(parents=True, exist_ok=True)
manual.write_bytes(fx("cnn_fear_greed.json"))
sentiment_dl.run(["cnn"])
s3 = pd.read_parquet(config.MACRO / "sentiment.parquet")
c = s3[s3["series"] == "cnn_fg"].set_index("date")
assert abs(c.loc[T("2026-10-23"), "value"] - 20.9809523809524) < 1e-9 and c.loc[T("2026-10-23"), "available"] == T("2026-10-26")
assert (c.index.weekday < 5).all() and c.index.is_unique
assert {"cnn_put_call_options", "cnn_junk_bond_demand"} <= set(s3["series"])
assert len(s3[s3["source"] != "cnn"]) == n_s

# ---------------------------------------------------------------- CFTC commodities
today = date(2026, 10, 25)
dis = cot_full_dl.download("disagg", today=today)
assert set(dis["symbol"]) == {"CL", "GC"}
cl = dis[dis["symbol"] == "CL"].set_index("date")
r = cl.loc[T("2026-10-20")]
assert r["oi"] == 1835144 and r["mm_net"] == 163413 - 127226 and abs(r["mm_net_pct_oi"] - 36187 / 1835144) < 1e-12
assert r["release"] == T("2026-10-23") and r["available"] == T("2026-10-26")
assert cl.loc[T("2016-12-27"), "mm_z3y"] == cl.loc[T("2016-12-27"), "mm_z3y"]            # not NaN after 3y
assert cl.loc[T("2006-06-13"), "mm_z3y"] != cl.loc[T("2006-06-13"), "mm_z3y"]            # NaN before 52 reports
w = cl["mm_net_pct_oi"].loc[:T("2016-12-27")].tail(156)
assert abs(cl.loc[T("2016-12-27"), "mm_z3y"] - (w.iloc[-1] - w.mean()) / w.std()) < 1e-9  # trailing, ends at the row
n_dis = len(dis)
dis2 = cot_full_dl.download("disagg", since="2026-01-01", today=today)
assert len(dis2) == n_dis and dis2["date"].min() == T("2006-06-13"), "incremental run lost history"
leg = cot_full_dl.download("legacy", today=today)
zw = leg[leg["symbol"] == "ZW"].set_index("date")
assert zw.index.min() == T("1986-01-15") and T("1997-12-30") in zw.index and T("1998-01-06") in zw.index
assert set(zw["code"]) == {"001601", "001602"}                         # 1998 renumbering chained
assert zw.loc[T("2026-10-20"), "available"] == T("2026-10-26")
assert leg[leg["symbol"] == "CL"]["noncomm_z3y"].notna().sum() > 1000

# ---------------------------------------------------------------- Deribit
now = T("2026-10-26 00:10", tz=config.TZ)
dv = deribit_dl.dvol(since="2026-10-18", now=now)
b1 = dv[(dv["currency"] == "BTC") & (dv["resolution"] == "1d")].set_index("ts")
k = T("2026-10-22 20:00", tz=config.TZ)                               # 10-23 00:00 UTC candle
assert b1.loc[k, "close"] == 37.35 and b1.loc[k, "available"] == T("2026-10-26")   # closes Fri 20:00 ET -> Mon
assert set(dv["resolution"]) == {"1d", "1h"} and "ETH" in set(dv["currency"])
n_dv = len(dv)
assert len(deribit_dl.dvol(since="2026-10-18", now=now)) == n_dv
hv = deribit_dl.hist_vol()
assert len(hv) == 24 and hv["available"].min() >= T("2026-10-23")
fu = deribit_dl.funding(since="2026-10-24", now=now)
assert set(fu["pair"]) == {"BTC-PERPETUAL"} and len(fu) == 24 and fu["ts"].is_unique
assert (fu["funding_rate"] == fu["interest_8h"]).all()
snap = deribit_dl.options(now=T("2026-10-25 02:07", tz=config.TZ))
btc = snap[snap["currency"] == "BTC"]
assert len(btc) == 16 and btc["mark_iv"].notna().all() and set(btc["cp"]) <= {"C", "P"}
row = btc[btc["instrument"] == "BTC-27NOV26-73000-P"].iloc[0]
assert row["strike"] == 73000 and row["expiry"] == T("2026-11-27 08:00", tz="UTC") and row["available"] == T("2026-10-26")
eth = snap[snap["currency"] == "ETH"]
assert len(eth) == 8 and eth["expiry"].notna().all() and eth["strike"].notna().all()   # parsed from names
deribit_dl.options(now=T("2026-10-26 02:07", tz=config.TZ))
allsnap = pd.read_parquet(config.LAKE / "deribit" / "option_snapshots" / "2026-10.parquet")
assert allsnap["fetched_at"].nunique() == 2 and len(allsnap) == 2 * len(snap)
ex = pd.read_parquet(config.LAKE / "deribit" / "expiries.parquet")
assert (ex["first_seen"] == T("2026-10-25")).all() and (ex["last_seen"] == T("2026-10-26")).all()
assert {"option", "future"} <= set(ex["kind"])

# ---------------------------------------------------------------- idx venue
from lab.alpha import venues as V
from lab.alpha.venues import _lake as L
L.reset()
V.load_all()
ven = V.REGISTRY["idx"]
assert ven.extra["tradable"] is False and ven.cost("VIX", 20.0) != ven.cost("VIX", 20.0)
assets = set(ven.assets())
for a_ in ["VIX", "VIX9D", "VVIX", "PC_EQUITY", "PC_SPX", "AAII_BULL_BEAR", "NAAIM_MEAN", "FINRA_DEBIT", "CNN_FG",
           "COT_CL_MM", "COT_GC_MMZ", "COT_ZW_NONCOMM", "DVOL_BTC"]:
    assert a_ in assets, a_
b = ven.bars("VIX")
assert str(b.index.tz) == config.TZ and b.index.is_unique and b.index.is_monotonic_increasing
assert b.loc[T("2026-10-26", tz=config.TZ), "close"] == 19.45           # Friday's close sits on Monday
assert T("2026-10-23", tz=config.TZ) not in b.index or b.loc[T("2026-10-23", tz=config.TZ), "close"] != 19.45
bc = ven.bars("COT_CL_MM", start="2026-10-01")
assert bc.loc[T("2026-10-26", tz=config.TZ), "close"] == cl.loc[T("2026-10-20"), "mm_net_pct_oi"]
ba = ven.bars("AAII_BULL_BEAR")
assert abs(ba.loc[T("2026-10-23", tz=config.TZ), "close"] + 0.089386) < 1e-5
bd = ven.bars("DVOL_BTC")
assert bd.loc[T("2026-10-26", tz=config.TZ), "close"] == 38.31           # Sat/Sun/Fri candles -> Monday, latest wins
bp = ven.bars("PC_EQUITY")
assert bp.loc[T("2019-10-08", tz=config.TZ), "close"] == d7.loc["equity", "pc_ratio"]
assert ven.bars("NOPE").empty and ven.bars("COT_CL_XX").empty
print("ok")
