"""Offline tests for the macro connectors: fred_dl, macro_dl (CFTC TFF, DIX/GEX, VIX) and
macro_extra_dl (TGA, auctions, EIA). Real payloads captured 2026-10-25 live in
tests/fixtures/macro/ (FRED csv, trimmed CFTC TFF zips, DIX.csv, fiscaldata json). The ALFRED,
FRED-calendar and EIA payloads are CONSTRUCTED from the documented response shape (those APIs
need a key, none was used).

    python tests/test_conn_macro.py
"""
import json
import os
import pathlib
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="market_lab_macro_")
os.environ["MARKET_LAB_DATA"] = TMP
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ.pop("FRED_API_KEY", None)
os.environ.pop("EIA_API_KEY", None)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config
from lab.data import fred_dl, http, macro_dl, macro_extra_dl

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "macro"
T = pd.Timestamp
OVERRIDE = {}          # url-key -> bytes, to serve a modified payload on a second run
CALLS = []

# ---- constructed payloads (documented shapes) ----
ALFRED_PAYEMS = {"realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "output_type": 4, "observations": [
    {"realtime_start": "2026-03-01", "realtime_end": "2026-04-01", "date": "2025-01-01", "value": "158000"},  # "first" vintage far too late
    {"realtime_start": "2025-09-05", "realtime_end": "2025-10-02", "date": "2025-08-01", "value": "159540"},
    {"realtime_start": "2025-11-20", "realtime_end": "2025-12-15", "date": "2025-09-01", "value": "159566"},
    {"realtime_start": "2025-12-16", "realtime_end": "2026-01-08", "date": "2025-10-01", "value": "159405"},
    {"realtime_start": "2026-01-09", "realtime_end": "2026-02-10", "date": "2025-12-01", "value": "159526"},
]}
FRED_RELEASE_DATES = {"release_dates": [{"release_id": 10, "date": "2026-10-14"}, {"release_id": 10, "date": "2026-11-10"},
                                        {"release_id": 10, "date": "2026-11-10"}]}
EIA = {"response": {"total": 3, "data": [
    {"period": "2026-10-09", "series": "WCESTUS1", "value": "421000", "units": "MBBL"},
    {"period": "2026-10-16", "series": "WCESTUS1", "value": "418500", "units": "MBBL"},
    {"period": "2026-10-16", "series": "WCESTUS1", "value": None, "units": "MBBL"}]}}


def _fiscal(path, params):
    if "operating_cash_balance" in path:
        data = sum((json.loads((FX / f).read_text())["data"] for f in ["tga_2015.json", "tga_2021.json", "tga_2026.json"]), [])
        data = [{k: d[k] for k in ["record_date", "account_type", "open_today_bal", "close_today_bal"]} for d in data]
    else:
        assert "indirect_bid_pct_accepted" not in params["fields"]
        data = sum((json.loads((FX / f).read_text())["data"] for f in ["auctions_2012.json", "auctions_oct.json"]), [])
    return json.dumps({"data": data, "meta": {"total-pages": 1}}).encode()


def fake_get(url, *, params=None, headers=None, min_interval=0.0, retries=4, timeout=60, cache=None, ok404=False,
             max_age_days=None):
    params = params or {}
    CALLS.append((url, dict(params), max_age_days))
    if "fredgraph.csv" in url:
        assert max_age_days is not None, "FRED csv must refresh"
        key = f"fred_{params['id']}"
        if key in OVERRIDE:
            return OVERRIDE[key]
        f = FX / f"{key}.csv"
        if not f.exists():
            raise RuntimeError(f"no fixture for {params['id']}")
        return f.read_bytes()
    if "series/observations" in url:
        assert params["output_type"] == 4 and params["realtime_start"] == "1776-07-04"
        if params["series_id"] == "PAYEMS":
            return json.dumps(ALFRED_PAYEMS).encode()
        raise RuntimeError("no ALFRED fixture")
    if "release/dates" in url:
        assert params["include_release_dates_with_no_data"] == "true"
        return json.dumps(FRED_RELEASE_DATES if params["release_id"] == 10 else {"release_dates": []}).encode()
    if "cftc.gov" in url:
        name = url.rsplit("/", 1)[1]
        if name in OVERRIDE:
            return OVERRIDE[name]
        f = FX / name
        if f.exists():
            return f.read_bytes()
        if ok404:
            return None
        raise RuntimeError("404")
    if "squeezemetrics" in url:
        assert max_age_days is not None, "DIX must refresh"
        return OVERRIDE.get("DIX", (FX / "DIX.csv").read_bytes())
    if "fiscaldata" in url:
        return _fiscal(url, params)
    if "api.eia.gov" in url:
        return json.dumps(EIA if params["facets[series][]"] == "WCESTUS1" else {"response": {"data": []}}).encode()
    raise AssertionError(f"unexpected url {url}")


http.get = fake_get


def av(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == (T(v) if k == "date" else v)
    assert m.sum() == 1, (kw, m.sum())
    return df.loc[m].iloc[0]


def test_fred_rules():
    s = lambda sid, d: fred_dl.rule_available(sid, pd.Series([T(d)])).iloc[0]
    assert s("VIXCLS", "2026-10-22") == T("2026-10-23")                    # close -> next session
    assert s("BAMLH0A0HYM2", "2026-10-22") == T("2026-10-26")              # posted 09:35 next day -> D+2
    assert s("DEXUSEU", "2026-10-16") == T("2026-10-20")                   # H.10 Monday 16:15 -> Tuesday
    assert s("DEXUSEU", "2026-10-13") == T("2026-10-20")
    assert s("DEXUSEU", "2026-10-09") == T("2026-10-14")                   # Columbus Day Monday -> Tue release
    assert s("DCOILWTICO", "2026-10-20") == T("2026-10-22")                # Wed release, data thru Tue
    assert s("DCOILWTICO", "2026-10-21") == T("2026-10-29")
    assert s("DCOILWTICO", "2026-10-13") == T("2026-10-16")                # holiday week: Thu release
    assert s("WALCL", "2026-10-21") == T("2026-10-23")                     # Thu 16:30 -> Fri
    assert s("NFCI", "2026-10-16") == T("2026-10-21")                      # Wed 08:30
    assert s("ICSA", "2026-10-17") == T("2026-10-22")                      # Thu 08:30
    assert s("ICSA", "2025-10-11") == T("2025-11-20")                      # 2025 shutdown backlog
    assert s("PAYEMS", "2025-08-01") == T("2025-09-11")                    # conservative bound (actual Sep 5)
    assert s("PAYEMS", "2025-09-01") == T("2025-11-20")                    # shutdown override
    assert s("PAYEMS", "2024-12-01") >= T("2025-01-10")                    # Dec-2024 jobs came Jan 10
    assert s("CPIAUCSL", "2025-09-01") == T("2025-10-24")
    assert s("CPIAUCSL", "2015-01-01") >= T("2015-02-26")                  # late January CPI
    assert s("PCEPILFE", "2025-09-01") == T("2025-12-08")                  # 10:00 ET release -> next day
    assert s("GDPC1", "2025-07-01") == T("2025-12-23")
    assert s("GDPC1", "2024-10-01") >= T("2025-01-30")                     # old 120-day lag leaked here
    assert s("RSAFS", "2026-03-01") == T("2026-04-21")
    assert s("HOUST", "2025-10-01") == T("2026-01-09")
    assert s("M2SL", "2026-08-01") == T("2026-10-01")


def test_fred_series_and_upsert():
    # rows another connector put into fred_long must survive a FRED run
    fred_dl.upsert_long(pd.DataFrame({"series": "TGA", "label": "x", "group": "liquidity",
                                      "date": [T("2026-10-01")], "value": [1.0], "available": [T("2026-10-05")]}))
    ids = ["VIXCLS", "VXVCLS", "DEXUSEU", "DCOILWTICO", "PAYEMS", "UNRATE"]
    out = fred_dl.series(ids)
    assert "TGA" in set(out["series"]), "fred_dl wiped other connectors' rows"
    assert {"value", "value_first", "available"} <= set(out.columns)
    assert out["value_first"].isna().all()                                 # no key -> no first releases
    assert av(out, series="UNRATE", date="2025-09-01")["value"] == 4.4
    assert out[(out.series == "UNRATE") & (out.date == T("2025-10-01"))].empty   # never published
    assert av(out, series="VIXCLS", date="2026-10-22")["available"] == T("2026-10-23")
    w = pd.read_parquet(config.MACRO / "fred.parquet")
    assert list(w.columns) == ["vix", "vix3m", "available"] and w.index.name == "date"
    assert w.loc[T("2026-10-22"), "vix"] == 19.03 and w.loc[T("2026-10-22"), "available"] == T("2026-10-23")
    n = len(out)
    # second run: a shorter, revised payload must neither duplicate nor wipe history
    lines = (FX / "fred_VIXCLS.csv").read_text().splitlines()
    OVERRIDE["fred_VIXCLS"] = ("\n".join([lines[0]] + lines[-5:-1] + ["2026-10-22,19.50"]) + "\n").encode()
    out2 = fred_dl.series(ids)
    OVERRIDE.pop("fred_VIXCLS")
    assert len(out2) == n, (len(out2), n)
    assert av(out2, series="VIXCLS", date="2026-10-22")["value"] == 19.5
    assert av(out2, series="VIXCLS", date="2026-08-03")["value"] == 15.86
    assert not out2.duplicated(["series", "date"]).any()
    assert any(c[2] is not None for c in CALLS if "fredgraph" in c[0])


def test_fred_first_release():
    os.environ["FRED_API_KEY"] = "test"
    try:
        out = fred_dl.series(["PAYEMS"])
    finally:
        os.environ.pop("FRED_API_KEY")
    r = av(out, series="PAYEMS", date="2025-09-01")
    assert r["value_first"] == 159566 and r["available"] == T("2025-11-20") and r["value"] == 158548
    assert av(out, series="PAYEMS", date="2025-08-01")["available"] == T("2025-09-05")   # exact, not the bound
    old = av(out, series="PAYEMS", date="2025-01-01")             # vintage way past the schedule = not a first release
    assert pd.isna(old["value_first"]) and old["available"] == T("2025-02-11")
    assert pd.isna(av(out, series="PAYEMS", date="2025-11-01")["value_first"])           # not in ALFRED fixture
    # a later run without a key keeps the first-release values and their availability
    out2 = fred_dl.series(["PAYEMS"])
    r2 = av(out2, series="PAYEMS", date="2025-08-01")
    assert r2["value_first"] == 159540 and r2["available"] == T("2025-09-05")


def test_fred_calendar():
    os.environ["FRED_API_KEY"] = "test"
    try:
        fred_dl.upsert_calendar(fred_dl.computed_calendar("2026-01-01", "2026-12-31"), replace_sources=["computed"])
        fred_dl.calendar()
        fred_dl.calendar()
    finally:
        os.environ.pop("FRED_API_KEY")
    cal = pd.read_parquet(config.CALENDAR / "events.parquet")
    cpi = cal[cal["type"] == "cpi"]
    assert sorted(cpi["date"]) == [T("2026-10-14"), T("2026-11-10")]       # future date kept, no dupes
    assert (cal["source"] == "computed").sum() == 24


def test_cot():
    # the CFTC 2026 release schedule (cftc.gov, fetched 2026-10-25); * = holiday-delayed
    sched = pd.to_datetime([f"2026-{m}" for m in [
        "01-05", "01-09", "01-16", "01-23", "01-30", "02-06", "02-13", "02-20", "02-27", "03-06", "03-13", "03-20",
        "03-27", "04-03", "04-10", "04-17", "04-24", "05-01", "05-08", "05-15", "05-22", "05-29", "06-05", "06-12",
        "06-22", "06-26", "07-06", "07-10", "07-17", "07-24", "07-31", "08-07", "08-14", "08-21", "08-28", "09-04",
        "09-11", "09-18", "09-25", "10-02", "10-09", "10-16", "10-23", "10-30", "11-06", "11-16", "11-20", "11-30",
        "12-04", "12-11", "12-18", "12-28"]])
    tues = pd.date_range("2025-12-30", "2026-12-22", freq="W-TUE")
    got = pd.DatetimeIndex([macro_dl.cot_release(t) for t in tues])
    assert list(got) == list(sched), [(t.date(), g.date()) for t, g in zip(tues, got) if g not in sched]
    assert macro_dl.cot_release("2025-11-10") == T("2025-12-10")           # shutdown catch-up table
    assert macro_dl.cot_release("2025-11-25") == T("2025-12-15")

    macro_dl._cot_year_files = lambda today=None: iter([("fin_fut_txt_2006_2016.zip", 2016), ("fut_fin_txt_2026.zip", 2026)])
    df = macro_dl.cot()
    for sym in ["ES", "NQ", "YM", "RTY", "ZN", "6E", "VX"]:
        assert (df["symbol"] == sym).any(), sym
    es12 = av(df, symbol="ES", date="2012-01-10")
    assert "STOCK INDEX" in es12["market"] and es12["code"] == "13874A"     # pre-2022 naming matched by code
    assert "ICE" in av(df, symbol="RTY", date="2012-01-10")["market"]
    es = av(df, symbol="ES", date="2026-10-20")
    assert es["release"] == T("2026-10-23") and es["available"] == T("2026-10-26")
    assert abs(es["levfund_net_pct_oi"] - es["levfund_net"] / es["oi"]) < 1e-12
    assert av(df, symbol="ES", date="2016-12-27")["available"] == T("2016-12-30") + pd.offsets.BDay()
    n = len(df)
    # incremental run with only the current-year file keeps the older history
    macro_dl._cot_year_files = lambda today=None: iter([("fut_fin_txt_2026.zip", 2026)])
    df2 = macro_dl.cot()
    assert len(df2) == n and not df2.duplicated(["symbol", "date"]).any()
    # a missing past-year archive is loud
    macro_dl._cot_year_files = lambda today=None: iter([("fut_fin_txt_2019.zip", 2019), ("fut_fin_txt_2026.zip", 2026)])
    try:
        macro_dl.cot()
        raise AssertionError("missing archive was silent")
    except RuntimeError as e:
        assert "fut_fin_txt_2019.zip" in str(e)
    assert len(pd.read_parquet(config.MACRO / "cot_tff.parquet")) == n


def test_dix():
    df = macro_dl.dix_gex()
    assert {"date", "spx", "dix", "gex", "available"} <= set(df.columns)
    r = av(df, date="2026-10-23")
    assert r["available"] == T("2026-10-26") and abs(r["dix"] - 0.4659628509981996) < 1e-12
    n = len(df)
    lines = (FX / "DIX.csv").read_text().splitlines()
    OVERRIDE["DIX"] = ("\n".join([lines[0]] + lines[-3:]) + "\n").encode()
    df2 = macro_dl.dix_gex()
    OVERRIDE.pop("DIX")
    assert len(df2) == n and not df2.duplicated("date").any()


def test_treasury():
    macro_extra_dl.treasury()
    fl = pd.read_parquet(config.MACRO / "fred_long.parquet")
    tga = fl[fl["series"] == "TGA"].set_index("date")
    assert tga.loc[T("2026-10-01"), "value"] == 893699                     # closing, not opening (984,046)
    assert tga.loc[T("2026-10-02"), "value"] == 871181
    assert tga.loc[T("2021-09-30"), "value"] == 215160                     # "Federal Reserve Account" era
    assert tga.loc[T("2021-10-01"), "value"] == 132452
    assert tga.loc[T("2015-06-01"), "value"] == 175350
    assert tga.loc[T("2026-10-01"), "available"] == T("2026-10-05")        # posted next day 16:00 -> +2 bdays
    assert tga.loc[T("2026-10-02"), "available"] == T("2026-10-06")
    assert {"VIXCLS", "PAYEMS"} <= set(fl["series"])                       # FRED rows survive
    a = pd.read_parquet(config.MACRO / "treasury_auctions.parquet")
    r = a[(a["cusip"] == "912828SF8")].iloc[0]
    assert abs(r["indirect_share"] - 9279319500 / (4266304500 + 9279319500 + 10327060000)) < 1e-12
    assert r["available"] == T("2012-02-09") and r["bid_to_cover_ratio"] == 3.05
    pend = a[a["auction_date"] == T("2026-10-22")].iloc[0]
    assert pd.isna(pend["bid_to_cover_ratio"])                             # results not posted yet
    n_a, n_tga = len(a), len(tga)
    cal1 = pd.read_parquet(config.CALENDAR / "events.parquet")
    macro_extra_dl.treasury()
    a2 = pd.read_parquet(config.MACRO / "treasury_auctions.parquet")
    cal2 = pd.read_parquet(config.CALENDAR / "events.parquet")
    fl2 = pd.read_parquet(config.MACRO / "fred_long.parquet")
    assert len(a2) == n_a and (fl2["series"] == "TGA").sum() == n_tga and len(cal2) == len(cal1)
    t = cal2[cal2["source"] == "Treasury"]
    assert (t["name"] == "10-Year Note auction").any() and set(t["time"]) <= {"13:00", "11:30"}
    assert (cal2["type"] == "cpi").sum() == 2                              # other sources untouched


def test_eia():
    os.environ["EIA_API_KEY"] = "test"
    try:
        macro_extra_dl.eia()
        macro_extra_dl.eia()
    finally:
        os.environ.pop("EIA_API_KEY")
    fl = pd.read_parquet(config.MACRO / "fred_long.parquet")
    e = fl[fl["series"] == "EIA_WCESTUS1"].set_index("date")
    assert len(e) == 2
    assert e.loc[T("2026-10-16"), "available"] == T("2026-10-22")          # Wed 10:30 -> Thu
    assert e.loc[T("2026-10-09"), "available"] == T("2026-10-16")          # Columbus week: Thu release -> Fri
    g = macro_extra_dl.eia_available(pd.Series([T("2026-10-16")]), 3).iloc[0]
    assert g == T("2026-10-23")                                            # gas: Thu 10:30 -> Fri
    assert {"TGA", "VIXCLS"} <= set(fl["series"])


def main():
    test_fred_rules()
    test_fred_series_and_upsert()
    test_fred_first_release()
    test_fred_calendar()
    test_cot()
    test_dix()
    test_treasury()
    test_eia()
    print("ok")


if __name__ == "__main__":
    main()
