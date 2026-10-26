"""Offline tests for data pack 2: treasury_curve_dl, fedtext_dl, schedule_dl, weather_dl,
corpactions_dl (+ daily_adj) and the adjusted stk venue.

Real payloads captured 2026-10-25 live in tests/fixtures/pack2/ (Treasury CSVs, Fed JSON
listings / pages / press-conference PDF / Beige Book index, BEA / Census / CFTC / TreasuryDirect
schedules, FOMC calendar, NOAA CPC degree days + climatology, Yahoo NVDA chart events). The BLS
ICS and the Massive splits/dividends payloads are CONSTRUCTED from the documented formats
(bls.gov refused this machine with 403; Massive needs a key, none was used).

    python tests/test_data_pack2.py
"""
import json
import os
import pathlib
import re
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="market_lab_pack2_")
os.environ["MARKET_LAB_DATA"] = TMP
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
os.environ.pop("MASSIVE_API_KEY", None)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from lab import config  # noqa: E402
from lab.data import corpactions_dl, fedtext_dl, fred_dl, http, schedule_dl, treasury_curve_dl, weather_dl  # noqa: E402

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "pack2"
B = lambda n: (FX / n).read_bytes()  # noqa: E731
T = pd.Timestamp
OVERRIDE: dict[str, bytes | None] = {}
CALLS: list[str] = []

BLS_ICS = b"""BEGIN:VCALENDAR\r
VERSION:2.0\r
PRODID:-//Bureau of Labor Statistics//Release Calendar//EN\r
BEGIN:VEVENT\r
DTSTART;TZID=US-Eastern:20261106T083000\r
DTEND;TZID=US-Eastern:20261106T083000\r
SUMMARY:Employment Situation for October 2026\r
UID:bls-empsit-20261106\r
END:VEVENT\r
BEGIN:VEVENT\r
DTSTART;TZID=US-Eastern:20261112T083000\r
SUMMARY:Consumer Price Index for October 2026\r
END:VEVENT\r
BEGIN:VEVENT\r
DTSTART;TZID=US-Eastern:20261104T100000\r
SUMMARY:Job Openings and Labor Turnover Survey for Sep\r
 tember 2026\r
END:VEVENT\r
END:VCALENDAR\r
"""
MASSIVE_SPLITS = {"request_id": 1, "status": "OK", "results": [
    {"adjustment_type": "forward_split", "execution_date": "2020-08-31", "historical_adjustment_factor": 0.25,
     "id": "Eaapl2020", "split_from": 1, "split_to": 4, "ticker": "AAPL"}]}
MASSIVE_DIVS_P1 = {"request_id": 2, "status": "OK", "next_url": "https://api.massive.com/stocks/v1/dividends?cursor=abc",
                   "results": [{"cash_amount": 0.26, "currency": "USD", "declaration_date": "2025-07-31",
                                "distribution_type": "recurring", "ex_dividend_date": "2025-08-11", "frequency": 4,
                                "historical_adjustment_factor": 0.997899, "id": "Ed1", "pay_date": "2025-08-14",
                                "record_date": "2025-08-11", "split_adjusted_cash_amount": 0.26, "ticker": "AAPL"}]}
MASSIVE_DIVS_P2 = {"request_id": 3, "status": "OK", "results": [
    {"cash_amount": 0.25, "currency": "USD", "declaration_date": None, "distribution_type": "recurring",
     "ex_dividend_date": "2025-05-12", "frequency": 4, "id": "Ed0", "pay_date": "2025-05-15",
     "record_date": "2025-05-12", "split_adjusted_cash_amount": 0.25, "ticker": "AAPL"}]}

TSY_EMPTY = b'Date,"1 Mo","3 Mo"\n'


def fake_get(url, *, params=None, headers=None, min_interval=0.0, retries=4, timeout=60, cache=None, ok404=False,
             max_age_days=None):
    params = params or {}
    CALLS.append(url)
    for k, v in OVERRIDE.items():
        if k in url:
            return v
    # --- Treasury
    if "daily-treasury-rates.csv" in url:
        y, typ = str(params.get("field_tdr_date_value")), params.get("type")
        name = {("2026", "daily_treasury_yield_curve"): "tsy_nominal_2026.csv",
                ("2012", "daily_treasury_yield_curve"): "tsy_nominal_2012.csv",
                ("2026", "daily_treasury_real_yield_curve"): "tsy_real_2026.csv",
                ("2026", "daily_treasury_bill_rates"): "tsy_bill_2026.csv"}.get((y, typ))
        return B(name) if name else TSY_EMPTY
    # --- Fed
    if url.endswith("/json/ne-press.json"):
        return B("ne-press.json")
    if url.endswith("/json/ne-speeches.json"):
        return B("ne-speeches.json")
    if url.endswith("/json/ne-testimony.json"):
        return B("ne-testimony.json")
    if "beige-book-default.htm" in url:
        return B("beige-book-default.htm")
    if re.search(r"/monetarypolicy/beigebook\d{4}\.htm$", url):
        return None                                           # older yearly indexes: 404 here
    if "beigebook" in url and "summary" in url:
        return B("beigebook202610-summary.htm")
    if "FOMCpresconf" in url:
        return B("FOMCpresconf20260916.pdf") if "20260916" in url else None
    if "fomcprojtabl" in url:
        return None                                           # SEP falls back to the press-release page
    if "fomcminutes" in url:
        return B("fomcminutes20260916.htm")
    if "/pressreleases/monetary" in url:
        if "20260729a" in url:                               # previous statement with a different decision
            return B("monetary20260916a.htm").replace(
                b"The Committee decided to raise the target range for the federal funds rate by 1/4 percentage point "
                b"to 3-3/4 to 4 percent", b"The Committee decided to maintain the target range for the federal funds "
                b"rate at 3-1/2 to 3-3/4 percent").replace(b"Inflation remains elevated.", b"Inflation has eased somewhat.")
        return B("monetary20260916a.htm")
    if "/newsevents/speech/" in url or "/newsevents/testimony/" in url:
        return B("waller20261008a.htm")
    if "fomccalendars.htm" in url:
        return B("fomccal.htm")
    # --- schedules
    if "bls.gov" in url:
        return BLS_ICS
    if "bea.gov" in url:
        return B("bea_schedule.htm")
    if "census.gov" in url:
        return B("census_calendar_2026.htm") if re.search(r"listview-\d{4}", url) else B("census_calendar.htm")
    if "treasurydirect.gov" in url:
        return B("td_upcoming.json")
    if "cftc.gov" in url:
        return B("cftc_sched.htm")
    # --- degree days
    if "cpc.ncep.noaa.gov" in url:
        name = url.rsplit("/daily_data/", 1)[1]
        m = {"2026/Population.Heating.txt": "2026_Population.Heating.txt",
             "2026/Population.Cooling.txt": "2026_Population.Cooling.txt",
             "2012/Population.Heating.txt": "2012_Population.Heating.txt",
             "climatology/1981-2010/Population.Heating.txt": "clim_Population.Heating.txt",
             "climatology/1981-2010/Population.Cooling.txt": "clim_Population.Cooling.txt"}.get(name)
        return B(m) if m else None
    # --- corporate actions
    if "finance.yahoo.com" in url:
        if "/NVDA" in url:
            return B("yahoo_NVDA_events.json")
        raise RuntimeError("404 not in fixture")
    if "api.massive.com/stocks/v1/splits" in url:
        return json.dumps(MASSIVE_SPLITS).encode()
    if "api.massive.com/stocks/v1/dividends" in url:
        return json.dumps(MASSIVE_DIVS_P2 if "cursor" in url else MASSIVE_DIVS_P1).encode()
    raise AssertionError(f"unexpected url {url}")


http.get = fake_get


def test_treasury():
    out = treasury_curve_dl.update(since=2026)
    n1 = len(out)
    assert set(out["curve_type"]) == {"nominal", "real", "bill_discount", "bill_cey", "spread"}, set(out["curve_type"])
    d = out[out["date"] == T("2026-10-23")].set_index(["curve_type", "tenor"])["yield"]
    assert d[("nominal", "10y")] == 5.00 and d[("nominal", "6w")] == 4.11 and d[("nominal", "4m")] == 4.30
    assert abs(d[("spread", "2s10s")] - 0.31) < 1e-9 and abs(d[("spread", "3m10y")] - 0.78) < 1e-9
    assert abs(d[("spread", "be10y")] - 2.34) < 1e-9
    assert abs(d[("spread", "fly_2s5s10s")] - (2 * 4.82 - 4.69 - 5.00)) < 1e-9
    assert d[("bill_cey", "13w")] == 4.14 and d[("real", "30y")] == 3.08
    fri = out[out["date"] == T("2026-10-23")]["available"].unique()
    assert list(fri) == [T("2026-10-26")], fri                       # Friday curve -> Monday open
    again = treasury_curve_dl.update(since=2026)
    assert len(again) == n1                                          # idempotent
    both = treasury_curve_dl.update(since=2012, end="2012-12-31")
    assert len(both) > n1 and (both["date"].dt.year == 2026).sum() == (out["date"].dt.year == 2026).sum()
    old = both[(both["date"] == T("2012-12-31")) & (both["curve_type"] == "nominal")]
    assert "2m" not in set(old["tenor"]) and old.set_index("tenor").loc["10y", "yield"] == 1.78
    print("treasury ok")


def test_fedtext():
    df = fedtext_dl.update(since="2008-01-01")
    n1 = len(df)
    types = df["type"].value_counts().to_dict()
    for t in ["statement", "minutes", "sep", "press_conference", "beige_book", "speech", "testimony"]:
        assert types.get(t, 0) > 0, (t, types)
    st = df[df["doc_id"] == "/newsevents/pressreleases/monetary20260916a.htm"].iloc[0]
    assert st["ts"] == T("2026-09-16 14:00", tz=config.TZ) and st["ts_source"] == "fed_json"
    assert st["available"] == T("2026-09-17") and st["available_session"] == T("2026-09-17")
    assert "raise the target range" in st["text"] and st["hawk"] > st["dove"] and st["hawk_dove"] > 0
    assert st["diff_prev_id"] == "/newsevents/pressreleases/monetary20260729a.htm"
    assert 0 < st["diff_changed_share"] < 0.5 and 0.8 < st["diff_word_similarity"] < 1, st[["diff_changed_share", "diff_word_similarity"]]
    # 2008 listing items have no time: the page's "For release at 2:00 p.m." fills it in
    old = df[df["doc_id"] == "/newsevents/pressreleases/monetary20080130a.htm"].iloc[0]
    assert old["ts_source"] == "page_release_time" and old["ts"].hour == 14
    mins = df[df["doc_id"] == "/newsevents/pressreleases/monetary20261007a.htm"].iloc[0]
    assert mins["type"] == "minutes" and mins["meeting_date"] == T("2026-09-16") and "Minutes of the Federal Open" in mins["text"]
    pc = df[(df["type"] == "press_conference") & (df["meeting_date"] == T("2026-09-16"))].iloc[0]
    assert pc["ts"] == T("2026-09-16 14:30", tz=config.TZ) and "CHAIRMAN WARSH" in pc["text"] and pc["n_words"] > 3000
    sp = df[df["doc_id"] == "/newsevents/speech/bowman20261014a.htm"].iloc[0]
    assert sp["ts"] == T("2026-10-14 22:55", tz=config.TZ) and sp["available"] == T("2026-10-15")
    assert sp["speaker"].startswith("Vice Chair for Supervision")
    early = df[df["doc_id"] == "/newsevents/speech/waller20261008a.htm"].iloc[0]
    assert early["available"] == T("2026-10-08")                    # 04:30 ET Thursday: before the open
    bb = df[df["type"] == "beige_book"]
    assert T("2026-10-14 14:00", tz=config.TZ) in set(bb["ts"]) and bb["text"].str.contains("National Summary").all()
    assert df["doc_id"].is_unique
    n_calls = len(CALLS)
    again = fedtext_dl.update(since="2008-01-01")
    assert len(again) == n1 and again["doc_id"].is_unique            # nothing re-downloaded or duplicated
    assert not [c for c in CALLS[n_calls:] if "/pressreleases/" in c or "/speech/" in c]
    re_all = fedtext_dl.update(since="2008-01-01", refetch=True)
    assert len(re_all) == n1
    print("fedtext ok")


def test_schedule():
    fred_dl.upsert_calendar(fred_dl.computed_calendar(), replace_sources=["computed"])
    n_comp = len(pd.read_parquet(config.CALENDAR / "events.parquet"))
    res = schedule_dl.update(today="2026-10-25")
    assert set(res) == set(schedule_dl.SOURCES), res
    cal = pd.read_parquet(config.CALENDAR / "events.parquet")
    assert (cal["source"] == "computed").sum() == n_comp
    g = cal[(cal["source"] == "BEA") & (cal["type"] == "gdp")]
    assert ((g["date"] == T("2026-10-29")) & (g["time"] == "08:30")).any()
    assert ((cal["source"] == "BLS") & (cal["type"] == "jobs") & (cal["date"] == T("2026-11-06")) & (cal["time"] == "08:30")).any()
    jolts = cal[(cal["source"] == "BLS") & (cal["type"] == "jolts")].iloc[0]
    assert jolts["time"] == "10:00" and "September 2026" in jolts["name"]          # folded ICS line
    cen = cal[(cal["source"] == "Census") & (cal["type"] == "retail_sales")]
    assert (cen["time"] == "08:30").all() and cen["date"].dt.year.nunique() == 2       # current + next year pages
    cot = cal[cal["source"] == "CFTC"]
    assert (cot["time"] == "15:30").all() and T("2026-11-16") in set(cot["date"])
    fomc = cal[(cal["source"] == "Fed") & (cal["type"] == "fomc")]
    assert ((fomc["date"] == T("2026-10-28")) & (fomc["time"] == "14:00")).any()
    au = cal[(cal["source"] == "Treasury") & (cal["symbol"] == "91282CRU7")].iloc[0]
    assert au["time"] == "13:00" and au["date"] == T("2026-10-26")
    n1 = len(cal)
    schedule_dl.update(today="2026-10-25")
    assert len(pd.read_parquet(config.CALENDAR / "events.parquet")) == n1           # idempotent
    # BEA reschedules: GDP moves to Oct 30 (future rows replaced, no duplicate)
    OVERRIDE["bea.gov"] = B("bea_schedule.htm").replace(b'release-date">October 29</div>\n<small class="text-muted">8:30 AM</small>        </td>\n                                                                      <td class="views-field views-field-field-scheduled-releases-type"><div class="icon-letter"><span class="caps">N</span><span class="tail">ews</span></div>        </td>\n                    <td class="release-title views-field views-field-field-scheduled-releases-type" headers="view-field-scheduled-release-subject-table-column">GDP',
                                                        b'release-date">October 30</div>\n<small class="text-muted">8:30 AM</small>        </td>\n                                                                      <td class="views-field views-field-field-scheduled-releases-type"><div class="icon-letter"><span class="caps">N</span><span class="tail">ews</span></div>        </td>\n                    <td class="release-title views-field views-field-field-scheduled-releases-type" headers="view-field-scheduled-release-subject-table-column">GDP', 1)
    schedule_dl.update(["bea"], today="2026-10-25")
    g = pd.read_parquet(config.CALENDAR / "events.parquet")
    g = g[(g["source"] == "BEA") & (g["type"] == "gdp") & g["name"].str.contains("Advance Estimate), 3rd Quarter 2026", regex=False)]
    assert list(g["date"]) == [T("2026-10-30")], g
    # later the page no longer lists past releases: they are kept
    OVERRIDE["bea.gov"] = re.sub(rb'<tr class="scheduled-releases-type-press">\s*<td[^>]*><div class="release-date">October 30.*?</tr>', b"",
                                 OVERRIDE["bea.gov"], flags=re.S)
    schedule_dl.update(["bea"], today="2026-11-02")
    g = pd.read_parquet(config.CALENDAR / "events.parquet")
    assert ((g["source"] == "BEA") & (g["date"] == T("2026-10-30")) & (g["type"] == "gdp")).any()
    OVERRIDE.pop("bea.gov")
    print("schedule ok")


def test_weather():
    out = weather_dl.update(since=2026)
    n1 = len(out)
    c = out[(out["region"] == "CONUS") & (out["kind"] == "hdd") & (out["weight"] == "population")].set_index("date")
    assert c.loc[T("2026-01-01"), "value"] == 29 and c.loc[T("2026-01-01"), "normal"] == 27
    assert c.loc[T("2026-01-01"), "anomaly"] == 2
    assert c.index.max() == T("2026-10-22") and c.loc[T("2026-10-22"), "available"] == T("2026-10-26")
    assert c.loc[T("2026-10-20"), "available"] == T("2026-10-22")
    assert set(out["region"]) == {"CONUS"} | {f"div{i}" for i in range(1, 10)}
    assert set(out["kind"]) == {"hdd", "cdd"}
    assert len(weather_dl.update(since=2026)) == n1
    both = weather_dl.update(since=2012, end="2012-12-31")
    assert len(both) > n1 and (both["date"].dt.year == 2026).sum() == n1
    print("weather ok")


def _raw_daily():
    days = pd.bdate_range("2024-06-03", "2024-06-14")
    rows = []
    for d in days:
        px = 1200.0 if d < T("2024-06-10") else 120.0
        rows.append({"symbol": "NVDA", "date": d, "open": px, "high": px * 1.01, "low": px * 0.99, "close": px,
                     "volume": 1e6 if px > 200 else 1e7})
        rows.append({"symbol": "XYZ", "date": d, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 5e5})
    df = pd.DataFrame(rows)
    df["available"] = df["date"] + pd.offsets.BDay(1)
    p = config.DAILY / "asset_class=stocks"
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "2024.parquet", index=False)


def test_corpactions_and_venue():
    try:
        corpactions_dl.fetch(source="yahoo", tickers=["NOPE"])
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert "MASSIVE_API_KEY" in str(e)
    corpactions_dl.fetch(tickers=["NVDA"])                          # no key -> Yahoo
    corpactions_dl.fetch(tickers=["NVDA"])                          # idempotent
    s = pd.read_parquet(config.FUNDAMENTALS / "splits.parquet")
    d = pd.read_parquet(config.FUNDAMENTALS / "dividends.parquet")
    assert len(s) == 6 and s.set_index("execution_date").loc[T("2024-06-10"), "ratio"] == 10
    assert (s["available"] == s["execution_date"]).all()
    dd = d.set_index("ex_date")
    assert abs(dd.loc[T("2022-11-30"), "amount"] - 0.04) < 1e-9          # 0.004 split-adjusted x 10
    assert abs(dd.loc[T("2012-11-20"), "amount"] - 0.075) < 1e-9         # x 4 (2021) x 10 (2024)
    assert (d["available"] == d["ex_date"]).all()                           # Yahoo: no declaration date
    try:
        corpactions_dl.build()
        raise AssertionError("expected SystemExit without raw daily bars")
    except SystemExit:
        pass
    _raw_daily()
    n = corpactions_dl.build()
    assert n == 10                                                       # NVDA only (XYZ not covered)
    assert corpactions_dl.build() == 0                                   # unchanged inputs: skipped
    a = pd.read_parquet(config.LAKE / "daily_adj" / "asset_class=stocks" / "2024.parquet").set_index("date")
    assert set(a["symbol"]) == {"NVDA"} and (a["adj_source"] == "yahoo").all()
    assert abs(a.loc[T("2024-06-07"), "adj_close"] / a.loc[T("2024-06-10"), "adj_close"] - 1) < 1e-12   # split removed
    assert abs(a.loc[T("2024-06-07"), "split_factor"] - 0.1) < 1e-12 and a.loc[T("2024-06-10"), "split_factor"] == 1
    div = 1 - dd.loc[T("2024-06-11"), "amount"] / 120.0
    assert abs(a.loc[T("2024-06-10"), "adj_factor"] / a.loc[T("2024-06-11"), "adj_factor"] - div) < 1e-12
    assert abs(a.loc[T("2024-06-07"), "adj_volume"] - 1e7) < 1e-6 and a.loc[T("2024-06-07"), "close"] == 1200
    assert a.loc[T("2024-06-14"), "available"] == T("2024-06-17")
    # strict as-of view: on 2024-06-01 the June split was not yet known
    asof = corpactions_dl.asof_adjusted("NVDA", "2024-06-01").set_index("date")
    assert abs(asof.loc[T("2024-06-07"), "split_factor"] - 1) < 1e-12
    # venue: adjusted daily bars for covered symbols, raw fallback otherwise, 1m raw
    from lab.alpha import venues as V
    from lab.alpha.venues import _lake
    _lake.reset()
    V.load_all()
    stk = V.REGISTRY["stk"]
    assert stk.extra["adjusted"] is True
    b = stk.bars("NVDA", freq="1d")
    assert b.attrs["adjusted"] is True and abs(b["close"].iloc[4] / b["close"].iloc[5] - 1) < 1e-12
    assert "raw_close" in b and b["raw_close"].iloc[0] == 1200 and str(b.index.tz) == config.TZ
    x = stk.bars("XYZ", freq="1d")
    assert x.attrs["adjusted"] is False and len(x) == 10 and x["close"].iloc[0] == 10
    # Massive (keyed): full pull -> coverage '*' -> every ticker adjusted, Massive preferred
    os.environ["MASSIVE_API_KEY"] = "test"
    try:
        corpactions_dl.fetch()
    finally:
        os.environ.pop("MASSIVE_API_KEY")
    d = pd.read_parquet(config.FUNDAMENTALS / "dividends.parquet")
    m = d[d["source"] == "massive"].set_index("ex_date")
    assert len(m) == 2 and m.loc[T("2025-08-11"), "available"] == T("2025-08-01")      # declaration + 1 bday
    assert m.loc[T("2025-05-12"), "available"] == T("2025-05-12")                        # no declaration -> ex date
    sp = pd.read_parquet(config.FUNDAMENTALS / "splits.parquet")
    assert sp[sp["source"] == "massive"]["ratio"].tolist() == [4.0]
    corpactions_dl.build()
    a = pd.read_parquet(config.LAKE / "daily_adj" / "asset_class=stocks" / "2024.parquet")
    assert set(a["symbol"]) == {"NVDA", "XYZ"} and (a["adj_source"] == "massive").all()
    assert (a["adj_factor"] == 1).all()                    # Massive fixture has no NVDA/XYZ actions
    print("corpactions + stk venue ok")


if __name__ == "__main__":
    test_treasury()
    test_fedtext()
    test_schedule()
    test_weather()
    test_corpactions_and_venue()
    print("ok")
