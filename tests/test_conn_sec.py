"""Offline checks for the SEC-family connectors: edgar_dl, ownership_dl, sectors_dl.

Fixtures in tests/fixtures/sec/ are trimmed REAL payloads captured 2026-10-25 (SEC
submissions/companyfacts for NVDA, Form 345 + 13F bulk zips, House FD zips, FINRA CNMS).
Exception: in 01jun2026-31aug2026_form13f.zip the ORIGINAL filings 0002098824-26-000003
and 0001948780-26-000009 carry synthetic holdings (copies of their real restatements with
VALUE*0.9), because their real rows were beyond the part of INFOTABLE we downloaded.

    python tests/test_conn_sec.py
"""
import io
import json
import os
import pathlib
import sys
import tempfile
import zipfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ["MARKET_LAB_UA"] = "market-lab test test@example.com"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config
from lab.data import edgar_dl, http, ownership_dl, sectors_dl

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "sec"
T = pd.Timestamp
CALLS = []


def _empty_zip():
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("README.txt", "empty")
    return b.getvalue()


SUB_JSON = json.loads((FX / "submissions_CIK0001045810.json").read_text())


def fake_get(url, **kw):
    CALLS.append(url)
    name = url.split("/")[-1]
    if name in ("company_tickers.json", "company_tickers_exchange.json"):
        return (FX / name).read_bytes()
    if "data.sec.gov/submissions/CIK0001045810" in url:
        return json.dumps(SUB_JSON).encode()
    if "data.sec.gov/submissions/" in url:        # other companies (sectors): minimal real-shaped payload
        return json.dumps({"sic": "7372", "sicDescription": "Services-Prepackaged Software",
                           "addresses": {"business": {"stateOrCountry": "CA"}}}).encode()
    if "companyfacts/CIK0001045810" in url:
        return (FX / "companyfacts_CIK0001045810.json").read_bytes()
    if url.endswith("insider-transactions-data-sets"):
        return (FX / "insider_index.html").read_bytes()
    if url.endswith("form-13f-data-sets"):
        return (FX / "f13_index.html").read_bytes()
    if name.endswith(".zip") and (FX / name).exists():
        return (FX / name).read_bytes()
    if name.endswith(("_form345.zip", "_form13f.zip")):
        return _empty_zip()
    if name.startswith("CNMSshvol") and (FX / name).exists():
        return (FX / name).read_bytes()
    raise RuntimeError(f"offline test: no fixture for {url}")


http.get = fake_get


def test_calendar_and_ua():
    ns = edgar_dl.next_session
    assert ns(pd.Series([T("2026-07-02")]))[0] == T("2026-07-06")      # Jul 3 = observed July 4
    assert ns(pd.Series([T("2026-04-02")]))[0] == T("2026-04-06")      # Good Friday
    assert ns(pd.Series([T("2026-10-09")]))[0] == T("2026-10-12")      # Columbus Day trades
    assert ns(pd.Series([T("2026-11-25")]))[0] == T("2026-11-27")      # Thanksgiving
    av = edgar_dl.available_from_ts(pd.Series(pd.to_datetime(
        ["2026-08-26 20:21", "2026-08-26 08:00", "2026-08-29 08:00", "2026-08-26 09:30"])))
    assert list(av) == [T("2026-08-27"), T("2026-08-26"), T("2026-08-31"), T("2026-08-27")]
    ua = os.environ.pop("MARKET_LAB_UA")
    for bad in (None, "no contact"):
        if bad:
            os.environ["MARKET_LAB_UA"] = bad
        try:
            edgar_dl.cik_map()
            raise AssertionError("should need MARKET_LAB_UA")
        except SystemExit as e:
            assert "MARKET_LAB_UA" in str(e)
        try:
            sectors_dl.build()
            raise AssertionError("should need MARKET_LAB_UA")
        except SystemExit:
            pass
    os.environ["MARKET_LAB_UA"] = ua


def test_edgar():
    global SUB_JSON
    r = SUB_JSON["filings"]["recent"]
    extra = [  # 8-K/A restating the 2026-08-26 release (must be dropped), a non-2.02 8-K, a Thursday-before-holiday release
        ("0001045810-26-000099", "2026-08-28", "2026-08-26", "2026-08-28T16:05:00.000Z", "8-K/A", "2.02,9.01"),
        ("0001045810-26-000098", "2026-07-02", "2026-07-02", "2026-07-02T08:00:00.000Z", "8-K", "7.01"),
        ("0001045810-26-000097", "2026-07-02", "2026-07-01", "2026-07-02T16:30:00.000Z", "8-K", "2.02"),
    ]
    for a, fd, rd, acc, form, items in extra:
        for k in r:
            r[k].append({"accessionNumber": a, "filingDate": fd, "reportDate": rd, "acceptanceDateTime": acc,
                         "form": form, "items": items}.get(k, ""))
    fl = edgar_dl.filings(1045810)
    e = edgar_dl.earnings("NVDA", 1045810, f=fl)
    assert "0001045810-26-000099" not in set(e["accessionNumber"])          # 8-K/A dropped
    assert "0001045810-26-000098" not in set(e["accessionNumber"])          # not item 2.02
    row = e.set_index("accessionNumber").loc["0001045810-26-000073"]
    assert row["session"] == "after_close" and row["reaction_date"] == T("2026-08-27") and row["available"] == T("2026-08-27")
    assert str(row["ts"].tz) == config.TZ
    hol = e.set_index("accessionNumber").loc["0001045810-26-000097"]
    assert hol["reaction_date"] == T("2026-07-06")                          # skips Fri Jul 3 holiday

    f = edgar_dl.facts("NVDA", 1045810, accept=edgar_dl.acceptance_map(fl))
    q10 = f[f["accn"] == "0001045810-26-000075"]
    assert (q10["filed"] == T("2026-08-26")).all() and (q10["available"] == T("2026-08-27")).all()  # accepted 20:36 ET
    q = edgar_dl.quarterly(f)
    cfo = q[q["metric"] == "cfo"].set_index("end")
    assert cfo.loc[T("2026-07-26"), "value"] == 74421e6 - 50344e6 and cfo.loc[T("2026-07-26"), "source"] == "ytd_diff"
    assert cfo.loc[T("2026-07-26"), "fp"] == "Q2" and cfo.loc[T("2026-07-26"), "fy"] == 2027
    assert cfo.loc[T("2026-01-25"), "value"] == 102718e6 - 66530e6                          # Q4 = FY - 9M
    assert abs(cfo.loc[T("2026-07-26"), "ttm"] - (24077e6 + 50344e6 + 36188e6 + 23751e6)) < 1
    capex = q[q["metric"] == "capex"]
    assert capex["ttm"].notna().sum() >= 4, "capex TTM must exist once YTD facts are de-cumulated"
    rev = q[q["metric"] == "revenue"].set_index("end")
    assert rev.loc[T("2026-07-26"), "source"] == "3m" and rev.loc[T("2026-07-26"), "value"] == 96221e6

    # main(): seed another ticker + a FRED calendar row, then two NVDA-only runs
    pd.DataFrame({"symbol": ["AAPL"], "cik": [320193], "date": [T("2026-07-30")],
                  "ts": [T("2026-07-30 16:30", tz=config.TZ)], "session": ["after_close"], "reaction_date": [T("2026-07-31")],
                  "accessionNumber": ["x-aapl"], "form": ["8-K"]}).to_parquet(config.FUNDAMENTALS / "earnings.parquet", index=False)
    pd.DataFrame({"symbol": ["AAPL"], "metric": ["revenue"], "concept": ["Revenues"], "unit": ["USD"], "start": [T("2026-03-29")],
                  "end": [T("2026-06-27")], "value": [1e11], "filed": [T("2026-08-01")], "form": ["10-Q"], "fy": [2026],
                  "fp": ["Q3"]}).to_parquet(config.FUNDAMENTALS / "facts.parquet", index=False)
    pd.DataFrame({"date": [T("2026-09-16"), T("2026-07-31")], "time": ["14:00", "after_close"], "type": ["fomc", "earnings"],
                  "name": ["FOMC", "AAPL earnings (after_close)"], "symbol": [None, "AAPL"], "source": ["FRED", "EDGAR"]}
                 ).to_parquet(config.CALENDAR / "events.parquet", index=False)
    for _ in range(2):
        sys.argv = ["edgar_dl", "--tickers", "NVDA"]
        edgar_dl.main()
    E = pd.read_parquet(config.FUNDAMENTALS / "earnings.parquet")
    F = pd.read_parquet(config.FUNDAMENTALS / "facts.parquet")
    Q = pd.read_parquet(config.FUNDAMENTALS / "quarterly.parquet")
    C = pd.read_parquet(config.CALENDAR / "events.parquet")
    assert "AAPL" in set(E["symbol"]) and "AAPL" in set(F["symbol"])                 # not wiped by --tickers
    assert not E.duplicated(["symbol", "accessionNumber"]).any()
    assert not F.duplicated(["symbol", "metric", "concept", "unit", "start", "end", "accn"]).any()
    assert not Q.duplicated(["symbol", "metric", "end"]).any() and "available" in Q
    assert (E["symbol"] == "NVDA").sum() == len(e)
    assert ((C["source"] == "FRED")).sum() == 1
    assert ((C["source"] == "EDGAR") & (C["symbol"] == "AAPL")).sum() == 1
    assert ((C["source"] == "EDGAR") & (C["symbol"] == "NVDA")).sum() == len(e)


def test_insiders():
    links = ownership_dl._zip_links("/data-research/sec-markets-data/insider-transactions-data-sets", 2026)
    assert sorted(l.split("/")[-1] for l in links) == ["2026q1_form345.zip", "2026q2_form345.zip", "2026q3_form345.zip"]
    assert all(l.startswith("https://www.sec.gov/files/") for l in links)
    f13 = ownership_dl._zip_links("/data-research/sec-markets-data/form-13f-data-sets", 2026)
    assert "01dec2025-28feb2026_form13f.zip" in [l.split("/")[-1] for l in f13]
    # a file written by the previous version (no row key, no `available`)
    pd.DataFrame({"accession_number": ["0001628280-26-047398", "0000000000-15-000001"], "symbol": ["DLHC", "OLD"],
                  "trans_date": [T("2026-07-02"), T("2015-01-02")], "trans_code": ["P", "S"], "trans_shares": [5640.0, 10.0],
                  "filing_date": [T("2026-07-07"), T("2015-01-05")]}).to_parquet(ownership_dl.OUT / "insider_trades.parquet", index=False)
    for _ in range(2):
        ownership_dl.insiders(2026)
    d = pd.read_parquet(ownership_dl.OUT / "insider_trades.parquet")
    assert "OLD" in set(d["symbol"]) and d.loc[d["symbol"] == "OLD", "available"].iloc[0] == T("2015-01-06")
    d = d[d["symbol"] != "OLD"]
    assert not d.duplicated(["accession_number", "nonderiv_trans_sk"]).any()
    dl = d[d["symbol"] == "DLHC"]
    # 4/A 0001628280-26-051490 corrects 5640 -> 5460 shares on 2026-07-02: only the amended row survives
    assert set(dl.loc[dl["trans_date"] == T("2026-07-02"), "trans_shares"]) == {5460.0}
    assert (dl["trans_date"] == T("2026-07-06")).sum() == 1
    eton = d[d["symbol"] == "ETON"]
    assert set(eton["accession_number"]) == {"0001437749-26-029308"}       # original fully restated
    assert (d["available"] > d["filing_date"]).all()
    assert d.loc[d["filing_date"] == T("2026-07-02"), "available"].eq(T("2026-07-06")).all() if \
        (d["filing_date"] == T("2026-07-02")).any() else True
    assert set(d["document_type"]) <= {"4", "4/A", "5", "5/A"}


def test_13f():
    ownership_dl.MANAGERS = pathlib.Path(tempfile.mkdtemp()) / "managers.txt"
    ownership_dl.MANAGERS.write_text("# watch\nNWM ADVISORS\nCorient\n")
    for _ in range(2):
        ownership_dl.thirteen_f(2022)
    fl = pd.read_parquet(ownership_dl.OUT / "f13_filings.parquet")
    tot = pd.read_parquet(ownership_dl.OUT / "f13_issuer_totals.parquet")
    pos = pd.read_parquet(ownership_dl.OUT / "f13_watchlist_positions.parquet")
    assert not fl.duplicated("accession_number").any()
    nwm = fl[fl["cik"] == "0002098824"].set_index("accession_number")
    assert nwm.loc["0002098824-26-000003", "in_totals"] and not nwm.loc["0002098824-26-000005", "in_totals"]
    assert nwm.loc["0002098824-26-000005", "available"] == T("2026-08-31")   # filed Fri 28-AUG
    assert set(pos.loc[pos["cik"] == "0002098824", "accession_number"]) == {"0002098824-26-000005"}   # restatement replaces
    assert set(pos.loc[pos["cik"] == "0001948780", "accession_number"]) == {"0001948780-26-000011"}
    assert not fl.loc[fl["period"] < T("2010-01-01"), "in_totals"].any()                   # 2001 backfills are late
    # value units: pre-2023 file in $1000s, new file in dollars
    _, _, wp = ownership_dl.parse_f13_zip((FX / "2022q4_form13f.zip").read_bytes(), ["WARTHER"], "x")
    with zipfile.ZipFile(FX / "2022q4_form13f.zip") as z:
        raw_old = pd.read_csv(z.open("INFOTABLE.tsv"), sep="\t", dtype=str).set_index("INFOTABLE_SK")["VALUE"].astype(float)
    assert len(wp) and (wp.set_index("infotable_sk")["value_usd"] == raw_old.loc[wp["infotable_sk"]].to_numpy() * 1000).all()
    amzn = wp[wp["cusip"] == "023135106"]
    if len(amzn):   # 1064 AMZN shares at end-2021 ~ $3.4k each: dollars now, not $1000s
        assert 3e6 < amzn["value_usd"].iloc[0] < 4e6
    with zipfile.ZipFile(FX / "01jun2026-31aug2026_form13f.zip") as z:
        raw_new = pd.read_csv(z.open("INFOTABLE.tsv"), sep="\t", dtype=str).set_index("INFOTABLE_SK")["VALUE"].astype(float)
    assert (pos.set_index("infotable_sk")["value_usd"] == raw_new.loc[pos["infotable_sk"]].to_numpy()).all()
    assert not fl.loc[fl["filing_date"] < T("2023-01-01"), "in_totals"].any()             # 2021 periods filed late
    p26 = tot[tot["period"] == T("2026-06-30")]
    assert len(p26) and (p26["available"] == T("2026-08-17")).all()       # deadline Fri 14-AUG -> Mon
    assert (tot["available"] > tot["max_filing_date"]).all()
    assert not tot.duplicated(["period", "cusip"]).any()
    nvda = p26[p26["cusip"] == "67066G104"]
    if len(nvda):
        assert nvda["n_managers"].iloc[0] >= 1


def test_congress_and_shorts():
    for _ in range(2):
        ownership_dl.congress(2013)
    h = pd.read_parquet(ownership_dl.OUT / "house_trade_reports.parquet")
    assert not h.duplicated("DocID").any()
    assert (h["year"] == 2026).sum() == 6 and (h["year"] == 2013).sum() == 4       # FilingType P / DisclosureType PTR
    r = h[h["DocID"] == "20034201"].iloc[0]
    assert r["pdf"].endswith("/ptr-pdfs/2026/20034201.pdf") and r["filing_date"] == T("2026-03-31")
    assert r["available"] == T("2026-04-01")

    p = ownership_dl.OUT / "finra_short_volume.parquet"
    pd.DataFrame({"date": [T("2026-10-21")], "symbol": ["OLD"], "short_volume": [1.0], "short_exempt_volume": [0.0],
                  "total_volume": [2.0], "short_ratio": [0.5]}).to_parquet(p, index=False)
    for _ in range(2):
        ownership_dl.shorts("2026-10-22", "2026-10-23")
    s = pd.read_parquet(p)
    assert "OLD" in set(s["symbol"]) and not s.duplicated(["date", "symbol"]).any()
    new = s[s["date"] == T("2026-10-23")]
    assert len(new) == 15 and (new["available"] == T("2026-10-26")).all()
    assert s["available"].notna().all()                                   # legacy row backfilled
    assert abs(new.set_index("symbol").loc["A", "short_volume"] - 322380.228185) < 1e-6


def test_sectors():
    sectors_dl.build(today="2026-10-01")
    s1 = pd.read_parquet(config.FUNDAMENTALS / "sectors.parquet")
    lst = json.loads((FX / "company_tickers_exchange.json").read_text())
    assert len(s1) == len(lst["data"]) and (s1["first_seen"] == T("2026-10-01")).all()
    dropped = lst["data"][-1][2]
    lst2 = {"fields": lst["fields"], "data": lst["data"][:-1]}
    orig = http.get
    http.get = lambda url, **kw: json.dumps(lst2).encode() if url.endswith("company_tickers_exchange.json") else orig(url, **kw)
    try:
        sectors_dl.build(today="2026-10-20")
    finally:
        http.get = orig
    s2 = pd.read_parquet(config.FUNDAMENTALS / "sectors.parquet").set_index("symbol")
    assert len(s2) == len(s1) and dropped in s2.index                  # delisted ticker retained
    assert s2.loc[dropped, "last_seen"] == T("2026-10-01")
    assert (s2.drop(index=dropped)["last_seen"] == T("2026-10-20")).all()
    assert (s2["first_seen"] == T("2026-10-01")).all()
    assert s2.loc["NVDA", "industry"] == "Semiconductors" and s2.loc["AAPL", "sic"] == "7372"


if __name__ == "__main__":
    test_calendar_and_ua()
    test_edgar()
    test_insiders()
    test_13f()
    test_congress_and_shorts()
    test_sectors()
    print("ok")
