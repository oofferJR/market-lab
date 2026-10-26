"""Offline checks for the Cboe VX and Cleveland Fed nowcast connectors, on real payloads saved
in tests/fixtures/new/ (trimmed). Run:  python tests/test_conn_new.py
"""
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from lab.data import http, nowcast_dl, vx_dl  # noqa: E402

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "new"
CALLS = []


def fake_get(url, *, params=None, cache=None, **kw):
    CALLS.append(url)
    if "product/list/VX" in url:
        return (FX / "vx_product_list.json").read_bytes()
    name = url.split("?")[0].rsplit("/", 1)[-1]
    p = FX / name
    if p.exists():
        return p.read_bytes()
    raise requests.HTTPError(f"403 Client Error: Forbidden for url: {url}")


def test_vx_parse():
    a = vx_dl.parse_csv((FX / "CFE_J07_VX.csv").read_bytes(), source="archive")
    assert a["expiry"].iloc[0] == pd.Timestamp("2007-04-18"), a["expiry"].iloc[0]
    pre = a[a["date"] == "2007-03-23"].iloc[0]
    post = a[a["date"] == "2007-03-26"].iloc[0]
    assert abs(pre["settle"] - 13.33) < 1e-9, pre["settle"]          # 133.30 VXB -> 13.33 VIX pts
    assert abs(post["settle"] - 13.38) < 1e-9, post["settle"]        # already 1x after rescale
    last = a[a["date"] == a["expiry"]].iloc[0]
    assert pd.isna(last["close"]) and last["volume"] == 0 and last["settle"] > 0   # final-settlement row
    assert (a["available"] > a["date"]).all()
    assert a.loc[a["date"] == "2007-03-23", "available"].iloc[0] == pd.Timestamp("2007-03-26")   # Fri -> Mon
    n = vx_dl.parse_csv((FX / "VX_2025-12-17.csv").read_bytes(), expiry="2025-12-17")
    assert set(["date", "expiry", "open", "high", "low", "close", "settle", "volume", "open_interest",
                "days_to_expiry", "weekly", "available"]) <= set(n.columns)
    r = n[n["date"] == "2025-11-19"].iloc[0]
    assert abs(r["settle"] - 21.2323) < 1e-9 and r["volume"] == 160802 and r["open_interest"] == 241371
    assert r["days_to_expiry"] == 28


def test_vx_download():
    http_get = http.get
    http.get = fake_get
    try:
        # archive years limited to 2007 so the test only touches the three 2007 fixtures
        c = vx_dl.download(weeklies=True, archive_years=[2007])
    finally:
        http.get = http_get
    assert set(c["expiry"].dt.strftime("%Y-%m-%d")) >= {"2007-03-21", "2007-04-18", "2007-05-16",
                                                         "2025-11-19", "2025-12-17", "2026-01-21", "2026-01-07"}
    assert c.loc[c["expiry"] == "2026-01-07", "weekly"].all()
    assert not c.loc[c["expiry"] == "2025-12-17", "weekly"].any()
    assert not c.duplicated(["date", "expiry"]).any()
    cv = pd.read_parquet(vx_dl.CURVE)
    # roll: on the Nov-2025 expiry day F1 is already the December contract
    d = cv.set_index("date")
    assert d.loc["2025-11-18", "f1_expiry"] == pd.Timestamp("2025-11-19")
    assert d.loc["2025-11-19", "f1_expiry"] == pd.Timestamp("2025-12-17")
    assert d.loc["2025-11-19", "roll"] and not d.loc["2025-11-20", "roll"]
    row = d.loc["2025-11-19"]
    assert abs(row["f1"] - 21.2323) < 1e-9
    # weekly (2026-01-07) is excluded from the curve: F2 must be the Jan monthly
    assert row["f2_expiry"] == pd.Timestamp("2026-01-21")
    # 30d CM interpolates between F1 (28d) and F2 (63d)
    w = (63 - 30) / (63 - 28)
    assert abs(row["vx_30d"] - (w * row["f1"] + (1 - w) * row["f2"])) < 1e-9
    assert row["term_inverted"] == (row["f1"] > row["f2"])
    assert abs(row["slope_f2_f1"] - (row["f2"] - row["f1"])) < 1e-12
    assert (cv["available"] > cv["date"]).all()
    # 2007: VXB prices rescaled, curve continuous across 2007-03-26
    s = d.loc["2007-03-20":"2007-03-28", "f1"]
    assert s.between(9, 30).all(), s
    n1, n_curve = len(c), len(cv)
    expiries_downloaded = sum("VX_" in u for u in CALLS)

    # second run with the same (overlapping) data: no duplicates, nothing wiped,
    # completed past expiries are not fetched again
    CALLS.clear()
    http.get = fake_get
    try:
        c2 = vx_dl.download(weeklies=True, archive_years=[2007])
    finally:
        http.get = http_get
    assert len(c2) == n1, (len(c2), n1)
    assert len(pd.read_parquet(vx_dl.CURVE)) == n_curve
    assert sum("VX_" in u for u in CALLS) < expiries_downloaded or expiries_downloaded == 0
    assert not any("CFE_H07" in u for u in CALLS)      # expired + complete -> skipped
    # incremental --since only adds
    http.get = fake_get
    try:
        c3 = vx_dl.download(since="2026-01-01", weeklies=False, archive_years=[2007])
    finally:
        http.get = http_get
    assert len(c3) == n1 and (c3["date"] < "2010-01-01").any()


def test_nowcast():
    raw = (FX / "nowcast_month.json").read_bytes()
    m = nowcast_dl.parse(raw, "month")
    assert set(m["target"]) == {"cpi_mom", "core_cpi_mom", "pce_mom", "core_pce_mom"}
    assert set(m["target_period"]) == {"2021-11", "2021-12"}
    # Dec-2021 target spans into Jan-2022: year inferred correctly
    dec = m[m["target_period"] == "2021-12"]
    assert dec["as_of_date"].min() >= pd.Timestamp("2021-11-01") and dec["as_of_date"].max() <= pd.Timestamp("2022-02-28")
    assert (dec["as_of_date"] >= "2022-01-01").any()
    # Nov-2021 CPI released 2021-12-10: actual on that day, last nowcast on 12-09
    nov = m[(m["target_period"] == "2021-11") & (m["target"] == "cpi_mom")]
    act = nov[nov["kind"] == "actual"]
    assert len(act) == 1 and act["as_of_date"].iloc[0] == pd.Timestamp("2021-12-10")
    assert act["available"].iloc[0] == pd.Timestamp("2021-12-10")                  # 08:30 ET release
    nc = nov[nov["kind"] == "nowcast"]
    assert nc["as_of_date"].max() == pd.Timestamp("2021-12-09")
    first = nc.sort_values("as_of_date").iloc[0]
    assert first["as_of_date"] == pd.Timestamp("2021-11-01") and abs(first["value"] - 0.388) < 0.001
    assert (nc["available"] == nc["as_of_date"] + pd.offsets.BDay(1)).all()
    fri = nc[nc["as_of_date"] == "2021-11-05"]
    assert fri["available"].iloc[0] == pd.Timestamp("2021-11-08")
    q = nowcast_dl.parse((FX / "nowcast_quarter.json").read_bytes(), "quarter")
    assert set(q["target_period"]) == {"2021Q4"} and "cpi_qoq_saar" in set(q["target"])
    assert (q["as_of_date"] >= "2022-01-01").any() and q["as_of_date"].min() >= pd.Timestamp("2021-10-01")
    y = nowcast_dl.parse((FX / "nowcast_year.json").read_bytes(), "year")
    assert "core_cpi_yoy" in set(y["target"])

    http_get = http.get
    http.get = fake_get
    try:
        out1 = nowcast_dl.download()
        n1 = len(out1)
        out2 = nowcast_dl.download()          # same data again: idempotent
        assert len(out2) == n1
        # a later file that drops the first chart and adds a fake new day must add, not wipe
        charts = json.loads(raw)
        later = [charts[1]]
        later[0]["dataset"][0]["data"].append({"value": "0.5", "tooltext": "CPI Inflation{br}02/25{br}0.5{br}"})
        orig = fake_get

        def get2(url, **kw):
            if "nowcast_month" in url:
                return json.dumps(later).encode()
            return orig(url, **kw)
        http.get = get2
        out3 = nowcast_dl.download()
        assert len(out3) == n1 + 1, (len(out3), n1)
        assert (out3["target_period"] == "2021-11").any()
        assert not out3.duplicated(nowcast_dl.KEYS).any()
    finally:
        http.get = http_get
    s = nowcast_dl.surprises(out3)
    r = s[(s["target"] == "cpi_mom") & (s["target_period"] == "2021-11")].iloc[0]
    assert r["nowcast_date"] == pd.Timestamp("2021-12-09") and abs(r["surprise"] - (r["actual"] - r["nowcast"])) < 1e-12


if __name__ == "__main__":
    test_vx_parse()
    test_vx_download()
    test_nowcast()
    print("ok")
