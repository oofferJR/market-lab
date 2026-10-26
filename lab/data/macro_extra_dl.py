"""Extra macro that moves markets: oil & gas inventories, Treasury auctions, the Treasury's
cash account (a liquidity drain/injection), all free.

    export EIA_API_KEY=...        # free at eia.gov/opendata
    python -m lab.data.macro_extra_dl eia
    python -m lab.data.macro_extra_dl treasury      # no key

Rows are upserted into macro/fred_long.parquet on (series, date) (same long format: series,
label, group, date, value, available) so the panel, cards and SQL treat them like any FRED
series. Auction results go to macro/treasury_auctions.parquet (upsert on cusip+auction_date)
and coupon auctions are added to the event calendar.

Availability:
  * EIA weekly petroleum (WPSR): week ending Friday, released Wednesday 10:30 ET -> Thursday;
    natural gas storage: Thursday 10:30 ET -> Friday. A federal holiday earlier in the release
    week pushes the release one day later (we also lag one day, conservatively).
  * TGA (Daily Treasury Statement): posted ~16:00 ET the next business day -> record_date + 2
    federal business days.
  * Auctions: results at ~11:30 (bills) / 13:00 ET (coupons) on auction day -> next session.
    The fiscaldata dataset itself fills results in with a lag of a few days (rows exist from
    announcement with null results), so recent rows are refetched on every run.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from lab import config
from lab.data import fred_dl, http, store

BDAY = pd.offsets.BDay()
FISCAL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
EIA_SERIES = {  # route, series facet, label, ET release weekday (2 = Wednesday, 3 = Thursday)
    "WCESTUS1": ("petroleum/stoc/wstk", "Crude oil stocks ex-SPR (k bbl)", 2),
    "WGTSTUS1": ("petroleum/stoc/wstk", "Gasoline stocks (k bbl)", 2),
    "WDISTUS1": ("petroleum/stoc/wstk", "Distillate stocks (k bbl)", 2),
    "WCRFPUS2": ("petroleum/sum/sndw", "Crude production (k bbl/d)", 2),
    "NW2_EPG0_SWO_R48_BCF": ("natural-gas/stor/wkly", "Nat gas storage Lower 48 (Bcf)", 3),
}
AUCTION_FIELDS = ("record_date,cusip,security_type,security_term,auction_date,issue_date,maturity_date,"
                  "announcemt_date,reopening,inflation_index_security,floating_rate,cash_management_bill_cmb,"
                  "offering_amt,total_tendered,total_accepted,comp_accepted,bid_to_cover_ratio,high_yield,"
                  "high_discnt_rate,int_rate,direct_bidder_accepted,indirect_bidder_accepted,"
                  "primary_dealer_accepted,soma_accepted,closing_time_comp")
AUCTION_NUM = ["offering_amt", "total_tendered", "total_accepted", "comp_accepted", "bid_to_cover_ratio",
               "high_yield", "high_discnt_rate", "int_rate", "direct_bidder_accepted",
               "indirect_bidder_accepted", "primary_dealer_accepted", "soma_accepted"]


def _append(df: pd.DataFrame):
    """Upsert into fred_long on (series, date); other series and older history are kept."""
    return fred_dl.upsert_long(df)


def eia_available(week_end: pd.Series, release_weekday: int) -> pd.Series:
    def f(d):
        rel = d + pd.Timedelta(days=(release_weekday - d.weekday()) % 7 or 7)   # first Wed/Thu after week end
        mon = rel - pd.Timedelta(days=rel.weekday())
        if any(fred_dl.is_fed_closed(mon + pd.Timedelta(days=k)) for k in range(rel.weekday() + 1)):
            rel += pd.Timedelta(days=1)                                         # holiday week: one day later
        return fred_dl.fed_roll(rel) + BDAY                                      # 10:30 ET -> next session
    return fred_dl._map_unique(week_end, f)


def parse_eia(res: dict, sid: str, label: str, wd: int) -> pd.DataFrame:
    d = pd.DataFrame(res.get("response", {}).get("data", []))
    if d.empty:
        return d
    d = pd.DataFrame({"series": f"EIA_{sid}", "label": label, "group": "energy",
                      "date": pd.to_datetime(d["period"]), "value": pd.to_numeric(d["value"], errors="coerce")})
    d = d.dropna()
    d["available"] = eia_available(d["date"], wd)
    return d


def eia(since: str = "2010-01-01"):
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise SystemExit("Set EIA_API_KEY (free)")
    rows = []
    for sid, (route, label, wd) in EIA_SERIES.items():
        try:
            res = json.loads(http.get(f"https://api.eia.gov/v2/{route}/data/", params={
                "api_key": key, "frequency": "weekly", "data[0]": "value", "facets[series][]": sid,
                "start": since, "sort[0][column]": "period", "sort[0][direction]": "asc", "length": 5000},
                min_interval=0.3))
        except Exception as e:
            print(f"  {sid}: {e}")
            continue
        d = parse_eia(res, sid, label, wd)
        if d.empty:
            continue
        rows.append(d)
        print(f"  {sid}: {len(d)} weeks")
    if rows:
        _append(pd.concat(rows, ignore_index=True))


def _fiscal(endpoint, fields, filt, sort="record_date"):
    out, page = [], 1
    while True:
        params = {"filter": filt, "sort": sort, "page[size]": 10000, "page[number]": page}
        if fields:
            params["fields"] = fields
        res = json.loads(http.get(f"{FISCAL}/{endpoint}", params=params, min_interval=0.3))
        out += res.get("data", [])
        if page >= res.get("meta", {}).get("total-pages", 1):
            break
        page += 1
    return pd.DataFrame(out)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.where(s.astype(str) != "null"), errors="coerce")


def parse_tga(t: pd.DataFrame) -> pd.DataFrame:
    """Closing TGA balance ($M) across the three naming eras of the DTS operating cash table:
         <= 2021-09-30  'Federal Reserve Account'                          -> close_today_bal
         2021-10-01 .. 2022-04-15  'Treasury General Account (TGA)'          -> close_today_bal
         >= 2022-04-18  'Treasury General Account (TGA) Closing Balance'    -> open_today_bal
                        (close_today_bal is 'null'; the 'Opening Balance' row must be ignored)"""
    if t.empty:
        return pd.DataFrame(columns=["date", "value"])
    t = t.copy()
    t["record_date"] = pd.to_datetime(t["record_date"])
    at = t["account_type"].astype(str).str.strip()
    close = _num(t["close_today_bal"])
    opn = _num(t["open_today_bal"])
    val = pd.Series(float("nan"), index=t.index)
    old = at.isin(["Federal Reserve Account", "Treasury General Account (TGA)"])
    new = at.eq("Treasury General Account (TGA) Closing Balance")
    val[old] = close[old]
    val[new] = close[new].fillna(opn[new])
    out = pd.DataFrame({"date": t["record_date"], "value": val}).dropna()
    return out.groupby("date", as_index=False)["value"].last()


def tga_available(dates: pd.Series) -> pd.Series:
    return fred_dl._map_unique(dates, lambda d: d + 2 * fred_dl.FBDAY)


def parse_auctions(a: pd.DataFrame) -> pd.DataFrame:
    a = a.copy()
    for c in ["record_date", "auction_date", "issue_date", "maturity_date", "announcemt_date"]:
        if c in a:
            a[c] = pd.to_datetime(a[c].where(a[c].astype(str) != "null"), errors="coerce")
    for c in AUCTION_NUM:
        if c in a:
            a[c] = _num(a[c])
    comp = a[["direct_bidder_accepted", "indirect_bidder_accepted", "primary_dealer_accepted"]].sum(axis=1, min_count=3)
    # shares of the competitive amount accepted from direct + indirect + primary dealers (market convention)
    a["indirect_share"] = a["indirect_bidder_accepted"] / comp
    a["direct_share"] = a["direct_bidder_accepted"] / comp
    a["dealer_share"] = a["primary_dealer_accepted"] / comp
    a["available"] = a["auction_date"] + BDAY        # results ~11:30/13:00 ET on auction day
    return a.dropna(subset=["auction_date"])


def _since(path, col, default, back_days, series=None):
    if not path.exists():
        return default
    try:
        df = pd.read_parquet(path, columns=[col] + (["series"] if series else []))
    except Exception:
        return default
    if series:
        df = df[df["series"] == series]
    if df.empty:
        return default
    return (pd.to_datetime(df[col]).max() - pd.Timedelta(days=back_days)).strftime("%Y-%m-%d")


def treasury(since: str | None = None):
    rows = []
    try:
        start = since or _since(config.MACRO / "fred_long.parquet", "date", "2010-01-01", 14, series="TGA")
        t = _fiscal("v1/accounting/dts/operating_cash_balance",
                    "record_date,account_type,open_today_bal,close_today_bal", f"record_date:gte:{start}")
        tga = parse_tga(t)
        tga = tga.assign(series="TGA", label="Treasury General Account ($M)", group="liquidity")
        tga["available"] = tga_available(tga["date"])
        rows.append(tga); print(f"  TGA: {len(tga)} days from {start}")
    except Exception as e:
        print(f"  TGA: {e}")
    try:
        p = config.MACRO / "treasury_auctions.parquet"
        start = _since(p, "auction_date", "2010-01-01", 90)       # refetch rows whose results came in late
        start = min(since, start) if since else start
        a = parse_auctions(_fiscal("v1/accounting/od/auctions_query", AUCTION_FIELDS,
                                   f"auction_date:gte:{start}", sort="auction_date"))
        merged = store.upsert(p, a, keys=["cusip", "auction_date"], sort=["auction_date", "security_type"])
        print(f"  auctions: {len(a)} fetched from {start}, {len(merged)} stored")
        # calendar rows for coupon auctions (2y-30y notes/bonds incl. TIPS/FRN): flow events for rates
        cpn = a[a["security_type"].isin(["Note", "Bond"])]
        tag = (cpn["inflation_index_security"].eq("Yes").map({True: " TIPS", False: ""})
               + cpn["floating_rate"].eq("Yes").map({True: " FRN", False: ""}))
        tm = pd.to_datetime(cpn["closing_time_comp"], format="%I:%M %p", errors="coerce")
        fred_dl.upsert_calendar(pd.DataFrame({
            "date": cpn["auction_date"], "time": tm.dt.strftime("%H:%M").fillna("13:00"), "type": "treasury_auction",
            "name": cpn["security_term"] + tag + " " + cpn["security_type"] + " auction",
            "symbol": None, "source": "Treasury"}), replace_sources=[], keys=["date", "type", "name", "source"])
    except Exception as e:
        print(f"  auctions: {e}")
    if rows:
        _append(pd.concat(rows, ignore_index=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["eia", "treasury"])
    ap.add_argument("--since", default=None)
    a = ap.parse_args()
    if a.what == "eia":
        eia(a.since or "2010-01-01")
    else:
        treasury(a.since)


if __name__ == "__main__":
    main()
