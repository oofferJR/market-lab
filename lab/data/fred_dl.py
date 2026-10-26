"""Macro + cross-asset daily series from FRED (free, no key for series data), and the
economic release calendar (free FRED API key: fred.stlouisfed.org -> My Account -> API Keys).

    python -m lab.data.fred_dl series
    export FRED_API_KEY=...;  python -m lab.data.fred_dl calendar

Output: macro/fred_long.parquet, one row per (series, date), upserted (other connectors such
as macro_extra_dl add EIA / TGA rows to the same file, so nothing here may drop them):
    series, label, group, date, value, value_first, available
  * value       = LATEST revised vintage (fredgraph.csv). For revised series (payrolls, GDP,
                  PCE...) this number may contain revisions published long after `available`.
  * value_first = first-release value (ALFRED, only when FRED_API_KEY is set, only for the
                  revised macro series in PIT_SERIES; NaN otherwise). Use this for backtests.
  * available   = first NY session on which the value could be known before the 09:30 open.
                  With FRED_API_KEY: derived from each observation's first-release date
                  (ALFRED realtime_start; same day for releases at/before 09:30 ET, next
                  business day otherwise). Without the key: schedule rules per series (below)
                  plus a hard-coded table of releases delayed by government shutdowns.
macro/fred.parquet is the wide VIX/VIX3M table read by lab/regimes.py (index date; vix,
vix3m, available), rebuilt from the merged long table on every run.

Shutdown caveat: the Oct 1 - Nov 12 2025 lapse delayed or cancelled most federal releases
(Sept-2025 jobs came out 2025-11-20, Q3 GDP 2025-12-23, Oct-2025 CPI and the Oct household
survey were never published) and the Census/BEA backlog lasted into April 2026. Fixed lags
are wrong for those months, hence SHUTDOWN_RELEASES. With an API key, ALFRED handles it.
"""
from __future__ import annotations

import argparse
import io
import json
import os

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from lab import config
from lab.data import http, store

BDAY = pd.offsets.BDay()            # next weekday: "next session" for market data

# Federal-government business days: agencies (BLS, BEA, Census, Fed H.10, CFTC, Treasury DTS,
# EIA) do not publish on federal holidays or executive-order closures. Extra closures only
# ever add lag, so the list errs on the inclusive side.
EXTRA_CLOSURES = ["2012-10-29", "2012-10-30", "2012-12-24", "2014-12-26", "2015-12-24", "2018-12-05",
                  "2018-12-24", "2019-12-24", "2020-12-24", "2024-12-24", "2025-01-09", "2025-12-24",
                  "2025-12-26"]
FED_HOLIDAYS = USFederalHolidayCalendar().holidays("1990-01-01", "2035-12-31").union(
    pd.DatetimeIndex(EXTRA_CLOSURES))
FBDAY = pd.offsets.CustomBusinessDay(holidays=FED_HOLIDAYS)


def is_fed_closed(d) -> bool:
    d = pd.Timestamp(d).normalize()
    return d.weekday() >= 5 or d in FED_HOLIDAYS


def fed_roll(d) -> pd.Timestamp:
    """First federal business day on/after d."""
    return FBDAY.rollforward(pd.Timestamp(d).normalize())


def after_open(release_date, release_time: str) -> pd.Timestamp:
    """available for a release at `release_time` ET on `release_date`."""
    d = pd.Timestamp(release_date).normalize()
    if d.weekday() >= 5:
        return d + BDAY
    return d + BDAY if release_time > "09:30" else d


def _map_unique(dates: pd.Series, fn) -> pd.Series:
    dates = pd.to_datetime(dates)
    m = {d: fn(pd.Timestamp(d)) for d in dates.dropna().unique()}
    return pd.to_datetime(dates.map(m))


# ---------------------------------------------------------------- availability rules (no key)
def _h10(d):
    """Fed H.10 FX rates: published weekly, Monday ~16:15 ET, for the week ending Friday
    (Tuesday when Monday is a holiday). Verified on FRED: DEXUSEU/DTWEXBGS updated Mon
    2026-10-19 16:16 ET with data through Fri 10-16. available = next session after release."""
    fri = d + pd.Timedelta(days=(4 - d.weekday()) % 7)
    return fed_roll(fri + pd.Timedelta(days=3)) + BDAY


def _eia_spot(d):
    """EIA spot prices (DCOILWTICO, DCOILBRENTEU, DHHNGSP): FRED updates them weekly on
    Wednesday ~13:20 ET with data through Tuesday (verified: updated Wed 2026-10-21 12:18 CT,
    last obs Tue 10-20). Holiday in Mon-Wed -> one day later. available = next session."""
    wed = d + pd.Timedelta(days=(2 - d.weekday()) % 7 or 7)        # first Wednesday strictly after d
    if any(is_fed_closed(wed - pd.Timedelta(days=k)) for k in (0, 1, 2)):
        wed += pd.Timedelta(days=1)
    return fed_roll(wed) + BDAY


def _nfci(d):
    """Chicago Fed NFCI: week ending Friday, released Wednesday 08:30 ET (Thursday in holiday weeks)."""
    wed = d + pd.Timedelta(days=(2 - d.weekday()) % 7 or 7)
    if any(is_fed_closed(wed - pd.Timedelta(days=k)) for k in (0, 1, 2)):
        wed += pd.Timedelta(days=1)
    return fed_roll(wed)


def _h41(d):
    """Fed H.4.1 (WALCL): Wednesday level, released Thursday 16:30 ET (next business day if
    Thursday is a holiday). available = next session after release."""
    return fed_roll(d + pd.Timedelta(days=1)) + BDAY


def _claims(d):
    """Initial claims: week ending Saturday, released Thursday 08:30 ET. When Thursday is a
    holiday DOL releases a day EARLIER; we roll forward instead (conservative)."""
    return fed_roll(d + pd.Timedelta(days=5))


def _monthly(months: int, day: int, jan_day: int | None = None):
    """Release no later than `day` of the month `months` after the period start (a safe upper
    bound of the normal schedule, at or before 09:30 ET or already lagged a day)."""
    def f(d):
        dd = jan_day if (jan_day and d.month == 1) else day
        return fed_roll(d + pd.DateOffset(months=months) + pd.Timedelta(days=dd - 1))
    return f


# id: (label, group, rule, ET release time).  rule is a function(date) -> available, or "eod"
# (close of D known by the next session) / "eod2" (posted publicly after 09:30 next day).
SERIES = {
    # rates & curve: Treasury/NY Fed publish end of day D (EFFR/SOFR ~08:00-09:00 D+1)
    "DFF": ("Fed funds effective", "rates", "eod", "09:00"), "SOFR": ("SOFR", "rates", "eod", "08:00"),
    "DGS2": ("2y Treasury", "rates", "eod", "16:00"), "DGS10": ("10y Treasury", "rates", "eod", "16:00"),
    "DGS30": ("30y Treasury", "rates", "eod", "16:00"), "T10Y2Y": ("10y-2y spread", "rates", "eod", "16:00"),
    "T10Y3M": ("10y-3m spread", "rates", "eod", "16:00"), "DFII10": ("10y real yield", "rates", "eod", "16:00"),
    "T5YIE": ("5y breakeven inflation", "rates", "eod", "16:00"),
    # dollar & FX: Fed H.10, weekly on Mondays
    "DTWEXBGS": ("Broad trade-weighted dollar", "fx", _h10, "16:15"), "DEXUSEU": ("USD per EUR", "fx", _h10, "16:15"),
    "DEXJPUS": ("JPY per USD", "fx", _h10, "16:15"), "DEXUSUK": ("USD per GBP", "fx", _h10, "16:15"),
    "DEXCHUS": ("CNY per USD", "fx", _h10, "16:15"), "DEXMXUS": ("MXN per USD", "fx", _h10, "16:15"),
    "DEXSZUS": ("CHF per USD", "fx", _h10, "16:15"), "DEXCAUS": ("CAD per USD", "fx", _h10, "16:15"),
    # commodities: EIA spot prices, weekly on Wednesdays
    "DCOILWTICO": ("WTI crude spot", "commodities", _eia_spot, "13:00"),
    "DCOILBRENTEU": ("Brent crude spot", "commodities", _eia_spot, "13:00"),
    "DHHNGSP": ("Henry Hub natural gas", "commodities", _eia_spot, "13:00"),
    # credit & stress: ICE BofA OAS posted on FRED ~09:35 ET the next day (verified) -> D+2
    "BAMLH0A0HYM2": ("High-yield spread", "credit", "eod2", "09:35"),
    "BAMLC0A0CM": ("Investment-grade spread", "credit", "eod2", "09:35"),
    "NFCI": ("Chicago Fed financial conditions", "credit", _nfci, "08:30"),
    "VIXCLS": ("VIX", "vol", "eod", "16:15"), "VXVCLS": ("VIX 3-month", "vol", "eod", "16:15"),
    # liquidity
    "WALCL": ("Fed balance sheet", "liquidity", _h41, "16:30"),
    "RRPONTSYD": ("Fed reverse repo", "liquidity", "eod", "13:15"),
    "M2SL": ("M2 money supply", "liquidity", _monthly(2, 1), "13:00"),       # H.6: 4th Tuesday of M+1
    # economy (period start date -> conservative upper bound of the release date)
    "ICSA": ("Initial jobless claims", "economy", _claims, "08:30"),
    "PAYEMS": ("Nonfarm payrolls", "economy", _monthly(1, 11), "08:30"),      # 1st-2nd Friday of M+1
    "UNRATE": ("Unemployment rate", "economy", _monthly(1, 11), "08:30"),
    # CPI ~10-15th of M+1; January CPI was released as late as Feb 26 (2015) -> Jan uses day 27
    "CPIAUCSL": ("CPI", "inflation", _monthly(1, 18, jan_day=27), "08:30"),
    "CPILFESL": ("Core CPI", "inflation", _monthly(1, 18, jan_day=27), "08:30"),
    "PCEPILFE": ("Core PCE", "inflation", _monthly(2, 3), "08:30"),            # end of M+1 / first days M+2
    "INDPRO": ("Industrial production", "economy", _monthly(1, 19), "09:15"),
    "RSAFS": ("Retail sales", "economy", _monthly(1, 19), "08:30"),
    "UMCSENT": ("Consumer sentiment", "economy", _monthly(1, 1), "10:00"),     # final: late in month M
    "HOUST": ("Housing starts", "economy", _monthly(1, 21), "08:30"),
    "GDPC1": ("Real GDP", "economy", _monthly(4, 3), "08:30"),                 # advance: ~end of Q+1 month
}

# Revised macro series for which ALFRED first releases are fetched when FRED_API_KEY is set.
# (Daily market series are not revised; their release time is mechanical.)
PIT_SERIES = ["ICSA", "PAYEMS", "UNRATE", "CPIAUCSL", "CPILFESL", "PCEPILFE", "INDPRO", "RSAFS",
              "UMCSENT", "HOUST", "GDPC1", "M2SL", "WALCL", "NFCI"]
# Normally-08:30 releases that came out after the open on these dates (BEA shutdown catch-up, 10:00 ET).
LATE_RELEASES = {"PCEPILFE": ["2025-12-05", "2026-01-22"]}

# Releases delayed by the 2013, 2018-19 and 2025 shutdowns (and the Census/BEA backlog that
# followed), used only WITHOUT an API key. period -> (release date, ET time).
# Verified (bls.gov archives, census.gov calendars, bea.gov schedule/blog, federalreserve.gov):
#   all 2025-26 entries, BLS 2013 entries, HOUST 2018-12. "mem" = from memory, not verified;
#   those dates were chosen on the late side.
_JOBS = {"2013-09": "2013-10-22", "2013-10": "2013-11-08", "2025-09": "2025-11-20",
         "2025-10": "2025-12-16",              # Oct establishment data came with the Nov report
         "2025-11": "2025-12-16", "2025-12": "2026-01-09", "2026-01": "2026-02-11"}
_CPI = {"2013-09": "2013-10-30", "2013-10": "2013-11-20", "2025-09": "2025-10-24",
        "2025-10": "2025-12-18",               # Oct-2025 CPI was never published; if FRED fills it, Dec 18
        "2025-11": "2025-12-18", "2025-12": "2026-01-13", "2026-01": "2026-02-13"}
SHUTDOWN_RELEASES = {
    "PAYEMS": {k: (v, "08:30") for k, v in _JOBS.items()},
    "UNRATE": {k: (v, "08:30") for k, v in _JOBS.items()},  # Oct-2025 household survey not collected
    "CPIAUCSL": {k: (v, "08:30") for k, v in _CPI.items()},
    "CPILFESL": {k: (v, "08:30") for k, v in _CPI.items()},
    "PCEPILFE": {"2013-09": ("2013-11-08", "08:30"), "2013-10": ("2013-12-06", "08:30"),      # mem
                 "2018-12": ("2019-03-01", "10:00"), "2019-01": ("2019-03-29", "08:30"),      # mem
                 "2025-09": ("2025-12-05", "10:00"), "2025-10": ("2026-01-22", "10:00"),
                 "2025-11": ("2026-01-22", "10:00"), "2025-12": ("2026-02-20", "08:30"),
                 "2026-01": ("2026-03-13", "08:30"), "2026-02": ("2026-04-09", "08:30")},
    "GDPC1": {"2013-07": ("2013-11-07", "08:30"), "2018-10": ("2019-02-28", "08:30"),          # mem
              "2025-07": ("2025-12-23", "08:30"), "2025-10": ("2026-02-20", "08:30")},
    "RSAFS": {"2013-09": ("2013-11-20", "08:30"), "2013-10": ("2013-11-20", "08:30"),          # mem
              "2018-12": ("2019-02-14", "08:30"), "2019-01": ("2019-03-11", "08:30"),          # mem
              "2019-02": ("2019-04-01", "08:30"),                                              # mem
              "2025-09": ("2025-11-25", "08:30"), "2025-10": ("2025-12-16", "08:30"),
              "2025-11": ("2026-01-14", "08:30"), "2025-12": ("2026-02-10", "08:30"),
              "2026-01": ("2026-03-06", "08:30"), "2026-02": ("2026-04-01", "08:30"),
              "2026-03": ("2026-04-21", "08:30")},
    "HOUST": {"2013-09": ("2013-12-18", "08:30"), "2013-10": ("2013-12-18", "08:30"),          # mem, late side
              "2018-12": ("2019-02-26", "08:30"),
              "2019-01": ("2019-03-26", "08:30"), "2019-02": ("2019-03-26", "08:30"),          # mem, late side
              "2025-09": ("2026-01-09", "08:30"), "2025-10": ("2026-01-09", "08:30"),
              "2025-11": ("2026-02-18", "08:30"), "2025-12": ("2026-02-18", "08:30"),
              "2026-01": ("2026-03-12", "08:30"), "2026-02": ("2026-04-29", "08:30"),
              "2026-03": ("2026-04-29", "08:30")},
    "INDPRO": {"2025-09": ("2025-12-03", "09:15"), "2025-10": ("2025-12-23", "09:15"),
               "2025-11": ("2025-12-23", "09:15")},
}
# Weekly claims: DOL published no releases Oct 2 - Nov 13 2025; the backlog came out Nov 20.
CLAIMS_GAP = ("2025-09-27", "2025-11-08", "2025-11-20")
PRE_ALFRED_DAYS = 180   # first vintage this far beyond the rule date = not a true first release


def rule_available(sid: str, dates: pd.Series) -> pd.Series:
    """Fallback availability from the publication schedule (no API key)."""
    dates = pd.to_datetime(dates)
    rule = SERIES[sid][2] if sid in SERIES else "eod"
    if rule == "eod":
        av = dates + BDAY
    elif rule == "eod2":
        av = dates + 2 * BDAY
    else:
        av = _map_unique(dates, rule)
    over = SHUTDOWN_RELEASES.get(sid, {})
    if over:
        per = dates.dt.strftime("%Y-%m")
        for p, (d, t) in over.items():
            av = av.mask(per == p, after_open(d, t))
    if sid == "ICSA":
        a, b, rel = CLAIMS_GAP
        av = av.mask((dates >= a) & (dates <= b), pd.Timestamp(rel))
    return pd.to_datetime(av)


# ---------------------------------------------------------------- downloads
def _fredgraph(sid: str) -> pd.DataFrame:
    raw = http.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": sid},
                   cache=config.RAW / "fred" / f"{sid}.csv", min_interval=0.5, max_age_days=0.5)
    return parse_fredgraph(raw)


def parse_fredgraph(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    df = df.iloc[:, :2]
    df.columns = ["date", "value"]                 # header is observation_date,<ID> (DATE,<ID> before 2024)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")   # "." = missing
    return df.dropna()


def first_release(sid: str, key: str) -> pd.DataFrame:
    """ALFRED initial-release values: date, value_first, realtime_start."""
    raw = http.get("https://api.stlouisfed.org/fred/series/observations", min_interval=0.6, params={
        "series_id": sid, "api_key": key, "file_type": "json", "output_type": 4,
        "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "limit": 100000})
    return parse_first_release(raw)


def parse_first_release(raw: bytes) -> pd.DataFrame:
    obs = json.loads(raw).get("observations", [])
    df = pd.DataFrame(obs, columns=["date", "value", "realtime_start"])
    df["date"] = pd.to_datetime(df["date"])
    df["realtime_start"] = pd.to_datetime(df["realtime_start"])
    df["value_first"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value_first"]).sort_values(["date", "realtime_start"])
    return df.drop_duplicates("date")[["date", "value_first", "realtime_start"]]


def pit_available(sid: str, rt: pd.Series) -> pd.Series:
    t = SERIES.get(sid, ("", "", "", "08:30"))[3]
    late = set(pd.to_datetime(LATE_RELEASES.get(sid, [])))
    return _map_unique(rt, lambda d: after_open(d, "10:00" if d in late else t))


def build_series(sid: str, key: str | None = None) -> pd.DataFrame:
    label, group = SERIES[sid][:2]
    df = _fredgraph(sid)
    df["value_first"] = float("nan")
    df["available"] = rule_available(sid, df["date"])
    if key and sid in PIT_SERIES:
        try:
            fr = first_release(sid, key)
        except Exception as e:                     # keep the rule-based rows
            print(f"  {sid}: ALFRED first release failed ({e}); using schedule lags")
            fr = None
        if fr is not None and len(fr):
            df = df.drop(columns=["value_first"]).merge(fr, on="date", how="outer")
            rule = rule_available(sid, df["date"])
            pit = pit_available(sid, df["realtime_start"])
            ok = pit.notna() & (pit <= rule + pd.Timedelta(days=PRE_ALFRED_DAYS))
            df["value_first"] = df["value_first"].where(ok)
            df["available"] = pit.where(ok, rule)
            df = df.drop(columns="realtime_start").dropna(subset=["value", "value_first"], how="all")
    df["series"], df["label"], df["group"] = sid, label, group
    return df[["series", "label", "group", "date", "value", "value_first", "available"]]


LONG = "fred_long.parquet"
COLS = ["series", "label", "group", "date", "value", "value_first", "available"]


def upsert_long(df: pd.DataFrame) -> pd.DataFrame:
    """Merge rows into macro/fred_long.parquet on (series, date). A run without an API key
    never overwrites first-release values (and their availability) stored by a keyed run."""
    path = config.MACRO / LONG
    df = df.copy()
    for c in COLS:
        if c not in df:
            df[c] = float("nan") if c == "value_first" else None
    df["date"] = pd.to_datetime(df["date"])
    df["available"] = pd.to_datetime(df["available"])
    df["value_first"] = pd.to_numeric(df["value_first"], errors="coerce").astype(float)
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_parquet(path)
        if "value_first" in old:
            keep = old.dropna(subset=["value_first"])[["series", "date", "value_first", "available"]]
            if len(keep):
                m = df[["series", "date"]].merge(keep, on=["series", "date"], how="left")
                fill = df["value_first"].isna().values & m["value_first"].notna().values
                df.loc[fill, "value_first"] = m.loc[fill, "value_first"].values
                df.loc[fill, "available"] = m.loc[fill, "available"].values
    return store.upsert(path, df[COLS + [c for c in df.columns if c not in COLS]],
                        keys=["series", "date"], sort=["series", "date"])


def build_wide(long: pd.DataFrame) -> pd.DataFrame:
    """macro/fred.parquet: index date; vix, vix3m, available (close of D usable at the open of D+1)."""
    v = long[long["series"].isin(["VIXCLS", "VXVCLS"])]
    w = v.pivot_table(index="date", columns="series", values="value", aggfunc="last")
    w = w.rename(columns={"VIXCLS": "vix", "VXVCLS": "vix3m"}).reindex(columns=["vix", "vix3m"])
    w.index = pd.to_datetime(w.index)
    w.index.name = "date"
    w.columns.name = None
    w["available"] = w.index + BDAY
    w.to_parquet(config.MACRO / "fred.parquet")
    return w


def series(ids: list[str] | None = None):
    key = os.environ.get("FRED_API_KEY")
    rows = []
    for sid in ids or list(SERIES):
        try:
            df = build_series(sid, key)
        except Exception as e:
            print(f"  {sid}: {e}")
            continue
        rows.append(df)
        pit = df["value_first"].notna().sum()
        print(f"  {sid:14s} {SERIES[sid][0]:34s} {len(df):6,} obs from {df['date'].min():%Y-%m-%d}"
              + (f"  ({pit:,} first-release)" if pit else ""))
    if not rows:
        raise RuntimeError("FRED: no series downloaded")
    out = upsert_long(pd.concat(rows, ignore_index=True))
    build_wide(out)
    print(f"fred_long: {len(out):,} rows")
    return out


# ---------------------------------------------------------------- calendar
# FRED release id -> (event type, label, ET release time)
RELEASES = {
    101: ("fomc", "FOMC statement", "14:00"),
    10: ("cpi", "CPI", "08:30"),
    50: ("jobs", "Employment Situation (NFP)", "08:30"),
    46: ("ppi", "PPI", "08:30"),
    53: ("gdp", "GDP", "08:30"),
    9: ("retail_sales", "Retail sales", "08:30"),
    54: ("pce", "Personal income & PCE", "08:30"),
    180: ("claims", "Jobless claims", "08:30"),
}


def calendar(start="2010-01-01"):
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise SystemExit("Set FRED_API_KEY (free).")
    rows = []
    for rid, (etype, label, t) in RELEASES.items():
        raw = http.get("https://api.stlouisfed.org/fred/release/dates", min_interval=0.6, params={
            "release_id": rid, "api_key": key, "file_type": "json", "realtime_start": start,
            "realtime_end": "9999-12-31", "include_release_dates_with_no_data": "true",   # keep scheduled future dates
            "limit": 10000, "sort_order": "asc"})
        dates = sorted({d["date"] for d in json.loads(raw).get("release_dates", [])})
        print(f"  {label:28s} {len(dates)} dates")
        rows += [{"date": d, "time": t, "type": etype, "name": label, "symbol": None, "source": "FRED"}
                 for d in dates]
    if not rows:
        raise RuntimeError("FRED calendar: no release dates returned")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    # full refetch every run, so replacing the FRED rows also drops rescheduled future dates
    upsert_calendar(df, replace_sources=["FRED"])


def computed_calendar(start="2010-01-01", end="2030-12-31") -> pd.DataFrame:
    """Expiration, witching and period-end dates: mechanical flow events."""
    rows = []
    for m in pd.date_range(start, end, freq="MS"):
        fri = m + pd.Timedelta(days=(4 - m.weekday()) % 7 + 14)
        quad = m.month in (3, 6, 9, 12)
        rows.append({"date": fri, "time": "16:00", "type": "quad_witching" if quad else "opex",
                     "name": "Quarterly expiration + S&P rebalance" if quad else "Monthly options expiration"})
        me = m + pd.offsets.BMonthEnd(0)
        rows.append({"date": me, "time": "16:00", "type": "quarter_end" if quad else "month_end",
                     "name": "Quarter end" if quad else "Month end"})
    df = pd.DataFrame(rows)
    df["symbol"], df["source"] = None, "computed"
    return df


def upsert_calendar(df: pd.DataFrame, replace_sources: list[str], keys: list[str] | None = None):
    """Write events into calendar/events.parquet.
    replace_sources: drop every old row of these sources first (for sources refetched in full).
    keys: instead merge on these columns (new rows win, old rows kept) for incremental sources."""
    path = config.CALENDAR / "events.parquet"
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=df.columns)
    old = old[~old["source"].isin(replace_sources)]
    out = pd.concat([old, df], ignore_index=True)
    if keys:
        out = out.drop_duplicates(subset=keys, keep="last")
    out = out.sort_values(["date", "time"]).reset_index(drop=True)
    out.to_parquet(path, index=False)
    print(f"calendar: {len(out):,} events")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["series", "calendar", "all"])
    a = ap.parse_args()
    if a.what in ("series", "all"):
        series()
    upsert_calendar(computed_calendar(), replace_sources=["computed"])
    if a.what in ("calendar", "all"):
        calendar()


if __name__ == "__main__":
    main()
