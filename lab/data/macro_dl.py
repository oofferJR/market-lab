"""Free context data: volatility, positioning by trader type, dealer gamma proxy.

This is the closest public data gets to "WHO is trading":
  * CFTC Traders in Financial Futures (weekly, free): positions of Dealers (banks),
    Asset Managers (pensions, mutual funds), Leveraged Funds (hedge funds, CTAs, quant
    shops) and small traders. As of Tuesday, released Friday 3:30pm ET (Monday when a
    federal holiday falls Wed-Fri of the report week).
  * SqueezeMetrics DIX / GEX (daily, free): dark-pool buying proxy and an estimate of
    dealer gamma exposure. Positive GEX = dealers dampen moves, negative = amplify.
  * FRED VIX (30d) and VIX3M: implied vol level and term structure (fear gauge).

Every series is stored with an `available` date: the first trading day you could
actually have used it. The regime layer only joins on `available`, so nothing
leaks from the future. Outputs are upserted (incremental runs add history, never replace):
  macro/cot_tff.parquet  date (report Tuesday), symbol, code, market, oi, {dealer,assetmgr,
                         levfund}_net(_pct_oi), release (publication date), available
  macro/dix_gex.parquet  date, spx, dix, gex, available
  macro/fred.parquet     (wide VIX table, built by fred_dl)

Usage:  python -m lab.data.macro_dl
If a site blocks scripted downloads, save the file by hand into data/raw/ (DIX.csv,
cftc/<archive name>) and rerun; local files are used when the download fails.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date

import pandas as pd

from lab import config
from lab.data import fred_dl, http, store

BDAY = pd.offsets.BDay()

FRED_SERIES = {"vix": "VIXCLS", "vix3m": "VXVCLS"}

# CFTC contract market codes (stable across the renames: e.g. ES was "E-MINI S&P 500 STOCK INDEX
# - CHICAGO MERCANTILE EXCHANGE" until 2022 and "E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE"
# after; ZN went from "10-YEAR U.S. TREASURY NOTES" to "UST 10Y NOTE"). Checked against the real
# 2006-2016, 2020 and 2026 TFF files. RTY traded on ICE (23977A) from 2008 to 2017.
COT_CODES = {
    "ES": ["13874A"], "NQ": ["209742"], "YM": ["124603"], "RTY": ["239742", "23977A"],
    "ZT": ["042601"], "ZF": ["044601"], "ZN": ["043602"], "ZB": ["020601"],
    "ZQ": ["045601"], "SR3": ["134741"],
    "6E": ["099741"], "6J": ["097741"], "6B": ["096742"], "6A": ["232741"], "6C": ["090741"],
    "6S": ["092741"], "VX": ["1170E1"], "BTC": ["133741"],
}

# CFTC catch-up schedule after the Oct-Nov 2025 shutdown (press release 9147-25, 2025-12-09,
# superseding 9138-25). report Tuesday -> publication date (15:30 ET).
COT_SHUTDOWN_2025 = {
    "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21", "2025-10-14": "2025-11-25",
    "2025-10-21": "2025-12-02", "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09",
    "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12", "2025-11-25": "2025-12-15",
    "2025-12-02": "2025-12-17", "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
    "2025-12-23": "2025-12-29",
}


# ---------------------------------------------------------------- FRED
def fred() -> pd.DataFrame:
    """Refresh VIX / VIX3M into fred_long (upsert) and return the wide macro/fred.parquet table."""
    long = fred_dl.series(list(FRED_SERIES.values()))
    return fred_dl.build_wide(long)


# ---------------------------------------------------------------- CFTC TFF
def _cot_year_files(today: date | None = None):
    today = today or date.today()
    yield "fin_fut_txt_2006_2016.zip", 2016
    for y in range(2017, today.year + 1):
        yield f"fut_fin_txt_{y}.zip", y


def cot_release(report_date) -> pd.Timestamp:
    """Publication date of the TFF report for a given as-of date. Normally the Friday of the
    report week; a federal holiday Wed-Fri pushes it to the next business day (Monday). The
    CFTC's 2026 schedule (Jan 5, Jun 22, Jul 6, Nov 16, Nov 30, Dec 28) follows this rule."""
    d = pd.Timestamp(report_date).normalize()
    if d.strftime("%Y-%m-%d") in COT_SHUTDOWN_2025:
        return pd.Timestamp(COT_SHUTDOWN_2025[d.strftime("%Y-%m-%d")])
    fri = d + pd.Timedelta(days=(4 - d.weekday()) % 7)
    if any(fred_dl.is_fed_closed(fri - pd.Timedelta(days=k)) for k in (0, 1, 2)):
        return fri + fred_dl.FBDAY
    return fri


def cot_available(report_dates: pd.Series) -> tuple[pd.Series, pd.Series]:
    rel = fred_dl._map_unique(report_dates, cot_release)
    return rel, rel + BDAY                    # released 15:30 ET -> next session


def _read_tff(blob: bytes) -> pd.DataFrame:
    dfs = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for member in z.namelist():
            dfs.append(pd.read_csv(z.open(member), low_memory=False,
                                   dtype={"CFTC_Contract_Market_Code": str, "As_of_Date_In_Form_YYMMDD": str}))
    df = pd.concat(dfs, ignore_index=True)
    # Report_Date is "1/10/2012 12:00:00 AM" in the 2006-2016 file and "2020-01-07" later;
    # the YYMMDD column is the same everywhere.
    df["date"] = pd.to_datetime(df["As_of_Date_In_Form_YYMMDD"].str.strip().str.zfill(6),
                                format="%y%m%d", errors="coerce")
    df["code"] = df["CFTC_Contract_Market_Code"].astype(str).str.strip()
    return df


def parse_tff(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    for sym, codes in COT_CODES.items():
        m = raw[raw["code"].isin(codes)].dropna(subset=["date"])
        if m.empty:
            continue
        # two venues at once (RTY 2017): keep the bigger market per date
        m = m.sort_values("Open_Interest_All").groupby("date").tail(1)
        f = pd.DataFrame({"date": m["date"].values, "symbol": sym, "code": m["code"].values,
                          "market": m["Market_and_Exchange_Names"].astype(str).str.strip().values,
                          "oi": pd.to_numeric(m["Open_Interest_All"], errors="coerce").values})
        for grp, col in [("dealer", "Dealer"), ("assetmgr", "Asset_Mgr"), ("levfund", "Lev_Money")]:
            f[f"{grp}_net"] = (pd.to_numeric(m[f"{col}_Positions_Long_All"], errors="coerce").values
                               - pd.to_numeric(m[f"{col}_Positions_Short_All"], errors="coerce").values)
            f[f"{grp}_net_pct_oi"] = f[f"{grp}_net"] / f["oi"]
        out.append(f)
    if not out:
        raise RuntimeError("CFTC: none of the contract codes found in the TFF files")
    df = pd.concat(out, ignore_index=True)
    df["release"], df["available"] = cot_available(df["date"])
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def cot() -> pd.DataFrame:
    """Download/refresh the TFF archives, upsert macro/cot_tff.parquet, return the merged table.
    A missing archive for a past year is an error (raised after the rest is saved)."""
    cot_dir = config.RAW / "cftc"
    today = date.today()
    blobs, missing = [], []
    for fname, year in _cot_year_files(today):
        local = cot_dir / fname
        recent = year >= today.year - (1 if today.month == 1 else 0)
        try:
            blob = http.get(f"https://www.cftc.gov/files/dea/history/{fname}", cache=local, ok404=True,
                            min_interval=0.5, max_age_days=0.5 if recent else None)
        except Exception as e:
            blob = local.read_bytes() if local.exists() else None
            print(f"  cftc {fname}: download failed ({e}){'; using local copy' if blob else ''}")
        if blob is None:
            if year == today.year and today.month == 1:
                print(f"  cftc {fname}: not published yet (January)")
            else:
                missing.append(fname)
                print(f"  cftc {fname}: MISSING (HTTP 404 or download failed)")
            continue
        blobs.append(_read_tff(blob))
    if not blobs:
        raise SystemExit("No CFTC files. Download fut_fin_txt_*.zip / fin_fut_txt_2006_2016.zip from "
                         "cftc.gov into data/raw/cftc/")
    df = parse_tff(pd.concat(blobs, ignore_index=True))
    merged = store.upsert(config.MACRO / "cot_tff.parquet", df, keys=["symbol", "date"], sort=["symbol", "date"])
    if missing:
        raise RuntimeError(f"CFTC archives missing: {missing} (rest saved)")
    return merged


# ---------------------------------------------------------------- SqueezeMetrics
def parse_dix(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip().lower() for c in df.columns]           # live: date,price,dix,gex
    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"price": "spx"})
    keep = ["date"] + [c for c in ["spx", "dix", "gex"] if c in df]
    df = df[keep].dropna(subset=["dix", "gex"], how="all")
    df["available"] = df["date"] + BDAY      # file updated ~18:00 ET with that day's row
    return df


def dix_gex() -> pd.DataFrame:
    local = config.RAW / "DIX.csv"
    try:
        raw = http.get("https://squeezemetrics.com/monitor/static/DIX.csv", cache=local,
                       headers={"User-Agent": "Mozilla/5.0 (research script)"}, max_age_days=0.5)
    except Exception as e:
        if not local.exists():
            raise
        print(f"  DIX.csv download failed ({e}); using the local copy")
        raw = local.read_bytes()
    df = parse_dix(raw)
    path = config.MACRO / "dix_gex.parquet"
    if path.exists():                                   # older versions stored date as the index
        old = pd.read_parquet(path)
        if "date" not in old.columns:
            old.reset_index().rename(columns={"index": "date"}).to_parquet(path, index=False)
    return store.upsert(path, df, keys=["date"], sort=["date"])


def main():
    for name, fn, path in [("FRED VIX", fred, "fred.parquet"),
                           ("CFTC TFF positioning", cot, "cot_tff.parquet"),
                           ("SqueezeMetrics DIX/GEX", dix_gex, "dix_gex.parquet")]:
        try:
            df = fn()                                   # each writer upserts its own file
            print(f"{name}: {len(df):,} rows -> data/lake/macro/{path}")
        except Exception as e:
            print(f"{name}: FAILED ({e}). See module docstring for the manual fallback.")


if __name__ == "__main__":
    main()
