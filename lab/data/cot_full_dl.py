"""CFTC Commitments of Traders for commodities: Disaggregated (2006+) and Legacy (1986+) reports.

Financial futures (TFF) stay in macro_dl (`positioning` view); this adds energy, metals, ags
and livestock mapped to config.INSTRUMENTS symbols (CL NG HO RB GC SI HG PL PA ZC ZS ZW KE ZL
ZM LE HE). Futures-only files from https://www.cftc.gov/files/dea/history/ (verified
2026-10-25):
  disaggregated: fut_disagg_txt_hist_2006_2016.zip, fut_disagg_txt_<YYYY>.zip (2017+)
  legacy:        deacot1986_2016.zip,               deacot<YYYY>.zip (2017+)
Contract codes are stable across renames (e.g. CL "CRUDE OIL, LIGHT SWEET" -> "WTI-PHYSICAL",
NG "NATURAL GAS" -> "NAT GAS NYME"); the grains were renumbered in 1998 (001601 -> 001602 etc.),
which the code lists chain. Not spliced: live hogs (054641, a different contract before lean
hogs 054642) and NY Harbor unleaded gasoline (111652, before RBOB 111659): HE starts 1996, RB 2006.

Same release rule as the TFF (macro_dl.cot_release / cot_available, imported read-only): as of
Tuesday, published Friday 15:30 ET (Monday after a Wed-Fri federal holiday; the 2025 shutdown
catch-up dates are mapped), so available = next session after release.

Outputs (data/lake/macro/, upserted on symbol+date):
  cot_disagg.parquet  date (report Tuesday), symbol, code, market, oi, {prod,swap,mm,other,nonrept}_net,
                      *_net_pct_oi, mm_long, mm_short, mm_spread, {prod,swap,mm}_z3y, release, available
  cot_legacy.parquet  date, symbol, code, market, oi, {noncomm,comm,nonrept}_net, *_net_pct_oi,
                      {noncomm,comm}_z3y, release, available
  *_z3y = z-score of net % OI vs the trailing 156 reports including the current one (min 52);
  it only uses reports up to that row's own date.

Usage:  python -m lab.data.cot_full_dl [--since YYYY-MM-DD] [--only disagg legacy]
"""
from __future__ import annotations

import argparse
import io
import zipfile
from datetime import date

import pandas as pd

from lab import config
from lab.data import http, store
from lab.data.macro_dl import cot_available

BASE = "https://www.cftc.gov/files/dea/history/"
Z_WIN, Z_MIN = 156, 52

CODES = {
    "CL": ["067651"], "NG": ["023651"], "HO": ["022651"], "RB": ["111659"],
    "GC": ["088691"], "SI": ["084691"], "HG": ["085692"], "PL": ["076651"], "PA": ["075651"],
    "ZC": ["002601", "002602"], "ZS": ["005601", "005602"], "ZW": ["001601", "001602"], "KE": ["001611", "001612"],
    "ZL": ["007601"], "ZM": ["026603"], "LE": ["057642"], "HE": ["054642"],
}
CODE2SYM = {c: s for s, cs in CODES.items() for c in cs}

REPORTS = {
    "disagg": {"hist": "fut_disagg_txt_hist_2006_2016.zip", "year": "fut_disagg_txt_{}.zip",
               "date": "As_of_Date_In_Form_YYMMDD", "code": "CFTC_Contract_Market_Code",
               "name": "Market_and_Exchange_Names", "oi": "Open_Interest_All",
               "groups": {"prod": ("Prod_Merc_Positions_Long_All", "Prod_Merc_Positions_Short_All"),
                          "swap": ("Swap_Positions_Long_All", "Swap__Positions_Short_All"),
                          "mm": ("M_Money_Positions_Long_All", "M_Money_Positions_Short_All"),
                          "other": ("Other_Rept_Positions_Long_All", "Other_Rept_Positions_Short_All"),
                          "nonrept": ("NonRept_Positions_Long_All", "NonRept_Positions_Short_All")},
               "extra": {"mm_long": "M_Money_Positions_Long_All", "mm_short": "M_Money_Positions_Short_All",
                         "mm_spread": "M_Money_Positions_Spread_All"},
               "z": ["prod", "swap", "mm"], "out": "cot_disagg.parquet"},
    "legacy": {"hist": "deacot1986_2016.zip", "year": "deacot{}.zip",
               "date": "As of Date in Form YYMMDD", "code": "CFTC Contract Market Code",
               "name": "Market and Exchange Names", "oi": "Open Interest (All)",
               "groups": {"noncomm": ("Noncommercial Positions-Long (All)", "Noncommercial Positions-Short (All)"),
                          "comm": ("Commercial Positions-Long (All)", "Commercial Positions-Short (All)"),
                          "nonrept": ("Nonreportable Positions-Long (All)", "Nonreportable Positions-Short (All)")},
               "extra": {}, "z": ["noncomm", "comm"], "out": "cot_legacy.parquet"},
}


def _files(kind: str, since: str | None, today: date):
    r = REPORTS[kind]
    first = 2017 if since is None else max(2017, pd.Timestamp(since).year)
    if since is None or pd.Timestamp(since).year <= 2016:
        yield r["hist"], 2016
    for y in range(first, today.year + 1):
        yield r["year"].format(y), y


def read_report(blob: bytes, kind: str) -> pd.DataFrame:
    """Rows of our contract codes only, with stripped column names."""
    r = REPORTS[kind]
    need = {r["date"], r["code"], r["name"], r["oi"], *r["extra"].values()} | {c for p in r["groups"].values() for c in p}
    out = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for member in z.namelist():
            df = pd.read_csv(z.open(member), dtype=str, low_memory=False, usecols=lambda c: c.strip() in need)
            df.columns = [c.strip() for c in df.columns]
            df = df[df[r["code"]].str.strip().isin(CODE2SYM)]
            out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def parse(raw: pd.DataFrame, kind: str) -> pd.DataFrame:
    r = REPORTS[kind]
    if raw.empty:
        return pd.DataFrame()
    num = lambda c: pd.to_numeric(raw[c].str.strip(), errors="coerce")
    df = pd.DataFrame({"date": pd.to_datetime(raw[r["date"]].str.strip().str.zfill(6), format="%y%m%d", errors="coerce"),
                       "code": raw[r["code"]].str.strip(), "market": raw[r["name"]].str.strip(), "oi": num(r["oi"])})
    df["symbol"] = df["code"].map(CODE2SYM)
    for g, (lo, sh) in r["groups"].items():
        df[f"{g}_net"] = num(lo) - num(sh)
        df[f"{g}_net_pct_oi"] = df[f"{g}_net"] / df["oi"]
    for k, c in r["extra"].items():
        df[k] = num(c)
    df = df.dropna(subset=["date", "symbol"])
    # renumbered codes never overlap, but keep the larger market if two rows share a date
    df = df.sort_values("oi").drop_duplicates(["symbol", "date"], keep="last")
    df["release"], df["available"] = cot_available(df["date"])
    return df


def add_z(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    for g in REPORTS[kind]["z"]:
        x = df.groupby("symbol")[f"{g}_net_pct_oi"]
        m = x.transform(lambda s: s.rolling(Z_WIN, min_periods=Z_MIN).mean())
        sd = x.transform(lambda s: s.rolling(Z_WIN, min_periods=Z_MIN).std())
        df[f"{g}_z3y"] = (df[f"{g}_net_pct_oi"] - m) / sd
    return df


def download(kind: str, since: str | None = None, today: date | None = None) -> pd.DataFrame:
    today = today or date.today()
    r = REPORTS[kind]
    raw_dir = config.RAW / "cftc"
    parts, missing = [], []
    for fname, year in _files(kind, since, today):
        recent = year >= today.year - (1 if today.month == 1 else 0)
        try:
            blob = http.get(BASE + fname, cache=raw_dir / fname, ok404=True, min_interval=0.5,
                            max_age_days=0.5 if recent else None, timeout=300)
        except Exception as e:
            local = raw_dir / fname
            blob = local.read_bytes() if local.exists() else None
            print(f"  cftc {fname}: download failed ({e}){'; using local copy' if blob else ''}")
        if blob is None:
            if not (year == today.year and today.month == 1):
                missing.append(fname)
            continue
        parts.append(parse(read_report(blob, kind), kind))
    parts = [p for p in parts if len(p)]
    if not parts:
        raise RuntimeError(f"cftc {kind}: no data (missing {missing})")
    new = pd.concat(parts, ignore_index=True)
    path = config.MACRO / r["out"]
    allrows = pd.concat([pd.read_parquet(path), new], ignore_index=True) if path.exists() else new
    allrows = allrows.drop_duplicates(["symbol", "date"], keep="last")
    allrows = add_z(allrows, kind)                     # z needs the whole history, recomputed every run
    merged = store.upsert(path, allrows, keys=["symbol", "date"], sort=["symbol", "date"])
    if missing:
        print(f"  cftc {kind}: archives missing {missing} (rest saved)")
    return merged


def run(since: str | None = None, only=None) -> dict:
    out = {}
    for kind in only or REPORTS:
        try:
            df = download(kind, since)
            out[kind] = f"{len(df):,} rows, {df['symbol'].nunique()} symbols, {df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}"
        except Exception as e:
            out[kind] = f"FAILED ({e})"
        print(f"  cot {kind}: {out[kind]}")
    if all(v.startswith("FAILED") for v in out.values()):
        raise RuntimeError(f"cot_full: {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since")
    ap.add_argument("--only", nargs="*", choices=list(REPORTS))
    a = ap.parse_args()
    run(a.since, a.only)


if __name__ == "__main__":
    main()
