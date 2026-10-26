"""US Treasury daily yield curves from home.treasury.gov (free, no key).

    python -m lab.data.treasury_curve_dl                 # continue from the last stored date
    python -m lab.data.treasury_curve_dl --since 1990    # full history (nominal since 1990)

Feeds (one CSV per year and curve; verified live 2026-10-25):
  .../interest-rates/daily-treasury-rates.csv/<YYYY>/all?type=<type>&field_tdr_date_value=<YYYY>&page&_format=csv
  * daily_treasury_yield_curve       nominal par yields (CMT), 1990+; tenors appear over time
                                      (2 Mo from 2018-10, 4 Mo 2022-10, 1.5 Month 2025)
  * daily_treasury_real_yield_curve  TIPS par real yields 5/7/10/20/30y, 2003+
  * daily_treasury_bill_rates        bill bank-discount and coupon-equivalent rates, 2002+

Output macro/treasury_curve.parquet, one row per (date, curve_type, tenor), upserted:
    date, curve_type (nominal | real | bill_discount | bill_cey | spread), tenor ("1m", "6w",
    "3m", "1y", "10y", "2s10s"...), tenor_years, yield (percent; spreads in percentage points),
    available
  spread rows (derived from the nominal/real curve of the same date):
    2s10s = 10y - 2y, 3m10y = 10y - 3m, 5s30s = 30y - 5y, fly_2s5s10s = 2*5y - 2y - 10y,
    be10y = nominal 10y - real 10y (breakeven inflation), be5y likewise.
`available`: Treasury computes the curves from ~15:30 ET indicative quotes and posts them in
the late afternoon/evening of `date`, so the first session that can use them before 09:30 is
the next business day (date + 1 BDay).
"""
from __future__ import annotations

import argparse
import io
import re
from datetime import date

import pandas as pd

from lab import config
from lab.data import http, store

URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
       "daily-treasury-rates.csv/{y}/all")
FEEDS = {"nominal": ("daily_treasury_yield_curve", 1990),
         "real": ("daily_treasury_real_yield_curve", 2003),
         "bill": ("daily_treasury_bill_rates", 2002)}
PATH_NAME = "treasury_curve.parquet"
COLS = ["date", "curve_type", "tenor", "tenor_years", "yield", "available"]


def path():
    return config.MACRO / PATH_NAME


def _tenor(label: str) -> tuple[str, float] | None:
    """'1 Mo' -> ('1m', 1/12), '1.5 Month' -> ('6w', 0.115), '10 Yr'/'10 YR' -> ('10y', 10),
    '13 WEEKS ...' -> ('13w', 0.25)."""
    s = label.strip().strip('"').lower()
    m = re.match(r"([\d.]+)\s*(mo|month|months|yr|year|years|week|weeks)\b", s)
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2)
    if unit.startswith("w"):
        return f"{int(n)}w", round(n * 7 / 365.25, 4)
    if unit.startswith("y"):
        return f"{int(n)}y", n
    if n == 1.5:
        return "6w", round(6 * 7 / 365.25, 4)
    return f"{int(n)}m", round(n / 12, 4)


def parse_csv(raw: bytes, curve: str) -> pd.DataFrame:
    """Wide Treasury CSV -> long rows (date, curve_type, tenor, tenor_years, yield)."""
    df = pd.read_csv(io.BytesIO(raw))
    if df.empty or "Date" not in df.columns:
        return pd.DataFrame(columns=COLS[:-1])
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    rows = []
    for c in df.columns[1:]:
        t = _tenor(c)
        if t is None:
            continue
        ct = curve
        if curve == "bill":
            ct = "bill_discount" if "DISCOUNT" in c.upper() else "bill_cey"
        v = pd.to_numeric(df[c], errors="coerce")
        part = pd.DataFrame({"date": df["Date"], "curve_type": ct, "tenor": t[0], "tenor_years": t[1], "yield": v})
        rows.append(part.dropna(subset=["yield"]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=COLS[:-1])


SPREADS = {  # name: (curve, [(tenor, weight), ...])
    "2s10s": ("nominal", [("10y", 1), ("2y", -1)]),
    "3m10y": ("nominal", [("10y", 1), ("3m", -1)]),
    "5s30s": ("nominal", [("30y", 1), ("5y", -1)]),
    "fly_2s5s10s": ("nominal", [("5y", 2), ("2y", -1), ("10y", -1)]),
}


def derive(long: pd.DataFrame) -> pd.DataFrame:
    """Spread rows (curve_type='spread') from the nominal and real curves of each date."""
    w = long[long["curve_type"].isin(["nominal", "real"])].pivot_table(
        index="date", columns=["curve_type", "tenor"], values="yield", aggfunc="last")
    out = []
    for name, (curve, legs) in SPREADS.items():
        if all((curve, t) in w.columns for t, _ in legs):
            v = sum(w[(curve, t)] * k for t, k in legs)
            out.append(pd.DataFrame({"date": v.index, "tenor": name, "yield": v.values}))
    for t in ("5y", "10y"):
        if ("nominal", t) in w.columns and ("real", t) in w.columns:
            v = w[("nominal", t)] - w[("real", t)]
            out.append(pd.DataFrame({"date": v.index, "tenor": f"be{t}", "yield": v.values}))
    if not out:
        return pd.DataFrame(columns=COLS[:-1])
    d = pd.concat(out, ignore_index=True).dropna(subset=["yield"])
    d["curve_type"], d["tenor_years"] = "spread", float("nan")
    d["yield"] = d["yield"].round(4)
    return d[COLS[:-1]]


def fetch_year(curve: str, year: int) -> pd.DataFrame:
    typ, first = FEEDS[curve]
    if year < first:
        return pd.DataFrame(columns=COLS[:-1])
    cur = date.today().year
    age = 0.5 if year >= cur else (7 if year == cur - 1 else None)   # past years are final
    raw = http.get(URL.format(y=year), params={"type": typ, "field_tdr_date_value": year, "page": "",
                                                "_format": "csv"},
                   cache=config.RAW / "treasury_curve" / f"{typ}_{year}.csv", min_interval=0.5,
                   max_age_days=age)
    return parse_csv(raw or b"", curve)


def last_date() -> pd.Timestamp | None:
    p = path()
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["date"])["date"]
    return pd.Timestamp(d.max()) if len(d) else None


def update(since=None, end=None, curves=None) -> pd.DataFrame:
    """since: year or date; None -> from the year of the last stored date (else 1990)."""
    if since is None:
        last = last_date()
        y0 = last.year if last is not None else FEEDS["nominal"][1]
    else:
        y0 = pd.Timestamp(str(since)).year
    y1 = pd.Timestamp(end).year if end else date.today().year
    frames = []
    for y in range(y0, y1 + 1):
        for c in curves or list(FEEDS):
            try:
                frames.append(fetch_year(c, y))
            except Exception as e:                 # one bad year/feed must not kill the rest
                print(f"  treasury {c} {y}: {e}")
    frames = [f for f in frames if len(f)]
    if not frames:
        raise RuntimeError("treasury curve: nothing downloaded")
    new = pd.concat(frames, ignore_index=True)
    # spreads need both curves for a date: derive from the merged table for the touched dates
    p = path()
    base = new
    if p.exists():
        old = pd.read_parquet(p)
        old = old[old["date"].isin(new["date"].unique()) & (old["curve_type"] != "spread")]
        base = pd.concat([old[COLS[:-1]], new], ignore_index=True).drop_duplicates(
            ["date", "curve_type", "tenor"], keep="last")
    new = pd.concat([new, derive(base)], ignore_index=True)
    new["available"] = new["date"] + pd.offsets.BDay(1)
    out = store.upsert(p, new[COLS], keys=["date", "curve_type", "tenor"], sort=["date", "curve_type", "tenor_years"])
    print(f"treasury_curve: {len(out):,} rows, {out['date'].min():%Y-%m-%d} .. {out['date'].max():%Y-%m-%d}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="year or date (default: continue)")
    ap.add_argument("--end", default=None)
    ap.add_argument("--curves", nargs="*", choices=list(FEEDS), default=None)
    a = ap.parse_args()
    update(a.since, a.end, a.curves)


if __name__ == "__main__":
    main()
