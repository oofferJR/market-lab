"""Industry tag for every US-listed company (SEC SIC code -> readable industry), so the
whole stock cross-section can be grouped: gold miners, biotech, semis, regional banks,
defense, airlines, REITs, SPACs, shipping... Free, from EDGAR.

    export MARKET_LAB_UA="Your Name you@email.com"
    python -m lab.data.sectors_dl            # ~10k companies, ~20 min at SEC's rate limit
    python -m lab.data.sectors_dl --tickers-only-universe   # just config.STOCKS (fast)

Output: fundamentals/sectors.parquet (symbol, cik, name, exchange, sic, sic_description,
industry, sector, first_seen, last_seen). Each run upserts: tickers that leave SEC's list are
kept (last_seen stops advancing), which limits survivorship bias from the first run on. Daily industry returns are then built by `python -m lab.ai.journal`.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from lab import config
from lab.data import http
from lab.data.edgar_dl import require_ua
from lab.data.store import upsert

# (low, high, industry, sector) — first match wins, so specific ranges go first
SIC_MAP = [
    (1040, 1040, "Gold & silver mining", "Materials"), (1000, 1099, "Metal mining", "Materials"),
    (1220, 1241, "Coal", "Energy"), (1311, 1311, "Oil & gas E&P", "Energy"), (1381, 1389, "Oil & gas services", "Energy"),
    (2911, 2911, "Oil refining", "Energy"), (1400, 1499, "Mining & quarrying", "Materials"),
    (2833, 2836, "Pharma & biotech", "Health care"), (8731, 8731, "Biotech R&D", "Health care"),
    (3826, 3826, "Lab instruments", "Health care"), (3841, 3851, "Medical devices", "Health care"),
    (8000, 8099, "Health services", "Health care"), (6324, 6324, "Health insurance", "Health care"),
    (3674, 3674, "Semiconductors", "Technology"), (3570, 3579, "Computer hardware", "Technology"),
    (3661, 3669, "Communications equipment", "Technology"), (3670, 3679, "Electronic components", "Technology"),
    (7370, 7379, "Software & IT services", "Technology"), (3577, 3577, "Computer peripherals", "Technology"),
    (3721, 3729, "Aerospace", "Industrials"), (3760, 3769, "Missiles & space (defense)", "Industrials"),
    (3812, 3812, "Defense electronics", "Industrials"), (3711, 3716, "Autos", "Consumer discretionary"),
    (3714, 3714, "Auto parts", "Consumer discretionary"), (4512, 4522, "Airlines", "Industrials"),
    (4400, 4499, "Shipping", "Industrials"), (4011, 4013, "Railroads", "Industrials"), (4210, 4231, "Trucking", "Industrials"),
    (4911, 4991, "Utilities", "Utilities"), (4812, 4899, "Telecom & media", "Communication"),
    (7810, 7819, "Film & entertainment", "Communication"), (2700, 2799, "Publishing", "Communication"),
    (6020, 6036, "Banks", "Financials"), (6199, 6199, "Finance services", "Financials"),
    (6200, 6211, "Brokers & exchanges", "Financials"), (6282, 6282, "Asset managers", "Financials"),
    (6311, 6411, "Insurance", "Financials"), (6770, 6770, "SPACs / blank checks", "Financials"),
    (6798, 6798, "REITs", "Real estate"), (6500, 6599, "Real estate", "Real estate"),
    (1520, 1531, "Homebuilders", "Consumer discretionary"), (1500, 1799, "Construction", "Industrials"),
    (5300, 5399, "General retail", "Consumer discretionary"), (5400, 5499, "Grocery", "Consumer staples"),
    (5800, 5813, "Restaurants", "Consumer discretionary"), (5900, 5999, "Retail (other)", "Consumer discretionary"),
    (5200, 5799, "Retail", "Consumer discretionary"), (5000, 5199, "Wholesale", "Industrials"),
    (2000, 2099, "Food & beverage", "Consumer staples"), (2100, 2199, "Tobacco", "Consumer staples"),
    (2800, 2899, "Chemicals", "Materials"), (3310, 3399, "Steel & metals", "Materials"),
    (3500, 3569, "Machinery", "Industrials"), (3600, 3699, "Electrical equipment", "Industrials"),
    (7000, 7099, "Hotels & casinos", "Consumer discretionary"), (7990, 7999, "Leisure & gaming", "Consumer discretionary"),
    (100, 999, "Agriculture", "Consumer staples"), (2000, 3999, "Manufacturing (other)", "Industrials"),
    (4000, 4999, "Transport (other)", "Industrials"), (6000, 6799, "Financials (other)", "Financials"),
    (7000, 8999, "Services (other)", "Industrials"),
]


def sic_to_industry(sic) -> tuple[str, str]:
    try:
        s = int(sic)
    except (TypeError, ValueError):
        return "Unknown", "Unknown"
    for lo, hi, ind, sec in SIC_MAP:
        if lo <= s <= hi:
            return ind, sec
    return "Other", "Other"


def build(only=None, today=None):
    """Upsert every ticker on SEC's current list into sectors.parquet. Rows are never
    deleted: a ticker that drops off the list (delisted, acquired, renamed) keeps its
    industry tag and its `last_seen` date stops advancing. One row per symbol; if SEC
    reassigns a symbol to a different CIK the row is re-tagged and `first_seen` restarts.

    Survivorship gap: companies delisted BEFORE the first run were never on the list and
    are missing; industry returns built from `sectors` therefore under-represent
    pre-first-run losers (see lab.ai.panel.build_sector_returns)."""
    require_ua()
    today = pd.Timestamp(today or pd.Timestamp.now(tz=config.TZ).date()).normalize()
    data = json.loads(http.get("https://www.sec.gov/files/company_tickers_exchange.json",
                               cache=config.RAW / "sec" / "company_tickers_exchange.json", max_age_days=7))
    df = pd.DataFrame(data["data"], columns=data["fields"])
    if only:
        df = df[df["ticker"].str.upper().isin({t.upper().replace(".", "-") for t in only})]
    out_p = config.FUNDAMENTALS / "sectors.parquet"
    done = pd.read_parquet(out_p) if out_p.exists() else pd.DataFrame(columns=["cik"])
    have = set(done["cik"].dropna().astype(int)) if len(done) else set()
    rows = []
    todo = df.drop_duplicates("cik")
    for i, r in enumerate(todo.itertuples()):
        if int(r.cik) in have:
            continue
        try:
            sub = json.loads(http.get(f"https://data.sec.gov/submissions/CIK{int(r.cik):010d}.json", min_interval=0.11))
        except Exception:
            continue
        rows.append({"cik": int(r.cik), "sic": sub.get("sic"), "sic_description": sub.get("sicDescription"),
                     "state": (sub.get("addresses", {}).get("business") or {}).get("stateOrCountry")})
        if i % 200 == 0:
            print(f"\r{i:,}/{len(todo):,}", end="")
    print()
    tag_cols = ["cik", "sic", "sic_description", "state"]
    old_tags = done[tag_cols].drop_duplicates("cik") if len(done) else pd.DataFrame(columns=tag_cols)
    tags = pd.concat([x for x in (old_tags, pd.DataFrame(rows, columns=tag_cols)) if len(x)] or [old_tags])
    tags["cik"] = tags["cik"].astype(int)
    tags = tags.drop_duplicates("cik", keep="last")
    df["cik"] = df["cik"].astype(int)
    cur = df.merge(tags, on="cik", how="inner").rename(columns={"ticker": "symbol"})
    cur["symbol"] = cur["symbol"].str.upper().str.replace("-", ".", regex=False)
    cur = cur.drop_duplicates("symbol", keep="first")
    cur[["industry", "sector"]] = cur["sic"].apply(lambda s: pd.Series(sic_to_industry(s)))
    cur["last_seen"] = today
    cur["first_seen"] = today
    if len(done) and {"symbol", "first_seen"} <= set(done.columns):      # keep first_seen unless the CIK changed
        prev = done.drop_duplicates("symbol", keep="last").set_index("symbol")
        fs = pd.to_datetime(cur["symbol"].map(prev["first_seen"]))
        same = cur["symbol"].map(pd.to_numeric(prev["cik"], errors="coerce")) == cur["cik"]
        cur["first_seen"] = fs.where(same & fs.notna(), today)
    out = upsert(out_p, cur, ["symbol"], sort=["symbol"])
    if out["first_seen"].isna().any() or out["last_seen"].isna().any():  # rows from before these columns existed
        out["first_seen"] = pd.to_datetime(out["first_seen"]).fillna(today)
        out["last_seen"] = pd.to_datetime(out["last_seen"]).fillna(today)
        out.to_parquet(out_p, index=False)
    n_gone = int((out["last_seen"] < today).sum())
    print(f"sectors: {len(out):,} tickers ({n_gone:,} no longer on SEC's list); "
          + ", ".join(f"{k} {v}" for k, v in out["sector"].value_counts().head(8).items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers-only-universe", action="store_true")
    a = ap.parse_args()
    build(config.STOCKS if a.tickers_only_universe else None)


if __name__ == "__main__":
    main()
