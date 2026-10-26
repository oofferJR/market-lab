"""Stock splits and cash dividends, and the split + dividend adjusted daily view (daily_adj).

    python -m lab.data.corpactions_dl fetch                  # Massive if MASSIVE_API_KEY, else Yahoo for the universe
    python -m lab.data.corpactions_dl fetch --source yahoo --tickers NVDA AAPL
    python -m lab.data.corpactions_dl build                  # (re)build daily_adj from daily + actions
    python -m lab.data.corpactions_dl all                    # fetch then build (what update.py runs)

Sources
  * Massive (MASSIVE_API_KEY; all US tickers in one paged pull). Current endpoints (massive.com
    docs, checked 2026-10-25; the old /v3/reference/splits|dividends paths are superseded):
      GET {MASSIVE_API_BASE}/stocks/v1/splits     execution_date, split_from, split_to, adjustment_type,
                                                  historical_adjustment_factor, id, ticker
      GET {MASSIVE_API_BASE}/stocks/v1/dividends  ex_dividend_date, declaration_date, record_date, pay_date,
                                                  cash_amount, split_adjusted_cash_amount, currency,
                                                  distribution_type, frequency, historical_adjustment_factor
    (not verified with a key: none was used; parsing follows the documented sample responses)
  * Yahoo chart events (keyless fallback, per ticker, default config.STOCKS + ETFS; verified live):
      query1.finance.yahoo.com/v8/finance/chart/<T>?period1=0&period2=...&interval=3mo&events=div,split
    Yahoo dividend amounts are already split-adjusted to today's share basis (NVDA 2013: 0.001875);
    they are converted back to the paid amount (x the ratios of later splits). No declaration or
    pay dates. SEC company facts cannot give splits.
  Without a key AND with Yahoo unreachable the fetch raises SystemExit(reason).

Tables (fundamentals/, upserted; one source per symbol is used when building):
  splits.parquet     symbol, execution_date, split_from, split_to, ratio (= to/from, 10 for 10:1),
                     adjustment_type, historical_adjustment_factor, source, id, available, fetched_at
  dividends.parquet  symbol, ex_date, declaration_date, record_date, pay_date, amount (cash per share
                     as paid), split_adjusted_amount, currency, distribution_type, frequency,
                     historical_adjustment_factor, source, id, available, fetched_at
  corpactions_coverage.parquet  symbol ('*' = every ticker, from a full Massive pull), source,
                     checked_at: which symbols' actions were looked up (no rows = no actions).
  available: dividends = declaration_date + 1 business day (time of day unknown), else ex_date;
  splits = execution_date (sources give no announcement date; the split is certainly public by
  the open of its execution date, which is when prices change).

daily_adj (lake/daily_adj/asset_class=stocks/<year>.parquet), for every covered symbol:
  date, symbol, open, high, low, close, volume (raw, as traded), adj_open, adj_high, adj_low,
  adj_close, adj_volume, adj_factor, split_factor, adj_source, available (= date + 1 bday).
  BACKWARD adjustment (CRSP / Massive convention, the standard for backtests): every event
  multiplies all prices strictly BEFORE its date by f, so the latest prices equal the raw
  prices; split f = split_from / split_to; dividend f = 1 - amount / raw close of the session
  before the ex date. adj_factor = product of f over events after the row's date (total return);
  split_factor = the splits-only product; adj_volume = volume / split_factor.
  Returns computed from adj_* are point-in-time correct (each factor is a ratio that already
  happened between the two prices). Price LEVELS on past rows are not: they embed later splits
  and dividends (hindsight). Use the raw columns for price filters ("price > $5"), costs and
  share counts; `asof_adjusted(symbol, as_of)` rebuilds the series using only events whose
  `available` <= as_of when a strict as-of view is needed.
  The table is DERIVED: `build` recomputes it in DuckDB from daily + actions (a new split
  changes every earlier factor of that symbol) and skips work when no input changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import date

import pandas as pd

from lab import config
from lab.data import http, store

API_BASE = os.environ.get("MASSIVE_API_BASE", "https://api.massive.com")
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{t}"
F = config.FUNDAMENTALS
ADJ = config.LAKE / "daily_adj" / "asset_class=stocks"
SPLIT_COLS = ["symbol", "execution_date", "split_from", "split_to", "ratio", "adjustment_type",
              "historical_adjustment_factor", "source", "id", "available", "fetched_at"]
DIV_COLS = ["symbol", "ex_date", "declaration_date", "record_date", "pay_date", "amount", "split_adjusted_amount",
            "currency", "distribution_type", "frequency", "historical_adjustment_factor", "source", "id",
            "available", "fetched_at"]
COV_COLS = ["symbol", "source", "checked_at"]


def _now():
    return pd.Timestamp.now(tz=config.TZ).floor("s")


def _dates(df, cols):
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="coerce") if c in df else pd.NaT
    return df


def div_available(df: pd.DataFrame) -> pd.Series:
    decl = pd.to_datetime(df["declaration_date"])
    av = decl + pd.offsets.BDay(1)
    return av.where(decl.notna(), pd.to_datetime(df["ex_date"]))


# ---------------------------------------------------------------- Massive
def _massive_pages(path: str, params: dict, key: str) -> list[dict]:
    url, p, out = f"{API_BASE}{path}", {**params, "apiKey": key}, []
    while url:
        res = json.loads(http.get(url, params=p, min_interval=0.25))
        out += res.get("results", []) or []
        url = res.get("next_url")
        p = {"apiKey": key}
    return out


def parse_massive_splits(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    if df.empty:
        return pd.DataFrame(columns=SPLIT_COLS)
    df = df.rename(columns={"ticker": "symbol"})
    df = _dates(df, ["execution_date"])
    df["ratio"] = df["split_to"].astype(float) / df["split_from"].astype(float)
    df["source"] = "massive"
    df["available"] = df["execution_date"]
    df["fetched_at"] = _now()
    for c in SPLIT_COLS:
        if c not in df:
            df[c] = None
    return df[SPLIT_COLS]


def parse_massive_dividends(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    if df.empty:
        return pd.DataFrame(columns=DIV_COLS)
    df = df.rename(columns={"ticker": "symbol", "ex_dividend_date": "ex_date", "cash_amount": "amount",
                            "split_adjusted_cash_amount": "split_adjusted_amount"})
    df = _dates(df, ["ex_date", "declaration_date", "record_date", "pay_date"])
    df["source"] = "massive"
    df["available"] = div_available(df)
    df["fetched_at"] = _now()
    for c in DIV_COLS:
        if c not in df:
            df[c] = None
    return df[DIV_COLS]


def fetch_massive(since=None):
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise SystemExit("Set MASSIVE_API_KEY (Massive Stocks plan; corporate actions are in every plan)")
    since = since or _resume_date()
    sp = {"limit": 5000, "sort": "execution_date.asc"}
    dv = {"limit": 5000, "sort": "ex_dividend_date.asc"}
    if since:
        sp["execution_date.gte"] = dv["ex_dividend_date.gte"] = pd.Timestamp(since).strftime("%Y-%m-%d")
    s = parse_massive_splits(_massive_pages("/stocks/v1/splits", sp, key))
    d = parse_massive_dividends(_massive_pages("/stocks/v1/dividends", dv, key))
    _write(s, d, pd.DataFrame({"symbol": ["*"], "source": ["massive"], "checked_at": [_now()]}))


def _resume_date():
    """Daily runs re-read the last 60 days (new declarations, corrections) instead of all history."""
    p = F / "corpactions_coverage.parquet"
    if not p.exists():
        return None
    c = pd.read_parquet(p)
    c = c[(c["symbol"] == "*") & (c["source"] == "massive")]
    if c.empty:
        return None
    return (pd.Timestamp(c["checked_at"].max()).tz_localize(None) - pd.Timedelta(days=60)).normalize()


# ---------------------------------------------------------------- Yahoo
def parse_yahoo(raw: bytes, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    res = (json.loads(raw).get("chart", {}).get("result") or [{}])[0]
    ev = res.get("events") or {}
    now = _now()

    def day(ts):
        return pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert(config.TZ).tz_localize(None).normalize()

    s = pd.DataFrame([{"symbol": symbol, "execution_date": day(v["date"]), "split_from": float(v["denominator"]),
                       "split_to": float(v["numerator"])} for v in (ev.get("splits") or {}).values()],
                     columns=["symbol", "execution_date", "split_from", "split_to"])
    s["ratio"] = s["split_to"] / s["split_from"]
    s["adjustment_type"] = s["ratio"].map(lambda r: "forward_split" if r > 1 else "reverse_split")
    s["historical_adjustment_factor"] = float("nan")
    s["source"], s["available"], s["fetched_at"] = "yahoo", s["execution_date"], now
    s["id"] = "yahoo:" + symbol + ":" + s["execution_date"].dt.strftime("%Y-%m-%d")
    d = pd.DataFrame([{"symbol": symbol, "ex_date": day(v["date"]), "split_adjusted_amount": float(v["amount"])}
                      for v in (ev.get("dividends") or {}).values()],
                     columns=["symbol", "ex_date", "split_adjusted_amount"])
    later = [(r.execution_date, r.ratio) for r in s.itertuples()]
    d["amount"] = [a * _prod([q for e, q in later if e > x]) for a, x in zip(d["split_adjusted_amount"], d["ex_date"])]
    d["amount"] = d["amount"].round(6)
    for c in ["declaration_date", "record_date", "pay_date"]:
        d[c] = pd.NaT
    d["currency"] = (res.get("meta") or {}).get("currency")
    d["distribution_type"], d["frequency"], d["historical_adjustment_factor"] = None, None, float("nan")
    d["source"], d["fetched_at"] = "yahoo", now
    d["available"] = div_available(d)
    d["id"] = "yahoo:" + symbol + ":" + d["ex_date"].dt.strftime("%Y-%m-%d")
    return s[SPLIT_COLS], d[DIV_COLS]


def _prod(xs):
    out = 1.0
    for x in xs:
        out *= x
    return out


def fetch_yahoo(tickers=None):
    tickers = tickers or list(dict.fromkeys(config.STOCKS + config.ETFS))
    S, D, ok = [], [], []
    for t in tickers:
        try:
            raw = http.get(YAHOO.format(t=t.replace(".", "-")), min_interval=0.4, retries=2,
                           params={"period1": 0, "period2": 9999999999, "interval": "3mo", "events": "div,split"},
                           cache=config.RAW / "corpactions" / f"yahoo_{t}.json", max_age_days=1)
            s, d = parse_yahoo(raw, t)
        except Exception as e:
            print(f"  {t}: {e}")
            continue
        S.append(s), D.append(d), ok.append(t)
    if not ok:
        raise SystemExit("corporate actions: no MASSIVE_API_KEY and the keyless Yahoo source failed for every ticker")
    _write(pd.concat(S, ignore_index=True), pd.concat(D, ignore_index=True),
           pd.DataFrame({"symbol": ok, "source": "yahoo", "checked_at": _now()}))
    print(f"yahoo corporate actions: {len(ok)}/{len(tickers)} tickers")


def _write(s, d, cov):
    if len(s):
        store.upsert(F / "splits.parquet", s, keys=["symbol", "execution_date", "source"], sort=["symbol", "execution_date"])
    if len(d):
        store.upsert(F / "dividends.parquet", d, keys=["symbol", "ex_date", "source", "id"], sort=["symbol", "ex_date"])
    store.upsert(F / "corpactions_coverage.parquet", cov[COV_COLS], keys=["symbol", "source"], sort=["symbol"])
    print(f"corporate actions: +{len(s):,} splits, +{len(d):,} dividends")


def fetch(source=None, tickers=None, since=None):
    if source == "massive" or (source is None and os.environ.get("MASSIVE_API_KEY")):
        return fetch_massive(since)
    return fetch_yahoo(tickers)


# ---------------------------------------------------------------- adjusted view
def _raw_glob() -> str:
    return (config.DAILY / "asset_class=stocks" / "*.parquet").as_posix()


def _fingerprint() -> str:
    h = hashlib.sha1()
    for p in sorted((config.DAILY / "asset_class=stocks").glob("*.parquet")) + \
            [F / n for n in ("splits.parquet", "dividends.parquet", "corpactions_coverage.parquet")]:
        if p.exists():
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _events_sql(asof: str | None = None) -> str:
    """Per (symbol, date) log factors, one source per symbol (massive if it covers it, else yahoo)."""
    av = f" and available <= DATE '{asof}'" if asof else ""
    return f"""
    with cov as (select symbol, source from read_parquet('{(F / 'corpactions_coverage.parquet').as_posix()}')),
    pick as (
        select r.symbol, case when exists (select 1 from cov where source = 'massive' and (cov.symbol = '*' or cov.symbol = r.symbol))
                         then 'massive' else 'yahoo' end as src
        from (select distinct symbol from raw) r
        where exists (select 1 from cov where cov.symbol = '*' or cov.symbol = r.symbol)),
    sp as (select s.symbol, s.execution_date::DATE as d, ln(s.split_from / s.split_to) as lf
           from splits s join pick p on s.symbol = p.symbol and s.source = p.src
           where s.split_from > 0 and s.split_to > 0{av}),
    sp_day as (select symbol, d, sum(lf) as lf from sp group by 1, 2),
    dv as (select d.symbol, d.ex_date::DATE as d, d.amount
           from dividends d join pick p on d.symbol = p.symbol and d.source = p.src
           where d.amount > 0 and coalesce(d.currency, 'USD') = 'USD'{av}),
    dv_px as (select dv.*, r.close as prev_close from dv asof left join raw r on dv.symbol = r.symbol and dv.d > r.date),
    dv_f as (select dv_px.symbol, dv_px.d,
                    sum(case when prev_close > 0 and amount < prev_close * exp(coalesce(s.lf, 0))   -- same-day split: post-split basis
                         then ln(1 - amount / (prev_close * exp(coalesce(s.lf, 0)))) else 0 end) as lf
             from dv_px left join sp_day s on s.symbol = dv_px.symbol and s.d = dv_px.d group by 1, 2),
    ev as (select symbol, d, sum(lf) as lf, sum(lfs) as lfs from (
              select symbol, d, lf, lf as lfs from sp_day union all select symbol, d, lf, 0 as lfs from dv_f) group by 1, 2),
    cum as (select symbol, d, sum(lf) over w as clf, sum(lfs) over w as clfs from ev
            window w as (partition by symbol order by d desc rows between unbounded preceding and current row))
    """


def _adj_select(asof: str | None = None, where: str = "") -> str:
    return _events_sql(asof) + f"""
    select r.date, r.symbol, r.open, r.high, r.low, r.close, r.volume,
           r.open * coalesce(exp(c.clf), 1) as adj_open, r.high * coalesce(exp(c.clf), 1) as adj_high,
           r.low * coalesce(exp(c.clf), 1) as adj_low, r.close * coalesce(exp(c.clf), 1) as adj_close,
           r.volume / coalesce(exp(c.clfs), 1) as adj_volume,
           coalesce(exp(c.clf), 1) as adj_factor, coalesce(exp(c.clfs), 1) as split_factor,
           p.src as adj_source
    from raw r join pick p on r.symbol = p.symbol
    asof left join cum c on r.symbol = c.symbol and r.date < c.d
    {where}
    """


def _con():
    import duckdb
    con = duckdb.connect()
    con.execute(f"create view raw as select date::DATE as date, symbol, open, high, low, close, volume "
                f"from read_parquet('{_raw_glob()}', union_by_name=true)")
    con.execute(f"create view splits as select * from read_parquet('{(F / 'splits.parquet').as_posix()}')"
                if (F / "splits.parquet").exists() else
                "create view splits as select NULL::VARCHAR symbol, NULL::DATE execution_date, NULL::DOUBLE split_from, "
                "NULL::DOUBLE split_to, NULL::VARCHAR source, NULL::DATE available where false")
    con.execute(f"create view dividends as select * from read_parquet('{(F / 'dividends.parquet').as_posix()}')"
                if (F / "dividends.parquet").exists() else
                "create view dividends as select NULL::VARCHAR symbol, NULL::DATE ex_date, NULL::DOUBLE amount, "
                "NULL::VARCHAR currency, NULL::VARCHAR source, NULL::DATE available where false")
    return con


def build(force=False) -> int:
    if not list((config.DAILY / "asset_class=stocks").glob("*.parquet")):
        raise SystemExit("daily_adj: no raw stock daily bars (run massive_dl day first)")
    if not (F / "corpactions_coverage.parquet").exists():
        raise SystemExit("daily_adj: no corporate actions stored yet (run corpactions_dl fetch)")
    state = ADJ.parent / "_state.json"
    fp = _fingerprint()
    if not force and state.exists() and json.loads(state.read_text()).get("fingerprint") == fp:
        print("daily_adj: inputs unchanged, nothing to do")
        return 0
    con = _con()
    con.execute(f"create temp table adj as {_adj_select()}")
    years = [r[0] for r in con.execute("select distinct year(date) from adj order by 1").fetchall()]
    ADJ.mkdir(parents=True, exist_ok=True)
    n = 0
    for y in years:
        tmp = ADJ / f".{y}.parquet.tmp"
        con.execute(f"copy (select * replace (date::TIMESTAMP as date), "
                    f"(date + interval 1 day * (case dayofweek(date) when 5 then 3 when 6 then 2 else 1 end))::TIMESTAMP "
                    f"as available from adj where year(date) = {y} order by date, symbol) to '{tmp.as_posix()}' (format parquet)")
        os.replace(tmp, ADJ / f"{y}.parquet")
        n += 1
    for p in ADJ.glob("*.parquet"):
        if int(p.stem) not in years:
            p.unlink()                                # derived table: a year with no covered symbol
    rows = con.execute("select count(*), count(distinct symbol) from adj").fetchone()
    state.write_text(json.dumps({"fingerprint": fp, "built_at": str(_now()), "rows": rows[0], "symbols": rows[1]}))
    print(f"daily_adj: {rows[0]:,} rows, {rows[1]:,} symbols, {n} year files")
    return rows[0]


def asof_adjusted(symbol: str, as_of, start=None, end=None) -> pd.DataFrame:
    """Adjusted bars for one symbol using ONLY corporate actions known (available) by `as_of`:
    what a researcher standing on `as_of` would have computed. Rows after as_of are included
    only if requested via `end` (they are raw-adjusted with the as-of event set)."""
    con = _con()
    w = ["r.symbol = ?"]
    if start:
        w.append(f"r.date >= DATE '{pd.Timestamp(start):%Y-%m-%d}'")
    if end:
        w.append(f"r.date < DATE '{pd.Timestamp(end):%Y-%m-%d}'")
    sql = _adj_select(f"{pd.Timestamp(as_of):%Y-%m-%d}", "where " + " and ".join(w)) + " order by r.date"
    return con.execute(sql, [symbol]).df()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fetch", "build", "all"])
    ap.add_argument("--source", choices=["massive", "yahoo"], default=None)
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--since", default=None, help="Massive: first execution/ex date to (re)read")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.what in ("fetch", "all"):
        fetch(a.source, a.tickers, a.since)
    if a.what in ("build", "all"):
        build(a.force)


if __name__ == "__main__":
    main()
