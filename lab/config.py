"""Central config: lake layout, instruments, sessions, universes. Edit here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MARKET_LAB_DATA", ROOT / "data"))
RAW = DATA / "raw"                 # untouched downloads (safe to delete once loaded)
LAKE = DATA / "lake"               # clean parquet, hive-partitioned, queried by DuckDB
OUT = ROOT / "output"              # reports, tables, charts

# Lake domains. Every connector writes into exactly one of these.
BARS = LAKE / "bars_1m"            # asset_class=*/symbol=*/year=*.parquet
DAILY = LAKE / "daily"             # asset_class=*/year=*.parquet (symbol column)
MACRO = LAKE / "macro"             # fred.parquet, cot_tff.parquet, dix_gex.parquet
CALENDAR = LAKE / "calendar"       # events.parquet: FOMC, CPI, NFP, earnings, opex...
FUNDAMENTALS = LAKE / "fundamentals"
NEWS = LAKE / "news"               # gdelt daily aggregates + top event urls, ticker news
RESEARCH = LAKE / "research"       # papers: arXiv q-fin, Fed, NY Fed, BIS...
OPTIONS = LAKE / "options"
JOURNAL = LAKE / "journal"         # AI layer: day cards + search index
for p in (RAW, LAKE, BARS, DAILY, MACRO, CALENDAR, FUNDAMENTALS, NEWS, RESEARCH, OPTIONS, JOURNAL, OUT):
    p.mkdir(parents=True, exist_ok=True)

TZ = "America/New_York"
HISTORY_START = "2010-06-07"
# Holdout: event studies tune and iterate on sessions BEFORE this date only. The holdout is
# looked at once per idea (run_study(..., final=True)), and every look is logged.
HOLDOUT_START = os.environ.get("MARKET_LAB_HOLDOUT", "2023-01-01")
DATABENTO_DATASET = "GLBX.MDP3"    # CME Globex: CME, CBOT, NYMEX, COMEX

# symbol -> (continuous root, tick size, $ per point, RTH start ET, RTH end ET, group)
# ".v.0" = front contract by volume. "RTH" here = the US day session used for the
# intraday grid; the downloader keeps all 23 hours.
INSTRUMENTS = {
    # equity index
    "ES":  ("ES.v.0",  0.25,       50.0,   "09:30", "16:00", "equity_index"),
    "NQ":  ("NQ.v.0",  0.25,       20.0,   "09:30", "16:00", "equity_index"),
    "YM":  ("YM.v.0",  1.00,        5.0,   "09:30", "16:00", "equity_index"),
    "RTY": ("RTY.v.0", 0.10,       50.0,   "09:30", "16:00", "equity_index"),
    # rates
    "ZT":  ("ZT.v.0",  0.00390625, 2000.0, "08:20", "15:00", "rates"),
    "ZF":  ("ZF.v.0",  0.0078125,  1000.0, "08:20", "15:00", "rates"),
    "ZN":  ("ZN.v.0",  0.015625,   1000.0, "08:20", "15:00", "rates"),
    "ZB":  ("ZB.v.0",  0.03125,    1000.0, "08:20", "15:00", "rates"),
    # policy-rate expectations: 30-day fed funds and 3-month SOFR (front contract only;
    # the implied path needs the strip, see roadmap). Tick = finest (expiring-month) tick.
    "ZQ":  ("ZQ.v.0",  0.0025,     4167.0, "08:20", "15:00", "rates"),
    "SR3": ("SR3.v.0", 0.0025,     2500.0, "08:20", "15:00", "rates"),
    # FX futures (the dollar vs majors; 6J is JPY/USD so it rises when the yen strengthens)
    "6E":  ("6E.v.0",  0.00005,  125000.0, "08:20", "15:00", "fx"),
    "6J":  ("6J.v.0",  0.0000005, 12500000.0, "08:20", "15:00", "fx"),
    "6B":  ("6B.v.0",  0.0001,    62500.0, "08:20", "15:00", "fx"),
    "6A":  ("6A.v.0",  0.00005,  100000.0, "08:20", "15:00", "fx"),
    "6C":  ("6C.v.0",  0.00005,  100000.0, "08:20", "15:00", "fx"),
    "6S":  ("6S.v.0",  0.00005,  125000.0, "08:20", "15:00", "fx"),
    # energy / metals / ags
    "CL":  ("CL.v.0",  0.01,       1000.0, "09:00", "14:30", "energy"),
    "NG":  ("NG.v.0",  0.001,     10000.0, "09:00", "14:30", "energy"),
    "GC":  ("GC.v.0",  0.10,        100.0, "08:20", "13:30", "metals"),
    "SI":  ("SI.v.0",  0.005,      5000.0, "08:25", "13:25", "metals"),
    "HG":  ("HG.v.0",  0.0005,    25000.0, "08:10", "13:00", "metals"),
    "ZC":  ("ZC.v.0",  0.25,         50.0, "09:30", "14:20", "ags"),
    "ZS":  ("ZS.v.0",  0.25,         50.0, "09:30", "14:20", "ags"),
    "ZW":  ("ZW.v.0",  0.25,         50.0, "09:30", "14:20", "ags"),
    "PL":  ("PL.v.0",  0.10,         50.0, "08:20", "13:05", "metals"),
    "PA":  ("PA.v.0",  0.50,        100.0, "08:30", "13:00", "metals"),
    "HO":  ("HO.v.0",  0.0001,    42000.0, "09:00", "14:30", "energy"),
    "RB":  ("RB.v.0",  0.0001,    42000.0, "09:00", "14:30", "energy"),
    "ZL":  ("ZL.v.0",  0.01,        600.0, "09:30", "14:20", "ags"),
    "ZM":  ("ZM.v.0",  0.10,        100.0, "09:30", "14:20", "ags"),
    "KE":  ("KE.v.0",  0.25,         50.0, "09:30", "14:20", "ags"),
    "LE":  ("LE.v.0",  0.025,       400.0, "09:30", "14:05", "livestock"),
    "HE":  ("HE.v.0",  0.025,       400.0, "09:30", "14:05", "livestock"),
    # crypto on CME
    "BTC": ("BTC.v.0", 5.0,           5.0, "09:30", "16:00", "crypto"),
}
EQUITY_INDEX = ["ES", "NQ", "YM", "RTY"]
CORE_FUTURES = ["ES", "NQ", "RTY", "ZN", "6E", "6J", "CL", "GC"]   # cheapest useful starter set

CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]

# Starter stock universe: mega caps that drive the index + sector ETFs + macro ETFs.
# Add tickers freely (the Massive day files contain every US ticker anyway).
STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "BRK.B", "JPM",
          "LLY", "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "NFLX", "AMD", "CRM",
          "BAC", "WMT", "ORCL", "GS", "MS", "C", "WFC", "CVX", "INTC", "MU", "SMCI", "PLTR",
          "COIN", "MSTR", "GME", "AMC", "BA", "CAT", "DIS", "KO", "PEP", "MCD", "NKE", "TSM", "ASML"]
BIOTECH = ["VRTX", "REGN", "MRNA", "BIIB", "GILD", "AMGN", "ALNY", "BMRN", "INCY", "SRPT", "EXEL", "NBIX",
           "IONS", "CRSP", "BNTX", "NVAX", "PFE", "MRK", "ABBV", "BMY", "AZN", "NVO", "VKTX", "SMMT"]
STOCKS = STOCKS + [t for t in BIOTECH if t not in STOCKS] + [
    "NEM", "GOLD", "AEM", "FCX", "SCCO", "CCJ", "LMT", "RTX", "NOC", "GD", "PLTR", "SLB", "OXY", "COP",
    "DAL", "UAL", "LEN", "DHI", "SCHW", "BLK", "KKR", "APO", "UBER", "SHOP", "SNOW", "CRWD", "PANW", "ARM", "DELL"]
# Sector / industry / theme / country ETFs: the fastest way to see rotation across everything.
ETF_GROUPS = {
    "broad": ["SPY", "QQQ", "IWM", "DIA", "RSP", "MDY"],
    "sectors": ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC"],
    "industries": ["SMH", "SOXX", "IGV", "XBI", "IBB", "KRE", "KBE", "IAI", "ITA", "XAR", "JETS", "IYT", "XHB", "ITB",
                   "XRT", "XOP", "OIH", "TAN", "ICLN", "PBW", "LIT", "URA", "HACK", "BOTZ", "PAVE", "MSOS", "VNQ", "XME"],
    "metals_miners": ["GLD", "SLV", "GDX", "GDXJ", "SIL", "COPX", "REMX", "PPLT"],
    "commodities": ["USO", "UNG", "DBA", "DBC", "CORN", "WEAT", "CPER"],
    "rates_credit": ["SHY", "IEF", "TLT", "TIP", "HYG", "JNK", "LQD", "EMB", "BIL"],
    "fx": ["UUP", "FXE", "FXY", "FXB", "CYB"],
    "countries": ["EEM", "EFA", "FXI", "KWEB", "MCHI", "EWJ", "EWZ", "INDA", "EWT", "EWY", "EWG", "EWU", "EWW", "EWC",
                  "EWA", "EZA", "TUR", "ARGT", "EIS", "KSA", "VNM"],
    "style_factor": ["MTUM", "QUAL", "USMV", "VLUE", "IWF", "IWD", "SPHB", "SPLV", "ARKK"],
    "vol_crypto": ["VXX", "SVXY", "UVXY", "IBIT", "ETHA", "BITO", "MSTR", "COIN"],
}
STOCKS = list(dict.fromkeys(STOCKS))          # de-duplicate, keep order
ETFS = sorted({t for g in ETF_GROUPS.values() for t in g if t not in ("MSTR", "COIN")})


def tick(sym: str) -> float:
    return INSTRUMENTS[sym][1]


def multiplier(sym: str) -> float:
    return INSTRUMENTS[sym][2]


def session(sym: str) -> tuple[str, str]:
    return INSTRUMENTS[sym][3], INSTRUMENTS[sym][4]


def bars_dir(asset_class: str, symbol: str) -> Path:
    p = BARS / f"asset_class={asset_class}" / f"symbol={symbol}"
    p.mkdir(parents=True, exist_ok=True)
    return p
