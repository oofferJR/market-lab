"""Paper-trading bridge, offline.

  * guard: any non-paper trading URL is refused (live Alpaca, http, look-alike hosts)
  * Alpaca paper client against a mocked HTTP layer serving documented payload shapes
    (tests/fixtures/live): order placement body, cancel, positions, fills, bars, quotes
  * missing keys -> SystemExit; Tradovate is a stub that never sends orders
  * SimBroker fills via lab.alpha.execution; ForwardLogger is idempotent; compare() reports
    realized vs modeled slippage and the backtest CI; scripts/forward_test.py replays end-to-end
Run:  python tests/test_live.py
"""
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_live_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
for k in ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"):
    os.environ.pop(k, None)
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from lab import config
from lab.alpha import engine as E
from lab.live import alpaca, forward as F, paper
from lab.live.broker import LiveTradingRefused, OrderRequest, TradovateBroker, assert_paper_url, get_broker

FIX = ROOT / "tests" / "fixtures" / "live"
TZ = config.TZ


class Resp:
    def __init__(self, code, js=None):
        self.status_code, self._js, self.text = code, js, json.dumps(js) if js is not None else ""

    def json(self):
        return self._js


class FakeHTTP:
    def __init__(self):
        self.calls = []

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        f = lambda n: json.loads((FIX / n).read_text())  # noqa: E731
        path = url.split(".markets", 1)[1]
        if method == "POST" and path == "/v2/orders":
            return Resp(200, f("order.json"))
        if method == "DELETE" and path.startswith("/v2/orders/"):
            return Resp(204)
        if method == "GET" and path.startswith("/v2/orders/"):
            return Resp(200, {**f("order.json"), "status": "filled", "filled_qty": "1", "filled_avg_price": "580.14",
                              "filled_at": "2026-10-23T14:31:02.456Z"})
        table = {"/v2/positions": "positions.json", "/v2/account/activities/FILL": "fills.json",
                 "/v2/stocks/SPY/bars": "bars_stock.json", "/v1beta3/crypto/us/bars": "bars_crypto.json",
                 "/v2/stocks/SPY/quotes/latest": "quote.json", "/v2/account": "account.json"}
        if path in table:
            return Resp(200, f(table[path]))
        return Resp(404, {"message": "not found"})


def test_guard():
    for bad in ["https://api.alpaca.markets", "http://paper-api.alpaca.markets", "https://paper-api.alpaca.markets.evil.com",
                "https://evil.com/paper-api.alpaca.markets", "https://paper-api.alpaca.markets:8443",
                "https://user@paper-api.alpaca.markets", "https://broker-api.alpaca.markets"]:
        try:
            assert_paper_url(bad)
            raise AssertionError(f"accepted {bad}")
        except LiveTradingRefused:
            pass
    assert assert_paper_url("https://paper-api.alpaca.markets/") == "https://paper-api.alpaca.markets"
    try:
        alpaca.AlpacaPaper("k", "s", base_url="https://api.alpaca.markets", http=FakeHTTP())
        raise AssertionError("live Alpaca URL accepted")
    except LiveTradingRefused:
        pass
    try:
        alpaca.AlpacaPaper(http=FakeHTTP())
        raise AssertionError("missing keys must SystemExit")
    except SystemExit:
        pass
    t = TradovateBroker()
    try:
        t.place(OrderRequest("ESZ6", "buy", 1))
        raise AssertionError("Tradovate stub sent an order")
    except NotImplementedError:
        pass
    try:
        OrderRequest("SPY", "buy", 1, type="limit")
        raise AssertionError("limit without price accepted")
    except ValueError:
        pass


def test_alpaca_mocked():
    http = FakeHTTP()
    a = alpaca.AlpacaPaper("KEYID", "SECRET", http=http)
    ack = a.place(OrderRequest("SPY", "buy", 1, client_order_id="ml-abc"))
    m, url, kw = http.calls[-1]
    assert m == "POST" and url == "https://paper-api.alpaca.markets/v2/orders"
    assert kw["json"] == {"symbol": "SPY", "qty": "1", "side": "buy", "type": "market", "time_in_force": "day",
                          "client_order_id": "ml-abc"}
    assert kw["headers"]["APCA-API-KEY-ID"] == "KEYID"
    assert ack["id"] == "61e69015-8549-4bfd-b9c3-01e75843f47d" and ack["status"] == "accepted"
    assert ack["submitted_at"].tz is not None and str(ack["submitted_at"].tz) == TZ
    a.place(OrderRequest("BTC/USD", "sell", 0.01, type="limit", limit_price=70000))
    body = http.calls[-1][2]["json"]
    assert body["time_in_force"] == "gtc" and body["limit_price"] == "70000"
    assert a.cancel(ack["id"]) is True and http.calls[-1][0] == "DELETE"
    assert a.order(ack["id"])["filled_avg_price"] == 580.14
    pos = a.positions()
    assert list(pos["qty"]) == [3.0, -0.01] and pos["avg_price"].iat[0] == 580.12
    fl = a.fills(since=pd.Timestamp("2026-10-23 09:00", tz=TZ))
    assert len(fl) == 2 and fl["price"].iat[0] == 580.14 and bool(fl["partial"].iat[1])
    assert http.calls[-1][2]["params"]["after"].startswith("2026-10-23T13:00")
    b = a.bars("SPY")
    assert len(b) == 3 and b.index[0] == pd.Timestamp("2026-10-23 10:30", tz=TZ) and b["volume"].iat[0] == 12000
    assert http.calls[-1][1].startswith("https://data.alpaca.markets/")
    cb = a.bars("BTC/USD")
    assert len(cb) == 1 and cb["close"].iat[0] == 67020
    q = a.quote("SPY")
    assert abs(q["mid"] - 580.13) < 1e-9
    assert a.account()["status"] == "ACTIVE"
    # every trading call went to the paper host only
    assert all(("paper-api.alpaca.markets" in u) or ("data.alpaca.markets" in u) for _, u, _ in http.calls)
    assert F.broker_symbol("cry:BTCUSDT", "alpaca_paper") == "BTC/USD"
    try:
        F.broker_symbol("fut:ES", "alpaca_paper")
        raise AssertionError("futures routed to Alpaca")
    except ValueError:
        pass


def es_bars(days=45, seed=4):
    rng = np.random.default_rng(seed)
    out, px = [], 4000.0
    for d in pd.bdate_range("2024-04-01", periods=days):
        t = pd.date_range(d + pd.Timedelta("9h30m"), periods=390, freq="1min", tz=TZ)
        c = px * np.exp(np.cumsum(rng.normal(0, 2e-4, 390)))
        c = np.round(c / 0.25) * 0.25
        o = np.r_[px, c[:-1]]
        out.append(pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25,
                                 "close": c, "volume": rng.integers(200, 2000, 390).astype(float)}, index=t))
        px = c[-1]
    return pd.concat(out)


def test_sim_and_forward():
    b = es_bars()
    sb = paper.SimBroker(bars_fn=lambda s: b, latency="retail_api")
    t0 = b.index[1000]
    ack = sb.place(OrderRequest("fut:ES", "buy", 2), ts=t0)
    new = sb.process()
    assert len(new) >= 1 and sb.order(ack["id"])["status"] == "filled"
    assert (new["ts"] >= t0).all()
    assert sb.positions()["qty"].iat[0] == 2
    far = sb.place(OrderRequest("fut:ES", "buy", 1, type="limit", limit_price=1000.0), ts=t0)
    sb.process()
    assert sb.order(far["id"])["status"] in ("new", "expired")
    assert len(sb.process()) == 0, "process() must not re-emit fills"

    # forward runner: events every ~2 hours, hold 15 minutes, bar-clock replay
    clock = {"now": b.index[0]}
    sb2 = paper.SimBroker(bars_fn=lambda s: b[b.index <= clock["now"]], latency="retail_api",
                          clock=lambda: clock["now"])
    ev = pd.DataFrame({"asset": "fut:ES", "ts": b.index[60::120][:140], "direction": np.tile([1, -1], 70)})
    log = F.ForwardLogger("testrun", broker="sim")
    run = F.Runner(lambda: ev, sb2, log, "test:planted", lambda a: b[b.index <= clock["now"]], qty=1, hold="15min",
                   start=b.index[0])
    for t in b.index[::15]:
        clock["now"] = t
        run.step(t)
    clock["now"] = b.index[-1]
    run.step(b.index[-1])
    s, o, f = F.read("signals", "testrun"), F.read("orders", "testrun"), F.read("fills", "testrun")
    assert len(s) == len(ev)
    assert set(o["leg"]) == {"entry", "exit"} and f["intended_px"].notna().all()
    assert f["ts"].dt.tz is not None and "available" in f and "available" in s
    # idempotent: logging the same fill id again does not add a row
    r = f.iloc[0]
    log.fill(r["signal_id"], r["order_id"], r["leg"], r["side"], r["qty"], r["price"], r["ts"], r["intended_px"],
             r["modeled_px"], 0.25, fill_id=r["fill_id"])
    assert len(F.read("fills", "testrun")) == len(f)
    bt = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=300), "ret_bps": np.random.default_rng(1).normal(0, 10, 300)})
    c = F.compare("testrun", backtest=bt, tick=0.25)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k != "backtest"})
    assert c["n_trades"] > 100 and "within_1_tick" in c and c["within_1_tick"]
    assert "expectancy_in_ci" in c and "win_rate_in_ci" in c and len(c["backtest"]["mean_ci"]) == 2
    assert abs(c["realized_slippage_bps"]) < 5


def test_cli_replay():
    """scripts/forward_test.py --event ... --broker sim --replay on bars written into the lake."""
    b = es_bars(days=40, seed=8)
    out = config.bars_dir("futures", "ES")
    df = b.reset_index().rename(columns={"index": "ts"})
    df.to_parquet(out / "2024.parquet", index=False)
    E.clear_cache()
    sys.path.insert(0, str(ROOT / "scripts"))
    import forward_test
    forward_test.main(["--event", "opening_range_break", "--sym", "ES", "--broker", "sim", "--run-id", "cli",
                       "--hold", "30min", "--poll", "900", "--replay", "2024-05-01", "2024-05-24"])
    s = F.read("signals", "cli")
    assert s.empty or s["signal"].iat[0] == "event:opening_range_break:ES"
    forward_test.main(["--compare", "cli"])
    try:
        get_broker("nope")
        raise AssertionError
    except ValueError:
        pass


def main():
    test_guard(); print("guard ok")
    test_alpaca_mocked(); print("alpaca mocked ok")
    test_sim_and_forward(); print("sim + forward ok")
    test_cli_replay(); print("cli ok")
    print("ok")


if __name__ == "__main__":
    main()
