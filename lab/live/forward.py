"""Forward-test log: every signal, the price we intended, the fill the model predicted, and the
fill the (paper) broker actually gave, in data/lake/live/*.parquet (merged with store.upsert, so
runs only ever add rows). `compare()` answers the two questions that decide whether a backtest
was honest:

  1. Execution: realized vs modeled slippage per fill (bps and ticks). Done-criterion: the
     average |realized - modeled| difference is within 1 tick.
  2. Outcome: realized win rate and expectancy of closed forward trades vs the backtest's 95%
     bootstrap CI (lab.trades.expectancy_ci). Outside the CI after ~30 trades = the backtest
     (or the execution model) is wrong.

Tables
  live_signals  run_id, signal_id, signal, asset, symbol, ts, direction, intended_px, meta, logged_at, date, available
  live_orders   run_id, signal_id, order_id, client_order_id, broker, leg (entry|exit), side, qty, type,
                limit_price, stop_price, submitted_at, intended_px, modeled_px, modeled_slippage_bps,
                modeled_latency_s, status
  live_fills    run_id, signal_id, order_id, fill_id, broker, leg, side, qty, price, ts, intended_px,
                slippage_bps (+ = cost vs intended), modeled_px, modeled_slippage_bps, tick, date, available
"""
from __future__ import annotations

import json
import uuid

import numpy as np
import pandas as pd

from lab import config
from lab.data import store

TABLES = {"signals": ["run_id", "signal_id"], "orders": ["order_id"], "fills": ["fill_id"]}


def _root():
    p = config.LAKE / "live"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _ny(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize(config.TZ) if t.tz is None else t.tz_convert(config.TZ)


def _available(ts: pd.Timestamp) -> pd.Timestamp:
    """Known before the 09:30 open -> same date, else the next business day."""
    d = ts.tz_localize(None).normalize()
    if ts.hour * 60 + ts.minute < 9 * 60 + 30 and d.dayofweek < 5:
        return d
    return d + pd.offsets.BDay(1)


class ForwardLogger:
    def __init__(self, run_id: str | None = None, broker: str = "sim", root=None):
        self.run_id = run_id or f"{pd.Timestamp.now(tz=config.TZ):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        self.broker = broker
        self.root = root or _root()

    def _write(self, table: str, row: dict):
        store.upsert(self.root / f"{table}.parquet", pd.DataFrame([row]), TABLES[table])

    def signal(self, signal: str, asset: str, ts, direction: int, intended_px: float | None,
               symbol: str | None = None, meta: dict | None = None, signal_id: str | None = None) -> str:
        sid = signal_id or uuid.uuid4().hex[:16]
        t = _ny(ts)
        self._write("signals", {"run_id": self.run_id, "signal_id": sid, "signal": signal, "asset": asset,
                                "symbol": symbol or asset.split(":", 1)[-1], "ts": t, "direction": int(np.sign(direction)),
                                "intended_px": float(intended_px) if intended_px is not None else np.nan,
                                "meta": json.dumps(meta or {}, default=str), "logged_at": pd.Timestamp.now(tz=config.TZ),
                                "date": t.tz_localize(None).normalize(), "available": _available(t)})
        return sid

    def order(self, signal_id: str, ack: dict, leg: str, side: str, qty: float, type: str = "market",
              intended_px: float | None = None, modeled_px: float | None = None, modeled_latency_s: float | None = None,
              limit_price=None, stop_price=None) -> str:
        s = 1 if side == "buy" else -1
        mslip = s * (modeled_px / intended_px - 1) * 1e4 if modeled_px and intended_px else np.nan
        oid = ack.get("id") or uuid.uuid4().hex
        self._write("orders", {"run_id": self.run_id, "signal_id": signal_id, "order_id": oid,
                               "client_order_id": ack.get("client_order_id"), "broker": self.broker, "leg": leg,
                               "side": side, "qty": float(qty), "type": type,
                               "limit_price": np.nan if limit_price is None else float(limit_price),
                               "stop_price": np.nan if stop_price is None else float(stop_price),
                               "submitted_at": _ny(ack.get("submitted_at") or pd.Timestamp.now(tz=config.TZ)),
                               "intended_px": np.nan if intended_px is None else float(intended_px),
                               "modeled_px": np.nan if modeled_px is None else float(modeled_px),
                               "modeled_slippage_bps": mslip,
                               "modeled_latency_s": np.nan if modeled_latency_s is None else float(modeled_latency_s),
                               "status": ack.get("status")})
        return oid

    def fill(self, signal_id: str, order_id: str, leg: str, side: str, qty: float, price: float, ts,
             intended_px: float | None, modeled_px: float | None = None, tick: float | None = None,
             fill_id: str | None = None) -> str:
        s = 1 if side == "buy" else -1
        t = _ny(ts)
        fid = fill_id or uuid.uuid4().hex
        self._write("fills", {"run_id": self.run_id, "signal_id": signal_id, "order_id": order_id, "fill_id": fid,
                              "broker": self.broker, "leg": leg, "side": side, "qty": float(qty), "price": float(price),
                              "ts": t, "intended_px": np.nan if intended_px is None else float(intended_px),
                              "slippage_bps": s * (price / intended_px - 1) * 1e4 if intended_px else np.nan,
                              "modeled_px": np.nan if modeled_px is None else float(modeled_px),
                              "modeled_slippage_bps": s * (modeled_px / intended_px - 1) * 1e4 if (modeled_px and intended_px) else np.nan,
                              "tick": np.nan if tick is None else float(tick),
                              "date": t.tz_localize(None).normalize(), "available": _available(t)})
        return fid


def read(table: str, run_id: str | None = None, root=None) -> pd.DataFrame:
    p = (root or _root()) / f"{table}.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    return df[df["run_id"] == run_id].reset_index(drop=True) if run_id else df


def closed_trades(run_id: str | None = None, root=None) -> pd.DataFrame:
    """One row per signal with both an entry and an exit fill: realized and modeled return (bps)."""
    f, s = read("fills", run_id, root), read("signals", run_id, root)
    if f.empty or s.empty:
        return pd.DataFrame(columns=["signal_id", "ret_bps", "ret_bps_modeled"])
    w = lambda g, c: (g[c] * g["qty"]).sum() / g["qty"].sum()  # noqa: E731
    rows = []
    for sid, g in f.groupby("signal_id"):
        en, ex = g[g["leg"] == "entry"], g[g["leg"] == "exit"]
        if en.empty or ex.empty:
            continue
        d = int(s.loc[s["signal_id"] == sid, "direction"].iat[0]) if (s["signal_id"] == sid).any() else (1 if en["side"].iat[0] == "buy" else -1)
        pe, px = w(en, "price"), w(ex, "price")
        me, mx = (w(en, "modeled_px"), w(ex, "modeled_px")) if en["modeled_px"].notna().all() and ex["modeled_px"].notna().all() else (np.nan, np.nan)
        rows.append({"signal_id": sid, "date": en["date"].iat[0], "direction": d, "entry_px": pe, "exit_px": px,
                     "ret_bps": d * (px / pe - 1) * 1e4, "ret_bps_modeled": d * (mx / me - 1) * 1e4 if me == me else np.nan})
    return pd.DataFrame(rows)


def compare(run_id: str | None = None, backtest=None, tick: float | None = None, root=None,
            backtest_col: str = "ret_bps") -> dict:
    """Realized vs modeled execution, and forward outcome vs the backtest's 95% CI.
    backtest: DataFrame of backtest trades (column `backtest_col`, or `ret` as a fraction, plus
    `date` for clustering) or a dict from lab.trades.expectancy_ci computed in bps."""
    from lab.trades import expectancy_ci
    f = read("fills", run_id, root)
    out: dict = {"run_id": run_id, "n_fills": len(f)}
    if len(f):
        tk = f["tick"].fillna(tick if tick else 0.01).to_numpy(float)
        sgn = np.where(f["side"] == "buy", 1, -1)
        diff_px = sgn * (f["price"] - f["modeled_px"]).to_numpy(float)
        ok = np.isfinite(diff_px)
        out.update({
            "realized_slippage_bps": float(f["slippage_bps"].mean()),
            "modeled_slippage_bps": float(f["modeled_slippage_bps"].mean()),
            "mean_diff_ticks": float(np.mean(diff_px[ok] / tk[ok])) if ok.any() else np.nan,
            "mean_abs_diff_ticks": float(np.mean(np.abs(diff_px[ok] / tk[ok]))) if ok.any() else np.nan,
            "n_with_model": int(ok.sum())})
        out["within_1_tick"] = bool(ok.any() and abs(out["mean_diff_ticks"]) <= 1.0)
    tr = closed_trades(run_id, root)
    out["n_trades"] = len(tr)
    if len(tr):
        out.update({"win_rate": float((tr["ret_bps"] > 0).mean()), "expectancy_bps": float(tr["ret_bps"].mean()),
                    "expectancy_bps_modeled": float(tr["ret_bps_modeled"].mean())})
    if backtest is not None:
        if isinstance(backtest, dict):
            ci = backtest
        else:
            bt = backtest.copy()
            if backtest_col not in bt and "ret" in bt:
                bt[backtest_col] = bt["ret"] * 1e4
            ci = expectancy_ci(bt, backtest_col, cluster="date" if "date" in bt else None)
        out["backtest"] = ci
        if len(tr) and ci.get("n"):
            out["expectancy_in_ci"] = bool(ci["mean_ci"][0] <= out["expectancy_bps"] <= ci["mean_ci"][1])
            out["win_rate_in_ci"] = bool(ci["win_ci"][0] <= out["win_rate"] <= ci["win_ci"][1])
    if len(tr) < 30:
        out["note"] = f"only {len(tr)} closed forward trades: an anecdote until ~30"
    return out


# ============================================================ runner (used by scripts/forward_test.py)
def broker_symbol(asset: str, broker: str) -> str:
    """Map a lab asset to the broker's symbol. Futures never go to Alpaca."""
    v, s = asset.split(":", 1) if ":" in asset else ("", asset)
    if broker.startswith("alpaca"):
        if v == "stk":
            return s
        if v in ("cry", "hl"):
            base = s.upper().replace("USDT", "").replace("USDC", "").replace("USD", "")
            return f"{base}/USD"
        raise ValueError(f"{asset}: Alpaca paper only trades US stocks/ETFs and spot crypto. Use --broker sim "
                         "(futures prop accounts route via Tradovate/Rithmic/NinjaTrader; only a stub exists)")
    return asset


class Runner:
    """Poll -> new events -> log signal -> modeled fill -> paper order -> log fills -> timed exit.

    events_fn()       -> DataFrame(asset, ts, direction) (the registered signal / futures event)
    bars_fn(asset)    -> recent 1-min bars (for the intended price and the cost model)
    broker            a lab.live.broker.Broker (paper); SimBroker gets `process()` called
    hold              exit after this long (pandas timedelta string)
    """

    def __init__(self, events_fn, broker, logger: ForwardLogger, signal_name: str, bars_fn, qty: float = 1,
                 hold: str = "15min", start=None, models: dict | None = None):
        from lab.alpha import execution as X
        self.X = X
        self.events_fn, self.broker, self.log, self.name = events_fn, broker, logger, signal_name
        self.bars_fn, self.qty, self.hold = bars_fn, qty, pd.Timedelta(hold)
        self.start = _ny(start) if start is not None else pd.Timestamp.now(tz=config.TZ)
        self.models = dict(models or {})
        self.seen: set = set()
        self.open: dict[str, dict] = {}          # signal_id -> entry info
        self.orders: dict[str, dict] = {}        # order_id -> context for fill logging
        self.logged_fills: set = set()

    def _model(self, asset, bars):
        if asset not in self.models:
            try:
                self.models[asset] = self.X.cost_model(asset)
            except Exception:
                self.models[asset] = self.X.CostModel.from_bars(asset, bars)
        return self.models[asset]

    def _send(self, sid, asset, side, ts, leg, bars):
        X = self.X
        px, _ = X.price_at(bars, [ts]) if bars is not None and len(bars) else (np.array([np.nan]), None)
        intended = float(px[0])
        m = self._model(asset, bars)
        tick, mult = X._contract(asset)
        cost = m.cost_bps(ts, abs(self.qty) * intended * mult, side, "normal") if intended == intended else np.nan
        s = 1 if side == "buy" else -1
        modeled = intended * (1 + s * cost / 1e4) if cost == cost else np.nan
        from lab.live.broker import OrderRequest
        sym = broker_symbol(asset, getattr(self.broker, "name", "sim"))
        req = OrderRequest(sym, side, self.qty, signal_id=sid)
        ack = self.broker.place(req, ts=ts) if hasattr(self.broker, "process") else self.broker.place(req)
        oid = self.log.order(sid, ack, leg, side, self.qty, intended_px=intended, modeled_px=modeled,
                             modeled_latency_s=X.latency(getattr(self.broker, "latency", "retail_api")).median())
        self.orders[oid] = {"signal_id": sid, "leg": leg, "side": side, "intended": intended, "modeled": modeled,
                            "tick": tick if tick else 0.01}
        return oid, intended

    def step(self, now=None) -> dict:
        from lab.alpha import engine as E
        now = _ny(now) if now is not None else pd.Timestamp.now(tz=config.TZ)
        ev = self.events_fn()
        n_new = n_exit = 0
        if ev is not None and len(ev):
            ev = ev.copy()
            ev["ts"] = E._event_times(ev["ts"])
            ev = ev[(ev["ts"] > self.start) & (ev["ts"] <= now)].sort_values("ts")
            for _, e in ev.iterrows():
                key = (e["asset"], e["ts"], int(np.sign(e["direction"])))
                if key in self.seen or e["direction"] == 0:
                    continue
                self.seen.add(key)
                bars = self.bars_fn(e["asset"])
                side = "buy" if e["direction"] > 0 else "sell"
                px0 = self.X.price_at(bars, [e["ts"]])[0][0] if bars is not None and len(bars) else np.nan
                sid = self.log.signal(self.name, e["asset"], e["ts"], int(np.sign(e["direction"])), px0,
                                      symbol=broker_symbol(e["asset"], getattr(self.broker, "name", "sim")))
                self._send(sid, e["asset"], side, e["ts"], "entry", bars)
                self.open[sid] = {"asset": e["asset"], "side": side, "ts": e["ts"]}
                n_new += 1
        for sid, o in list(self.open.items()):
            if o["ts"] + self.hold <= now:
                t_exit = o["ts"] + self.hold
                self._send(sid, o["asset"], "sell" if o["side"] == "buy" else "buy", t_exit, "exit", self.bars_fn(o["asset"]))
                del self.open[sid]
                n_exit += 1
        if hasattr(self.broker, "process"):
            self.broker.process()
        n_f = self.sync_fills()
        return {"now": now, "new_signals": n_new, "exits": n_exit, "fills_logged": n_f}

    def sync_fills(self) -> int:
        f = self.broker.fills(since=self.start)
        n = 0
        for _, r in f.iterrows() if len(f) else []:
            ctx = self.orders.get(r["order_id"])
            if ctx is None or r["fill_id"] in self.logged_fills:
                continue
            self.log.fill(ctx["signal_id"], r["order_id"], ctx["leg"], ctx["side"], r["qty"], r["price"], r["ts"],
                          ctx["intended"], ctx["modeled"], ctx["tick"], fill_id=str(r["fill_id"]))
            self.logged_fills.add(r["fill_id"])
            n += 1
        return n
