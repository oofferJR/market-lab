"""Local simulated broker: orders fill on live/recent 1-min bars through
lab.alpha.execution.simulate_order (latency, spread, impact, limit trade-through, stop gaps,
participation caps). No network, no money. Useful for futures events (Alpaca has no futures)
and as the "modeled fill" reference next to a real paper broker.

    sb = SimBroker(bars_fn=lambda s: engine.bars(s, "1m"), latency="retail_api")
    ack = sb.place(OrderRequest("fut:ES", "buy", 1), ts=signal_ts)
    sb.process()          # fill whatever the bars now allow
"""
from __future__ import annotations

import uuid

import pandas as pd

from lab import config
from lab.alpha import execution as X
from lab.live.broker import Broker, OrderRequest


def _lake_bars(symbol: str) -> pd.DataFrame:
    from lab.alpha import engine
    return engine.bars(symbol, "1m")


class SimBroker(Broker):
    name = "sim"

    def __init__(self, bars_fn=None, latency="retail_api", participation: float | None = 0.1,
                 queue_haircut: float = 0.0, models: dict | None = None, clock=None, tif_minutes: int = 390):
        self.bars_fn = bars_fn or _lake_bars
        self.latency = latency
        self.participation = participation
        self.queue_haircut = queue_haircut
        self.models = dict(models or {})
        self.clock = clock or (lambda: pd.Timestamp.now(tz=config.TZ))
        self.tif_minutes = tif_minutes
        self.orders: dict[str, dict] = {}
        self._fills: list[dict] = []

    def model(self, symbol: str, bars: pd.DataFrame) -> X.CostModel:
        if symbol not in self.models:
            asset = symbol if ":" in symbol else f"sim:{symbol}"
            self.models[symbol] = X.CostModel.from_bars(asset, bars)
        return self.models[symbol]

    def place(self, order: OrderRequest, ts=None) -> dict:
        oid = uuid.uuid4().hex
        ts = pd.Timestamp(ts) if ts is not None else self.clock()
        ts = ts.tz_localize(config.TZ) if ts.tz is None else ts.tz_convert(config.TZ)
        self.orders[oid] = {"id": oid, "client_order_id": order.client_order_id, "symbol": order.symbol,
                            "side": order.side, "type": order.type, "qty": order.qty, "status": "new",
                            "submitted_at": ts, "filled_qty": 0.0, "filled_avg_price": None,
                            "limit_price": order.limit_price, "stop_price": order.stop_price, "_req": order,
                            "_seed": len(self.orders)}
        return {k: v for k, v in self.orders[oid].items() if not k.startswith("_")}

    def cancel(self, order_id: str) -> bool:
        o = self.orders.get(order_id)
        if o and o["status"] in ("new", "partially_filled"):
            o["status"] = "canceled"
            return True
        return False

    def order(self, order_id: str) -> dict:
        return {k: v for k, v in self.orders[order_id].items() if not k.startswith("_")}

    def process(self) -> pd.DataFrame:
        """Fill open orders on the bars available now; returns the NEW fills."""
        new = []
        for oid, o in self.orders.items():
            if o["status"] not in ("new", "partially_filled"):
                continue
            req: OrderRequest = o["_req"]
            b = self.bars_fn(o["symbol"])
            if b is None or b.empty:
                continue
            b = b[b.index >= o["submitted_at"].floor("min")]
            if b.empty:
                continue
            m = self.model(o["symbol"], self.bars_fn(o["symbol"]))
            xo = X.Order(side=req.sign, qty=req.qty, type=req.type, ts=o["submitted_at"], limit=req.limit_price,
                         stop=req.stop_price, tif_minutes=self.tif_minutes if req.tif != "gtc" else None)
            f = X.simulate_order(xo, b, m, lat=self.latency, participation=self.participation,
                                 queue_haircut=self.queue_haircut, seed=o["_seed"])
            done = sum(x["qty"] for x in self._fills if x["order_id"] == oid)
            cum = 0.0
            for _, r in f.iterrows():
                cum += r["qty"]
                if cum <= done + 1e-12:
                    continue
                q = min(r["qty"], cum - done)
                row = {"fill_id": uuid.uuid4().hex, "order_id": oid, "client_order_id": o["client_order_id"],
                       "symbol": o["symbol"], "side": o["side"], "qty": float(q), "price": float(r["price"]),
                       "ts": r["ts"], "partial": cum < req.qty - 1e-12, "modeled_slippage_bps": r["slippage_bps"],
                       "latency_bps": r["latency_bps"], "spread_bps": r["spread_bps"], "impact_bps": r["impact_bps"],
                       "ref_price": r["ref_price"], "reason": r["reason"]}
                self._fills.append(row); new.append(row)
                done += q
            filled = sum(x["qty"] for x in self._fills if x["order_id"] == oid)
            if filled > 0:
                px = sum(x["qty"] * x["price"] for x in self._fills if x["order_id"] == oid) / filled
                o.update(filled_qty=filled, filled_avg_price=px,
                         status="filled" if filled >= req.qty - 1e-12 else "partially_filled")
            last = b.index[-1]
            if req.tif != "gtc" and o["status"] != "filled" and last >= o["submitted_at"] + pd.Timedelta(minutes=self.tif_minutes):
                o["status"] = "expired"
        return pd.DataFrame(new)

    def positions(self) -> pd.DataFrame:
        f = self.fills()
        if f.empty:
            return pd.DataFrame(columns=["symbol", "qty", "avg_price", "market_value"])
        f["sq"] = f["qty"] * f["side"].map({"buy": 1, "sell": -1})
        rows = []
        for s, g in f.groupby("symbol"):
            q = g["sq"].sum()
            buys = g[g["sq"] > 0]
            avg = (buys["qty"] * buys["price"]).sum() / buys["qty"].sum() if q > 0 and len(buys) else \
                (g[g["sq"] < 0]["qty"] * g[g["sq"] < 0]["price"]).sum() / max(g[g["sq"] < 0]["qty"].sum(), 1e-12)
            if abs(q) > 1e-12:
                rows.append({"symbol": s, "qty": q, "avg_price": avg, "market_value": q * g["price"].iat[-1]})
        return pd.DataFrame(rows, columns=["symbol", "qty", "avg_price", "market_value"])

    def fills(self, since=None) -> pd.DataFrame:
        f = pd.DataFrame(self._fills)
        if f.empty:
            return pd.DataFrame(columns=["fill_id", "order_id", "symbol", "side", "qty", "price", "ts", "partial"])
        if since is not None:
            f = f[f["ts"] > pd.Timestamp(since)]
        return f.reset_index(drop=True)
