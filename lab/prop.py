"""Prop-firm lifecycle simulator fed by a REAL trade stream (bootstrapped by session).

Rules are DATA: one `Plan` per firm's 50K plan with `source_url`, `checked` date and an
`unverified` list naming every field that could not be confirmed on an official page
(checked 2026-10-26; Tradeify help-center and Apex pages refused direct fetches, so their
values come from search excerpts of the official pages). Firms change rules often: re-check
before paying, and update the table here.

Drawdown types:
  "eod"       trailing high-water mark of END-OF-DAY balances; the floor set at the close is
              enforced intraday (equity touching it fails), as Topstep/Apex/Tradeify describe
  "intraday"  trailing the intraday equity peak incl. unrealized P&L (tick by tick)
  "static"    fixed floor at start - dd
  lock_floor: the floor stops trailing at start + lock_floor once the peak reaches dd + lock_floor.

Intraday paths: when the trade stream has `mae_usd` / `mfe_usd` per trade (lab.trades.simulate
adds them), each day carries its intraday low, high and max drawdown from the running peak
(within a trade the best excursion is assumed to come BEFORE the worst: pessimistic), so
intraday trailing drawdown and daily-loss limits are applied to the path, not just the close.
Without them a day's low is min(0, pnl) (optimistic for intraday rules; flagged in the output).

Simulation is vectorized over accounts: each account draws sessions with replacement from the
real per-session P&L INCLUDING zero-trade days (trade frequency preserved), runs the evaluation,
then the funded phase with payouts. EV = split * payouts - eval fees - activation fee (one
attempt per account; resets not bought).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

CHECKED = "2026-10-26"
TRADING_DAYS_PER_MONTH = 21


@dataclass
class Plan:
    name: str
    fee: float                              # evaluation price (per month if monthly)
    monthly: bool = False
    activation_fee: float = 0.0
    reset_fee: float | None = None
    target: float = 3000
    dd: float = 2000
    dd_type: str = "eod"                    # evaluation drawdown type
    lock_floor: float | None = 100          # eval floor stops at start + this (None = keeps trailing)
    dll: float | None = None                # daily loss limit ($), None = none
    dll_mode: str = "soft"                  # soft = flattened for the day, hard = account fails
    consistency: float | None = 0.40        # eval: best day <= this share of total profit at pass
    min_days: int = 0                       # eval: minimum traded days
    time_limit_days: int | None = None      # eval: trading days allowed
    # funded
    funded_dd_type: str = "eod"
    funded_lock_floor: float | None = 100
    lock_after_payout: bool = True          # floor moves to start + funded_lock_floor after a payout
    funded_dll: float | None = None
    funded_consistency: float | None = None  # best day <= share of cycle profit to request a payout
    win_days: int = 5                       # winning days per payout cycle (0 = none needed)
    win_day_min: float = 150
    payout_every: int = 0                   # trading days between payouts (0 = whenever eligible)
    buffer: float = 0.0                     # balance above start needed before a payout
    keep: float = 100.0                     # balance above start that must stay after a payout
    payout_frac: float | None = None        # payout <= this share of the balance/profit
    caps: tuple = (2500,)                   # cap per payout (last value repeats)
    min_payout: float = 500
    split: float = 0.90
    max_payouts: int | None = None          # then moved to live / closed (simulation stops)
    max_contracts: int | None = None
    sim_funded: bool = True
    source_url: str = ""
    checked: str = CHECKED
    unverified: list = field(default_factory=list)
    notes: str = ""

    # backward-compatible aliases for the old Firm fields
    @property
    def cap(self) -> float:
        return self.caps[0]

    @property
    def win_days_needed(self) -> int:
        return self.win_days


Firm = Plan                                 # old name

H = "https://help.tradeify.co/en/articles/"
LU = "https://support.lucidtrading.com/en/articles/"
TS = "https://help.topstep.com/en/articles/"
AP = "https://apextraderfunding.com/help-center/eod-trailing-drawdown-accounts/"
MF = "https://help.myfundedfutures.com/en/articles/"

PLANS: dict[str, Plan] = {
    "tradeify_select_50k": Plan(
        "Tradeify Select 50K (Flex payouts)", 165, reset_fee=109, target=3000, dd=2000, dd_type="eod", lock_floor=100,
        consistency=0.40, min_days=3, funded_dd_type="eod", funded_lock_floor=100, win_days=5, win_day_min=150,
        caps=(2500,), min_payout=500, split=0.90,
        source_url=f"{H}12853921 ; {H}12853966 ; {H}14369021 ; https://tradeify.co/select-plan",
        unverified=["all values from search excerpts of help.tradeify.co (403 to fetch)", "lock_floor", "funded_lock_floor",
                    "min_days", "win_day_min", "min_payout", "max_contracts"],
        notes="choose Flex or Daily payouts at funding (permanent). 50K Flex cap $2,500 if bought on/after 2026-09-01 "
              "($3,000 before). 50% consistency add-on costs $205."),
    "tradeify_select_daily_50k": Plan(
        "Tradeify Select 50K (Daily payouts)", 165, reset_fee=109, target=3000, dd=2000, dd_type="eod", lock_floor=100,
        consistency=0.40, min_days=3, funded_dd_type="eod", funded_lock_floor=100, funded_dll=1000, win_days=0,
        buffer=2100, keep=2100, caps=(1250,), min_payout=250, split=0.90,
        source_url=f"{H}12853966 ; {H}14369021",
        unverified=["all values from search excerpts (403)", "funded_dll mode (soft assumed)", "lock_floor", "min_days"],
        notes="daily payouts once the $2,100 buffer is exceeded; cap $1,250 (bought on/after 2026-09-01), max 2x cycle profit."),
    "tradeify_growth_50k": Plan(
        "Tradeify Growth 50K", 145, reset_fee=95, target=3000, dd=2000, dd_type="eod", lock_floor=100, dll=1250,
        consistency=None, min_days=1, funded_dd_type="eod", funded_lock_floor=100, funded_dll=1250,
        funded_consistency=0.35, win_days=5, win_day_min=150, buffer=3000, keep=100, caps=(1500, 2000, 2500, 3000),
        min_payout=500, split=0.90, max_contracts=4,
        source_url=f"{H}10495915 ; {H}11083796",
        unverified=["all values from search excerpts (403)", "lock_floor", "min_payout", "max_contracts (4 or 5)"],
        notes="payout needs balance >= $53,000; touching the EOD floor intraday fails; DLL soft."),
    "lucid_flex_50k": Plan(
        "LucidFlex 50K", 150, target=3000, dd=2000, dd_type="eod", lock_floor=100, consistency=0.40, min_days=0,
        funded_dd_type="eod", funded_lock_floor=100, lock_after_payout=True, win_days=5, win_day_min=150,
        payout_frac=0.5, caps=(2000,), min_payout=500, split=0.90, max_payouts=5, max_contracts=4,
        source_url=f"{LU}12945790 ; {LU}12945795 ; {LU}12945796 ; {LU}12945815",
        unverified=["fee (price not read; $150 is an older estimate)", "reset_fee", "optional DLL amount"],
        notes="EOD trailing on closing balances, locks at $50,100 once $52,100 is reached (and after a payout). "
              "Payout 50% of profit up to $2,000, min $500; live after 5 payouts. No fixed min days."),
    "topstep_50k": Plan(
        "Topstep Trading Combine 50K (Standard path)", 49, monthly=True, activation_fee=149, reset_fee=49, target=3000,
        dd=2000, dd_type="eod", lock_floor=0, dll=None, consistency=0.55, min_days=2, funded_dd_type="eod",
        funded_lock_floor=0, lock_after_payout=False, win_days=5, win_day_min=150, payout_frac=0.5, caps=(5000,),
        min_payout=0, split=0.90, max_contracts=5,
        source_url=f"{TS}8284204 ; {TS}8284099 ; {TS}8284215 ; {TS}14289835 ; https://www.topstep.com/express-funded-account-rules",
        unverified=["min_days (consistency implies >= 2)", "min_payout", "Combine lock point (MLL article says locks at start)",
                    "DLL enforcement in Combine"],
        notes="MLL recalculated from EOD balance, enforced in real time with unrealized P&L. DLL $1,000 optional (not "
              "modelled by default). 55% consistency breach raises the target. XFA: 5 winning days >= $150, payout "
              "50% of balance up to $5,000 (consistency path: 3 days, 40%, up to $6,000)."),
    "topstep_50k_naf": Plan(
        "Topstep Trading Combine 50K (No Activation Fee)", 95, monthly=True, activation_fee=0, reset_fee=95, target=3000,
        dd=2000, dd_type="eod", lock_floor=0, consistency=0.55, min_days=2, funded_dd_type="eod", funded_lock_floor=0,
        lock_after_payout=False, win_days=5, win_day_min=150, payout_frac=0.5, caps=(5000,), min_payout=0, split=0.90,
        max_contracts=5, source_url=f"{TS}14289835 ; {TS}8284204 ; {TS}8284215",
        unverified=["min_days", "min_payout", "Combine lock point"]),
    "apex_50k_eod": Plan(
        "Apex 50K EOD Trail Evaluation (2026)", 119, activation_fee=0, target=3000, dd=2000, dd_type="eod",
        lock_floor=100, dll=1000, dll_mode="soft", consistency=None, min_days=0, time_limit_days=21,
        funded_dd_type="eod", funded_lock_floor=100, lock_after_payout=False, funded_dll=1000,
        funded_consistency=0.50, win_days=5, win_day_min=250, buffer=2600, keep=2600,
        caps=(1500, 1500, 2000, 2500, 2500, 3000), min_payout=500, split=1.0, max_payouts=6, max_contracts=4,
        source_url=f"{AP}eod-evaluations/ ; {AP}eod-payouts/ ; {AP}eod-performance-accounts-pa/",
        unverified=["all values from search excerpts (403)", "fee list price ($119 seen cached)", "reset_fee",
                    "payout caps after payout 2", "safety net $52,100 vs $52,600", "split 100%"],
        notes="30 calendar-day eval limit (~21 sessions). Old Eval/PA products are 'Legacy'; an intraday-trailing 50K "
              "also exists (not modelled)."),
    "takeprofit_50k": Plan(
        "Take Profit Trader 50K (Test -> PRO)", 150, monthly=True, activation_fee=130, reset_fee=99, target=3000, dd=2000,
        dd_type="eod", lock_floor=None, dll=None, consistency=0.50, min_days=0, funded_dd_type="intraday",
        funded_lock_floor=0, lock_after_payout=False, win_days=0, buffer=2000, keep=2000, caps=(1e9,), min_payout=0,
        split=0.80, max_contracts=6,
        source_url="https://takeprofittrader.com ; takeprofittraderhelp.zendesk.com articles 15169070804125, "
                   "15171769361053, 15172219527581",
        unverified=["test fee (monthly price not read; $150 placeholder)", "help-center values from excerpts (403)",
                    "min_days", "min_payout", "eval lock point"],
        notes="PRO: intraday trailing on peak incl. unrealized, stops at start; payouts any day above the $2,000 buffer at "
              "80% (PRO+ live, 90%). DLL removed."),
    "mffu_rapid_50k": Plan(
        "MyFundedFutures Rapid 50K", 150, target=3000, dd=2000, dd_type="eod", lock_floor=None, consistency=0.50,
        min_days=2, funded_dd_type="intraday", funded_lock_floor=100, lock_after_payout=False, win_days=0,
        buffer=2100, keep=2100, caps=(5000,), min_payout=500, split=0.90, max_contracts=5,
        source_url=f"{MF}13134709",
        unverified=["fee ($150 placeholder)", "reset_fee", "payout cap ($5,000 placeholder)", "eval lock point"],
        notes="funded intraday trailing $2,000 below equity peak, locks at +$100; daily payouts over a $2,100 realized "
              "buffer; tier-1 news not allowed."),
    "mffu_pro_50k": Plan(
        "MyFundedFutures Pro 50K", 265, target=3000, dd=2000, dd_type="eod", lock_floor=None, consistency=0.50,
        min_days=2, funded_dd_type="eod", funded_lock_floor=None, lock_after_payout=True, win_days=0, payout_every=10,
        buffer=2100, keep=2100, caps=(1e9,), min_payout=1000, split=0.80, max_contracts=3,
        source_url="https://myfundedfutures.com/plans/pro",
        unverified=["reset_fee", "payout cap (page contradicts itself)"],
        notes="list $265 (promo $159). Bi-weekly payouts (~10 sessions), floor locks at +$100 after the first payout; "
              "3 payouts -> live review."),
}
FIRMS = PLANS                               # report.py iterates this


# ============================================================ per-session paths
def day_paths(trades: pd.DataFrame, all_dates, contracts: float = 1.0) -> dict:
    """Per session (incl. zero-trade days): pnl, low (min intraday equity vs the day start, <= 0),
    high (max, >= 0), mdd (max drawdown from the running intraday peak, >= 0), traded (bool)."""
    dates = pd.DatetimeIndex(pd.to_datetime(all_dates))
    n = len(dates)
    pnl = np.zeros(n); low = np.zeros(n); high = np.zeros(n); mdd = np.zeros(n); traded = np.zeros(n, bool)
    intraday = trades is not None and len(trades) and {"mae_usd", "mfe_usd"} <= set(trades.columns)
    if trades is not None and len(trades):
        pos = {d: i for i, d in enumerate(dates)}
        t = trades.copy()
        t["date"] = pd.to_datetime(t["date"])
        sort = ["date"] + (["entry_minute"] if "entry_minute" in t else [])
        t = t.sort_values(sort, kind="stable")
        dv = t["date"].to_numpy()
        pv = t["pnl_usd"].to_numpy(float)
        fv = t["mfe_usd"].to_numpy(float) if intraday else None
        av = t["mae_usd"].to_numpy(float) if intraday else None
        starts = np.flatnonzero(np.r_[True, dv[1:] != dv[:-1]])
        ends = np.r_[starts[1:], len(dv)]
        for s0, e0 in zip(starts, ends):        # same arithmetic, in the same order, as the old per-row loop
            i = pos.get(pd.Timestamp(dv[s0]))
            if i is None:
                continue
            traded[i] = True
            c, peak, lo, hi, dd = 0.0, 0.0, 0.0, 0.0, 0.0
            for k in range(s0, e0):
                p = pv[k] * contracts
                pts = (c + fv[k] * contracts, c + av[k] * contracts, c + p) if intraday else (c + p,)
                for x in pts:
                    peak = max(peak, x); dd = max(dd, peak - x); lo = min(lo, x); hi = max(hi, x)
                c += p
            pnl[i], low[i], high[i], mdd[i] = c, lo, hi, dd
    return {"pnl": pnl, "low": low, "high": high, "mdd": mdd, "traded": traded, "intraday": bool(intraday)}


# ============================================================ vectorized lifecycle
def _run(paths: dict, p: Plan, n_accounts: int, rng, days: int = 250) -> dict:
    nd = len(paths["pnl"])
    steps = 2 * days
    idx = rng.integers(0, nd, (n_accounts, steps))
    P, LO, HI, MDD, TR = (paths[k][idx] for k in ("pnl", "low", "high", "mdd", "traded"))
    A = n_accounts
    phase = np.zeros(A, int)                # 0 eval, 1 funded, 2 done
    passed = np.zeros(A, bool)
    bal = np.zeros(A); hwm = np.zeros(A); maxday = np.zeros(A); tdays = np.zeros(A); edays = np.zeros(A)
    locked = np.zeros(A, bool); wins = np.zeros(A); paid = np.zeros(A); npay = np.zeros(A)
    cyc_max = np.zeros(A); cyc_start = np.zeros(A); fdays = np.zeros(A); since_pay = np.zeros(A)
    eval_days_at_end = np.full(A, np.nan)

    def day(x, lo, hi, mdd, ev, dd_type, lock_floor, dll, dll_mode):
        """Apply one session to accounts `ev`; returns (x, breach) arrays for those accounts."""
        x, lo, hi, mdd = x.copy(), lo.copy(), hi.copy(), mdd.copy()
        breach = np.zeros(len(x), bool)
        if dll is not None:
            hit = lo <= -dll
            if dll_mode == "hard":
                breach |= hit
            x = np.where(hit, -dll, x)
            lo = np.where(hit, -dll, lo)
            mdd = np.where(hit, np.minimum(mdd, hi + dll), mdd)
        b, h, lk = bal[ev], hwm[ev], locked[ev]
        if dd_type == "static":
            breach |= b + lo <= -p.dd
        elif dd_type == "eod":
            floor = np.where(lk, lock_floor if lock_floor is not None else -np.inf, h - p.dd)
            breach |= b + lo <= floor
        else:                                   # intraday trailing on the equity peak
            unl = (b + lo <= h - p.dd) | (mdd >= p.dd)
            lkb = b + lo <= (lock_floor if lock_floor is not None else -np.inf)
            breach |= np.where(lk, lkb, unl)
        return x, hi, breach

    for k in range(steps):
        x_all, lo_all, hi_all, mdd_all, tr_all = P[:, k], LO[:, k], HI[:, k], MDD[:, k], TR[:, k]
        # ---------------- evaluation
        ev = np.flatnonzero(phase == 0)
        if len(ev):
            x, hi, br = day(x_all[ev], lo_all[ev], hi_all[ev], mdd_all[ev], ev, p.dd_type, p.lock_floor, p.dll, p.dll_mode)
            bal[ev] += x
            edays[ev] += 1
            tdays[ev] += tr_all[ev]
            maxday[ev] = np.maximum(maxday[ev], x)
            peak = bal[ev] if p.dd_type != "intraday" else bal[ev] - x + hi
            hwm[ev] = np.where(locked[ev], hwm[ev], np.maximum(hwm[ev], peak))
            if p.lock_floor is not None:
                locked[ev] |= hwm[ev] >= p.dd + p.lock_floor
            fail = br | ((edays[ev] >= (p.time_limit_days or days)))
            ok = ~br & (bal[ev] >= p.target) & (tdays[ev] >= p.min_days)
            if p.consistency is not None:
                ok &= maxday[ev] <= p.consistency * bal[ev]
            win = ev[ok]
            lose = ev[fail & ~ok]
            phase[lose] = 2
            eval_days_at_end[lose] = edays[lose]
            eval_days_at_end[win] = edays[win]
            phase[win] = 1; passed[win] = True
            bal[win] = hwm[win] = 0.0; locked[win] = False; wins[win] = 0; cyc_max[win] = 0; cyc_start[win] = 0
            fdays[win] = 0; since_pay[win] = 0
            continue_funded = np.setdiff1d(np.flatnonzero(phase == 1), win)
        else:
            continue_funded = np.flatnonzero(phase == 1)
        # ---------------- funded
        fu = continue_funded
        if len(fu):
            x, hi, br = day(x_all[fu], lo_all[fu], hi_all[fu], mdd_all[fu], fu, p.funded_dd_type, p.funded_lock_floor,
                            p.funded_dll, p.dll_mode)
            bal[fu] += x
            fdays[fu] += 1; since_pay[fu] += 1
            wins[fu] += x >= p.win_day_min
            cyc_max[fu] = np.maximum(cyc_max[fu], x)
            peak = bal[fu] if p.funded_dd_type != "intraday" else bal[fu] - x + hi
            hwm[fu] = np.where(locked[fu], hwm[fu], np.maximum(hwm[fu], peak))
            if p.funded_lock_floor is not None:
                locked[fu] |= hwm[fu] >= p.dd + p.funded_lock_floor
            dead = fu[br]
            phase[dead] = 2
            al = fu[~br]
            elig = (wins[al] >= p.win_days) & (bal[al] >= p.buffer) & (bal[al] > 0) & (since_pay[al] >= p.payout_every)
            if p.funded_consistency is not None:
                prof = bal[al] - cyc_start[al]
                elig &= (prof > 0) & (cyc_max[al] <= p.funded_consistency * np.maximum(prof, 1e-9))
            caps = np.array(p.caps, float)
            cap = caps[np.minimum(npay[al].astype(int), len(caps) - 1)]
            amt = np.minimum(cap, bal[al] - p.keep)
            if p.payout_frac is not None:
                amt = np.minimum(amt, p.payout_frac * bal[al])
            pay = elig & (amt >= max(p.min_payout, 1e-9))
            pa = al[pay]
            paid[pa] += amt[pay]; bal[pa] -= amt[pay]; npay[pa] += 1
            wins[pa] = 0; cyc_max[pa] = 0; cyc_start[pa] = bal[pa]; since_pay[pa] = 0
            if p.lock_after_payout:
                locked[pa] = True
                if p.funded_lock_floor is None:   # floor jumps to start + $100 after the first payout
                    hwm[pa] = np.maximum(hwm[pa], p.dd + 100)
            if p.max_payouts:
                phase[pa[npay[pa] >= p.max_payouts]] = 2
            phase[al[fdays[al] >= days]] = 2
        if not (phase < 2).any():
            break
    eval_days_at_end = np.where(np.isnan(eval_days_at_end), edays, eval_days_at_end)
    months = np.maximum(np.ceil(eval_days_at_end / TRADING_DAYS_PER_MONTH), 1)
    fees = (p.fee * months if p.monthly else np.full(A, p.fee)) + np.where(passed, p.activation_fee, 0.0)
    return {"ev": p.split * paid - fees, "passed": passed, "npay": npay, "paid": paid, "fees": fees,
            "eval_days": eval_days_at_end}


def simulate(trades: pd.DataFrame, all_dates: pd.DatetimeIndex, firm="tradeify_select_50k",
             contracts=1.0, n_accounts=5000, seed=0, days=250) -> dict:
    """Per-session P&L including zero-trade days, so trade frequency is preserved. Uses the
    trades' intraday paths (mae_usd/mfe_usd) when present."""
    f = firm if isinstance(firm, Plan) else PLANS[firm]
    paths = day_paths(trades, all_dates, contracts)
    r = _run(paths, f, n_accounts, np.random.default_rng(seed), days)
    return {"firm": f.name, "contracts": contracts, "ev_per_account": float(r["ev"].mean()),
            "stdev": float(r["ev"].std()), "pass_rate": float(r["passed"].mean()), "avg_payouts": float(r["npay"].mean()),
            "p_lose_fee": float((r["ev"] < 0).mean()), "avg_paid_gross": float(r["paid"].mean()),
            "avg_fees": float(r["fees"].mean()), "median_eval_days": float(np.median(r["eval_days"])),
            "intraday_paths": paths["intraday"]}


def compare_firms(trades: pd.DataFrame, all_dates, contracts: float = 1.0, n_accounts: int = 3000, seed: int = 0,
                  plans: list[str] | None = None) -> pd.DataFrame:
    """One row per plan, best EV first, with the rule source and how much of it is unverified."""
    rows = []
    for key in plans or list(PLANS):
        p = PLANS[key]
        s = simulate(trades, all_dates, key, contracts, n_accounts, seed)
        rows.append({"plan": key, **s, "fee": p.fee, "monthly": p.monthly, "activation_fee": p.activation_fee,
                     "dd_eval": p.dd_type, "dd_funded": p.funded_dd_type, "split": p.split, "checked": p.checked,
                     "n_unverified": len(p.unverified), "source_url": p.source_url})
    return pd.DataFrame(rows).sort_values("ev_per_account", ascending=False).reset_index(drop=True)


def rules_table() -> pd.DataFrame:
    return pd.DataFrame([{"plan": k, **{c: v for c, v in asdict(p).items() if c != "notes"}} for k, p in PLANS.items()])
