"""Statistics that make overfitting hard to hide.

Every function is plain numpy/scipy and works on per-period returns (any unit; Sharpe ratios
are scale-free). Conventions:
  * `sr` arguments are PER-PERIOD Sharpe ratios (mean / sd of one observation), not annualized,
    unless a function says otherwise; `n` is the number of observations behind them.
  * `kurt` is Pearson kurtosis (normal = 3), as in Bailey & Lopez de Prado; `skew` is the
    third standardized moment.

What is here
  sharpe                     annualized Sharpe of a return series
  probabilistic_sharpe       PSR: P(true SR > benchmark) given n, skew, kurtosis (Bailey & LdP 2012)
  expected_max_sharpe        E[max SR] of n_trials unskilled strategies (extreme-value approximation)
  deflated_sharpe            DSR: PSR against that expected maximum (Bailey & LdP 2014)
  trials_t_variance          cross-trial dispersion of t-stats in the experiment log (feeds DSR)
  min_track_record_length    observations needed before PSR reaches 1 - alpha
  pbo                        Probability of Backtest Overfitting by CSCV (Bailey, Borwein, LdP, Zhu 2017)
  haircut_sharpe             Harvey & Liu (2015) Bonferroni / Holm / BHY haircuts
  bhy_threshold              Benjamini-Hochberg-Yekutieli FDR cut-off (also plain BH)
  block_bootstrap_ci         stationary-bootstrap CI (Politis & Romano 1994) for mean and Sharpe

How DSR gets its inputs from the log (the approximation, stated plainly)
  DSR needs the number of trials N and the variance of the Sharpe ratios across those trials.
  N defaults to `lab.experiments.total_tests()` (every grid cell ever tried, all ideas, all
  markets). The log does NOT store every cell's Sharpe, only each run's headline t-stat, and the
  runs differ in sample length and frequency, so Sharpes are not comparable across rows. t-stats
  are: t ~ SR * sqrt(T). We therefore estimate the cross-trial variance in t units, V_t =
  var(logged t-stats), and rescale it to the strategy at hand, Var[SR] = V_t / n. Under the
  global null every t is ~N(0, 1), so V_t = 1; by default V_t is floored at 1 (a log whose
  t-stats look LESS dispersed than pure noise is correlated, not evidence of fewer trials).
  With fewer than 10 logged t-stats, V_t = 1 is used. In t units DSR then reads
  z ~ (t - sqrt(V_t) * E[max Z_N]) / sqrt(1 - skew*SR + (kurt-1)/4*SR^2): the headline t has to
  clear the expected best-of-N t of a noise search, which is the Bonferroni idea made
  distribution-aware.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats as st

EULER_GAMMA = 0.5772156649015329


def _arr(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a[np.isfinite(a)]


# ---------------------------------------------------------------- Sharpe family
def sharpe(returns, periods_per_year: float = 252) -> float:
    """Annualized Sharpe: mean / sd(ddof=1) * sqrt(periods_per_year). NaN if < 2 obs or sd = 0."""
    r = _arr(returns)
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan")


def moments(returns) -> dict:
    """Per-period Sharpe, n, skew and Pearson kurtosis of a return series (inputs for PSR/DSR)."""
    r = _arr(returns)
    if len(r) < 3 or r.std(ddof=1) == 0:
        return {"sr": float("nan"), "n": len(r), "skew": 0.0, "kurt": 3.0}
    return {"sr": float(r.mean() / r.std(ddof=1)), "n": len(r),
            "skew": float(st.skew(r)), "kurt": float(st.kurtosis(r, fisher=False))}


def _sr_sd(sr, n, skew, kurt) -> float:
    """sd of the SR estimator times sqrt(n-1) (Mertens 2002 / Bailey & LdP)."""
    v = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    return math.sqrt(max(v, 1e-12))


def probabilistic_sharpe(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0,
                         sr_benchmark: float = 0.0) -> float:
    """PSR = Phi[(SR - SR*) sqrt(n - 1) / sqrt(1 - skew SR + (kurt - 1)/4 SR^2)], per-period SRs."""
    if not (n and n > 1) or sr != sr:
        return float("nan")
    return float(st.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / _sr_sd(sr, n, skew, kurt)))


def expected_max_z(n_trials: int) -> float:
    """E[max of n iid N(0,1)] ~ (1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)) (g = Euler-Mascheroni)."""
    n = float(n_trials)
    if n <= 1:
        return 0.0
    return float((1 - EULER_GAMMA) * st.norm.ppf(1 - 1 / n) + EULER_GAMMA * st.norm.ppf(1 - 1 / (n * math.e)))


def expected_max_sharpe(n_trials: int, sr_trials_var: float, sr_mean: float = 0.0) -> float:
    """Expected maximum Sharpe of `n_trials` strategies with no skill whose estimated Sharpes have
    variance `sr_trials_var` (same units as the SRs): the DSR benchmark SR0."""
    return float(sr_mean + math.sqrt(max(sr_trials_var, 0.0)) * expected_max_z(n_trials))


def trials_t_variance(floor_null: bool = True, min_trials: int = 10) -> tuple[float, int]:
    """(V_t, k): variance of the k finite headline t-stats in the experiment log. See the module
    docstring for why t units and why the floor at 1."""
    try:
        from lab import experiments
        h = experiments.history()
    except Exception:
        h = pd.DataFrame()
    t = _arr(h["t_stat"]) if len(h) and "t_stat" in h else np.array([])
    if len(t) < min_trials:
        return 1.0, len(t)
    v = float(np.var(t, ddof=1))
    return (max(v, 1.0) if floor_null else v), len(t)


def _default_trials() -> int:
    try:
        from lab import experiments
        return max(int(experiments.total_tests()), 1)
    except Exception:
        return 1


def deflated_sharpe(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0,
                    n_trials: int | None = None, sr_trials_var: float | None = None) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014): probability that the true Sharpe
    exceeds the best Sharpe a search over `n_trials` unskilled strategies would find.
    sr: per-period Sharpe; n: observations. n_trials defaults to the global test count;
    sr_trials_var (per-period units) defaults to V_t / n from the experiment log."""
    return deflated_sharpe_detail(sr, n, skew, kurt, n_trials, sr_trials_var)["dsr"]


def deflated_sharpe_detail(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0,
                           n_trials: int | None = None, sr_trials_var: float | None = None) -> dict:
    """deflated_sharpe plus the pieces: SR0, n_trials, the variance used and where it came from."""
    src = "given"
    if n_trials is None:
        n_trials = _default_trials()
    if sr_trials_var is None:
        vt, k = trials_t_variance()
        sr_trials_var = vt / max(n, 1)
        src = f"log: V_t={vt:.2f} from {k} logged t-stats" + (" (null V_t=1)" if k < 10 else "")
    sr0 = expected_max_sharpe(n_trials, sr_trials_var)
    return {"dsr": probabilistic_sharpe(sr, n, skew, kurt, sr0), "sr0": sr0, "n_trials": int(n_trials),
            "sr_trials_var": float(sr_trials_var), "var_source": src, "psr0": probabilistic_sharpe(sr, n, skew, kurt, 0.0)}


def min_track_record_length(sr: float, skew: float = 0.0, kurt: float = 3.0, sr_benchmark: float = 0.0,
                            alpha: float = 0.05) -> float:
    """Minimum number of observations for PSR(sr_benchmark) >= 1 - alpha (Bailey & LdP 2012):
    1 + (1 - skew SR + (kurt-1)/4 SR^2) (z_alpha / (SR - SR*))^2. inf if SR <= SR*."""
    if sr != sr or sr <= sr_benchmark:
        return float("inf")
    z = st.norm.ppf(1 - alpha)
    return float(1 + (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) * (z / (sr - sr_benchmark)) ** 2)


# ---------------------------------------------------------------- multiple testing
def bhy_threshold(pvalues, alpha: float = 0.05, method: str = "bhy") -> dict:
    """Benjamini-Hochberg-Yekutieli step-up (valid under any dependence): reject the k smallest
    p-values where k = max{i: p_(i) <= i alpha / (m c(m))}, c(m) = sum_{j<=m} 1/j. method="bh"
    drops c(m) (Benjamini-Hochberg, valid under independence/positive dependence).
    Returns threshold (p cut-off, 0 if nothing passes), t_threshold (two-sided normal), reject mask,
    adjusted p-values (same order as input), and the Bonferroni cut-off for comparison."""
    p = np.asarray(pvalues, dtype=float).ravel()
    m = len(p)
    if m == 0:
        return {"threshold": 0.0, "t_threshold": float("inf"), "reject": np.array([], bool), "adjusted": np.array([]),
                "n_reject": 0, "m": 0, "bonferroni": alpha}
    c = float(np.sum(1.0 / np.arange(1, m + 1))) if method == "bhy" else 1.0
    order = np.argsort(p)
    ps = p[order]
    crit = np.arange(1, m + 1) * alpha / (m * c)
    ok = np.nonzero(ps <= crit)[0]
    k = int(ok.max()) + 1 if len(ok) else 0
    thr = float(ps[k - 1]) if k else 0.0
    adj_sorted = np.minimum.accumulate((ps * m * c / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return {"threshold": thr, "t_threshold": float(st.norm.ppf(1 - thr / 2)) if k else float("inf"),
            "reject": p <= thr if k else np.zeros(m, bool), "adjusted": adj, "n_reject": k, "m": m,
            "bonferroni": alpha / m}


def haircut_sharpe(sr: float, n_trials: int | None = None, n_obs: int | None = None, periods_per_year: float = 12,
                   years: float | None = None, pvalues=None, method: str = "all") -> dict:
    """Harvey & Liu (2015) "Backtesting": convert an ANNUALIZED Sharpe into a t-stat
    (t = SR sqrt(years)), its two-sided p-value, adjust it for multiple testing, and map the
    adjusted p back to a Sharpe. Haircut = 1 - SR_adjusted / SR.

    Sample length: `years`, or `n_obs` / periods_per_year. n_trials defaults to the global test count.
    Bonferroni: p * N. Holm and BHY depend on the OTHER trials' p-values: pass `pvalues` (e.g. from
    the log's t-stats; the strategy's own p is added). Without them the strategy is assumed to be
    the strongest of N tests whose others are unremarkable (Holm then equals Bonferroni, BHY is
    p * N * c(N)), which is the conservative reading; H&L's own calibration of the other tests
    is not reproduced here."""
    if n_trials is None:
        n_trials = _default_trials()
    n_trials = max(int(n_trials), 1)
    if years is None:
        if n_obs is None:
            raise ValueError("give years or n_obs")
        years = n_obs / periods_per_year
    t = sr * math.sqrt(years)
    p = float(2 * st.norm.sf(abs(t)))
    out = {"sr": sr, "t": t, "p": p, "n_trials": n_trials, "years": years}
    adj = {}
    adj["bonferroni"] = min(p * n_trials, 1.0)
    if pvalues is not None and len(_arr(pvalues)):
        others = np.sort(_arr(pvalues))
        allp = np.sort(np.append(others, p))
        m = max(len(allp), n_trials)
        i = int(np.searchsorted(allp, p, side="left")) + 1          # 1-based rank of our p
        holm = max(min((m - j + 1) * allp[j - 1], 1.0) for j in range(1, i + 1))
        c = float(np.sum(1.0 / np.arange(1, m + 1)))
        tail = allp[i - 1:]
        ranks = np.arange(i, i + len(tail))
        bhy = float(min(1.0, np.min(tail * m * c / ranks)))
        adj["holm"], adj["bhy"] = float(holm), bhy
    else:
        c = float(np.sum(1.0 / np.arange(1, n_trials + 1)))
        adj["holm"], adj["bhy"] = adj["bonferroni"], min(p * n_trials * c, 1.0)
    keep = adj if method == "all" else {method: adj[method]}
    for k, pa in keep.items():
        ta = float(st.norm.isf(pa / 2)) if pa < 1 else 0.0
        sra = math.copysign(ta / math.sqrt(years), sr) if years > 0 else float("nan")
        out[k] = {"p_adj": pa, "t_adj": ta, "sr_adj": sra, "haircut": 1 - sra / sr if sr else float("nan")}
    return out


# ---------------------------------------------------------------- PBO via CSCV
def _sr_from_sums(s, ss, c):
    mean = s / c
    var = np.maximum((ss - s * s / c) / np.maximum(c - 1, 1), 0)
    sd = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, mean / sd, 0.0)


def pbo(matrix_of_strategy_returns, n_splits: int = 16, metric=None, max_combos: int | None = None,
        seed: int = 0) -> dict:
    """Probability of Backtest Overfitting by Combinatorially Symmetric Cross-Validation.

    Input: T x N per-period returns of N variants (columns), e.g. every grid cell's daily P&L.
    The T rows are cut into `n_splits` (even) contiguous blocks; for each of the C(S, S/2)
    ways to pick half the blocks as in-sample, the best in-sample variant (by Sharpe) is
    located in the out-of-sample ranking: w = rank / (N + 1), logit = ln(w / (1 - w)).
    PBO = share of splits where the in-sample winner is at or below the OOS median (logit <= 0).

    Returns pbo, logits (array), performance degradation (OLS of OOS Sharpe on IS Sharpe of the
    selected variant: slope, intercept, r2), prob_oos_loss (selected variant's OOS Sharpe < 0),
    n_combos, n_splits, n_variants. Sharpe here is per period (not annualized).
    `metric(returns_2d) -> 1d` may replace Sharpe (slow path). `max_combos` samples combinations."""
    M = np.asarray(matrix_of_strategy_returns.values if isinstance(matrix_of_strategy_returns, pd.DataFrame)
                   else matrix_of_strategy_returns, dtype=float)
    if M.ndim != 2 or M.shape[1] < 2:
        raise ValueError("pbo needs a T x N matrix with N >= 2 variants")
    M = np.nan_to_num(M)
    S = int(n_splits) - int(n_splits) % 2
    T, N = M.shape
    if S < 2 or T < 2 * S:
        raise ValueError(f"need T >= 2 * n_splits rows (T={T}, n_splits={S})")
    L = T // S
    M = M[T - L * S:]                                  # drop the oldest remainder rows
    blocks = M.reshape(S, L, N)
    combos = list(itertools.combinations(range(S), S // 2))
    if max_combos and len(combos) > max_combos:
        rng = np.random.default_rng(seed)
        combos = [combos[i] for i in rng.choice(len(combos), max_combos, replace=False)]
    I = np.zeros((len(combos), S))
    for r, c in enumerate(combos):
        I[r, list(c)] = 1.0
    O = 1.0 - I
    if metric is None:
        bs, bss = blocks.sum(axis=1), (blocks ** 2).sum(axis=1)       # S x N
        cnt = L * (S // 2)
        r_is = _sr_from_sums(I @ bs, I @ bss, cnt)
        r_oos = _sr_from_sums(O @ bs, O @ bss, cnt)
    else:
        r_is = np.array([metric(blocks[list(c)].reshape(-1, N)) for c in combos])
        r_oos = np.array([metric(blocks[[j for j in range(S) if j not in c]].reshape(-1, N)) for c in combos])
    best = np.argmax(r_is, axis=1)
    rows = np.arange(len(combos))
    oos_best = r_oos[rows, best]
    less = (r_oos < oos_best[:, None]).sum(axis=1)
    eq = (r_oos == oos_best[:, None]).sum(axis=1)
    rank = less + (eq + 1) / 2.0                       # 1..N, ties averaged
    w = rank / (N + 1)
    logits = np.log(w / (1 - w))
    is_best = r_is[rows, best]
    if np.ptp(is_best) > 0:
        slope, intercept, rv, _, _ = st.linregress(is_best, oos_best)
        r2 = rv ** 2
    else:
        slope = intercept = r2 = float("nan")
    return {"pbo": float(np.mean(logits <= 0)), "logits": logits, "logit_median": float(np.median(logits)),
            "degradation": {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)},
            "prob_oos_loss": float(np.mean(oos_best < 0)), "is_sharpe_selected": is_best, "oos_sharpe_selected": oos_best,
            "n_combos": len(combos), "n_splits": S, "n_variants": N, "rows_used": L * S}


# ---------------------------------------------------------------- bootstrap
def stationary_bootstrap_indices(n: int, n_boot: int, block: float, seed: int = 0) -> np.ndarray:
    """n_boot x n index matrix of the Politis-Romano stationary bootstrap: blocks start at a random
    position and have geometric lengths with mean `block` (wrapping around the end)."""
    rng = np.random.default_rng(seed)
    p = 1.0 / max(block, 1.0)
    jump = rng.random((n_boot, n)) < p
    jump[:, 0] = True
    starts = rng.integers(0, n, (n_boot, n))
    pos = np.arange(n)[None, :].repeat(n_boot, 0)
    last = np.maximum.accumulate(np.where(jump, pos, 0), axis=1)          # position of the latest jump
    start_at_last = np.take_along_axis(np.where(jump, starts, 0), last, axis=1)
    return (start_at_last + pos - last) % n


def block_bootstrap_ci(returns, block: float | None = None, n_boot: int = 2000, alpha: float = 0.05,
                       periods_per_year: float = 252, seed: int = 0) -> dict:
    """Stationary-bootstrap percentile CIs for the mean and the annualized Sharpe of a series
    with serial dependence (overlapping horizons, volatility clustering). `block` = mean block
    length; default round(n ** (1/3)), a common rate-optimal order of magnitude."""
    r = _arr(returns)
    n = len(r)
    if n < 10:
        return {"n": n, "mean": float(r.mean()) if n else float("nan"), "mean_ci": (float("nan"),) * 2,
                "sharpe": float("nan"), "sharpe_ci": (float("nan"),) * 2, "block": block}
    block = block or max(1, int(round(n ** (1 / 3))))
    idx = stationary_bootstrap_indices(n, n_boot, block, seed)
    x = r[idx]
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=1)
    srs = np.where(sd > 0, mu / np.where(sd > 0, sd, 1) * math.sqrt(periods_per_year), np.nan)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"n": n, "block": block, "mean": float(r.mean()), "mean_ci": tuple(np.percentile(mu, q)),
            "sharpe": sharpe(r, periods_per_year), "sharpe_ci": tuple(np.nanpercentile(srs, q)),
            "p_mean_le_0": float(np.mean(mu <= 0))}
