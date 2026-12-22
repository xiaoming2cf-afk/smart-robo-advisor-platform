"""
Aurelia SimLab — 4-Regime Markov Switching + GARCH(1,1) Volatility Clustering +
Correlated Multivariate Student-t (df=5) Multi-Asset Market Simulator.

Strictly follows `docs/04-agents-and-simulation-architecture.md` Section 3.1:
  - 4 Regimes: EXPANSION, STAGFLATION, CRISIS, RECOVERY
  - Exact 4x4 monthly Markov transition matrix
  - Regime-specific drift mu(s_t), volatility scale k_vol(s_t), and correlation matrix R(s_t)
    (including stagflation stock-bond correlation flip to +0.32 and crisis equity correlation surge)
  - Mid-path user-configurable shock injection (`injectShock`)
  - GARCH(1,1) volatility clustering (alpha=0.09, beta=0.86, persistence=0.95)
  - Cholesky-correlated unit-variance multivariate Student-t innovations (df=5)
  - 100% deterministic reproducibility for any given integer seed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

from ..data_universe import (
    ASSET_IDS,
    ASSET_INDEX,
    CORRELATION_MATRIX,
    EQUITY_INDICES,
    EXPECTED_RETURNS,
    VOLATILITIES,
)

REGIMES: Tuple[str, ...] = ("EXPANSION", "STAGFLATION", "CRISIS", "RECOVERY")
REGIME_INDEX: Dict[str, int] = {r: i for i, r in enumerate(REGIMES)}

REGIME_LABELS_CN: Dict[str, str] = {
    "EXPANSION": "繁荣扩张",
    "STAGFLATION": "滞胀紧缩",
    "CRISIS": "流动性危机",
    "RECOVERY": "复苏修复",
}

# Exact 4x4 monthly Markov transition matrix from docs/04 Section 3.1
TRANSITION_MATRIX: np.ndarray = np.array(
    [
        [0.92, 0.05, 0.03, 0.00],  # EXPANSION
        [0.06, 0.82, 0.08, 0.04],  # STAGFLATION
        [0.00, 0.06, 0.74, 0.20],  # CRISIS
        [0.24, 0.04, 0.02, 0.70],  # RECOVERY
    ],
    dtype=np.float64,
)

# GARCH(1,1) stationary parameters (alpha + beta = 0.95 < 1)
GARCH_ALPHA: float = 0.09
GARCH_BETA: float = 0.86


def _nearest_spd_correlation(mat: np.ndarray, min_eig: float = 0.02) -> np.ndarray:
    """Projects a symmetric matrix onto the nearest SPD correlation matrix with unit diagonal."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, min_eig)
    spd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(1e-12, np.diag(spd)))
    corr = spd / np.outer(d, d)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def _compute_stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Computes the exact stationary distribution pi satisfying pi^T P = pi^T."""
    pi = np.full(P.shape[0], 1.0 / P.shape[0], dtype=np.float64)
    for _ in range(300):
        pi = pi @ P
    return pi / np.sum(pi)


STATIONARY_REGIME_PROBS: np.ndarray = _compute_stationary_distribution(TRANSITION_MATRIX)


def _build_regime_parameters() -> Dict[str, Dict[str, Any]]:
    """
    Precomputes CMA-consistent regime-conditional annualized drift vectors, vol multipliers,
    and Cholesky correlation factors satisfying:  sum_s pi_s * mu(s) == EXPECTED_RETURNS.
    """
    base_mu = EXPECTED_RETURNS.copy()
    base_r = CORRELATION_MATRIX.copy()

    # 1. STAGFLATION: equities & US duration negative, GOLD & CASH outperform, stock-bond corr -> +0.32
    mu_stag = base_mu.copy()
    mu_stag[ASSET_INDEX["US_EQ"]] = -0.055
    mu_stag[ASSET_INDEX["US_TECH"]] = -0.095
    mu_stag[ASSET_INDEX["CN_A"]] = -0.045
    mu_stag[ASSET_INDEX["HK_TECH"]] = -0.085
    mu_stag[ASSET_INDEX["DEV_INTL"]] = -0.050
    mu_stag[ASSET_INDEX["US_BOND"]] = -0.080
    mu_stag[ASSET_INDEX["CN_BOND"]] = 0.025
    mu_stag[ASSET_INDEX["GOLD"]] = 0.165
    mu_stag[ASSET_INDEX["REITS"]] = 0.020
    mu_stag[ASSET_INDEX["CASH"]] = base_mu[ASSET_INDEX["CASH"]] + 0.014

    r_stag = base_r.copy()
    us_bond_i = ASSET_INDEX["US_BOND"]
    for eq_i in (ASSET_INDEX["US_EQ"], ASSET_INDEX["US_TECH"], ASSET_INDEX["DEV_INTL"], ASSET_INDEX["REITS"]):
        r_stag[eq_i, us_bond_i] = 0.32
        r_stag[us_bond_i, eq_i] = 0.32
    r_stag = _nearest_spd_correlation(r_stag)

    # 2. CRISIS: severe equity & REITs drawdown, sovereign bonds & gold rally, equity correlation surge
    mu_crisis = base_mu.copy()
    mu_crisis[ASSET_INDEX["US_EQ"]] = -0.280
    mu_crisis[ASSET_INDEX["US_TECH"]] = -0.320
    mu_crisis[ASSET_INDEX["CN_A"]] = -0.300
    mu_crisis[ASSET_INDEX["HK_TECH"]] = -0.360
    mu_crisis[ASSET_INDEX["DEV_INTL"]] = -0.300
    mu_crisis[ASSET_INDEX["US_BOND"]] = 0.160
    mu_crisis[ASSET_INDEX["CN_BOND"]] = 0.072
    mu_crisis[ASSET_INDEX["GOLD"]] = 0.110
    mu_crisis[ASSET_INDEX["REITS"]] = -0.280
    mu_crisis[ASSET_INDEX["CASH"]] = 0.028

    r_crisis = base_r.copy()
    risk_indices = list(EQUITY_INDICES) + [ASSET_INDEX["REITS"]]
    for i in risk_indices:
        for j in risk_indices:
            if i != j:
                r_crisis[i, j] = 0.55 * base_r[i, j] + 0.45 * 1.0
    for eq_i in EQUITY_INDICES:
        r_crisis[eq_i, ASSET_INDEX["US_BOND"]] = -0.42
        r_crisis[ASSET_INDEX["US_BOND"], eq_i] = -0.42
    r_crisis = _nearest_spd_correlation(r_crisis)

    # 3. RECOVERY: strong post-crisis rebound led by equities & tech
    mu_rec = base_mu.copy()
    mu_rec[ASSET_INDEX["US_EQ"]] = 0.250
    mu_rec[ASSET_INDEX["US_TECH"]] = 0.320
    mu_rec[ASSET_INDEX["CN_A"]] = 0.230
    mu_rec[ASSET_INDEX["HK_TECH"]] = 0.300
    mu_rec[ASSET_INDEX["DEV_INTL"]] = 0.210
    mu_rec[ASSET_INDEX["US_BOND"]] = 0.032
    mu_rec[ASSET_INDEX["CN_BOND"]] = 0.028
    mu_rec[ASSET_INDEX["GOLD"]] = 0.045
    mu_rec[ASSET_INDEX["REITS"]] = 0.190
    mu_rec[ASSET_INDEX["CASH"]] = 0.024
    r_rec = base_r.copy()

    # 4. EXPANSION: solved analytically so stationary expected return equals exact CMA EXPECTED_RETURNS
    pi_exp, pi_stag, pi_crisis, pi_rec = STATIONARY_REGIME_PROBS
    mu_exp = (base_mu - (pi_stag * mu_stag + pi_crisis * mu_crisis + pi_rec * mu_rec)) / max(1e-6, pi_exp)
    r_exp = base_r.copy()

    return {
        "EXPANSION": {
            "mu": mu_exp,
            "k_vol": 0.86,
            "corr": r_exp,
            "chol": np.linalg.cholesky(r_exp),
        },
        "STAGFLATION": {
            "mu": mu_stag,
            "k_vol": 1.35,
            "corr": r_stag,
            "chol": np.linalg.cholesky(r_stag),
        },
        "CRISIS": {
            "mu": mu_crisis,
            "k_vol": 1.95,
            "corr": r_crisis,
            "chol": np.linalg.cholesky(r_crisis),
        },
        "RECOVERY": {
            "mu": mu_rec,
            "k_vol": 1.15,
            "corr": r_rec,
            "chol": np.linalg.cholesky(r_rec),
        },
    }


REGIME_PARAMS: Dict[str, Dict[str, Any]] = _build_regime_parameters()


@dataclass
class SimulatedMarketPath:
    seed: int
    horizon_months: int
    date_labels: List[str]
    regimes: List[str]
    returns: np.ndarray  # shape (horizon_months, 10) simple monthly returns
    garch_vols_ann: np.ndarray  # shape (horizon_months, 10) annualized conditional asset vols
    market_vol_ann: List[float]  # equity-weighted annualized conditional market volatility
    regime_breakdown: Dict[str, int]


def _month_date_label(start_year: int, start_month: int, step_idx: int) -> str:
    total_m = (start_year * 12 + (start_month - 1)) + step_idx
    yr = total_m // 12
    mo = (total_m % 12) + 1
    return f"{yr:04d}-{mo:02d}"


def simulate_market_path(
    horizon_months: int = 60,
    seed: int = 202612,
    initial_regime: str = "EXPANSION",
    fat_tail_df: int = 5,
    inject_shock: Optional[Dict[str, Any]] = None,
    start_year: int = 2027,
    start_month: int = 1,
) -> SimulatedMarketPath:
    """
    Simulates a single reproducible multi-asset monthly return path using:
      Markov(4 regimes) + GARCH(1,1) volatility clustering + Correlated Student-t(df) innovations.
    """
    T = max(12, min(180, int(horizon_months)))
    df = max(3, min(30, int(fat_tail_df)))
    init_reg = initial_regime.upper() if initial_regime.upper() in REGIME_INDEX else "EXPANSION"

    rng = np.random.default_rng(int(seed))
    n = len(ASSET_IDS)

    shock_enabled = bool(inject_shock and inject_shock.get("enabled", False))
    shock_start = int(inject_shock.get("stepMonth", 18)) if shock_enabled else -1
    shock_dur = max(1, int(inject_shock.get("durationMonths", 6))) if shock_enabled else 0
    shock_regime = (
        str(inject_shock.get("regime", "CRISIS")).upper()
        if shock_enabled and str(inject_shock.get("regime", "CRISIS")).upper() in REGIME_INDEX
        else "CRISIS"
    )

    regimes: List[str] = []
    date_labels: List[str] = []
    returns = np.zeros((T, n), dtype=np.float64)
    garch_vols_ann = np.zeros((T, n), dtype=np.float64)
    market_vol_ann: List[float] = []

    curr_regime = init_reg
    # Initialize GARCH(1,1) conditional monthly variance h_{i,0}
    k0 = float(REGIME_PARAMS[curr_regime]["k_vol"])
    h = ((k0 * VOLATILITIES) ** 2) / 12.0
    prev_eps_sq = h.copy()

    eq_weights_for_vol = np.array([0.36, 0.24, 0.16, 0.10, 0.14], dtype=np.float64)
    breakdown: Dict[str, int] = {r: 0 for r in REGIMES}

    for step in range(T):
        month_num = step + 1  # 1-indexed
        date_labels.append(_month_date_label(start_year, start_month, step))

        # Step 1: Regime transition (with optional mid-path forced shock injection)
        if shock_enabled and shock_start <= month_num < shock_start + shock_dur:
            curr_regime = shock_regime
        elif shock_enabled and shock_start + shock_dur <= month_num < shock_start + shock_dur + 4:
            # Natural post-shock policy-stimulus recovery phase
            curr_regime = "RECOVERY"
        elif step > 0:
            probs = TRANSITION_MATRIX[REGIME_INDEX[curr_regime]]
            curr_regime = REGIMES[int(rng.choice(len(REGIMES), p=probs))]

        regimes.append(curr_regime)
        breakdown[curr_regime] += 1

        rp = REGIME_PARAMS[curr_regime]
        mu_vec: np.ndarray = rp["mu"]
        k_vol: float = rp["k_vol"]
        chol: np.ndarray = rp["chol"]

        # Step 2: GARCH(1,1) conditional monthly variance update
        target_monthly_var = ((k_vol * VOLATILITIES) ** 2) / 12.0
        omega = (1.0 - GARCH_ALPHA - GARCH_BETA) * target_monthly_var
        h = omega + GARCH_ALPHA * prev_eps_sq + GARCH_BETA * h
        # Keep conditional variance within sensible stability floor/ceiling
        h = np.clip(h, target_monthly_var * 0.25, target_monthly_var * 4.5)
        sigma_m = np.sqrt(h)
        ann_vol_vec = sigma_m * math.sqrt(12.0)
        garch_vols_ann[step, :] = ann_vol_vec

        # Equity-weighted conditional annualized market volatility
        mkt_v = float(np.dot(eq_weights_for_vol, ann_vol_vec[list(EQUITY_INDICES)]))
        market_vol_ann.append(round(mkt_v, 4))

        # Step 3: Correlated unit-variance multivariate Student-t (df) innovation
        z = rng.standard_normal(n)
        corr_z = chol @ z
        chi2 = float(rng.chisquare(df))
        t_scale = math.sqrt((df - 2.0) / max(0.35, chi2))
        eta = t_scale * corr_z

        eps = sigma_m * eta
        r_month = (mu_vec / 12.0) + eps
        # Clamp extreme single-month simple return to physically possible ETF range
        r_month = np.clip(r_month, -0.35, 0.35)
        returns[step, :] = r_month
        prev_eps_sq = np.clip(eps * eps, 0.0, target_monthly_var * 9.0)

    return SimulatedMarketPath(
        seed=int(seed),
        horizon_months=T,
        date_labels=date_labels,
        regimes=regimes,
        returns=returns,
        garch_vols_ann=garch_vols_ann,
        market_vol_ann=market_vol_ann,
        regime_breakdown=breakdown,
    )
