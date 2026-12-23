"""
Aurelia SimLab — 4-Regime Markov Switching + GARCH(1,1) Volatility Clustering +
Correlated Multivariate Student-t (df=5) Multi-Asset Market Simulator.

Strictly follows `docs/投顾流程与市场模拟.md` Section 3.1:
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

from dataclasses import dataclass, field
import hashlib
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


# Canonical independent exogenous RNG stream names (never include strategy/arm name!)
RNG_STREAM_NAMES: Tuple[str, ...] = (
    "market_rng",
    "income_rng",
    "life_event_rng",
    "disclosure_rng",
    "settlement_rng",
    "response_rng",
    "model_rng",
)


def derive_stream_seed(
    base_seed: int,
    stream_name: str,
    step: int = 0,
    *,
    household_id: str = "default",
    path_id: str = "p0",
    slot: int = 0,
) -> int:
    """
    Deterministic cross-process cryptographic seed derivation via SHA-256 over
    (base_seed, household_id, path_id, stream_name, step, slot).
    Never uses Python's randomized built-in `hash()`, and excludes policy/arm labels
    so paired counterfactual runs share identical non-market random streams.
    """
    payload = f"{int(base_seed)}|{household_id}|{path_id}|{stream_name}|{int(step)}|{int(slot)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def make_stream_rng(
    base_seed: int,
    stream_name: str,
    step: int = 0,
    *,
    household_id: str = "default",
    path_id: str = "p0",
    slot: int = 0,
) -> np.random.Generator:
    """Creates an isolated NumPy Generator seeded from a SHA-256 stream key."""
    return np.random.default_rng(
        derive_stream_seed(
            base_seed=base_seed,
            stream_name=stream_name,
            step=step,
            household_id=household_id,
            path_id=path_id,
            slot=slot,
        )
    )


def _digest_array_hex(arr: Any) -> str:
    raw = str(arr).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def generate_exogenous_streams(
    horizon_months: int,
    base_seed: int,
    *,
    household_id: str = "default",
    path_id: str = "p0",
    monthly_income_cny: float = 0.0,
    income_shocks: Optional[List[Dict[str, Any]]] = None,
    annual_bonus_month: int = 12,
    annual_bonus_cny: float = 0.0,
    life_event_probability: float = 0.0,
) -> Dict[str, Any]:
    """
    Generates independent paired exogenous streams (`income_rng`, `life_event_rng`,
    `disclosure_rng`, `settlement_rng`, `response_rng`, `model_rng`) completely decoupled
    from market shock toggles. Returns draws plus SHA-256 stream digests.
    """
    T = max(1, int(horizon_months))
    income_draws: List[float] = []
    income_multipliers: List[float] = []
    bonus_amounts: List[float] = []
    life_event_uniforms: List[float] = []
    disclosure_uniforms: List[float] = []
    settlement_delay_uniforms: List[float] = []
    response_uniforms: List[float] = []
    model_uniforms: List[float] = []

    shock_mult_by_month: Dict[int, float] = {}
    for sh in income_shocks or []:
        if not sh.get("enabled", True):
            continue
        start_m = int(sh.get("stepMonth", sh.get("startMonth", sh.get("month", 1))))
        dur = max(1, int(sh.get("durationMonths", 1)))
        mult = float(sh.get("multiplier", 0.0))
        for m in range(start_m, min(T + 1, start_m + dur)):
            shock_mult_by_month[m] = min(shock_mult_by_month.get(m, 1.0), mult)

    for step in range(T):
        month_num = step + 1
        # Independent per-stream, per-step SHA-256 RNGs
        inc_rng = make_stream_rng(base_seed, "income_rng", step, household_id=household_id, path_id=path_id, slot=0)
        life_rng = make_stream_rng(base_seed, "life_event_rng", step, household_id=household_id, path_id=path_id, slot=0)
        disc_rng = make_stream_rng(base_seed, "disclosure_rng", step, household_id=household_id, path_id=path_id, slot=0)
        sett_rng = make_stream_rng(base_seed, "settlement_rng", step, household_id=household_id, path_id=path_id, slot=0)
        resp_rng = make_stream_rng(base_seed, "response_rng", step, household_id=household_id, path_id=path_id, slot=0)
        mod_rng = make_stream_rng(base_seed, "model_rng", step, household_id=household_id, path_id=path_id, slot=0)

        inc_u = float(inc_rng.uniform(0.0, 1.0))
        inc_mult = float(shock_mult_by_month.get(month_num, 1.0))
        income_draws.append(round(inc_u, 12))
        income_multipliers.append(inc_mult)
        # Bonus depends strictly on calendar & income multiplier, NEVER on market regime buttons
        if annual_bonus_cny > 0.0 and ((month_num - 1) % 12 + 1) == annual_bonus_month:
            bonus_amounts.append(round(float(annual_bonus_cny) * inc_mult, 2))
        else:
            bonus_amounts.append(0.0)

        life_event_uniforms.append(round(float(life_rng.uniform(0.0, 1.0)), 12))
        disclosure_uniforms.append(round(float(disc_rng.uniform(0.0, 1.0)), 12))
        settlement_delay_uniforms.append(round(float(sett_rng.uniform(0.0, 1.0)), 12))
        response_uniforms.append(round(float(resp_rng.uniform(0.0, 1.0)), 12))
        model_uniforms.append(round(float(mod_rng.uniform(0.0, 1.0)), 12))

    stream_payloads = {
        "income_rng": {
            "uniforms": income_draws,
            "multipliers": income_multipliers,
            "monthly_income_cny": float(monthly_income_cny),
            "bonus_amounts_cny": bonus_amounts,
        },
        "life_event_rng": {
            "uniforms": life_event_uniforms,
            "trigger_probability": float(life_event_probability),
        },
        "disclosure_rng": {"uniforms": disclosure_uniforms},
        "settlement_rng": {"uniforms": settlement_delay_uniforms},
        "response_rng": {"uniforms": response_uniforms},
        "model_rng": {"uniforms": model_uniforms},
    }
    digests = {name: _digest_array_hex(data) for name, data in stream_payloads.items()}
    return {
        "streams": stream_payloads,
        "digests": digests,
    }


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
    stream_digests: Dict[str, str] = field(default_factory=dict)
    shock_config: Dict[str, Any] = field(default_factory=dict)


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
    *,
    household_id: str = "default",
    path_id: str = "p0",
    scenario_mode: Optional[str] = None,
) -> SimulatedMarketPath:
    """
    Simulates a single reproducible multi-asset monthly return path using:
      Markov(4 regimes) + GARCH(1,1) volatility clustering + Correlated Student-t(df) innovations.

    Uses per-step, per-slot SHA-256 `market_rng` substreams so modifying a single shock step
    NEVER shifts any subsequent step's random slots or any non-market exogenous stream.

    Supports independently toggleable market regimes/shocks WITHOUT forced 4-month recovery:
      - `scenario_mode` / `inject_shock["mode"]`:
          * None / "markov": standard Markov switching
          * "sustained_drawdown": sustained drawdown regime with negative drift override
          * "sideways": low-drift range-bound market
          * "recovery": explicit recovery window
          * "joint": market shock (income disruption handled independently in income_rng!)
      - `inject_shock["recoveryMonths"]`: defaults to 0 (NO forced post-shock recovery!).
    """
    T = max(12, min(180, int(horizon_months)))
    df = max(3, min(30, int(fat_tail_df)))
    init_reg = initial_regime.upper() if initial_regime.upper() in REGIME_INDEX else "EXPANSION"
    n = len(ASSET_IDS)

    shock_cfg = dict(inject_shock or {})
    mode = str(scenario_mode or shock_cfg.get("mode") or "markov").lower()
    shock_enabled = bool(shock_cfg.get("enabled", False))
    shock_start = int(shock_cfg.get("stepMonth", 18)) if shock_enabled else -1
    shock_dur = max(1, int(shock_cfg.get("durationMonths", 6))) if shock_enabled else 0
    # Default 0: NO hardcoded forced 4-month recovery! Callers must explicitly request it.
    recovery_months = max(0, int(shock_cfg.get("recoveryMonths", 0))) if shock_enabled else 0
    shock_regime = (
        str(shock_cfg.get("regime", "CRISIS")).upper()
        if shock_enabled and str(shock_cfg.get("regime", "CRISIS")).upper() in REGIME_INDEX
        else "CRISIS"
    )
    shock_return_shift = float(shock_cfg.get("returnShiftPerMonth", 0.0)) if shock_enabled else 0.0

    regimes: List[str] = []
    date_labels: List[str] = []
    returns = np.zeros((T, n), dtype=np.float64)
    garch_vols_ann = np.zeros((T, n), dtype=np.float64)
    market_vol_ann: List[float] = []

    curr_regime = init_reg
    if mode == "sustained_drawdown":
        curr_regime = "CRISIS"
    elif mode == "recovery":
        curr_regime = "RECOVERY"

    # Initialize GARCH(1,1) conditional monthly variance h_{i,0}
    k0 = float(REGIME_PARAMS[curr_regime]["k_vol"])
    h = ((k0 * VOLATILITIES) ** 2) / 12.0
    prev_eps_sq = h.copy()

    eq_weights_for_vol = np.array([0.36, 0.24, 0.16, 0.10, 0.14], dtype=np.float64)
    breakdown: Dict[str, int] = {r: 0 for r in REGIMES}

    for step in range(T):
        month_num = step + 1  # 1-indexed
        date_labels.append(_month_date_label(start_year, start_month, step))

        # Per-step, per-slot SHA-256 RNGs -> changing step k shock NEVER shifts step k+1 slots!
        reg_rng = make_stream_rng(seed, "market_rng", step, household_id=household_id, path_id=path_id, slot=0)
        z_rng = make_stream_rng(seed, "market_rng", step, household_id=household_id, path_id=path_id, slot=1)
        chi_rng = make_stream_rng(seed, "market_rng", step, household_id=household_id, path_id=path_id, slot=2)

        # Step 1: Regime transition (independent explicit shock window, NO forced 4-month recovery)
        if mode == "sustained_drawdown":
            curr_regime = "CRISIS"
        elif mode == "sideways":
            curr_regime = "EXPANSION"
        elif mode == "recovery":
            curr_regime = "RECOVERY"
        elif shock_enabled and shock_start <= month_num < shock_start + shock_dur:
            curr_regime = shock_regime
        elif (
            shock_enabled
            and recovery_months > 0
            and shock_start + shock_dur <= month_num < shock_start + shock_dur + recovery_months
        ):
            # Only entered when caller explicitly sets recoveryMonths > 0
            curr_regime = "RECOVERY"
        elif step > 0:
            probs = TRANSITION_MATRIX[REGIME_INDEX[curr_regime]]
            curr_regime = REGIMES[int(reg_rng.choice(len(REGIMES), p=probs))]

        regimes.append(curr_regime)
        breakdown[curr_regime] += 1

        rp = REGIME_PARAMS[curr_regime]
        mu_vec: np.ndarray = rp["mu"].copy()
        k_vol: float = float(rp["k_vol"])
        chol: np.ndarray = rp["chol"]

        if mode == "sideways":
            # Range-bound market: near-zero drift for risky assets, moderate vol
            mu_vec = np.zeros(n, dtype=np.float64)
            mu_vec[ASSET_INDEX["CASH"]] = float(rp["mu"][ASSET_INDEX["CASH"]])
            k_vol = 0.65
        elif mode == "sustained_drawdown":
            # Ensure equities sustain downward drift throughout the scenario
            for eq_i in EQUITY_INDICES:
                mu_vec[eq_i] = min(float(mu_vec[eq_i]), -0.24)
        if shock_enabled and shock_start <= month_num < shock_start + shock_dur and abs(shock_return_shift) > 0.0:
            for eq_i in EQUITY_INDICES:
                mu_vec[eq_i] += shock_return_shift * 12.0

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
        z = z_rng.standard_normal(n)
        corr_z = chol @ z
        chi2 = float(chi_rng.chisquare(df))
        t_scale = math.sqrt((df - 2.0) / max(0.35, chi2))
        eta = t_scale * corr_z

        eps = sigma_m * eta
        r_month = (mu_vec / 12.0) + eps
        # Clamp extreme single-month simple return to physically possible ETF range
        r_month = np.clip(r_month, -0.35, 0.35)
        returns[step, :] = r_month
        prev_eps_sq = np.clip(eps * eps, 0.0, target_monthly_var * 9.0)

    market_digest = _digest_array_hex(np.round(returns, 12).tolist())
    return SimulatedMarketPath(
        seed=int(seed),
        horizon_months=T,
        date_labels=date_labels,
        regimes=regimes,
        returns=returns,
        garch_vols_ann=garch_vols_ann,
        market_vol_ann=market_vol_ann,
        regime_breakdown=breakdown,
        stream_digests={"market_rng": market_digest},
        shock_config={
            "mode": mode,
            "enabled": shock_enabled,
            "stepMonth": shock_start,
            "durationMonths": shock_dur,
            "regime": shock_regime,
            "recoveryMonths": recovery_months,
            "returnShiftPerMonth": shock_return_shift,
        },
    )
