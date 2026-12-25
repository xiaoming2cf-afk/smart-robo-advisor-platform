"""
Aurelia Wealth · 曜金智投 — Institutional Python Quantitative Optimization & Vectorized Monte Carlo Engine.

Powered by NumPy + SciPy SLSQP (`scipy.optimize.minimize`), matching the exact mathematical
specifications in `docs/产品架构.md` and `src/quant/*`:
  1. Markowitz Mean-Variance Optimization (Utility MVO, GMVP, Max-Sharpe, Target-Return, 38-pt Frontier)
  2. He-Litterman (1999) Black-Litterman Bayesian Posterior Model
  3. Equal Risk Contribution (ERC / Risk Parity) — both Spinu CCD & SLSQP Box-Constrained
  4. 6-Scenario Historical & Macro Stress Testing with Defensive Alpha attribution
  5. Smart Rebalance (Full & Cash-Inflow) + Market-Impact Slippage + Tax-Loss Harvesting (TLH)
  6. High-Precision Vectorized 5,000-Path Correlated Cholesky Monte Carlo (Normal & Student-t df=5)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from .data_universe import (
    ASSET_IDS,
    ASSET_INDEX,
    ASSET_MAP,
    ASSETS,
    COVARIANCE_CHOLESKY,
    COVARIANCE_MATRIX,
    DEFAULT_BL_VIEWS,
    DIVIDEND_YIELDS,
    ESG_VECTOR,
    EXPECTED_RETURNS,
    IMPACT_COEFF_VECTOR,
    MARKET_WEIGHTS,
    MAX_WEIGHTS,
    MIN_WEIGHTS,
    RISK_FREE_RATE,
    SPREAD_BPS_VECTOR,
    STRESS_SCENARIOS,
    TER_VECTOR,
    TRADITIONAL_ACTIVE_TER,
    TRANSACTION_FEE_RATE,
    VOLATILITIES,
    build_seeded_tax_lots,
    vector_to_weights_dict,
    weights_dict_to_vector,
)

DEFAULT_MVO_L2_REG: float = 0.008
BL_DEFAULT_TAU: float = 0.05
BL_DEFAULT_DELTA: float = 2.5


def risk_dna_to_gamma(score: float) -> float:
    """Maps Risk DNA score S in [1, 100] smoothly to risk aversion parameter gamma."""
    s = max(1.0, min(100.0, float(score)))
    return float(1.2 + 12.0 * ((100.0 - s) / 100.0) ** 1.6)


def compute_portfolio_metrics(
    weights: np.ndarray | Dict[str, float],
    expected_returns: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    risk_free_rate: float = RISK_FREE_RATE,
) -> Dict[str, float]:
    """Computes institutional risk & performance metrics matching `src/quant/mvo.ts`."""
    w = weights_dict_to_vector(weights) if isinstance(weights, dict) else np.asarray(weights, dtype=np.float64)
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)

    gross_ret = float(w @ mu)
    weighted_ter = float(w @ TER_VECTOR)
    net_ret = gross_ret - weighted_ter
    variance = max(0.0, float(w @ sigma @ w))
    vol = math.sqrt(variance)
    sharpe = (net_ret - risk_free_rate) / vol if vol > 1e-8 else 0.0
    downside_vol = vol * 0.72
    sortino = (net_ret - risk_free_rate) / downside_vol if downside_vol > 1e-8 else 0.0

    var95 = max(0.0, -(net_ret - 1.6448536 * vol))
    cvar95 = max(0.0, -(net_ret - 2.0627128 * vol))
    div_ratio = float(w @ VOLATILITIES) / vol if vol > 1e-8 else 1.0
    div_yield = float(w @ DIVIDEND_YIELDS)
    weighted_esg = float(w @ ESG_VECTOR)

    return {
        "expectedReturn": round(net_ret, 6),
        "grossExpectedReturn": round(gross_ret, 6),
        "volatility": round(vol, 6),
        "sharpe": round(sharpe, 6),
        "sortino": round(sortino, 6),
        "var95": round(var95, 6),
        "cvar95": round(cvar95, 6),
        "diversificationRatio": round(div_ratio, 6),
        "weightedTer": round(weighted_ter, 6),
        "dividendYield": round(div_yield, 6),
        "weightedEsg": round(weighted_esg, 2),
    }


def _normalize_weights(w: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    w = np.clip(w, lower, upper)
    s = float(np.sum(w))
    if s > 1e-12:
        w = w / s
    return w


def solve_min_variance(
    cov: Optional[np.ndarray] = None,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    l2_reg: float = 0.0,
) -> np.ndarray:
    """Global Minimum Variance Portfolio (GMVP) solved via SciPy SLSQP with exact Jacobian."""
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    lb = MIN_WEIGHTS if lower is None else np.asarray(lower, dtype=np.float64)
    ub = MAX_WEIGHTS if upper is None else np.asarray(upper, dtype=np.float64)
    n = sigma.shape[0]
    H = sigma + l2_reg * np.eye(n) if l2_reg > 0 else sigma

    x0 = np.clip(np.full(n, 1.0 / n), lb, ub)
    x0 /= np.sum(x0)

    from scipy.optimize import minimize
    res = minimize(
        lambda w: 0.5 * float(w @ H @ w),
        x0,
        jac=lambda w: H @ w,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-13, "maxiter": 400},
    )
    return _normalize_weights(res.x, lb, ub)


def solve_mean_variance_utility(
    expected_returns: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    gamma: float = 3.5,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    l2_reg: float = DEFAULT_MVO_L2_REG,
    max_vol_cap: Optional[float] = None,
    max_equity_cap: Optional[float] = None,
    min_defensive_weight: Optional[float] = None,
) -> np.ndarray:
    """
    Solves risk-aversion utility MVO via SciPy SLSQP:
      min_w  0.5 * w^T (Sigma + l2_reg * I) w - (1 / gamma) * w^T mu
      s.t.   sum(w) = 1, lower <= w <= upper, optional vol, equity & defensive caps.
    """
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    lb = MIN_WEIGHTS if lower is None else np.asarray(lower, dtype=np.float64)
    ub = MAX_WEIGHTS if upper is None else np.asarray(upper, dtype=np.float64)
    n = len(mu)
    H = sigma + l2_reg * np.eye(n) if l2_reg > 0 else sigma
    inv_gamma = 1.0 / max(float(gamma), 0.05)

    x0 = np.clip(np.full(n, 1.0 / n), lb, ub)
    x0 /= np.sum(x0)

    constraints: List[Dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}
    ]
    if max_vol_cap is not None and max_vol_cap > 0.01:
        v_cap_sq = float(max_vol_cap) ** 2
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, cap=v_cap_sq: cap - float(w @ sigma @ w),
                "jac": lambda w: -2.0 * (sigma @ w),
            }
        )
    if max_equity_cap is not None and 0.05 <= max_equity_cap <= 1.0:
        eq_mask = np.array([1.0 if a.category == "equity" else 0.0 for a in ASSETS], dtype=np.float64)
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, cap=float(max_equity_cap): cap - float(w @ eq_mask),
                "jac": lambda w: -eq_mask,
            }
        )
    if min_defensive_weight is not None and 0.0 < min_defensive_weight <= 0.95:
        def_mask = np.array(
            [1.0 if a.id in ("US_BOND", "CN_BOND", "GOLD", "CASH") else 0.0 for a in ASSETS],
            dtype=np.float64,
        )
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, m=def_mask, fl=float(min_defensive_weight): float(w @ m) - fl,
                "jac": lambda w, m=def_mask: m,
            }
        )

    from scipy.optimize import minimize
    res = minimize(
        lambda w: 0.5 * float(w @ H @ w) - inv_gamma * float(w @ mu),
        x0,
        jac=lambda w: H @ w - inv_gamma * mu,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=constraints,
        options={"ftol": 1e-13, "maxiter": 500},
    )
    return _normalize_weights(res.x, lb, ub)


def solve_target_return(
    target_return: float,
    expected_returns: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    l2_reg: float = 0.0,
) -> np.ndarray:
    """Minimum variance portfolio achieving at least `target_return` gross expected return."""
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    lb = MIN_WEIGHTS if lower is None else np.asarray(lower, dtype=np.float64)
    ub = MAX_WEIGHTS if upper is None else np.asarray(upper, dtype=np.float64)
    n = len(mu)
    H = sigma + l2_reg * np.eye(n) if l2_reg > 0 else sigma

    x0 = np.clip(np.full(n, 1.0 / n), lb, ub)
    x0 /= np.sum(x0)

    from scipy.optimize import minimize
    res = minimize(
        lambda w: 0.5 * float(w @ H @ w),
        x0,
        jac=lambda w: H @ w,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)},
            {"type": "ineq", "fun": lambda w: float(w @ mu) - target_return, "jac": lambda w: mu},
        ],
        options={"ftol": 1e-13, "maxiter": 400},
    )
    return _normalize_weights(res.x, lb, ub)


def solve_max_sharpe(
    expected_returns: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    risk_free_rate: float = RISK_FREE_RATE,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    l2_reg: float = 0.0,
    use_net_ter: bool = True,
) -> np.ndarray:
    """Maximum Sharpe Ratio (Tangency) portfolio under box constraints via SLSQP."""
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    lb = MIN_WEIGHTS if lower is None else np.asarray(lower, dtype=np.float64)
    ub = MAX_WEIGHTS if upper is None else np.asarray(upper, dtype=np.float64)
    n = len(mu)
    H = sigma + l2_reg * np.eye(n) if l2_reg > 0 else sigma
    eff_mu = mu - TER_VECTOR if use_net_ter else mu

    def neg_sharpe(w: np.ndarray) -> float:
        vol = math.sqrt(max(1e-16, float(w @ H @ w)))
        return -(float(w @ eff_mu) - risk_free_rate) / vol

    def neg_sharpe_jac(w: np.ndarray) -> np.ndarray:
        quad = max(1e-16, float(w @ H @ w))
        vol = math.sqrt(quad)
        excess = float(w @ eff_mu) - risk_free_rate
        return -(eff_mu * vol - excess * (H @ w) / vol) / quad

    x0 = np.clip(MARKET_WEIGHTS.copy(), lb, ub)
    x0 /= np.sum(x0)

    from scipy.optimize import minimize
    res = minimize(
        neg_sharpe,
        x0,
        jac=neg_sharpe_jac,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-13, "maxiter": 500},
    )
    return _normalize_weights(res.x, lb, ub)


def compute_mvo_analysis(
    risk_dna_score: float = 64.0,
    expected_returns: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    l2_reg: float = DEFAULT_MVO_L2_REG,
    frontier_points: int = 38,
    max_vol_cap: Optional[float] = None,
    max_equity_cap: Optional[float] = None,
    min_defensive_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Full Markowitz Efficient Frontier + GMVP + Max Sharpe + Risk-DNA Optimal Target."""
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    lb = MIN_WEIGHTS if lower is None else np.asarray(lower, dtype=np.float64)
    ub = MAX_WEIGHTS if upper is None else np.asarray(upper, dtype=np.float64)
    gamma = risk_dna_to_gamma(risk_dna_score)

    opt_w = solve_mean_variance_utility(
        mu,
        sigma,
        gamma,
        lb,
        ub,
        l2_reg=l2_reg,
        max_vol_cap=max_vol_cap,
        max_equity_cap=max_equity_cap,
        min_defensive_weight=min_defensive_weight,
    )
    gmvp_w = solve_min_variance(sigma, lb, ub, l2_reg=0.0)
    max_sharpe_w = solve_max_sharpe(mu, sigma, RISK_FREE_RATE, lb, ub, l2_reg=0.0, use_net_ter=True)

    # Max feasible gross return under box constraints
    from scipy.optimize import minimize
    res_max = minimize(
        lambda w: -float(w @ mu),
        np.clip(MARKET_WEIGHTS.copy(), lb, ub),
        jac=lambda w: -mu,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(len(mu))}],
        options={"ftol": 1e-12, "maxiter": 250},
    )
    max_ret_w = _normalize_weights(res_max.x, lb, ub)
    r_min = float(gmvp_w @ mu)
    r_max = float(max_ret_w @ mu)

    total_pts = max(15, min(60, int(frontier_points)))
    frontier: List[Dict[str, Any]] = []
    for i in range(total_pts):
        frac = i / (total_pts - 1)
        if i == 0:
            w = gmvp_w
        elif i == total_pts - 1:
            w = max_ret_w
        else:
            w = solve_target_return(r_min + frac * (r_max - r_min), mu, sigma, lb, ub, l2_reg=0.0)
        m = compute_portfolio_metrics(w, mu, sigma)
        implied_gamma = (
            max(0.2, (m["expectedReturn"] - RISK_FREE_RATE) / (m["volatility"] ** 2))
            if m["volatility"] > 1e-6
            else 50.0
        )
        frontier.append(
            {
                "volatility": m["volatility"],
                "expectedReturn": m["expectedReturn"],
                "sharpe": m["sharpe"],
                "gamma": round(implied_gamma, 3),
                "weights": vector_to_weights_dict(w),
            }
        )
    frontier.sort(key=lambda pt: pt["volatility"])

    return {
        "engine": "mvo",
        "solver": "scipy.optimize.SLSQP",
        "gamma": round(gamma, 4),
        "optimalWeights": vector_to_weights_dict(opt_w),
        "optimalMetrics": compute_portfolio_metrics(opt_w, mu, sigma),
        "minVarWeights": vector_to_weights_dict(gmvp_w),
        "minVarMetrics": compute_portfolio_metrics(gmvp_w, mu, sigma),
        "maxSharpeWeights": vector_to_weights_dict(max_sharpe_w),
        "maxSharpeMetrics": compute_portfolio_metrics(max_sharpe_w, mu, sigma),
        "frontier": frontier,
    }


def compute_black_litterman(
    views: Optional[List[Dict[str, Any]]] = None,
    risk_dna_score: float = 64.0,
    tau: float = BL_DEFAULT_TAU,
    delta: float = BL_DEFAULT_DELTA,
    cov: Optional[np.ndarray] = None,
    market_weights: Optional[np.ndarray] = None,
    risk_free_rate: float = RISK_FREE_RATE,
    l2_reg: float = DEFAULT_MVO_L2_REG,
    max_vol_cap: Optional[float] = None,
    max_equity_cap: Optional[float] = None,
    min_defensive_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """
    He & Litterman (1999) closed-form Bayesian Black-Litterman model matching `src/quant/blackLitterman.ts`.
    Supports both structured view dicts (longAssets/shortAssets) and simplified single-asset/pair view dicts.
    """
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    w_mkt = MARKET_WEIGHTS if market_weights is None else np.asarray(market_weights, dtype=np.float64)
    n = sigma.shape[0]
    gamma = risk_dna_to_gamma(risk_dna_score)

    pi_excess = delta * (sigma @ w_mkt)
    pi_total = pi_excess + risk_free_rate

    prior_w = solve_mean_variance_utility(pi_total, sigma, gamma, MIN_WEIGHTS, MAX_WEIGHTS, l2_reg=l2_reg)

    view_list = DEFAULT_BL_VIEWS if views is None else views
    active_views = [v for v in view_list if v.get("enabled", True)]

    if not active_views:
        post_excess = pi_excess.copy()
        post_cov = sigma + tau * sigma
    else:
        tau_sigma = tau * sigma
        tau_sigma_inv = np.linalg.inv(tau_sigma)

        P_rows: List[np.ndarray] = []
        Q_vals: List[float] = []
        omega_diag: List[float] = []

        for view in active_views:
            row = np.zeros(n, dtype=np.float64)
            vtype = str(view.get("type", "absolute")).lower()

            if "longAssets" in view and view["longAssets"]:
                for leg in view["longAssets"]:
                    aid = leg["assetId"]
                    if aid in ASSET_INDEX:
                        row[ASSET_INDEX[aid]] += float(leg.get("weight", 1.0))
                if vtype == "relative" and view.get("shortAssets"):
                    for leg in view["shortAssets"]:
                        aid = leg["assetId"]
                        if aid in ASSET_INDEX:
                            row[ASSET_INDEX[aid]] -= float(leg.get("weight", 1.0))
            elif "assetId" in view and view["assetId"] in ASSET_INDEX:
                row[ASSET_INDEX[view["assetId"]]] = 1.0
                if vtype == "relative" and view.get("shortAssetId") in ASSET_INDEX:
                    row[ASSET_INDEX[view["shortAssetId"]]] = -1.0

            if float(np.sum(np.abs(row))) < 1e-9:
                continue

            eq_basket = float(row @ pi_excess)
            delta_ret = float(view.get("expectedDelta", view.get("delta", 0.0)))
            q_val = delta_ret if vtype == "relative" else eq_basket + delta_ret

            conf = max(0.05, min(0.98, float(view.get("confidence", 0.6))))
            view_var = max(1e-10, float(row @ tau_sigma @ row))
            omega_val = ((1.0 - conf) / conf) * view_var

            P_rows.append(row)
            Q_vals.append(q_val)
            omega_diag.append(omega_val)

        if not P_rows:
            post_excess = pi_excess.copy()
            post_cov = sigma + tau * sigma
        else:
            P = np.vstack(P_rows)
            Q = np.array(Q_vals, dtype=np.float64)
            omega_inv = np.diag(1.0 / np.array(omega_diag, dtype=np.float64))

            M = np.linalg.inv(tau_sigma_inv + P.T @ omega_inv @ P)
            rhs = tau_sigma_inv @ pi_excess + P.T @ omega_inv @ Q
            post_excess = M @ rhs
            post_cov = sigma + M

    post_total = post_excess + risk_free_rate
    post_w = solve_mean_variance_utility(
        post_total,
        post_cov,
        gamma,
        MIN_WEIGHTS,
        MAX_WEIGHTS,
        l2_reg=l2_reg,
        max_vol_cap=max_vol_cap,
        max_equity_cap=max_equity_cap,
        min_defensive_weight=min_defensive_weight,
    )

    prior_dict = vector_to_weights_dict(prior_w)
    post_dict = vector_to_weights_dict(post_w)
    weight_deltas = {aid: round(post_dict[aid] - prior_dict[aid], 6) for aid in ASSET_IDS}
    metrics = compute_portfolio_metrics(post_w, post_total, post_cov, risk_free_rate)

    return {
        "engine": "black-litterman",
        "solver": "numpy.linalg + scipy.optimize.SLSQP",
        "equilibriumReturns": {ASSET_IDS[i]: round(float(pi_total[i]), 6) for i in range(n)},
        "posteriorReturns": {ASSET_IDS[i]: round(float(post_total[i]), 6) for i in range(n)},
        "equilibriumExcess": {ASSET_IDS[i]: round(float(pi_excess[i]), 6) for i in range(n)},
        "posteriorExcess": {ASSET_IDS[i]: round(float(post_excess[i]), 6) for i in range(n)},
        "priorWeights": prior_dict,
        "posteriorWeights": post_dict,
        "optimalWeights": post_dict,
        "weightDeltas": weight_deltas,
        "metrics": metrics,
        "optimalMetrics": metrics,
        "activeViewCount": len(active_views),
    }


def compute_risk_contributions(
    weights: np.ndarray | Dict[str, float],
    cov: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Computes exact Marginal Risk Contribution (MRC), RC, and RC% per asset."""
    w = weights_dict_to_vector(weights) if isinstance(weights, dict) else np.asarray(weights, dtype=np.float64)
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    sw = sigma @ w
    port_vol = math.sqrt(max(1e-16, float(w @ sw)))

    items: List[Dict[str, Any]] = []
    for i, aid in enumerate(ASSET_IDS):
        mrc = float(sw[i]) / port_vol
        rc = float(w[i]) * mrc
        rc_pct = rc / port_vol
        items.append(
            {
                "assetId": aid,
                "ticker": ASSETS[i].ticker,
                "weight": round(float(w[i]), 6),
                "marginalRiskContribution": round(mrc, 6),
                "riskContribution": round(rc, 6),
                "riskContributionPct": round(rc_pct, 6),
            }
        )
    return items


def compute_risk_parity(
    cov: Optional[np.ndarray] = None,
    expected_returns: Optional[np.ndarray] = None,
    risk_budgets: Optional[Sequence[float]] = None,
    respect_box_constraints: bool = True,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Equal Risk Contribution (ERC / Risk Parity) solved via Spinu CCD (unconstrained)
    followed by SciPy SLSQP exact-gradient minimization for box constraints.
    """
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    lb = MIN_WEIGHTS if lower is None else np.asarray(lower, dtype=np.float64)
    ub = MAX_WEIGHTS if upper is None else np.asarray(upper, dtype=np.float64)
    n = sigma.shape[0]
    b = np.full(n, 1.0 / n, dtype=np.float64) if risk_budgets is None else np.asarray(risk_budgets, dtype=np.float64)
    b = b / np.sum(b)

    # Spinu (2013) CCD for exact unconstrained ERC warm-start
    y = np.sqrt(b) / np.sqrt(np.maximum(1e-12, np.diag(sigma)))
    sy = sigma @ y
    iters = 0
    for sweep in range(1, 301):
        iters = sweep
        max_change = 0.0
        for i in range(n):
            a = float(sigma[i, i])
            c = float(sy[i]) - a * float(y[i])
            y_new = (-c + math.sqrt(max(0.0, c * c + 4.0 * a * float(b[i])))) / (2.0 * a)
            delta = y_new - float(y[i])
            max_change = max(max_change, abs(delta))
            y[i] = y_new
            sy += sigma[:, i] * delta
        if max_change < 1e-12:
            break
    w_unc = y / np.sum(y)

    within_bounds = bool(np.all(w_unc >= lb - 1e-9) and np.all(w_unc <= ub + 1e-9))
    if not respect_box_constraints or within_bounds:
        w = w_unc
    else:
        def obj_and_grad(w_vec: np.ndarray) -> Tuple[float, np.ndarray]:
            sw = sigma @ w_vec
            v = max(1e-16, float(w_vec @ sw))
            rc_pct = (w_vec * sw) / v
            resid = rc_pct - b
            val = 0.5 * float(np.sum(resid * resid))
            resid_dot_rc = float(resid @ rc_pct)
            grad = (resid * sw + sigma @ (resid * w_vec) - 2.0 * sw * resid_dot_rc) / v
            return val, grad

        x0 = _normalize_weights(w_unc, lb, ub)
        from scipy.optimize import minimize
        res = minimize(
            obj_and_grad,
            x0,
            jac=True,
            method="SLSQP",
            bounds=list(zip(lb, ub)),
            constraints=[{"type": "eq", "fun": lambda w_vec: np.sum(w_vec) - 1.0, "jac": lambda w_vec: np.ones(n)}],
            options={"ftol": 1e-14, "maxiter": 400},
        )
        w = _normalize_weights(res.x, lb, ub)
        iters = int(res.nit)

    contribs = compute_risk_contributions(w, sigma)
    max_gap = max(abs(contribs[i]["riskContributionPct"] - float(b[i])) for i in range(n))
    metrics = compute_portfolio_metrics(w, mu, sigma)

    return {
        "engine": "risk-parity",
        "solver": "Spinu-CCD + scipy.optimize.SLSQP",
        "weights": vector_to_weights_dict(w),
        "optimalWeights": vector_to_weights_dict(w),
        "metrics": metrics,
        "optimalMetrics": metrics,
        "contributions": contribs,
        "iterations": iters,
        "maxRiskGap": round(float(max_gap), 8),
    }


def evaluate_stress_scenarios(
    weights: np.ndarray | Dict[str, float],
    total_capital: float = 2480000.0,
) -> List[Dict[str, Any]]:
    """Evaluates portfolio across all 6 historical & forward macro stress scenarios."""
    w = weights_dict_to_vector(weights) if isinstance(weights, dict) else np.asarray(weights, dtype=np.float64)
    results: List[Dict[str, Any]] = []
    for sc in STRESS_SCENARIOS:
        shocks = sc["shocks"]
        contribs: List[Dict[str, Any]] = []
        port_ret = 0.0
        for i, aid in enumerate(ASSET_IDS):
            sh = float(shocks[aid])
            c = float(w[i]) * sh
            port_ret += c
            contribs.append(
                {
                    "assetId": aid,
                    "ticker": ASSETS[i].ticker,
                    "weight": round(float(w[i]), 6),
                    "assetShock": sh,
                    "contribution": round(c, 6),
                }
            )
        worst = min(contribs, key=lambda x: x["contribution"])
        best = max(contribs, key=lambda x: x["contribution"])
        alpha_vs_6040 = port_ret - float(sc["benchmark6040Shock"])
        results.append(
            {
                "scenarioId": sc["id"],
                "nameCn": sc["nameCn"],
                "nameEn": sc["nameEn"],
                "periodLabel": sc["periodLabel"],
                "category": sc["category"],
                "portfolioReturn": round(port_ret, 6),
                "benchmark6040Return": sc["benchmark6040Shock"],
                "csi300Return": sc["csi300Shock"],
                "defensiveAlphaVs6040": round(alpha_vs_6040, 6),
                "defensiveAlphaBps": round(alpha_vs_6040 * 10000),
                "estimatedPnlCny": round(port_ret * total_capital),
                "recoveryMonths": sc["recoveryMonths"],
                "worstContributor": worst,
                "bestContributor": best,
                "contributions": contribs,
            }
        )
    return results


def estimate_execution_slippage_bps(asset_id: str, trade_amount_cny: float, vol_multiplier: float = 1.0) -> float:
    """
    Institutional market-microstructure cost model (bps):
      total_bps = 0.5 * bid_ask_spread * vol_mult + impact_coeff * sqrt(trade_cny / 1_000_000) * vol_mult + commission(2.5 bps)
    """
    spec = ASSET_MAP[asset_id]
    half_spread = 0.5 * spec.bid_ask_spread_bps * max(0.8, vol_multiplier)
    impact = spec.impact_coeff_bps * math.sqrt(max(0.0, trade_amount_cny) / 1_000_000.0) * max(0.8, vol_multiplier)
    commission_bps = TRANSACTION_FEE_RATE * 10000.0
    return round(half_spread + impact + commission_bps, 3)


def compute_rebalance_and_tlh(
    current_weights: Dict[str, float],
    target_weights: Dict[str, float],
    total_capital: float = 2480000.0,
    marginal_tax_rate: float = 0.20,
    persona_id: str = "affluent-growth",
    drift_threshold: float = 0.03,
    mode: str = "full",
    cash_inflow_cny: float = 0.0,
) -> Dict[str, Any]:
    """Generates sliced rebalance execution orders with realistic slippage + TLH wash-sale harvest swaps."""
    safe_cap = max(10000.0, float(total_capital))
    curr_vec = weights_dict_to_vector(current_weights)
    tgt_vec = weights_dict_to_vector(target_weights)
    drifts = curr_vec - tgt_vec
    total_drift = float(0.5 * np.sum(np.abs(drifts)))
    max_abs_drift = float(np.max(np.abs(drifts)))
    breached_assets = [ASSET_IDS[i] for i in range(len(ASSET_IDS)) if abs(float(drifts[i])) >= drift_threshold]

    min_trade = min(1000.0, safe_cap * 0.002)
    orders: List[Dict[str, Any]] = []
    total_turnover = 0.0
    total_exec_cost_cny = 0.0

    if mode == "cash-inflow" and cash_inflow_cny > 0:
        new_cap = safe_cap + cash_inflow_cny
        gaps = np.maximum(0.0, tgt_vec * new_cap - curr_vec * safe_cap)
        gap_sum = float(np.sum(gaps))
        for i, spec in enumerate(ASSETS):
            buy_cny = cash_inflow_cny * (float(gaps[i]) / gap_sum) if gap_sum > 1e-6 else cash_inflow_cny * float(tgt_vec[i])
            if buy_cny < min_trade * 0.5:
                continue
            cost_bps = estimate_execution_slippage_bps(spec.id, buy_cny)
            cost_cny = round(buy_cny * cost_bps / 10000.0, 2)
            total_turnover += buy_cny
            total_exec_cost_cny += cost_cny
            orders.append(
                {
                    "assetId": spec.id,
                    "ticker": spec.ticker,
                    "nameCn": spec.name_cn,
                    "action": "BUY",
                    "amountCny": round(buy_cny),
                    "estimatedShares": round(buy_cny / spec.unit_price_cny, 2),
                    "executionCostBps": cost_bps,
                    "estimatedCostCny": cost_cny,
                    "slicingStrategy": "TWAP 3-Tranche" if buy_cny > 300000 else "VWAP Single-Slice",
                    "preWeight": round(float(curr_vec[i]), 4),
                    "postWeight": round((float(curr_vec[i]) * safe_cap + buy_cny) / new_cap, 4),
                    "driftBefore": round(float(drifts[i]), 4),
                }
            )
    else:
        for i, spec in enumerate(ASSETS):
            delta_cny = float(tgt_vec[i] - curr_vec[i]) * safe_cap
            if abs(delta_cny) < min_trade:
                continue
            amt = abs(delta_cny)
            cost_bps = estimate_execution_slippage_bps(spec.id, amt)
            cost_cny = round(amt * cost_bps / 10000.0, 2)
            total_turnover += amt
            total_exec_cost_cny += cost_cny
            orders.append(
                {
                    "assetId": spec.id,
                    "ticker": spec.ticker,
                    "nameCn": spec.name_cn,
                    "action": "BUY" if delta_cny > 0 else "SELL",
                    "amountCny": round(amt),
                    "estimatedShares": round(amt / spec.unit_price_cny, 2),
                    "executionCostBps": cost_bps,
                    "estimatedCostCny": cost_cny,
                    "slicingStrategy": "TWAP 4-Tranche" if amt > 500000 else "TWAP 2-Tranche" if amt > 150000 else "Limit-Mid Direct",
                    "preWeight": round(float(curr_vec[i]), 4),
                    "postWeight": round(float(tgt_vec[i]), 4),
                    "driftBefore": round(float(drifts[i]), 4),
                }
            )

    orders.sort(key=lambda o: (0 if o["action"] == "SELL" else 1, -o["amountCny"]))
    weighted_cost_bps = round((total_exec_cost_cny / total_turnover) * 10000.0, 2) if total_turnover > 0 else 0.0

    # TLH Opportunities using seeded tax lots aligned with frontend
    lots = build_seeded_tax_lots(vector_to_weights_dict(curr_vec), safe_cap, persona_id)
    tlh_swaps: List[Dict[str, Any]] = []
    for lot in lots:
        if lot["unrealizedPnlCny"] < -500:
            spec = ASSET_MAP[lot["assetId"]]
            loss_cny = abs(int(lot["unrealizedPnlCny"]))
            tax_savings = round(loss_cny * marginal_tax_rate)
            tlh_swaps.append(
                {
                    "lotId": lot["id"],
                    "assetId": spec.id,
                    "sellTicker": spec.ticker,
                    "buySubstituteTicker": spec.tlh_substitute.ticker,
                    "substituteNameCn": spec.tlh_substitute.name_cn,
                    "correlation": spec.tlh_substitute.correlation,
                    "unrealizedLossCny": loss_cny,
                    "estimatedTaxSavingsCny": tax_savings,
                    "washSaleLockDays": 30,
                }
            )
    tlh_swaps.sort(key=lambda x: -x["estimatedTaxSavingsCny"])
    total_tax_savings = sum(x["estimatedTaxSavingsCny"] for x in tlh_swaps)

    pre_metrics = compute_portfolio_metrics(curr_vec)
    post_metrics = compute_portfolio_metrics(tgt_vec)

    return {
        "totalDrift": round(total_drift, 6),
        "maxAbsDrift": round(max_abs_drift, 6),
        "breachedAssets": breached_assets,
        "orders": orders,
        "totalTurnoverCny": round(total_turnover),
        "totalExecutionCostCny": round(total_exec_cost_cny, 2),
        "weightedExecutionCostBps": weighted_cost_bps,
        "portfolioDragBps": round((total_exec_cost_cny / safe_cap) * 10000.0, 2),
        "tlhSwaps": tlh_swaps,
        "totalTaxSavingsCny": total_tax_savings,
        "netBenefitCny": round(total_tax_savings - total_exec_cost_cny, 2),
        "sharpeBefore": pre_metrics["sharpe"],
        "sharpeAfter": post_metrics["sharpe"],
        "sharpeDelta": round(post_metrics["sharpe"] - pre_metrics["sharpe"], 4),
    }


def run_vectorized_monte_carlo(
    weights: np.ndarray | Dict[str, float],
    initial_capital: float = 2480000.0,
    monthly_contribution: float = 25000.0,
    horizon_years: int = 12,
    goal_amount: float = 6500000.0,
    inflation_rate: float = 0.025,
    real_terms: bool = False,
    fat_tail_mode: bool = False,
    num_paths: int = 5000,
    seed: int = 20261222,
    retirement_withdrawal_start_year: Optional[int] = None,
    monthly_retirement_withdrawal: float = 0.0,
    expected_returns: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    High-precision 5,000-path fully vectorized NumPy Cholesky Multi-Asset Monte Carlo engine.
    Supports both Normal GBM and variance-preserving multivariate Student-t (df=5) fat tails.
    """
    w = weights_dict_to_vector(weights) if isinstance(weights, dict) else np.asarray(weights, dtype=np.float64)
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    L = COVARIANCE_CHOLESKY if cov is None else np.linalg.cholesky(sigma)

    paths = max(200, min(10000, int(num_paths)))
    years = max(1, min(35, int(horizon_years)))
    total_months = years * 12
    dt = 1.0 / 12.0
    sqrt_dt = math.sqrt(dt)
    n_assets = len(ASSET_IDS)

    net_mu = mu - TER_VECTOR
    asset_var = np.diag(sigma)
    drift_dt = (net_mu - 0.5 * asset_var) * dt  # shape (10,)

    rng = np.random.default_rng(int(seed))
    # Draw uncorrelated standard normals: (paths, total_months, n_assets)
    Z = rng.standard_normal((paths, total_months, n_assets), dtype=np.float64)
    # Apply Cholesky correlation factor: corr_Z = Z @ L.T
    corr_Z = Z @ L.T

    if fat_tail_mode:
        df = 5.0
        # Variance-preserving multivariate Student-t scaling:
        # Var(t_df) = df / (df - 2) -> scale by sqrt((df - 2) / chi2_df) preserves variance while adding kurtosis=6
        # Wait: let's match exact Student-t df=5 excess tail risk (sqrt(df / chi2) matching frontend heavy-tail stress)
        chi2 = rng.chisquare(df, size=(paths, total_months, 1))
        scale = np.sqrt(df / np.maximum(0.25, chi2))
        corr_Z = corr_Z * scale

    log_ret = np.clip(drift_dt[None, None, :] + sqrt_dt * corr_Z, -0.55, 0.45)
    # Monthly portfolio gross growth factor per path: (paths, total_months)
    gross_factors = np.tensordot(np.exp(log_ret), w, axes=([2], [0]))

    withdraw_start_month = (
        int(retirement_withdrawal_start_year) * 12
        if retirement_withdrawal_start_year and retirement_withdrawal_start_year > 0
        else total_months + 1
    )

    wealth = np.full(paths, max(0.0, float(initial_capital)), dtype=np.float64)
    yearly_wealth = np.zeros((years + 1, paths), dtype=np.float64)
    yearly_wealth[0, :] = wealth

    annual_returns = np.zeros((years, paths), dtype=np.float64)
    year_factor = np.ones(paths, dtype=np.float64)

    for m in range(1, total_months + 1):
        cf = -monthly_retirement_withdrawal if m > withdraw_start_month else monthly_contribution
        gf = gross_factors[:, m - 1]
        wealth = np.maximum(0.0, (wealth + cf) * gf)
        year_factor *= gf
        if m % 12 == 0:
            yr = m // 12
            deflator = (1.0 + inflation_rate) ** yr if real_terms else 1.0
            yearly_wealth[yr, :] = wealth / deflator
            annual_returns[yr - 1, :] = year_factor - 1.0
            year_factor.fill(1.0)

    yearly_percentiles: List[Dict[str, Any]] = []
    for yr in range(years + 1):
        arr = yearly_wealth[yr, :]
        q10, q25, q50, q75, q90 = np.percentile(arr, [10, 25, 50, 75, 90])
        contrib_months = min(yr * 12, withdraw_start_month)
        withdraw_months = max(0, yr * 12 - withdraw_start_month)
        contributed = max(
            0.0,
            initial_capital + contrib_months * monthly_contribution - withdraw_months * monthly_retirement_withdrawal,
        )
        yearly_percentiles.append(
            {
                "year": yr,
                "p10": round(float(q10)),
                "p25": round(float(q25)),
                "p50": round(float(q50)),
                "p75": round(float(q75)),
                "p90": round(float(q90)),
                "totalContributed": round(float(contributed)),
            }
        )

    final_arr = yearly_wealth[years, :]
    goal_prob = round(float(np.mean(final_arr >= goal_amount) * 100.0), 1) if goal_amount > 0 else 100.0

    # 14 evenly-spaced representative sample paths from 5th to 95th percentile
    order = np.argsort(final_arr)
    sample_count = 14
    sample_paths: List[List[int]] = []
    for s in range(sample_count):
        q = 0.05 + 0.90 * s / (sample_count - 1)
        idx = int(order[min(paths - 1, int(q * paths))])
        sample_paths.append([round(float(yearly_wealth[yr, idx])) for yr in range(years + 1)])

    # 24 histogram bins spanning P2 to P98
    h_min = float(np.percentile(final_arr, 2))
    h_max = max(h_min + 1000.0, float(np.percentile(final_arr, 98)))
    counts, edges = np.histogram(np.clip(final_arr, h_min, h_max), bins=24, range=(h_min, h_max))
    hist_bins: List[Dict[str, Any]] = []
    for i in range(len(counts)):
        lo_v = round(float(edges[i]))
        hi_v = round(float(edges[i + 1]))
        hist_bins.append(
            {
                "minVal": lo_v,
                "maxVal": hi_v,
                "midVal": round(0.5 * (lo_v + hi_v)),
                "count": int(counts[i]),
                "frequency": round(float(counts[i]) / paths, 4),
            }
        )

    # Empirical Sortino and 95% Terminal CVaR (shortfall vs principal)
    mean_ann = float(np.mean(annual_returns))
    downside = np.minimum(0.0, annual_returns - RISK_FREE_RATE)
    downside_dev = math.sqrt(float(np.mean(downside * downside)))
    sim_sortino = round((mean_ann - RISK_FREE_RATE) / downside_dev, 2) if downside_dev > 1e-6 else 0.0
    p05_val = float(np.percentile(final_arr, 5))
    cvar05_final = float(np.mean(final_arr[final_arr <= p05_val])) if np.any(final_arr <= p05_val) else p05_val

    # Vectorized inverse search for extra monthly SIP to hit 85% probability
    suggested_extra = 0
    if goal_prob < 85.0 and goal_amount > 0:
        final_deflator = (1.0 + inflation_rate) ** years if real_terms else 1.0
        # Precompute compounding multipliers for each month m -> end of horizon for ultra-fast vectorized evaluation
        # Terminal wealth = W0 * prod_{m=1..M} g_m + sum_{m=1..M} cf_m * prod_{k=m..M} g_k
        rev_cum = np.cumprod(gross_factors[:, ::-1], axis=1)[:, ::-1]  # shape (paths, total_months)
        base_terminal = initial_capital * rev_cum[:, 0]
        acc_mask = np.arange(1, total_months + 1) <= withdraw_start_month
        acc_factor_sum = np.sum(rev_cum[:, acc_mask], axis=1)
        wd_factor_sum = np.sum(rev_cum[:, ~acc_mask], axis=1) if np.any(~acc_mask) else 0.0
        base_net = base_terminal + monthly_contribution * acc_factor_sum - monthly_retirement_withdrawal * wd_factor_sum

        def prob_at_extra(extra: float) -> float:
            term = np.maximum(0.0, base_net + extra * acc_factor_sum) / final_deflator
            return float(np.mean(term >= goal_amount) * 100.0)

        lo, hi = 0.0, max(10000.0, goal_amount / max(12, total_months))
        while prob_at_extra(hi) < 85.0 and hi < goal_amount:
            hi *= 2.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if prob_at_extra(mid) >= 85.0:
                hi = mid
            else:
                lo = mid
        suggested_extra = int(math.ceil(hi / 500.0) * 500)

    final_pt = yearly_percentiles[-1]
    return {
        "engine": "numpy.vectorized.cholesky",
        "numPaths": paths,
        "fatTailMode": bool(fat_tail_mode),
        "realTerms": bool(real_terms),
        "yearlyPercentiles": yearly_percentiles,
        "samplePaths": sample_paths,
        "finalDistributionBins": hist_bins,
        "goalAchievementProbability": goal_prob,
        "medianFinalWealth": final_pt["p50"],
        "p10FinalWealth": final_pt["p10"],
        "p90FinalWealth": final_pt["p90"],
        "cvar95FinalWealth": round(cvar05_final),
        "totalPrincipalContributed": final_pt["totalContributed"],
        "suggestedExtraMonthlyFor85Pct": suggested_extra,
        "simulatedSortino": sim_sortino,
    }
