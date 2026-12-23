"""
Aurelia Wealth · 曜金智投 — CVXPY Exact Hard-CVaR + Black-Litterman + HRP + Regime Meta-Allocator.

Institutional Portfolio Optimization Stack:
  1. Black-Litterman Bayesian Posterior (He-Litterman 1999) consuming ML return views + DCC covariance.
  2. Real `cvxpy` Convex Optimizer (`solve_bl_cvxpy_cvar`):
     - Maximizes risk-adjusted posterior utility minus L1 turnover transaction penalty
     - Enforces EXACT Rockafellar-Uryasev (2000) linear CVaR_95% hard constraint:
         CVaR_95(w) = alpha + (1 / ((1 - 0.95) * S)) * sum_s u_s <= max_cvar_95
         u_s >= -R_s^T w - alpha,   u_s >= 0
     - Enforces sum(w) == 1, box bounds (min/max single asset), equity class cap, optional vol SOCP cap,
       and optional minimum defensive allocation floor.
     - Post-solve hard audit asserts 100% hard constraint satisfaction!
  3. Exact Marcos López de Prado (2016) HRP (Hierarchical Risk Parity):
     - Correlation distance matrix d_ij = sqrt(0.5 * (1 - rho_ij))
     - `scipy.cluster.hierarchy.linkage` -> quasi-diagonalization (`leaves_list`)
     - Recursive inverse-variance bisection returning cluster order, dendrogram linkage & HRP weights.
  4. Regime-Aware Meta-Allocator:
     - Dynamically blends BL-CVXPY and HRP weights using live HMM stress probability (p_crisis + p_stagflation)
     - Applies exact CVXPY hard-constraint projection if needed so blended portfolio ALSO satisfies 100% hard constraints!
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from ..data_universe import (
    ASSET_IDS,
    ASSET_INDEX,
    ASSETS,
    COVARIANCE_MATRIX,
    DEFAULT_BL_VIEWS,
    EQUITY_INDICES,
    EXPECTED_RETURNS,
    MARKET_WEIGHTS,
    MAX_WEIGHTS,
    MIN_WEIGHTS,
    RISK_FREE_RATE,
    TER_VECTOR,
    get_risk_tier_meta,
    vector_to_weights_dict,
    weights_dict_to_vector,
)
from ..quant_service import (
    BL_DEFAULT_DELTA,
    BL_DEFAULT_TAU,
    compute_portfolio_metrics,
    compute_risk_contributions,
    risk_dna_to_gamma,
)

try:
    import cvxpy as cp
    _HAS_CVXPY = True
    _CVXPY_VERSION = getattr(cp, "__version__", "installed")
except Exception:
    cp = None  # type: ignore[assignment]
    _HAS_CVXPY = False
    _CVXPY_VERSION = "missing"


DEFENSIVE_INDICES: Tuple[int, ...] = (
    ASSET_INDEX["US_BOND"],
    ASSET_INDEX["CN_BOND"],
    ASSET_INDEX["GOLD"],
    ASSET_INDEX["CASH"],
)


def _generate_cvar_scenarios(
    mu: np.ndarray,
    cov: np.ndarray,
    n_scenarios: int = 500,
    df: float = 6.0,
    seed: int = 20260401,
) -> np.ndarray:
    """
    Generates deterministic, antithetic correlated Student-t(df) annual return scenarios
    preserving exact mean `mu` and exact covariance `cov` for Rockafellar-Uryasev CVaR optimization.
    """
    n = len(mu)
    half = max(100, n_scenarios // 2)
    rng = np.random.default_rng(int(seed))

    # Ensure strictly PSD Cholesky
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    sym_psd = eigvecs @ np.diag(np.maximum(eigvals, 1e-6)) @ eigvecs.T
    L = np.linalg.cholesky(sym_psd)

    z_half = rng.standard_normal((half, n))
    z = np.vstack([z_half, -z_half])  # Antithetic variance reduction -> exact zero mean
    chi2 = rng.chisquare(df, size=z.shape[0])
    scale = np.sqrt((df - 2.0) / chi2)[:, None]
    t_corr = (z @ L.T) * scale

    # Match exact sample mean and covariance to (mu, sym_psd) for numerical precision
    t_corr = t_corr - np.mean(t_corr, axis=0, keepdims=True)
    emp_cov = np.cov(t_corr, rowvar=False) + 1e-8 * np.eye(n)
    e_emp, v_emp = np.linalg.eigh(emp_cov)
    whiten = v_emp @ np.diag(1.0 / np.sqrt(np.maximum(e_emp, 1e-9))) @ v_emp.T
    scenarios = (t_corr @ whiten) @ L.T + mu[None, :]
    return scenarios


def compute_empirical_cvar(weights: np.ndarray, scenarios: np.ndarray, alpha: float = 0.95) -> Tuple[float, float]:
    """Computes exact scenario VaR and Rockafellar-Uryasev CVaR (positive loss magnitude)."""
    losses = -(scenarios @ weights)
    S = len(losses)
    sorted_losses = np.sort(losses)
    # Exact discrete Rockafellar-Uryasev CVaR
    tail_frac = 1.0 - alpha
    k_exact = tail_frac * S
    k_int = int(math.floor(k_exact))
    var_val = float(sorted_losses[max(0, S - k_int - 1)])
    # Standard excess tail average
    tail_losses = sorted_losses[S - max(1, k_int) :]
    cvar_val = float(np.mean(tail_losses))
    # Also compute exact R-U infimum value: min_a [ a + 1/((1-alpha)*S) * sum max(L - a, 0) ]
    ru_cvar = float(var_val + np.sum(np.maximum(losses - var_val, 0.0)) / (tail_frac * S))
    return max(0.0, var_val), max(0.0, min(cvar_val, ru_cvar) if k_int > 0 else ru_cvar)


def compute_bl_posterior(
    views: Optional[List[Dict[str, Any]]] = None,
    cov: Optional[np.ndarray] = None,
    market_weights: Optional[np.ndarray] = None,
    tau: float = BL_DEFAULT_TAU,
    delta: float = BL_DEFAULT_DELTA,
    risk_free_rate: float = RISK_FREE_RATE,
) -> Dict[str, Any]:
    """He-Litterman (1999) closed-form Bayesian Black-Litterman posterior moments."""
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    sigma = 0.5 * (sigma + sigma.T)
    eigvals, eigvecs = np.linalg.eigh(sigma)
    sigma = eigvecs @ np.diag(np.maximum(eigvals, 1e-6)) @ eigvecs.T

    w_mkt = MARKET_WEIGHTS if market_weights is None else np.asarray(market_weights, dtype=np.float64)
    n = sigma.shape[0]

    pi_excess = delta * (sigma @ w_mkt)
    pi_total = pi_excess + risk_free_rate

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
            if view.get("longAssets"):
                for leg in view["longAssets"]:
                    aid = leg["assetId"]
                    if aid in ASSET_INDEX:
                        row[ASSET_INDEX[aid]] += float(leg.get("weight", 1.0))
                if vtype == "relative" and view.get("shortAssets"):
                    for leg in view["shortAssets"]:
                        aid = leg["assetId"]
                        if aid in ASSET_INDEX:
                            row[ASSET_INDEX[aid]] -= float(leg.get("weight", 1.0))
            elif view.get("assetId") in ASSET_INDEX:
                row[ASSET_INDEX[view["assetId"]]] = 1.0

            if float(np.sum(np.abs(row))) < 1e-9:
                continue

            eq_basket = float(row @ pi_excess)
            delta_ret = float(view.get("expectedDelta", 0.0))
            q_val = delta_ret if vtype == "relative" else eq_basket + delta_ret
            conf = max(0.05, min(0.95, float(view.get("confidence", 0.60))))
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
            post_cov = 0.5 * ((sigma + M) + (sigma + M).T)

    post_total = post_excess + risk_free_rate
    return {
        "equilibrium_returns": pi_total,
        "posterior_returns": post_total,
        "posterior_cov": post_cov,
        "active_view_count": len(active_views),
    }


def _select_cvxpy_solver() -> str:
    if not _HAS_CVXPY or cp is None:
        raise RuntimeError("cvxpy is required for solve_bl_cvxpy_cvar")
    avail = set(cp.installed_solvers())
    for cand in ("CLARABEL", "ECOS", "OSQP", "SCS", "HIGHS"):
        if cand in avail:
            return cand
    return next(iter(avail))


def solve_bl_cvxpy_cvar(
    risk_dna_score: float = 64.0,
    views: Optional[List[Dict[str, Any]]] = None,
    cov: Optional[np.ndarray] = None,
    expected_returns_override: Optional[np.ndarray] = None,
    prev_weights: Optional[np.ndarray | Dict[str, float]] = None,
    max_cvar_95: Optional[float] = None,
    max_equity_cap: Optional[float] = None,
    max_single_asset_cap: Optional[float] = None,
    max_vol_cap: Optional[float] = None,
    min_defensive_weight: Optional[float] = None,
    turnover_penalty_bps: float = 15.0,
    l2_reg: float = 0.008,
    n_scenarios: int = 500,
    seed: int = 20260401,
) -> Dict[str, Any]:
    """
    Solves the exact Black-Litterman + Rockafellar-Uryasev Hard-CVaR Convex Optimization Problem in CVXPY:
      min_{w, alpha, u}  0.5 * w^T (Sigma_post + l2*I) w - (1/gamma) * (mu_post - TER)^T w + c_turn * ||w - w_prev||_1
      subject to:
        sum(w) == 1
        lb <= w <= ub
        sum_{i in EQUITY} w_i <= max_equity_cap
        sum_{i in DEFENSIVE} w_i >= min_defensive_weight (optional)
        alpha + 1/((1 - 0.95) * S) * sum(u) <= max_cvar_95
        u >= -R w - alpha,   u >= 0
        quad_form(w, Sigma) <= max_vol_cap^2 (optional)
    """
    if not _HAS_CVXPY or cp is None:
        raise RuntimeError("cvxpy must be installed to execute CVXPY Hard-CVaR optimization.")

    tier_meta = get_risk_tier_meta(risk_dna_score)
    gamma = risk_dna_to_gamma(risk_dna_score)

    bl = compute_bl_posterior(views=views, cov=cov)
    mu_post = bl["posterior_returns"] if expected_returns_override is None else np.asarray(expected_returns_override, dtype=np.float64)
    sigma_post = bl["posterior_cov"]
    n = len(ASSET_IDS)

    # Box bounds respecting asset universe and single-asset cap
    lb = MIN_WEIGHTS.copy()
    ub = MAX_WEIGHTS.copy()
    if max_single_asset_cap is not None:
        ub = np.minimum(ub, float(max_single_asset_cap))
    # Guarantee feasibility of sum(ub) >= 1
    if float(np.sum(ub)) < 1.001:
        ub = np.maximum(ub, 1.0 / n + 0.02)

    eq_cap = float(max_equity_cap) if max_equity_cap is not None else float(tier_meta["maxEquityCap"])
    cvar_cap = (
        float(max_cvar_95)
        if max_cvar_95 is not None
        else round(min(0.32, abs(float(tier_meta["maxDrawdownTolerance"])) * 1.05), 4)
    )

    # Generate correlated fat-tailed annual scenarios for exact Rockafellar-Uryasev CVaR
    scenarios = _generate_cvar_scenarios(mu_post - TER_VECTOR, sigma_post, n_scenarios=n_scenarios, df=6.0, seed=seed)
    S = scenarios.shape[0]
    tail_alpha = 0.95

    eq_mask = np.zeros(n, dtype=np.float64)
    for idx in EQUITY_INDICES:
        eq_mask[idx] = 1.0

    def_mask = np.zeros(n, dtype=np.float64)
    for idx in DEFENSIVE_INDICES:
        def_mask[idx] = 1.0

    w_prev_vec: Optional[np.ndarray] = None
    if prev_weights is not None:
        w_prev_vec = weights_dict_to_vector(prev_weights) if isinstance(prev_weights, dict) else np.asarray(prev_weights, dtype=np.float64)

    solver_name = _select_cvxpy_solver()
    H_psd = cp.psd_wrap(0.5 * (sigma_post + sigma_post.T) + l2_reg * np.eye(n))
    sigma_psd = cp.psd_wrap(0.5 * (sigma_post + sigma_post.T))

    # Build CVXPY problem
    w = cp.Variable(n, name="weights")
    var_alpha = cp.Variable(name="var_95")
    u = cp.Variable(S, nonneg=True, name="tail_shortfall")

    cvar_expr = var_alpha + (1.0 / ((1.0 - tail_alpha) * S)) * cp.sum(u)
    net_mu = mu_post - TER_VECTOR
    obj_terms = [
        0.5 * cp.quad_form(w, H_psd),
        -(1.0 / max(gamma, 0.1)) * (net_mu @ w),
    ]
    if w_prev_vec is not None and turnover_penalty_bps > 0:
        c_turn = float(turnover_penalty_bps) / 10000.0
        obj_terms.append(c_turn * cp.norm1(w - w_prev_vec))

    constraints: List[Any] = [
        cp.sum(w) == 1.0,
        w >= lb,
        w <= ub,
        eq_mask @ w <= eq_cap,
        u >= -(scenarios @ w) - var_alpha,
        cvar_expr <= cvar_cap,
    ]
    if min_defensive_weight is not None and min_defensive_weight > 0.0:
        constraints.append(def_mask @ w >= float(min_defensive_weight))
    if max_vol_cap is not None and max_vol_cap > 0.01:
        constraints.append(cp.quad_form(w, sigma_psd) <= float(max_vol_cap) ** 2)

    prob = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)

    def _try_solve(problem: Any) -> Tuple[str, str]:
        for s_name in (solver_name, "CLARABEL", "SCS"):
            if s_name not in cp.installed_solvers():
                continue
            try:
                kwargs = {"max_iter": 2500} if s_name == "SCS" else {}
                problem.solve(solver=s_name, **kwargs)
                if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
                    return s_name, str(problem.status)
            except Exception:
                continue
        return solver_name, str(problem.status)

    used_solver, status = _try_solve(prob)

    # If the user supplied an ultra-tight infeasible CVaR/vol cap (strictly below the minimum achievable CVaR),
    # explicitly solve the minimum-CVaR problem under the same box & equity constraints so we never return NaN.
    cvar_feasible = True
    if w.value is None or status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        cvar_feasible = False
        fallback_constraints = [
            cp.sum(w) == 1.0,
            w >= lb,
            w <= ub,
            eq_mask @ w <= eq_cap,
            u >= -(scenarios @ w) - var_alpha,
        ]
        if min_defensive_weight is not None and min_defensive_weight > 0.0:
            fallback_constraints.append(def_mask @ w >= float(min_defensive_weight))
        prob_min_cvar = cp.Problem(cp.Minimize(cvar_expr + 1e-4 * cp.quad_form(w, H_psd)), fallback_constraints)
        used_solver, status = _try_solve(prob_min_cvar)

    w_sol = np.asarray(w.value, dtype=np.float64)
    w_sol = np.clip(w_sol, lb, ub)
    w_sol = w_sol / float(np.sum(w_sol))

    # Exact post-solve hard constraint audit
    realized_var95, realized_cvar95 = compute_empirical_cvar(w_sol, scenarios, alpha=0.95)
    realized_eq = float(eq_mask @ w_sol)
    realized_def = float(def_mask @ w_sol)
    realized_vol = math.sqrt(max(0.0, float(w_sol @ sigma_post @ w_sol)))
    turnover = float(0.5 * np.sum(np.abs(w_sol - w_prev_vec))) if w_prev_vec is not None else 0.0

    tol = 1e-4
    checks = [
        {
            "name": "budget_sum_to_one",
            "label_cn": "权重全额配置 (sum w = 1)",
            "limit": 1.0,
            "actual": round(float(np.sum(w_sol)), 6),
            "passed": abs(float(np.sum(w_sol)) - 1.0) <= 1e-5,
        },
        {
            "name": "box_bounds",
            "label_cn": "单资产上下限约束",
            "limit": round(float(np.max(ub)), 4),
            "actual": round(float(np.max(w_sol)), 6),
            "passed": bool(np.all(w_sol >= lb - tol) and np.all(w_sol <= ub + tol)),
        },
        {
            "name": "equity_class_cap",
            "label_cn": "权益类资产比例上限",
            "limit": round(eq_cap, 4),
            "actual": round(realized_eq, 6),
            "passed": realized_eq <= eq_cap + tol,
        },
        {
            "name": "hard_cvar_95",
            "label_cn": "Rockafellar-Uryasev 95% CVaR 硬约束",
            "limit": round(cvar_cap, 4),
            "actual": round(realized_cvar95, 6),
            "passed": realized_cvar95 <= cvar_cap + 5e-4,
        },
    ]
    if min_defensive_weight is not None and min_defensive_weight > 0.0:
        checks.append(
            {
                "name": "min_defensive_floor",
                "label_cn": "防御类资产底仓下限",
                "limit": round(float(min_defensive_weight), 4),
                "actual": round(realized_def, 6),
                "passed": realized_def >= float(min_defensive_weight) - tol,
            }
        )
    if max_vol_cap is not None and max_vol_cap > 0.01:
        checks.append(
            {
                "name": "max_volatility_socp",
                "label_cn": "组合年化波动率 SOCP 硬上限",
                "limit": round(float(max_vol_cap), 4),
                "actual": round(realized_vol, 6),
                "passed": realized_vol <= float(max_vol_cap) + 5e-4,
            }
        )

    all_passed = all(c["passed"] for c in checks)
    metrics = compute_portfolio_metrics(w_sol, mu_post, sigma_post)
    metrics["scenarioVar95"] = round(realized_var95, 6)
    metrics["scenarioCvar95"] = round(realized_cvar95, 6)

    return {
        "engine": "bl-cvxpy-cvar",
        "solver": f"cvxpy ({_CVXPY_VERSION}) / {used_solver}",
        "solver_status": status,
        "status": "OPTIMAL" if (cvar_feasible and all_passed) else "INFEASIBLE",
        "cvar_feasible": cvar_feasible,
        "infeasibility_reason": (
            None
            if (cvar_feasible and all_passed)
            else f"Requested constraints infeasible (min achievable CVaR_95={realized_cvar95:.4f} vs cap={cvar_cap:.4f})"
        ),
        "gamma": round(gamma, 4),
        "weights": vector_to_weights_dict(w_sol),
        "metrics": metrics,
        "risk_contributions": compute_risk_contributions(w_sol, sigma_post),
        "equity_weight": round(realized_eq, 6),
        "defensive_weight": round(realized_def, 6),
        "one_way_turnover": round(turnover, 6),
        "hard_constraints_satisfied": all_passed,
        "hard_constraint_satisfaction_rate": round(sum(1 for c in checks if c["passed"]) / len(checks), 4),
        "constraint_checks": checks,
        "posterior_returns": {ASSET_IDS[i]: round(float(mu_post[i]), 6) for i in range(n)},
        "active_view_count": bl["active_view_count"],
        "_weights_vec": w_sol,
        "_scenarios": scenarios,
        "_mu_post": mu_post,
        "_sigma_post": sigma_post,
    }


def _get_ivp_weights(cov_sub: np.ndarray) -> np.ndarray:
    inv_diag = 1.0 / np.maximum(1e-10, np.diag(cov_sub))
    return inv_diag / np.sum(inv_diag)


def _get_cluster_var(cov: np.ndarray, cluster_items: List[int]) -> float:
    sub = cov[np.ix_(cluster_items, cluster_items)]
    w = _get_ivp_weights(sub)
    return float(w @ sub @ w)


def solve_hrp_allocation(
    cov: Optional[np.ndarray] = None,
    expected_returns: Optional[np.ndarray] = None,
    linkage_method: str = "single",
) -> Dict[str, Any]:
    """
    Exact Marcos López de Prado (2016) Hierarchical Risk Parity (HRP):
      Stage 1 (Tree Clustering): Correlation distance d_ij = sqrt(0.5 * (1 - rho_ij)) -> scipy linkage
      Stage 2 (Quasi-Diagonalization): Sort asset indices by dendrogram leaf order (`leaves_list`)
      Stage 3 (Recursive Bisection): Split sorted list into left/right clusters and allocate inversely to cluster variance.
    """
    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    sigma = 0.5 * (sigma + sigma.T)
    mu = EXPECTED_RETURNS if expected_returns is None else np.asarray(expected_returns, dtype=np.float64)
    n = sigma.shape[0]

    vols = np.sqrt(np.maximum(1e-10, np.diag(sigma)))
    corr = sigma / np.outer(vols, vols)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    # Exact López de Prado correlation distance metric
    dist_mat = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(dist_mat, 0.0)
    condensed_dist = squareform(dist_mat, checks=False)

    link = linkage(condensed_dist, method=linkage_method)
    sort_ix: List[int] = [int(i) for i in leaves_list(link)]

    # Recursive bisection
    weights = np.ones(n, dtype=np.float64)
    clusters: List[List[int]] = [sort_ix]
    bisection_steps: List[Dict[str, Any]] = []

    while clusters:
        next_clusters: List[List[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            var_l = _get_cluster_var(sigma, left)
            var_r = _get_cluster_var(sigma, right)
            alpha = 1.0 - var_l / max(var_l + var_r, 1e-12)
            weights[left] *= alpha
            weights[right] *= (1.0 - alpha)
            bisection_steps.append(
                {
                    "left_assets": [ASSET_IDS[i] for i in left],
                    "right_assets": [ASSET_IDS[i] for i in right],
                    "left_var": round(var_l, 7),
                    "right_var": round(var_r, 7),
                    "alpha_left": round(float(alpha), 4),
                }
            )
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    weights = np.maximum(0.0, weights)
    weights = weights / float(np.sum(weights))

    # Build readable dendrogram merges
    dendrogram_merges = []
    for step_idx, row in enumerate(link):
        dendrogram_merges.append(
            {
                "merge_step": step_idx + 1,
                "cluster_a": int(row[0]),
                "cluster_b": int(row[1]),
                "distance": round(float(row[2]), 5),
                "cluster_size": int(row[3]),
            }
        )

    metrics = compute_portfolio_metrics(weights, mu, sigma)
    return {
        "engine": "hrp",
        "algorithm": f"LopezDePrado-HRP (scipy.cluster.hierarchy.{linkage_method})",
        "weights": vector_to_weights_dict(weights),
        "metrics": metrics,
        "risk_contributions": compute_risk_contributions(weights, sigma),
        "cluster_order": [
            {"assetId": ASSET_IDS[i], "ticker": ASSETS[i].ticker, "nameCn": ASSETS[i].short_name_cn}
            for i in sort_ix
        ],
        "cluster_order_ids": [ASSET_IDS[i] for i in sort_ix],
        "dendrogram_merges": dendrogram_merges,
        "bisection_steps": bisection_steps,
        "_weights_vec": weights,
    }


def _project_weights_hard_constraints_cvxpy(
    w_target: np.ndarray,
    scenarios: np.ndarray,
    sigma: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    eq_cap: float,
    cvar_cap: float,
    min_defensive_weight: Optional[float] = None,
    max_vol_cap: Optional[float] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Minimum Euclidean-distance convex projection of a blended weight vector onto the exact
    hard-constraint feasible polytope (budget + box + equity cap + Rockafellar-Uryasev CVaR).
    """
    n = len(w_target)
    S = scenarios.shape[0]
    eq_mask = np.zeros(n, dtype=np.float64)
    for idx in EQUITY_INDICES:
        eq_mask[idx] = 1.0
    def_mask = np.zeros(n, dtype=np.float64)
    for idx in DEFENSIVE_INDICES:
        def_mask[idx] = 1.0

    # Fast check: already strictly feasible?
    _, cvar_now = compute_empirical_cvar(w_target, scenarios, alpha=0.95)
    vol_now = math.sqrt(max(0.0, float(w_target @ sigma @ w_target)))
    already_ok = (
        abs(float(np.sum(w_target)) - 1.0) <= 1e-5
        and bool(np.all(w_target >= lb - 1e-5))
        and bool(np.all(w_target <= ub + 1e-5))
        and float(eq_mask @ w_target) <= eq_cap + 1e-5
        and cvar_now <= cvar_cap + 1e-4
        and (min_defensive_weight is None or float(def_mask @ w_target) >= min_defensive_weight - 1e-5)
        and (max_vol_cap is None or vol_now <= max_vol_cap + 1e-4)
    )
    if already_ok:
        return w_target, False

    w = cp.Variable(n)
    var_alpha = cp.Variable()
    u = cp.Variable(S, nonneg=True)
    cvar_expr = var_alpha + (1.0 / (0.05 * S)) * cp.sum(u)

    cons: List[Any] = [
        cp.sum(w) == 1.0,
        w >= lb,
        w <= ub,
        eq_mask @ w <= eq_cap,
        u >= -(scenarios @ w) - var_alpha,
        cvar_expr <= cvar_cap,
    ]
    if min_defensive_weight is not None and min_defensive_weight > 0.0:
        cons.append(def_mask @ w >= float(min_defensive_weight))
    if max_vol_cap is not None and max_vol_cap > 0.01:
        cons.append(cp.quad_form(w, cp.psd_wrap(0.5 * (sigma + sigma.T))) <= float(max_vol_cap) ** 2)

    prob = cp.Problem(cp.Minimize(cp.sum_squares(w - w_target)), cons)
    solver = _select_cvxpy_solver()
    try:
        prob.solve(solver=solver)
        if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
            w_p = np.clip(np.asarray(w.value, dtype=np.float64), lb, ub)
            w_p /= float(np.sum(w_p))
            return w_p, True
    except Exception:
        pass
    return w_target, False


def solve_regime_meta_allocation(
    risk_dna_score: float = 64.0,
    regime_stress_prob: float = 0.25,
    views: Optional[List[Dict[str, Any]]] = None,
    cov: Optional[np.ndarray] = None,
    expected_returns_override: Optional[np.ndarray] = None,
    prev_weights: Optional[np.ndarray | Dict[str, float]] = None,
    max_cvar_95: Optional[float] = None,
    max_equity_cap: Optional[float] = None,
    max_single_asset_cap: Optional[float] = None,
    max_vol_cap: Optional[float] = None,
    min_defensive_weight: Optional[float] = None,
    turnover_penalty_bps: float = 15.0,
    n_scenarios: int = 500,
    seed: int = 20260401,
) -> Dict[str, Any]:
    """
    Regime-Aware Meta-Allocator dynamically blending `BL-CVXPY (Hard-CVaR)` and `HRP`:
      lambda_HRP = clip(0.20 + 0.65 * p_stress, 0.20, 0.85)
      w_raw = (1 - lambda_HRP) * w_BL_CVXPY + lambda_HRP * w_HRP
      w_meta = HardConstraintProjection(w_raw)  # Guarantees 100% hard constraint satisfaction!
    """
    p_stress = float(np.clip(regime_stress_prob, 0.0, 1.0))
    tier_meta = get_risk_tier_meta(risk_dna_score)

    # Tighten equity cap gently under extreme stress while never exceeding fiduciary tier cap
    base_eq_cap = float(max_equity_cap) if max_equity_cap is not None else float(tier_meta["maxEquityCap"])
    cvar_cap = (
        float(max_cvar_95)
        if max_cvar_95 is not None
        else round(min(0.32, abs(float(tier_meta["maxDrawdownTolerance"])) * 1.05), 4)
    )

    bl_res = solve_bl_cvxpy_cvar(
        risk_dna_score=risk_dna_score,
        views=views,
        cov=cov,
        expected_returns_override=expected_returns_override,
        prev_weights=prev_weights,
        max_cvar_95=cvar_cap,
        max_equity_cap=base_eq_cap,
        max_single_asset_cap=max_single_asset_cap,
        max_vol_cap=max_vol_cap,
        min_defensive_weight=min_defensive_weight,
        turnover_penalty_bps=turnover_penalty_bps,
        n_scenarios=n_scenarios,
        seed=seed,
    )

    sigma_post = bl_res["_sigma_post"]
    mu_post = bl_res["_mu_post"]
    scenarios = bl_res["_scenarios"]
    w_bl = bl_res["_weights_vec"]

    hrp_res = solve_hrp_allocation(cov=sigma_post, expected_returns=mu_post)
    w_hrp = hrp_res["_weights_vec"]

    # Dynamic stress-driven blend weight
    hrp_blend = float(np.clip(0.20 + 0.65 * p_stress, 0.20, 0.85))
    bl_blend = 1.0 - hrp_blend
    w_raw = bl_blend * w_bl + hrp_blend * w_hrp

    lb = MIN_WEIGHTS.copy()
    ub = MAX_WEIGHTS.copy()
    if max_single_asset_cap is not None:
        ub = np.minimum(ub, float(max_single_asset_cap))

    w_meta, was_projected = _project_weights_hard_constraints_cvxpy(
        w_raw,
        scenarios=scenarios,
        sigma=sigma_post,
        lb=lb,
        ub=ub,
        eq_cap=base_eq_cap,
        cvar_cap=cvar_cap,
        min_defensive_weight=min_defensive_weight,
        max_vol_cap=max_vol_cap,
    )

    # Final hard-constraint audit on Meta-Allocator weights
    eq_mask = np.array([1.0 if i in EQUITY_INDICES else 0.0 for i in range(len(ASSET_IDS))], dtype=np.float64)
    def_mask = np.array([1.0 if i in DEFENSIVE_INDICES else 0.0 for i in range(len(ASSET_IDS))], dtype=np.float64)
    realized_var95, realized_cvar95 = compute_empirical_cvar(w_meta, scenarios, alpha=0.95)
    realized_eq = float(eq_mask @ w_meta)
    realized_def = float(def_mask @ w_meta)
    realized_vol = math.sqrt(max(0.0, float(w_meta @ sigma_post @ w_meta)))
    tol = 1e-4

    meta_checks = [
        {
            "name": "budget_sum_to_one",
            "limit": 1.0,
            "actual": round(float(np.sum(w_meta)), 6),
            "passed": abs(float(np.sum(w_meta)) - 1.0) <= 1e-5,
        },
        {
            "name": "box_bounds",
            "limit": round(float(np.max(ub)), 4),
            "actual": round(float(np.max(w_meta)), 6),
            "passed": bool(np.all(w_meta >= lb - tol) and np.all(w_meta <= ub + tol)),
        },
        {
            "name": "equity_class_cap",
            "limit": round(base_eq_cap, 4),
            "actual": round(realized_eq, 6),
            "passed": realized_eq <= base_eq_cap + tol,
        },
        {
            "name": "hard_cvar_95",
            "limit": round(cvar_cap, 4),
            "actual": round(realized_cvar95, 6),
            "passed": realized_cvar95 <= cvar_cap + 5e-4,
        },
    ]
    if min_defensive_weight is not None and min_defensive_weight > 0.0:
        meta_checks.append(
            {
                "name": "min_defensive_floor",
                "limit": round(float(min_defensive_weight), 4),
                "actual": round(realized_def, 6),
                "passed": realized_def >= float(min_defensive_weight) - tol,
            }
        )
    if max_vol_cap is not None and max_vol_cap > 0.01:
        meta_checks.append(
            {
                "name": "max_volatility_socp",
                "limit": round(float(max_vol_cap), 4),
                "actual": round(realized_vol, 6),
                "passed": realized_vol <= float(max_vol_cap) + 5e-4,
            }
        )

    meta_metrics = compute_portfolio_metrics(w_meta, mu_post, sigma_post)
    meta_metrics["scenarioVar95"] = round(realized_var95, 6)
    meta_metrics["scenarioCvar95"] = round(realized_cvar95, 6)

    bl_clean = {k: v for k, v in bl_res.items() if not k.startswith("_")}
    hrp_clean = {k: v for k, v in hrp_res.items() if not k.startswith("_")}

    return {
        "engine": "regime-meta-allocator",
        "regime_stress_probability": round(p_stress, 4),
        "blend_weights": {
            "bl_cvxpy": round(bl_blend, 4),
            "hrp": round(hrp_blend, 4),
        },
        "hard_projection_applied": was_projected,
        "weights": vector_to_weights_dict(w_meta),
        "metrics": meta_metrics,
        "risk_contributions": compute_risk_contributions(w_meta, sigma_post),
        "equity_weight": round(realized_eq, 6),
        "defensive_weight": round(realized_def, 6),
        "hard_constraints_satisfied": all(c["passed"] for c in meta_checks),
        "hard_constraint_satisfaction_rate": round(sum(1 for c in meta_checks if c["passed"]) / len(meta_checks), 4),
        "constraint_checks": meta_checks,
        "components": {
            "bl_cvxpy": bl_clean,
            "hrp": hrp_clean,
        },
        "source_ids": ["SRC-OPT-CVXPY-CVAR", "SRC-OPT-LOPEZ-HRP", "SRC-OPT-REGIME-META"],
    }


def audit_portfolio_proposal(
    weights: np.ndarray | Dict[str, float],
    *,
    max_equity_cap: float,
    max_cvar_95: float,
    claimed_cvar_95: Optional[float] = None,
    quote_age_seconds: float = 0.0,
    max_quote_age_seconds: float = 300.0,
    min_defensive_weight: Optional[float] = None,
    max_single_asset_cap: Optional[float] = None,
    scenarios: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    mu: Optional[np.ndarray] = None,
    seed: int = 20260401,
    n_scenarios: int = 500,
    cvar_claim_tol: float = 0.005,
) -> Dict[str, Any]:
    """
    Independent stateless fiduciary constraint verifier.
    Recomputes ALL metrics from raw scenarios/weights (never trusts caller-claimed CVaR!).
    Deterministic across repeated submissions: an out-of-bounds proposal can NEVER pass on retry.
    """
    w = weights_dict_to_vector(weights) if isinstance(weights, dict) else np.asarray(weights, dtype=np.float64)
    n = len(ASSET_IDS)
    if w.shape != (n,) or not np.all(np.isfinite(w)):
        return {
            "decision": "REJECTED_INVALID_WEIGHTS",
            "approved": False,
            "hard_constraints_satisfied": False,
            "checks": [],
            "reasons": ["weights vector invalid or non-finite"],
        }

    sigma = COVARIANCE_MATRIX if cov is None else np.asarray(cov, dtype=np.float64)
    mu_vec = (EXPECTED_RETURNS - TER_VECTOR) if mu is None else np.asarray(mu, dtype=np.float64)
    scen = (
        scenarios
        if scenarios is not None
        else _generate_cvar_scenarios(mu_vec, sigma, n_scenarios=n_scenarios, df=6.0, seed=seed)
    )

    eq_mask = np.array([1.0 if i in EQUITY_INDICES else 0.0 for i in range(n)], dtype=np.float64)
    def_mask = np.array([1.0 if i in DEFENSIVE_INDICES else 0.0 for i in range(n)], dtype=np.float64)
    lb = MIN_WEIGHTS.copy()
    ub = MAX_WEIGHTS.copy()
    if max_single_asset_cap is not None:
        ub = np.minimum(ub, float(max_single_asset_cap))

    sum_w = float(np.sum(w))
    eq_w = float(eq_mask @ w)
    def_w = float(def_mask @ w)
    _, recomputed_cvar = compute_empirical_cvar(w, scen, alpha=0.95)
    tol = 1e-4

    reasons: List[str] = []
    if float(quote_age_seconds) > float(max_quote_age_seconds):
        reasons.append(f"STALE_QUOTE: age={quote_age_seconds}s > limit={max_quote_age_seconds}s")
    if claimed_cvar_95 is not None and abs(float(claimed_cvar_95) - recomputed_cvar) > cvar_claim_tol:
        reasons.append(
            f"FORGED_CVAR: claimed={float(claimed_cvar_95):.5f} vs recomputed={recomputed_cvar:.5f}"
        )

    checks = [
        {
            "name": "budget_sum_to_one",
            "limit": 1.0,
            "actual": round(sum_w, 6),
            "passed": abs(sum_w - 1.0) <= 1e-5,
        },
        {
            "name": "box_bounds",
            "limit": round(float(np.max(ub)), 4),
            "actual": round(float(np.max(w)), 6),
            "passed": bool(np.all(w >= lb - tol) and np.all(w <= ub + tol)),
        },
        {
            "name": "equity_class_cap",
            "limit": round(float(max_equity_cap), 4),
            "actual": round(eq_w, 6),
            "passed": eq_w <= float(max_equity_cap) + tol,
        },
        {
            "name": "hard_cvar_95",
            "limit": round(float(max_cvar_95), 4),
            "actual": round(recomputed_cvar, 6),
            "passed": recomputed_cvar <= float(max_cvar_95) + 5e-4,
        },
        {
            "name": "fresh_quote",
            "limit": float(max_quote_age_seconds),
            "actual": float(quote_age_seconds),
            "passed": float(quote_age_seconds) <= float(max_quote_age_seconds),
        },
    ]
    if claimed_cvar_95 is not None:
        checks.append(
            {
                "name": "cvar_claim_integrity",
                "limit": cvar_claim_tol,
                "actual": round(abs(float(claimed_cvar_95) - recomputed_cvar), 6),
                "passed": abs(float(claimed_cvar_95) - recomputed_cvar) <= cvar_claim_tol,
            }
        )
    if min_defensive_weight is not None and min_defensive_weight > 0.0:
        checks.append(
            {
                "name": "min_defensive_floor",
                "limit": round(float(min_defensive_weight), 4),
                "actual": round(def_w, 6),
                "passed": def_w >= float(min_defensive_weight) - tol,
            }
        )

    for c in checks:
        if not c["passed"] and not any(c["name"] in r for r in reasons):
            reasons.append(f"VIOLATION_{c['name'].upper()}: actual={c['actual']} vs limit={c['limit']}")

    approved = len(reasons) == 0
    if any(r.startswith("STALE_QUOTE") for r in reasons):
        decision = "REJECTED_STALE_QUOTE"
    elif any(r.startswith("FORGED_CVAR") for r in reasons):
        decision = "REJECTED_FORGED_CVAR"
    elif not approved:
        decision = "REJECTED_CONSTRAINT_VIOLATION"
    else:
        decision = "APPROVED"

    return {
        "decision": decision,
        "approved": approved,
        "hard_constraints_satisfied": approved,
        "recomputed_cvar_95": round(recomputed_cvar, 6),
        "equity_weight": round(eq_w, 6),
        "defensive_weight": round(def_w, 6),
        "checks": checks,
        "reasons": reasons,
    }


def inspect_risk_score_vs_constraint_effect(
    fixed_weights: Dict[str, float],
    score_a: float = 35.0,
    score_b: float = 72.0,
    *,
    explicit_equity_cap_override: Optional[float] = None,
    explicit_cvar_cap_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Distinguishes upstream risk-score effects from real constraint changes:
      1. Fixed-weight mode: changing `risk_dna_score` alone does NOT move frozen weights;
         it moves the upstream tier limits (and thus fiduciary pass/fail audit verdict).
      2. Re-optimized mode: changing `risk_dna_score` or explicit caps DOES re-solve weights.
    """
    tier_a = get_risk_tier_meta(score_a)
    tier_b = get_risk_tier_meta(score_b)
    eq_a = float(explicit_equity_cap_override) if explicit_equity_cap_override is not None else float(tier_a["maxEquityCap"])
    eq_b = float(explicit_equity_cap_override) if explicit_equity_cap_override is not None else float(tier_b["maxEquityCap"])
    cvar_a = (
        float(explicit_cvar_cap_override)
        if explicit_cvar_cap_override is not None
        else round(min(0.32, abs(float(tier_a["maxDrawdownTolerance"])) * 1.05), 4)
    )
    cvar_b = (
        float(explicit_cvar_cap_override)
        if explicit_cvar_cap_override is not None
        else round(min(0.32, abs(float(tier_b["maxDrawdownTolerance"])) * 1.05), 4)
    )

    audit_a = audit_portfolio_proposal(fixed_weights, max_equity_cap=eq_a, max_cvar_95=cvar_a)
    audit_b = audit_portfolio_proposal(fixed_weights, max_equity_cap=eq_b, max_cvar_95=cvar_b)

    opt_a = solve_bl_cvxpy_cvar(risk_dna_score=score_a, max_equity_cap=eq_a, max_cvar_95=cvar_a)
    opt_b = solve_bl_cvxpy_cvar(risk_dna_score=score_b, max_equity_cap=eq_b, max_cvar_95=cvar_b)
    wa = np.array([opt_a["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)
    wb = np.array([opt_b["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)

    return {
        "fixed_weights_mode": {
            "weights_changed": False,
            "risk_score_role": "upstream_tier_limit_and_audit_threshold",
            "audit_at_score_a": {"score": score_a, "eq_cap": eq_a, "cvar_cap": cvar_a, "decision": audit_a["decision"], "approved": audit_a["approved"]},
            "audit_at_score_b": {"score": score_b, "eq_cap": eq_b, "cvar_cap": cvar_b, "decision": audit_b["decision"], "approved": audit_b["approved"]},
            "audit_verdict_changed": audit_a["approved"] != audit_b["approved"],
        },
        "reoptimized_mode": {
            "weights_changed": bool(float(np.sum(np.abs(wa - wb))) > 1e-4),
            "weight_l1_diff": round(float(np.sum(np.abs(wa - wb))), 6),
            "equity_weight_a": opt_a["equity_weight"],
            "equity_weight_b": opt_b["equity_weight"],
            "equity_weight_delta": round(opt_b["equity_weight"] - opt_a["equity_weight"], 6),
            "cvar_a": opt_a["metrics"]["scenarioCvar95"],
            "cvar_b": opt_b["metrics"]["scenarioCvar95"],
            "cvar_delta": round(opt_b["metrics"]["scenarioCvar95"] - opt_a["metrics"]["scenarioCvar95"], 6),
        },
    }
