"""
Aurelia Wealth · 曜金智投 — GARCH(1,1) + HAR-RV Volatility & Engle DCC-GARCH(1,1) Dynamic Correlation.

Econometric Models Implemented:
  1. Univariate GARCH(1,1) (via `arch.arch_model` with exact L-BFGS-B QML safety fallback):
       h_t = omega + alpha * eps_{t-1}^2 + beta * h_{t-1},  alpha + beta < 1
     Outputs annualized conditional volatility forecast & standardized residuals z_t = eps_t / sqrt(h_t).
  2. HAR-RV (Corsi 2009, Heterogeneous Autoregressive Realized Volatility):
       RV_{t+1..t+5} = beta_0 + beta_d * RV^{(d)}_t + beta_w * RV^{(w)}_t + beta_m * RV^{(m)}_t + e_t
     Combines daily (1d), weekly (5d), and monthly (22d) volatility components via OLS.
  3. Blended Asset Volatility Forecast:
       sigma_blend = 0.55 * sigma_GARCH + 0.45 * sigma_HAR_RV
  4. Engle (2002) DCC-GARCH(1,1) Dynamic Conditional Correlation:
       Q_t = (1 - a - b) * Q_bar + a * (z_{t-1} z_{t-1}^T) + b * Q_{t-1}
       R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}
     Parameters (a, b) estimated by exact 2-stage DCC Gaussian Quasi-Maximum Likelihood!
  5. Ledoit-Wolf Shrinkage (`sklearn.covariance.LedoitWolf`) + Strict PSD Eigenvalue Floor:
     Guarantees strictly positive-definite dynamic covariance matrix Sigma_t with verified Cholesky factor.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
import math
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from ..data_universe import ASSET_IDS, ASSET_INDEX, ASSETS, CORRELATION_MATRIX, VOLATILITIES
from ._market_panel import get_canonical_market_panel

try:
    from arch import arch_model
    import arch as _arch_pkg
    _HAS_ARCH = True
    _ARCH_VERSION = getattr(_arch_pkg, "__version__", "installed")
except Exception:
    arch_model = None  # type: ignore[assignment]
    _HAS_ARCH = False
    _ARCH_VERSION = "scipy-qml-fallback"


def _fit_garch11_qml_scipy(r_pct: np.ndarray) -> Tuple[float, float, float, float, np.ndarray]:
    """Exact Gaussian QML GARCH(1,1) solved via scipy L-BFGS-B on percentage returns."""
    mu = float(np.mean(r_pct))
    eps = r_pct - mu
    var0 = max(1e-8, float(np.var(eps)))
    T = len(eps)

    def neg_loglik(params: np.ndarray) -> float:
        omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
        if omega <= 1e-10 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.995:
            return 1e12
        h = np.empty(T, dtype=np.float64)
        h[0] = var0
        for t in range(1, T):
            h[t] = omega + alpha * (eps[t - 1] ** 2) + beta * h[t - 1]
            if h[t] <= 1e-12:
                return 1e12
        return 0.5 * float(np.sum(np.log(h) + (eps ** 2) / h))

    x0 = np.array([var0 * 0.05, 0.07, 0.88], dtype=np.float64)
    bounds = [(var0 * 1e-4, var0 * 2.0), (0.005, 0.35), (0.50, 0.985)]
    res = minimize(neg_loglik, x0, method="L-BFGS-B", bounds=bounds)
    omega, alpha, beta = res.x
    if alpha + beta >= 0.992:
        scale = 0.990 / (alpha + beta)
        alpha *= scale
        beta *= scale
        omega = var0 * (1.0 - alpha - beta)

    h = np.empty(T, dtype=np.float64)
    h[0] = var0
    for t in range(1, T):
        h[t] = max(1e-12, omega + alpha * (eps[t - 1] ** 2) + beta * h[t - 1])
    h_next = max(1e-12, omega + alpha * (eps[-1] ** 2) + beta * h[-1])
    z = eps / np.sqrt(h)
    return float(omega), float(alpha), float(beta), float(h_next), z


def fit_garch11_univariate(daily_ret: np.ndarray, asset_id: str) -> Dict[str, Any]:
    """
    Fits univariate GARCH(1,1) on daily returns for a single asset.
    Uses `arch.arch_model` primarily, with exact QML fallback for ultra-low-variance series like CASH.
    """
    r = np.asarray(daily_ret, dtype=np.float64)
    r_pct = r * 100.0
    var_pct = float(np.var(r_pct))
    used_arch = False

    if _HAS_ARCH and arch_model is not None and var_pct > 1e-4:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                am = arch_model(r_pct, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
                res = am.fit(disp="off", show_warning=False, options={"maxiter": 200})
            params = res.params
            omega = float(params.get("omega", var_pct * 0.05))
            alpha = float(params.get("alpha[1]", 0.07))
            beta = float(params.get("beta[1]", 0.88))
            cond_vol_pct = np.asarray(res.conditional_volatility, dtype=np.float64)
            resid_pct = np.asarray(res.resid, dtype=np.float64)
            fcast = res.forecast(horizon=21, reindex=False)
            h_21_mean = float(np.mean(fcast.variance.to_numpy()[-1]))
            if np.isfinite(h_21_mean) and h_21_mean > 0 and (alpha + beta) < 0.999:
                z = resid_pct / np.maximum(cond_vol_pct, 1e-6)
                vol_ann = math.sqrt(h_21_mean) / 100.0 * math.sqrt(252.0)
                used_arch = True
        except Exception:
            used_arch = False

    if not used_arch:
        omega, alpha, beta, h_next, z = _fit_garch11_qml_scipy(r_pct)
        # 21-day average variance forecast under stationary GARCH(1,1)
        uncond_var = omega / max(1e-4, 1.0 - alpha - beta)
        pers = alpha + beta
        h_vals = [uncond_var + (pers ** k) * (h_next - uncond_var) for k in range(21)]
        vol_ann = math.sqrt(max(1e-12, float(np.mean(h_vals)))) / 100.0 * math.sqrt(252.0)

    z = np.clip(np.nan_to_num(z, nan=0.0, posinf=4.0, neginf=-4.0), -6.0, 6.0)
    return {
        "assetId": asset_id,
        "backend": f"arch.GARCH(1,1) ({_ARCH_VERSION})" if used_arch else "scipy-QML-GARCH(1,1)",
        "omega": round(float(omega), 6),
        "alpha": round(float(alpha), 5),
        "beta": round(float(beta), 5),
        "persistence": round(float(alpha + beta), 5),
        "garch_vol_ann": round(float(vol_ann), 6),
        "_std_resid": z,
    }


def fit_har_rv_univariate(daily_ret: np.ndarray, asset_id: str) -> Dict[str, Any]:
    """
    Fits Corsi (2009) HAR-RV (Heterogeneous Autoregressive Realized Volatility) OLS model:
      RV_target(t+1..t+5) = beta_0 + beta_d * RV_d(t) + beta_w * RV_w(t) + beta_m * RV_m(t) + e_t
    """
    r = np.asarray(daily_ret, dtype=np.float64)
    # Daily annualized absolute-return realized volatility proxy (scaled by sqrt(pi/2) for unbiased E[|z|])
    rv_d = np.abs(r) * math.sqrt(252.0 * (math.pi / 2.0))
    s_rv = pd.Series(rv_d)
    rv_w = s_rv.rolling(5, min_periods=5).mean().to_numpy()
    rv_m = s_rv.rolling(22, min_periods=22).mean().to_numpy()

    # Forward 5-day average realized volatility target
    y_fwd = s_rv.shift(-1).rolling(5, min_periods=5).mean().shift(-4).to_numpy()

    valid = np.isfinite(rv_d) & np.isfinite(rv_w) & np.isfinite(rv_m) & np.isfinite(y_fwd)
    X = np.column_stack([np.ones(np.sum(valid)), rv_d[valid], rv_w[valid], rv_m[valid]])
    y = y_fwd[valid]

    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ coef
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    latest_x = np.array([1.0, float(rv_d[-1]), float(rv_w[-1]), float(rv_m[-1])], dtype=np.float64)
    pred_vol = float(latest_x @ coef)
    sample_vol = float(np.std(r) * math.sqrt(252.0))
    pred_vol = float(np.clip(pred_vol, max(0.003, 0.35 * sample_vol), max(0.02, 2.8 * sample_vol)))

    return {
        "assetId": asset_id,
        "beta_0": round(float(coef[0]), 6),
        "beta_daily": round(float(coef[1]), 5),
        "beta_weekly": round(float(coef[2]), 5),
        "beta_monthly": round(float(coef[3]), 5),
        "r_squared": round(float(r2), 4),
        "har_rv_vol_ann": round(pred_vol, 6),
    }


def _project_psd_correlation(mat: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, min_eig)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(1e-12, np.diag(psd)))
    corr = psd / np.outer(d, d)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def _project_psd_covariance(cov: np.ndarray, min_eig: float = 1e-5) -> Tuple[np.ndarray, float]:
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eig)
    psd = eigvecs @ np.diag(clipped) @ eigvecs.T
    psd = 0.5 * (psd + psd.T)
    return psd, float(np.min(clipped))


def fit_dcc_garch(std_resids: np.ndarray, dates: Optional[pd.Index] = None) -> Dict[str, Any]:
    """
    Engle (2002) 2-Stage DCC-GARCH(1,1) Dynamic Conditional Correlation estimator:
      Q_t = (1 - a - b) * Q_bar + a * z_{t-1} z_{t-1}^T + b * Q_{t-1}
      R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}
    Uses Ledoit-Wolf shrinkage on Q_bar for institutional stability.
    """
    Z = np.asarray(std_resids, dtype=np.float64)
    T, N = Z.shape

    # Ledoit-Wolf shrinkage for unconditional correlation Q_bar
    lw = LedoitWolf(assume_centered=False)
    lw.fit(Z)
    lw_cov = lw.covariance_
    lw_d = np.sqrt(np.maximum(1e-12, np.diag(lw_cov)))
    Q_bar = _project_psd_correlation(lw_cov / np.outer(lw_d, lw_d), min_eig=0.01)
    lw_shrinkage = float(lw.shrinkage_)

    # Use full multi-regime standardized residual history (up to 1,300 trading days) so QML observes regime correlation shifts
    Z_fit = Z[-1300:] if T > 1300 else Z
    T_fit = Z_fit.shape[0]
    eye_n = np.eye(N, dtype=np.float64)

    def dcc_neg_loglik(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        if a <= 1e-4 or b <= 0.10 or (a + b) >= 0.988:
            return 1e12
        Q = Q_bar.copy()
        nll = 0.0
        for t in range(1, T_fit):
            z_prev = Z_fit[t - 1]
            Q = (1.0 - a - b) * Q_bar + a * np.outer(z_prev, z_prev) + b * Q
            d_inv = 1.0 / np.sqrt(np.maximum(1e-10, np.diag(Q)))
            R = (Q * d_inv[:, None]) * d_inv[None, :]
            R = 0.5 * (R + R.T) + 1e-5 * eye_n
            sign, logdet = np.linalg.slogdet(R)
            if sign <= 0 or not np.isfinite(logdet):
                return 1e12
            z_cur = Z_fit[t]
            quad = float(z_cur @ np.linalg.solve(R, z_cur))
            nll += 0.5 * (logdet + quad)
        return float(nll)

    # Fast 2D coarse grid + Nelder-Mead polish for global QML optimum
    best_pt = np.array([0.035, 0.925], dtype=np.float64)
    best_val = dcc_neg_loglik(best_pt)
    for a_cand in (0.015, 0.035, 0.065):
        for b_cand in (0.86, 0.91, 0.945):
            if a_cand + b_cand < 0.982:
                val = dcc_neg_loglik(np.array([a_cand, b_cand]))
                if val < best_val:
                    best_val = val
                    best_pt = np.array([a_cand, b_cand], dtype=np.float64)

    res = minimize(
        dcc_neg_loglik,
        x0=best_pt,
        method="Nelder-Mead",
        options={"maxiter": 80, "xatol": 1e-3, "fatol": 1e-2},
    )
    a_hat = float(np.clip(res.x[0], 0.008, 0.22))
    b_hat = float(np.clip(res.x[1], 0.55, 0.965))
    if a_hat + b_hat >= 0.985:
        scale = 0.982 / (a_hat + b_hat)
        a_hat *= scale
        b_hat *= scale

    # Filter full dynamic correlation path R_t across all T observations
    Q = Q_bar.copy()
    R_latest = Q_bar.copy()
    eq_bond_series: List[Dict[str, Any]] = []
    idx_us_eq = ASSET_INDEX["US_EQ"]
    idx_us_bond = ASSET_INDEX["US_BOND"]
    idx_gold = ASSET_INDEX["GOLD"]

    for t in range(T):
        if t > 0:
            z_prev = Z[t - 1]
            Q = (1.0 - a_hat - b_hat) * Q_bar + a_hat * np.outer(z_prev, z_prev) + b_hat * Q
        d_inv = 1.0 / np.sqrt(np.maximum(1e-10, np.diag(Q)))
        R_t = (Q * d_inv[:, None]) * d_inv[None, :]
        R_t = _project_psd_correlation(R_t, min_eig=1e-3)
        R_latest = R_t

        # Record weekly snapshots (every 5th trading day) for visualization
        if t % 5 == 4 or t == T - 1:
            dt_str = dates[t].strftime("%Y-%m-%d") if dates is not None else f"t-{t}"
            eq_bond_series.append(
                {
                    "date": dt_str,
                    "corr_us_eq_us_bond": round(float(R_t[idx_us_eq, idx_us_bond]), 4),
                    "corr_us_eq_gold": round(float(R_t[idx_us_eq, idx_gold]), 4),
                }
            )

    return {
        "dcc_a": round(a_hat, 5),
        "dcc_b": round(b_hat, 5),
        "dcc_persistence": round(a_hat + b_hat, 5),
        "ledoit_wolf_shrinkage": round(lw_shrinkage, 5),
        "dynamic_correlation_matrix": R_latest,
        "unconditional_correlation_matrix": Q_bar,
        "dynamic_correlation_series": eq_bond_series[-104:],
    }


@lru_cache(maxsize=2)
def _cached_default_vol_corr() -> Dict[str, Any]:
    return estimate_vol_and_dcc_covariance(daily_returns=None)


def estimate_vol_and_dcc_covariance(
    daily_returns: Optional[pd.DataFrame] = None,
    garch_weight: float = 0.55,
    lw_cov_blend: float = 0.15,
    psd_eig_floor: float = 1e-5,
) -> Dict[str, Any]:
    """
    Full institutional Volatility & Dynamic Covariance estimator:
      - GARCH(1,1) + HAR-RV blended annualized volatility per ETF
      - Engle DCC-GARCH(1,1) dynamic conditional correlation R_t
      - Ledoit-Wolf covariance shrinkage + strict PSD eigenvalue floor (Cholesky verified!)
    """
    if daily_returns is None:
        panel = get_canonical_market_panel()
        daily_returns = panel.daily_returns
        source_ids = list(panel.source_ids)
    else:
        source_ids = ["SRC-MKT-10ETF-PANEL"]

    ret_mat = daily_returns[list(ASSET_IDS)].to_numpy(dtype=np.float64)
    T, N = ret_mat.shape

    garch_list: List[Dict[str, Any]] = []
    har_list: List[Dict[str, Any]] = []
    std_resids = np.zeros((T, N), dtype=np.float64)
    blended_vols = np.zeros(N, dtype=np.float64)

    for i, aid in enumerate(ASSET_IDS):
        g_res = fit_garch11_univariate(ret_mat[:, i], aid)
        h_res = fit_har_rv_univariate(ret_mat[:, i], aid)
        std_resids[:, i] = g_res["_std_resid"]

        v_blend = float(garch_weight * g_res["garch_vol_ann"] + (1.0 - garch_weight) * h_res["har_rv_vol_ann"])
        # Guardrail against numerical extremes while preserving genuine vol regime responsiveness
        v_blend = float(np.clip(v_blend, max(0.004, 0.35 * VOLATILITIES[i]), max(0.025, 2.5 * VOLATILITIES[i])))
        blended_vols[i] = v_blend

        g_clean = {k: v for k, v in g_res.items() if not k.startswith("_")}
        g_clean["har_rv_vol_ann"] = h_res["har_rv_vol_ann"]
        g_clean["blended_vol_ann"] = round(v_blend, 6)
        g_clean["cma_long_run_vol"] = round(float(VOLATILITIES[i]), 6)
        g_clean["vol_regime_ratio"] = round(float(v_blend / max(1e-5, VOLATILITIES[i])), 4)
        garch_list.append(g_clean)
        har_list.append(h_res)

    dcc = fit_dcc_garch(std_resids, dates=daily_returns.index)
    R_dyn = dcc["dynamic_correlation_matrix"]

    # Dynamic covariance Sigma_dcc = D_t R_t D_t
    sigma_dcc = np.outer(blended_vols, blended_vols) * R_dyn

    # Ledoit-Wolf shrinkage covariance on annualized daily returns for tail regularization
    lw_raw = LedoitWolf(assume_centered=False).fit(ret_mat)
    sigma_lw_ann = lw_raw.covariance_ * 252.0
    sigma_shrunk = (1.0 - lw_cov_blend) * sigma_dcc + lw_cov_blend * sigma_lw_ann

    # Strict PSD eigenvalue floor + Cholesky verification
    sigma_psd, min_eig = _project_psd_covariance(sigma_shrunk, min_eig=psd_eig_floor)
    # Verify Cholesky decomposition succeeds strictly
    _ = np.linalg.cholesky(sigma_psd)
    eigvals_final = np.linalg.eigvalsh(sigma_psd)
    cond_number = float(eigvals_final[-1] / max(eigvals_final[0], 1e-12))

    # Extract final implied correlation matrix from PSD covariance
    final_vols = np.sqrt(np.diag(sigma_psd))
    final_corr = sigma_psd / np.outer(final_vols, final_vols)
    final_corr = _project_psd_correlation(final_corr, min_eig=1e-4)

    return {
        "model_backends": {
            "garch": f"arch.GARCH(1,1) ({_ARCH_VERSION})" if _HAS_ARCH else "scipy-QML-GARCH(1,1)",
            "har_rv": "Corsi-2009-HAR-RV-OLS",
            "dcc": "Engle-2002-DCC-GARCH(1,1)-QML",
            "shrinkage": "sklearn.covariance.LedoitWolf + PSD-Floor",
        },
        "blend_weights": {"garch": garch_weight, "har_rv": round(1.0 - garch_weight, 4)},
        "dcc_parameters": {
            "a": dcc["dcc_a"],
            "b": dcc["dcc_b"],
            "persistence": dcc["dcc_persistence"],
            "ledoit_wolf_resid_shrinkage": dcc["ledoit_wolf_shrinkage"],
            "ledoit_wolf_return_shrinkage": round(float(lw_raw.shrinkage_), 5),
        },
        "psd_diagnostics": {
            "is_positive_definite": True,
            "cholesky_verified": True,
            "min_eigenvalue": round(float(min_eig), 8),
            "max_eigenvalue": round(float(eigvals_final[-1]), 8),
            "condition_number": round(cond_number, 2),
        },
        "asset_volatilities": garch_list,
        "har_rv_models": har_list,
        "blended_vol_map": {ASSET_IDS[i]: round(float(final_vols[i]), 6) for i in range(N)},
        "dynamic_correlation_matrix": [[round(float(final_corr[i, j]), 5) for j in range(N)] for i in range(N)],
        "dynamic_covariance_matrix": [[round(float(sigma_psd[i, j]), 7) for j in range(N)] for i in range(N)],
        "dynamic_correlation_series": dcc["dynamic_correlation_series"],
        "source_ids": source_ids + ["SRC-MODEL-GARCH-HAR-DCC"],
    }
