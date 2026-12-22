"""
Aurelia Wealth · 曜金智投 — Institutional Quantitative ML & Econometrics Suite.

Modules:
  1. risk_profile_ml     : Conjugate Bayesian Risk Estimator + LightGBM Behavioral Panic/FOMO Profiler
  2. regime_hmm          : 4-State Gaussian HMM + Causal Hamilton Markov-Switching Regime Detector
  3. return_forecast     : Purged Time-Series CV Elastic Net + LightGBM Return Predictor (RankIC / ICIR)
  4. vol_corr_models     : GARCH(1,1) + HAR-RV Volatility & Engle DCC-GARCH(1,1) + Ledoit-Wolf PSD Covariance
  5. portfolio_cvxpy_hrp : CVXPY Exact Rockafellar-Uryasev Hard-CVaR + Black-Litterman + HRP + Regime Meta-Allocator
  6. walkforward_backtest: Strict Point-in-Time 156-Week Out-of-Sample Walk-Forward Backtester + Deflated Sharpe Ratio
"""

from .risk_profile_ml import (
    assess_investor_risk_ml,
    compute_bayesian_risk_posterior,
    predict_behavioral_propensity,
)
from .regime_hmm import (
    detect_market_regime_hmm,
    fit_hmm_regime_model,
)
from .return_forecast import (
    forecast_asset_returns_ml,
    PurgedTimeSeriesCV,
)
from .vol_corr_models import (
    estimate_vol_and_dcc_covariance,
    fit_garch11_univariate,
    fit_har_rv_univariate,
    fit_dcc_garch,
)
from .portfolio_cvxpy_hrp import (
    compute_bl_posterior,
    solve_bl_cvxpy_cvar,
    solve_hrp_allocation,
    solve_regime_meta_allocation,
)
from .walkforward_backtest import (
    run_walkforward_backtest,
    compute_deflated_sharpe_ratio,
)

__all__ = [
    "assess_investor_risk_ml",
    "compute_bayesian_risk_posterior",
    "predict_behavioral_propensity",
    "detect_market_regime_hmm",
    "fit_hmm_regime_model",
    "forecast_asset_returns_ml",
    "PurgedTimeSeriesCV",
    "estimate_vol_and_dcc_covariance",
    "fit_garch11_univariate",
    "fit_har_rv_univariate",
    "fit_dcc_garch",
    "compute_bl_posterior",
    "solve_bl_cvxpy_cvar",
    "solve_hrp_allocation",
    "solve_regime_meta_allocation",
    "run_walkforward_backtest",
    "compute_deflated_sharpe_ratio",
]
