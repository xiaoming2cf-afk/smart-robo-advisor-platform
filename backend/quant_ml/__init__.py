"""Quantitative ML exports, loaded when the corresponding capability is used."""

from importlib import import_module

_EXPORTS = {
    "risk_profile_ml": (
        "assess_investor_risk_ml",
        "compute_bayesian_risk_posterior",
        "predict_behavioral_propensity",
    ),
    "regime_hmm": ("detect_market_regime_hmm", "fit_hmm_regime_model"),
    "return_forecast": ("forecast_asset_returns_ml", "PurgedTimeSeriesCV"),
    "vol_corr_models": (
        "estimate_vol_and_dcc_covariance", "fit_garch11_univariate",
        "fit_har_rv_univariate", "fit_dcc_garch",
    ),
    "portfolio_cvxpy_hrp": (
        "compute_bl_posterior", "solve_bl_cvxpy_cvar",
        "solve_hrp_allocation", "solve_regime_meta_allocation",
    ),
    "walkforward_backtest": ("run_walkforward_backtest", "compute_deflated_sharpe_ratio"),
}
_MODULE_FOR = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = list(_MODULE_FOR)


def __getattr__(name):
    if name not in _MODULE_FOR:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_MODULE_FOR[name]}", __name__), name)
    globals()[name] = value
    return value
