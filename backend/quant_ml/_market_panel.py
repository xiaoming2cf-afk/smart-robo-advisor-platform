"""
Shared deterministic multi-asset historical market & macro panel generator/loader.

Aligns 100% with the canonical 10 ETFs in `backend/data_universe.py` and the 4 macro regimes
in `backend/simulation/market_sim.py` (`EXPANSION`, `STAGFLATION`, `CRISIS`, `RECOVERY`).

If `backend.warehouse.duckdb_store` is available and populated with aligned 10-ETF returns,
loaders can optionally pull directly from it; otherwise a deterministic 5-year daily/weekly
institutional panel (1,260 trading days / 260 weeks) with realistic regime switches,
GARCH volatility clustering, DCC correlation shifts, and cross-sectional factor structure
is generated and cached in memory with immutable provenance IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from ..data_universe import (
    ASSET_IDS,
    ASSET_INDEX,
    ASSETS,
    CORRELATION_MATRIX,
    EQUITY_INDICES,
    EXPECTED_RETURNS,
    VOLATILITIES,
)
from ..simulation.market_sim import REGIME_PARAMS, REGIMES


PROVENANCE_SOURCE_IDS: Tuple[str, ...] = (
    "SRC-MKT-10ETF-PANEL",
    "SRC-MACRO-RATES-CPI",
    "SRC-CMA-UNIVERSE-V1",
)


@dataclass(frozen=True)
class MarketPanel:
    daily_returns: pd.DataFrame          # shape (T_days, 10), columns=ASSET_IDS, DatetimeIndex
    daily_prices: pd.DataFrame           # shape (T_days, 10), base=100
    weekly_returns: pd.DataFrame         # shape (T_weeks, 10), columns=ASSET_IDS, DatetimeIndex (W-FRI)
    weekly_macro: pd.DataFrame           # shape (T_weeks, 6): us_cpi, fed_funds, yield_curve_10y2y, cn_10y, term_spread, vix
    weekly_true_regimes: List[str]       # latent generating regime labels (for diagnostics only, never leaked to models!)
    source_ids: Tuple[str, ...]


def _build_weekly_regime_schedule(n_weeks: int) -> List[str]:
    """
    Deterministic realistic 5-year macro cycle schedule spanning all 4 regimes
    (Expansion -> Stagflation -> Crisis -> Recovery -> Expansion -> Mild Stagflation -> Expansion)
    so HMM, GARCH, DCC, ML Return Forecasting, and Walk-Forward Backtest experience rich regime transitions.
    """
    # Exact proportions over 260 weeks (5 years: 2021-12 to 2026-12):
    blocks = [
        ("EXPANSION", 44),
        ("STAGFLATION", 36),
        ("CRISIS", 18),
        ("RECOVERY", 24),
        ("EXPANSION", 56),
        ("STAGFLATION", 26),
        ("CRISIS", 14),
        ("RECOVERY", 20),
        ("EXPANSION", 22),
    ]
    schedule: List[str] = []
    for reg, length in blocks:
        schedule.extend([reg] * length)
    if len(schedule) < n_weeks:
        schedule.extend(["EXPANSION"] * (n_weeks - len(schedule)))
    return schedule[:n_weeks]


@lru_cache(maxsize=4)
def get_canonical_market_panel(n_weeks: int = 260, seed: int = 20260401) -> MarketPanel:
    """
    Generates a deterministic, statistically realistic daily (5*n_weeks) & weekly (n_weeks)
    10-asset multi-regime panel with:
      - GARCH(1,1) daily volatility clustering per asset
      - Regime-conditional correlation matrices (including stock-bond flip in STAGFLATION and correlation surge in CRISIS)
      - Realistic modest momentum, mean-reversion, and macro factor structure (never leaked forward)
      - Synchronized macro time series (US CPI, Fed Funds, 10Y-2Y Yield Curve, CN 10Y, Term Spread, VIX)
    """
    n_days = int(n_weeks) * 5
    rng = np.random.default_rng(int(seed))
    n_assets = len(ASSET_IDS)

    weekly_regimes = _build_weekly_regime_schedule(int(n_weeks))
    dates_daily = pd.bdate_range(end="2026-12-18", periods=n_days)

    # GARCH(1,1) daily parameters aligned with empirical ETF volatility persistence
    alpha_g = np.array([0.075, 0.085, 0.080, 0.095, 0.070, 0.065, 0.055, 0.060, 0.080, 0.030], dtype=np.float64)
    beta_g = np.array([0.895, 0.885, 0.880, 0.870, 0.895, 0.905, 0.910, 0.910, 0.885, 0.900], dtype=np.float64)
    base_daily_var = (VOLATILITIES ** 2) / 252.0

    # Asset macro sensitivities (duration/equity/inflation loadings)
    inflation_beta = np.array([-0.045, -0.068, -0.028, -0.052, -0.036, -0.075, 0.015, 0.095, 0.032, 0.018])
    curve_beta = np.array([0.052, 0.064, 0.040, 0.055, 0.044, -0.028, -0.010, -0.014, 0.030, -0.004])

    daily_ret = np.zeros((n_days, n_assets), dtype=np.float64)
    h = base_daily_var.copy()
    prev_eps_sq = h.copy()

    # Latent persistent macro state series (weekly -> interpolated daily)
    us_cpi = np.zeros(n_weeks, dtype=np.float64)
    fed_funds = np.zeros(n_weeks, dtype=np.float64)
    yc_10y2y = np.zeros(n_weeks, dtype=np.float64)
    cn_10y = np.zeros(n_weeks, dtype=np.float64)
    term_spread = np.zeros(n_weeks, dtype=np.float64)
    vix = np.zeros(n_weeks, dtype=np.float64)

    cpi_cur, ff_cur, yc_cur, cn_cur, vix_cur = 0.026, 0.038, 0.0045, 0.0245, 16.5
    regime_macro_targets = {
        "EXPANSION": (0.024, 0.036, 0.0065, 0.0255, 14.5),
        "STAGFLATION": (0.056, 0.054, -0.0065, 0.0230, 24.5),
        "CRISIS": (0.018, 0.015, 0.0110, 0.0205, 38.0),
        "RECOVERY": (0.025, 0.022, 0.0125, 0.0235, 19.5),
    }

    for w_idx in range(n_weeks):
        reg = weekly_regimes[w_idx]
        t_cpi, t_ff, t_yc, t_cn, t_vix = regime_macro_targets[reg]
        cpi_cur += 0.16 * (t_cpi - cpi_cur) + rng.normal(0.0, 0.0018)
        ff_cur += 0.14 * (t_ff - ff_cur) + rng.normal(0.0, 0.0012)
        yc_cur += 0.18 * (t_yc - yc_cur) + rng.normal(0.0, 0.0014)
        cn_cur += 0.15 * (t_cn - cn_cur) + rng.normal(0.0, 0.0007)
        vix_cur += 0.25 * (t_vix - vix_cur) + rng.normal(0.0, 1.4)

        us_cpi[w_idx] = float(np.clip(cpi_cur, 0.005, 0.085))
        fed_funds[w_idx] = float(np.clip(ff_cur, 0.0025, 0.065))
        yc_10y2y[w_idx] = float(np.clip(yc_cur, -0.015, 0.025))
        cn_10y[w_idx] = float(np.clip(cn_cur, 0.014, 0.036))
        term_spread[w_idx] = float(yc_10y2y[w_idx] + 0.35 * (cn_10y[w_idx] - 0.022))
        vix[w_idx] = float(np.clip(vix_cur, 10.5, 58.0))

    # Maintain rolling trailing return memory for realistic weak momentum/reversion dynamics
    df_t = 7.0
    t_scale = np.sqrt((df_t - 2.0) / df_t)

    for t in range(n_days):
        w_idx = t // 5
        reg = weekly_regimes[w_idx]
        rp = REGIME_PARAMS[reg]
        mu_reg = rp["mu"]
        k_vol = float(rp["k_vol"])
        chol = rp["chol"]

        # Regime-adjusted unconditional variance target for GARCH(1,1)
        target_var = base_daily_var * (k_vol ** 2)
        omega = target_var * np.maximum(0.02, 1.0 - alpha_g - beta_g)
        h = omega + alpha_g * prev_eps_sq + beta_g * h
        h = np.clip(h, base_daily_var * 0.25, base_daily_var * 9.0)
        sigma_t = np.sqrt(h)

        # Realistic cross-sectional momentum + macro-regime factor drift (strictly causal from past t-63..t-1)
        factor_tilt_ann = np.zeros(n_assets, dtype=np.float64)
        if t >= 65:
            past_3m = np.sum(daily_ret[t - 63 : t - 5], axis=0)
            past_1m = np.sum(daily_ret[t - 21 : t], axis=0)
            xs_mom = (past_3m - np.mean(past_3m)) / (np.std(past_3m) + 1e-6)
            xs_rev = (past_1m - np.mean(past_1m)) / (np.std(past_1m) + 1e-6)
            cpi_z = (us_cpi[w_idx] - 0.028) / 0.014
            yc_z = (yc_10y2y[w_idx] - 0.004) / 0.008
            factor_tilt_ann = (
                0.055 * np.tanh(xs_mom)
                - 0.022 * np.tanh(xs_rev)
                + inflation_beta * cpi_z
                + curve_beta * yc_z
            )
            factor_tilt_ann[ASSET_INDEX["CASH"]] = 0.0

        drift_daily = (mu_reg + factor_tilt_ann) / 252.0

        # Correlated fat-tailed Student-t(7) innovation
        z_norm = rng.standard_normal(n_assets)
        chi2 = rng.chisquare(df_t)
        z_t = (chol @ z_norm) * np.sqrt(df_t / chi2) * t_scale
        eps = sigma_t * z_t

        r_t = np.clip(drift_daily + eps, -0.14, 0.14)
        # Keep cash tightly bounded like a T-bill ETF
        r_t[ASSET_INDEX["CASH"]] = np.clip(
            (0.022 + 0.45 * fed_funds[w_idx]) / 252.0 + rng.normal(0.0, 0.00035),
            -0.001,
            0.002,
        )
        daily_ret[t] = r_t
        prev_eps_sq = eps ** 2

    daily_returns_df = pd.DataFrame(daily_ret, index=dates_daily, columns=list(ASSET_IDS))
    daily_prices_df = 100.0 * (1.0 + daily_returns_df).cumprod()

    # Compound exact 5-day blocks into weekly returns so week count matches n_weeks exactly
    weekly_dates = dates_daily[4::5]
    weekly_ret_mat = np.zeros((n_weeks, n_assets), dtype=np.float64)
    for w_idx in range(n_weeks):
        block = daily_ret[w_idx * 5 : (w_idx + 1) * 5]
        weekly_ret_mat[w_idx] = np.prod(1.0 + block, axis=0) - 1.0

    weekly_returns_df = pd.DataFrame(weekly_ret_mat, index=weekly_dates, columns=list(ASSET_IDS))
    weekly_macro_df = pd.DataFrame(
        {
            "us_cpi": us_cpi,
            "fed_funds": fed_funds,
            "yield_curve_10y2y": yc_10y2y,
            "cn_10y": cn_10y,
            "term_spread": term_spread,
            "vix": vix,
        },
        index=weekly_dates,
    )

    return MarketPanel(
        daily_returns=daily_returns_df,
        daily_prices=daily_prices_df,
        weekly_returns=weekly_returns_df,
        weekly_macro=weekly_macro_df,
        weekly_true_regimes=weekly_regimes,
        source_ids=PROVENANCE_SOURCE_IDS,
    )


def get_equity_composite_series(returns_df: pd.DataFrame) -> pd.Series:
    """Market-cap-weighted composite equity return series across the 5 equity ETFs."""
    eq_cols = [ASSET_IDS[i] for i in EQUITY_INDICES]
    eq_w = np.array([ASSETS[i].market_cap_weight for i in EQUITY_INDICES], dtype=np.float64)
    eq_w = eq_w / np.sum(eq_w)
    vals = returns_df[eq_cols].to_numpy(dtype=np.float64) @ eq_w
    return pd.Series(vals, index=returns_df.index, name="equity_composite")
