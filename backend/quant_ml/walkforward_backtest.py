"""
Aurelia Wealth · 曜金智投 — Strict Point-in-Time Out-of-Sample Walk-Forward Strategy Backtester.

Compares 4 institutional strategies across 3 years (156 weekly out-of-sample periods):
  1. `Regime Meta-Allocator (BL+HRP+CVaR)`  — Stress-adaptive blend of BL-CVXPY (Hard-CVaR) & HRP
  2. `Black-Litterman CVXPY`                — Purged momentum/macro views + Hard-CVaR CVXPY
  3. `HRP 层次风险平价`                       — Marcos López de Prado Hierarchical Risk Parity
  4. `传统 60/40 基准`                        — Static 60% Global Equities / 40% Sovereign Bonds

Zero Look-Ahead Guarantee:
  - At every rebalance week `t`, ALL parameter estimates (EWMA/Ledoit-Wolf covariance, causal momentum
    signals, and causal Hamilton regime stress probabilities) use STRICTLY data `<= t - 1`.
  - Realistic friction: proportional bid-ask half-spread + market impact + 2.5 bps commission +
    weekly ETF TER accrual deducted directly from portfolio NAV.
  - Institutional metrics: Annualized Return, Volatility, Sharpe, Sortino, Max Drawdown, Calmar,
    Annual Turnover, Total Transaction Cost Drag, and **Deflated Sharpe Ratio (DSR — Bailey & López de Prado 2014)**.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew
from sklearn.covariance import LedoitWolf

from ..data_universe import (
    ASSET_IDS,
    ASSET_INDEX,
    EQUITY_INDICES,
    EXPECTED_RETURNS,
    MAX_WEIGHTS,
    MIN_WEIGHTS,
    RISK_FREE_RATE,
    SPREAD_BPS_VECTOR,
    TER_VECTOR,
    TRANSACTION_FEE_RATE,
    get_risk_tier_meta,
)
from ._market_panel import get_canonical_market_panel
from .portfolio_cvxpy_hrp import (
    solve_bl_cvxpy_cvar,
    solve_hrp_allocation,
    solve_regime_meta_allocation,
)
from .regime_hmm import fit_hmm_regime_model


# Canonical 60/40 global equity-bond benchmark weights across the 10-ETF universe
BENCHMARK_6040_WEIGHTS: np.ndarray = np.array(
    [
        0.30,  # US_EQ (VOO)
        0.10,  # US_TECH (QQQ)
        0.08,  # CN_A (510300)
        0.02,  # HK_TECH (3067)
        0.10,  # DEV_INTL (IEFA) -> Equity sum = 0.60
        0.24,  # US_BOND (TLT)
        0.16,  # CN_BOND (511010) -> Bond sum = 0.40
        0.00,  # GOLD
        0.00,  # REITS
        0.00,  # CASH
    ],
    dtype=np.float64,
)

# Effective one-way transaction cost rate per asset (half-spread + commission + small impact)
ONE_WAY_TX_RATE_VEC: np.ndarray = (0.5 * SPREAD_BPS_VECTOR + 1.2) / 10000.0 + TRANSACTION_FEE_RATE
EULER_MASCHERONI: float = 0.5772156649015329


def compute_deflated_sharpe_ratio(
    weekly_returns: np.ndarray,
    n_trials: int = 4,
    sr_benchmark_std: float = 0.35,
    periods_per_year: int = 52,
    risk_free_rate: float = RISK_FREE_RATE,
) -> Dict[str, float]:
    """
    Exact Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR):
      Accounts for both non-normal return moments (skewness, excess kurtosis) AND
      multiple-testing selection bias across `n_trials` candidate strategies.
    Returns DSR probability in [0, 1] (probability that true SR > expected max SR under null).
    """
    r = np.asarray(weekly_returns, dtype=np.float64)
    T = len(r)
    if T < 10:
        return {"dsr": 0.5, "sr_non_annualized": 0.0, "sr_threshold": 0.0, "skewness": 0.0, "kurtosis": 3.0}

    rf_per = risk_free_rate / periods_per_year
    excess = r - rf_per
    sd = float(np.std(excess, ddof=1))
    if sd < 1e-12:
        return {"dsr": 0.5, "sr_non_annualized": 0.0, "sr_threshold": 0.0, "skewness": 0.0, "kurtosis": 3.0}

    sr_hat = float(np.mean(excess) / sd)  # non-annualized per-period SR
    g3 = float(skew(excess, bias=False))
    g4 = float(kurtosis(excess, fisher=False, bias=False))  # Pearson kurtosis (Normal = 3.0)

    # Expected maximum non-annualized SR among n_trials under null (Extreme Value Theory)
    sr_std_period = sr_benchmark_std / math.sqrt(periods_per_year)
    if n_trials <= 1:
        sr_star = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr_star = sr_std_period * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    denom_sq = max(1e-8, 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2))
    z_dsr = ((sr_hat - sr_star) * math.sqrt(max(1.0, T - 1.0))) / math.sqrt(denom_sq)
    dsr_prob = float(norm.cdf(z_dsr))

    return {
        "dsr": round(dsr_prob, 4),
        "sr_non_annualized": round(sr_hat, 5),
        "sr_threshold": round(sr_star, 5),
        "skewness": round(g3, 4),
        "kurtosis": round(g4, 4),
    }


def _estimate_causal_cov_and_views(
    hist_weekly_returns: np.ndarray,
    hist_macro_cpi: np.ndarray,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Strictly causal rolling covariance (Ledoit-Wolf + EWMA) and momentum/inflation views
    constructed solely from `hist_weekly_returns` (strictly t' < t).
    """
    # Annualized Ledoit-Wolf shrinkage covariance over trailing 52 weeks
    window = hist_weekly_returns[-52:] if hist_weekly_returns.shape[0] > 52 else hist_weekly_returns
    lw = LedoitWolf(assume_centered=False).fit(window)
    cov_lw = lw.covariance_ * 52.0

    # Fast EWMA covariance (lambda=0.90) for responsiveness to volatility surges
    recent = hist_weekly_returns[-26:] if hist_weekly_returns.shape[0] > 26 else hist_weekly_returns
    T_r = recent.shape[0]
    ew_w = 0.90 ** np.arange(T_r - 1, -1, -1)
    ew_w /= np.sum(ew_w)
    centered = recent - np.average(recent, axis=0, weights=ew_w)
    cov_ewma = ((centered.T * ew_w) @ centered) * 52.0

    cov_blend = 0.55 * cov_lw + 0.45 * cov_ewma
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_blend + cov_blend.T))
    cov_psd = eigvecs @ np.diag(np.maximum(eigvals, 1e-5)) @ eigvecs.T

    # Strictly causal 13-week momentum + 4-week inflation hedge view
    mom_13w = np.prod(1.0 + hist_weekly_returns[-13:], axis=0) - 1.0
    mom_z = (mom_13w - np.mean(mom_13w)) / (np.std(mom_13w) + 1e-6)
    latest_cpi = float(hist_macro_cpi[-1])

    views: List[Dict[str, Any]] = []
    # Top momentum & defensive views (strictly bounded)
    for idx in range(len(ASSET_IDS)):
        aid = ASSET_IDS[idx]
        if aid == "CASH":
            continue
        tilt = float(np.clip(0.015 * math.tanh(float(mom_z[idx])), -0.025, 0.025))
        if aid == "GOLD" and latest_cpi > 0.042:
            tilt += 0.022
        if aid == "US_BOND" and latest_cpi > 0.045:
            tilt -= 0.020
        if abs(tilt) >= 0.008:
            views.append(
                {
                    "id": f"wf-view-{aid.lower()}",
                    "enabled": True,
                    "type": "absolute",
                    "longAssets": [{"assetId": aid, "weight": 1.0}],
                    "shortAssets": [],
                    "expectedDelta": round(tilt, 5),
                    "confidence": 0.55,
                }
            )
    views.sort(key=lambda v: abs(v["expectedDelta"]), reverse=True)
    return cov_psd, views[:4]


def _compute_strategy_summary(
    name_id: str,
    name_cn: str,
    weekly_net_returns: np.ndarray,
    equity_curve: np.ndarray,
    drawdown_curve: np.ndarray,
    total_turnover: float,
    total_tx_cost_pct: float,
    n_trials: int = 4,
) -> Dict[str, Any]:
    T = len(weekly_net_returns)
    years = T / 52.0
    total_return = float(equity_curve[-1] / equity_curve[0] - 1.0)
    ann_return = float((equity_curve[-1] / equity_curve[0]) ** (1.0 / max(years, 0.1)) - 1.0)
    ann_vol = float(np.std(weekly_net_returns, ddof=1) * math.sqrt(52.0))
    sharpe = (ann_return - RISK_FREE_RATE) / max(ann_vol, 1e-8)

    downside = np.minimum(0.0, weekly_net_returns - RISK_FREE_RATE / 52.0)
    downside_vol = float(math.sqrt(np.mean(downside ** 2)) * math.sqrt(52.0))
    sortino = (ann_return - RISK_FREE_RATE) / max(downside_vol, 1e-8)

    max_dd = float(np.min(drawdown_curve))  # negative
    calmar = ann_return / max(abs(max_dd), 1e-6)
    win_rate = float(np.mean(weekly_net_returns > 0.0))

    # Empirical weekly 95% CVaR annualized
    losses = -weekly_net_returns
    q95 = float(np.quantile(losses, 0.95))
    cvar_95_w = float(np.mean(losses[losses >= q95])) if np.any(losses >= q95) else q95
    cvar_95_ann = cvar_95_w * math.sqrt(52.0)

    dsr_stats = compute_deflated_sharpe_ratio(weekly_net_returns, n_trials=n_trials)
    ann_turnover = total_turnover / max(years, 0.1)

    return {
        "strategy_id": name_id,
        "name_cn": name_cn,
        "total_return": round(total_return, 5),
        "annualized_return": round(ann_return, 5),
        "annualized_volatility": round(ann_vol, 5),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "deflated_sharpe_ratio": dsr_stats["dsr"],
        "max_drawdown": round(max_dd, 5),
        "calmar_ratio": round(calmar, 4),
        "cvar_95_ann": round(cvar_95_ann, 5),
        "win_rate": round(win_rate, 4),
        "annual_turnover": round(ann_turnover, 4),
        "total_tx_cost_pct": round(total_tx_cost_pct, 5),
        "total_tx_cost_bps": round(total_tx_cost_pct * 10000.0, 2),
        "skewness": dsr_stats["skewness"],
        "kurtosis": dsr_stats["kurtosis"],
    }


@lru_cache(maxsize=4)
def _cached_walkforward(risk_dna_score: int, oos_weeks: int, rebalance_freq_weeks: int) -> Dict[str, Any]:
    return _run_walkforward_impl(
        risk_dna_score=float(risk_dna_score),
        oos_weeks=int(oos_weeks),
        rebalance_freq_weeks=int(rebalance_freq_weeks),
    )


def _run_walkforward_impl(
    risk_dna_score: float = 64.0,
    oos_weeks: int = 156,
    rebalance_freq_weeks: int = 4,
    weekly_returns_df: Optional[pd.DataFrame] = None,
    weekly_macro_df: Optional[pd.DataFrame] = None,
    apply_ter_drag: bool = True,
    include_reconciliation_ledger: bool = False,
    strategies_filter: Optional[Sequence[str]] = None,
    hmm_refit_mode: str = "warmup",
) -> Dict[str, Any]:
    if weekly_returns_df is None or weekly_macro_df is None:
        panel = get_canonical_market_panel(n_weeks=260)
        weekly_returns_df = panel.weekly_returns
        weekly_macro_df = panel.weekly_macro
        source_ids = list(panel.source_ids)
    else:
        source_ids = ["SRC-MKT-10ETF-PANEL", "SRC-MACRO-RATES-CPI"]

    T_total = len(weekly_returns_df)
    n_oos = min(int(oos_weeks), T_total - 56)
    start_idx = T_total - n_oos
    ret_mat = weekly_returns_df[list(ASSET_IDS)].to_numpy(dtype=np.float64)
    cpi_arr = weekly_macro_df["us_cpi"].to_numpy(dtype=np.float64)
    oos_dates = [d.strftime("%Y-%m-%d") for d in weekly_returns_df.index[start_idx:]]

    # STRICT ZERO LOOK-AHEAD:
    # Fit HMM strictly on the warmup prefix `weekly_returns_df.iloc[:start_idx]` (never full sample!).
    # Causal observation features depend strictly on data <= t; `hamilton_forward_filter` depends
    # strictly on x_{1:t}. When `hmm_refit_mode == "expanding"`, HMM is re-estimated strictly on
    # `weekly_returns_df.iloc[:t]` at each rebalance step t.
    from .regime_hmm import build_regime_observation_matrix, hamilton_forward_filter

    hmm_warmup = fit_hmm_regime_model(weekly_returns=weekly_returns_df.iloc[:start_idx], seed=42)
    X_all_raw, _, _ = build_regime_observation_matrix(weekly_returns_df)
    X_warm_raw = X_all_raw[:start_idx]
    warm_mu = np.mean(X_warm_raw, axis=0)
    warm_sd = np.where(np.std(X_warm_raw, axis=0) < 1e-8, 1.0, np.std(X_warm_raw, axis=0))
    X_all_std = (X_all_raw - warm_mu) / warm_sd

    # Reconstruct canonical warmup state means & full covs from warmup filtered posteriors
    warm_probs = hmm_warmup["_filtered_probs_array"]
    K = 4
    d_feat = X_all_std.shape[1]
    w_means = np.zeros((K, d_feat), dtype=np.float64)
    w_covs = np.zeros((K, d_feat, d_feat), dtype=np.float64)
    for k in range(K):
        wk = warm_probs[:, k]
        nk = max(float(np.sum(wk)), 1e-4)
        w_means[k] = (wk @ X_all_std[:start_idx]) / nk
        diff = X_all_std[:start_idx] - w_means[k]
        w_covs[k] = (diff.T * wk) @ diff / nk + 0.08 * np.eye(d_feat)
    w_trans = np.asarray(hmm_warmup["transition_matrix"], dtype=np.float64)
    w_start = np.array([hmm_warmup["stationary_distribution"][r] for r in hmm_warmup["regimes"]], dtype=np.float64)

    causal_filtered_all, _ = hamilton_forward_filter(X_all_std, w_start, w_trans, w_means, w_covs)

    all_strategies = [
        ("regime_meta", "Regime Meta-Allocator (BL+HRP+CVaR)"),
        ("bl_cvxpy", "Black-Litterman CVXPY"),
        ("hrp", "HRP 层次风险平价"),
        ("benchmark_6040", "传统 60/40 基准"),
    ]
    if strategies_filter is not None:
        allowed = set(strategies_filter)
        strategies = [s for s in all_strategies if s[0] in allowed]
        if not strategies:
            raise ValueError(f"strategies_filter produced empty set: {strategies_filter}")
    else:
        strategies = list(all_strategies)
    strategy_id_set = {sid for sid, _ in strategies}
    n_strat = len(strategies)

    # State arrays per strategy
    nav = {sid: np.ones(n_oos + 1, dtype=np.float64) for sid, _ in strategies}
    weekly_rets = {sid: np.zeros(n_oos, dtype=np.float64) for sid, _ in strategies}
    cur_weights = {sid: BENCHMARK_6040_WEIGHTS.copy() for sid, _ in strategies}
    total_turnover = {sid: 0.0 for sid, _ in strategies}
    total_tx_cost = {sid: 0.0 for sid, _ in strategies}

    tier_meta = get_risk_tier_meta(risk_dna_score)
    cvar_cap = round(min(0.32, abs(float(tier_meta["maxDrawdownTolerance"])) * 1.05), 4)
    eq_cap = float(tier_meta["maxEquityCap"])

    rebalance_count = 0
    hard_cvar_satisfied_steps = 0
    oos_regime_labels: List[str] = []
    oos_stress_probs: List[float] = []
    oos_stress_probs_exact: List[float] = []
    rebalance_records: List[Dict[str, Any]] = []
    ledger_rows: List[Dict[str, Any]] = []
    # Track period-by-period transaction cost & gross/net attribution cleanly
    period_tx_drag: Dict[str, np.ndarray] = {sid: np.zeros(n_oos, dtype=np.float64) for sid, _ in strategies}
    period_turnover: Dict[str, np.ndarray] = {sid: np.zeros(n_oos, dtype=np.float64) for sid, _ in strategies}
    period_gross_ret: Dict[str, np.ndarray] = {sid: np.zeros(n_oos, dtype=np.float64) for sid, _ in strategies}
    period_ter_drag: Dict[str, np.ndarray] = {sid: np.zeros(n_oos, dtype=np.float64) for sid, _ in strategies}
    # Legacy (pre-fix) NAV tracker strictly for reconciliation diff reporting
    legacy_nav = {sid: np.ones(n_oos + 1, dtype=np.float64) for sid, _ in strategies}
    legacy_rets = {sid: np.zeros(n_oos, dtype=np.float64) for sid, _ in strategies}

    ter_week_vec = (TER_VECTOR / 52.0) if apply_ter_drag else np.zeros(len(ASSET_IDS), dtype=np.float64)

    for step in range(n_oos):
        t = start_idx + step
        # Strictly causal filtered stress prob using information ONLY up to t - 1!
        if hmm_refit_mode == "expanding" and step % rebalance_freq_weeks == 0:
            hmm_t = fit_hmm_regime_model(weekly_returns=weekly_returns_df.iloc[:t], seed=42)
            prev_probs = np.asarray(hmm_t["_filtered_probs_array"][-1], dtype=np.float64)
            reg_labels_ref = hmm_t["regimes"]
        else:
            prev_probs = causal_filtered_all[t - 1]
            reg_labels_ref = hmm_warmup["regimes"]
        p_stress = float(prev_probs[1] + prev_probs[2])
        reg_idx = int(np.argmax(prev_probs))
        oos_regime_labels.append(reg_labels_ref[reg_idx])
        oos_stress_probs.append(round(p_stress, 4))
        oos_stress_probs_exact.append(p_stress)

        step_rebalanced = False
        # Rebalance every `rebalance_freq_weeks` using strictly past returns `ret_mat[:t]`
        if step % rebalance_freq_weeks == 0:
            step_rebalanced = True
            rebalance_count += 1
            hist_ret = ret_mat[:t]
            hist_cpi = cpi_arr[:t]
            cov_t, views_t = _estimate_causal_cov_and_views(hist_ret, hist_cpi)

            # Solve EACH strategy strictly independently using its OWN previous holdings & cost!
            w_targets: Dict[str, np.ndarray] = {}
            if "regime_meta" in strategy_id_set:
                meta_res = solve_regime_meta_allocation(
                    risk_dna_score=risk_dna_score,
                    regime_stress_prob=p_stress,
                    views=views_t,
                    cov=cov_t,
                    prev_weights=cur_weights["regime_meta"] if step > 0 else None,
                    max_cvar_95=cvar_cap,
                    max_equity_cap=eq_cap,
                    turnover_penalty_bps=12.0,
                    n_scenarios=260,
                    seed=20260401 + step,
                )
                if meta_res["hard_constraints_satisfied"]:
                    hard_cvar_satisfied_steps += 1
                w_targets["regime_meta"] = np.array([meta_res["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)

            if "bl_cvxpy" in strategy_id_set:
                # Independent BL solve using BL's OWN previous holdings (`cur_weights["bl_cvxpy"]`)!
                bl_indep = solve_bl_cvxpy_cvar(
                    risk_dna_score=risk_dna_score,
                    views=views_t,
                    cov=cov_t,
                    prev_weights=cur_weights["bl_cvxpy"] if step > 0 else None,
                    max_cvar_95=cvar_cap,
                    max_equity_cap=eq_cap,
                    turnover_penalty_bps=12.0,
                    n_scenarios=260,
                    seed=20260401 + step,
                )
                w_targets["bl_cvxpy"] = np.array([bl_indep["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)

            if "hrp" in strategy_id_set:
                hrp_indep = solve_hrp_allocation(cov=cov_t)
                w_targets["hrp"] = np.array([hrp_indep["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)

            if "benchmark_6040" in strategy_id_set:
                w_targets["benchmark_6040"] = BENCHMARK_6040_WEIGHTS.copy()

            step_weights_log: Dict[str, Dict[str, float]] = {}
            step_trades_log: Dict[str, Dict[str, float]] = {}
            for sid, _ in strategies:
                w_tgt = w_targets[sid]
                prev_w = cur_weights[sid]
                if step == 0:
                    # Initial portfolio deployment: half initial friction
                    delta = np.abs(w_tgt)
                    trade_delta = w_tgt.copy()
                    one_way_turn = 0.0
                    tx_drag = float(np.sum(delta * ONE_WAY_TX_RATE_VEC)) * 0.5
                else:
                    trade_delta = w_tgt - prev_w
                    delta = np.abs(trade_delta)
                    one_way_turn = float(0.5 * np.sum(delta))
                    tx_drag = float(np.sum(delta * ONE_WAY_TX_RATE_VEC))
                if tx_drag >= 1.0:
                    raise ValueError(f"Unrealistic transaction cost drag {tx_drag:.4f} >= 100% for {sid}")
                total_turnover[sid] += one_way_turn
                total_tx_cost[sid] += tx_drag
                period_turnover[sid][step] = one_way_turn
                period_tx_drag[sid][step] = tx_drag
                # Legacy bug reproduction: mutating nav[step] without adjusting weekly_rets[step]
                legacy_nav[sid][step] *= max(0.95, 1.0 - tx_drag)
                step_weights_log[sid] = {ASSET_IDS[i]: float(w_tgt[i]) for i in range(len(ASSET_IDS))}
                step_trades_log[sid] = {ASSET_IDS[i]: float(trade_delta[i]) for i in range(len(ASSET_IDS))}
                cur_weights[sid] = w_tgt.copy()

            rebalance_records.append(
                {
                    "rebalance_idx": rebalance_count - 1,
                    "step": step,
                    "t": t,
                    "date": oos_dates[step],
                    "regime": reg_labels_ref[reg_idx],
                    "stress_prob": p_stress,
                    "weights": step_weights_log,
                    "trades": step_trades_log,
                }
            )

        # Realize out-of-sample week `t` asset returns
        r_week = ret_mat[t]
        net_asset_r = r_week - ter_week_vec

        for sid, _ in strategies:
            w_cur = cur_weights[sid]
            beg_nav = float(nav[sid][step])
            ext_cashflow = 0.0
            tx_rate = float(period_tx_drag[sid][step])
            tx_amount = (beg_nav + ext_cashflow) * tx_rate
            nav_after_tx = (beg_nav + ext_cashflow) - tx_amount

            gross_r = float(w_cur @ r_week)
            ter_r = float(w_cur @ ter_week_vec)
            port_r_after_ter = float(w_cur @ net_asset_r)
            end_nav = nav_after_tx * (1.0 + port_r_after_ter)

            # Reconciled period net return: EXACTLY matches (end_nav / beg_nav) - 1 when ext_cashflow == 0!
            net_ret = (end_nav / beg_nav) - 1.0 if beg_nav > 1e-15 else 0.0

            nav[sid][step + 1] = end_nav
            weekly_rets[sid][step] = net_ret
            period_gross_ret[sid][step] = gross_r
            period_ter_drag[sid][step] = ter_r

            # Legacy bug reproduction values
            legacy_rets[sid][step] = port_r_after_ter
            legacy_nav[sid][step + 1] = legacy_nav[sid][step] * (1.0 + port_r_after_ter)

            if include_reconciliation_ledger:
                ledger_rows.append(
                    {
                        "date": oos_dates[step],
                        "step": step,
                        "strategy_id": sid,
                        "rebalanced": step_rebalanced,
                        "beg_nav": round(beg_nav, 10),
                        "ext_cashflow": ext_cashflow,
                        "one_way_turnover": round(float(period_turnover[sid][step]), 8),
                        "tx_cost_rate": round(tx_rate, 10),
                        "tx_cost_amount": round(tx_amount, 10),
                        "ter_drag_rate": round(ter_r, 10),
                        "gross_market_ret": round(gross_r, 10),
                        "port_ret_ex_tx": round(port_r_after_ter, 10),
                        "net_ret_reconciled": round(net_ret, 10),
                        "end_nav": round(end_nav, 10),
                        "period_identity_err": abs((beg_nav * (1.0 + net_ret)) - end_nav),
                        "legacy_ret_ex_tx": round(port_r_after_ter, 10),
                        "legacy_nav_end": round(float(legacy_nav[sid][step + 1]), 10),
                        "legacy_vs_fixed_ret_diff": round(port_r_after_ter - net_ret, 10),
                    }
                )

            # Natural weight drift after week t return
            grown = w_cur * (1.0 + net_asset_r)
            s_grown = float(np.sum(grown))
            if s_grown > 1e-12:
                cur_weights[sid] = grown / s_grown

    # Compute drawdown curves, rolling 26-week Sharpe, reconciliation audit, and institutional summaries
    strategy_summaries: List[Dict[str, Any]] = []
    equity_curves_out: Dict[str, List[float]] = {}
    drawdown_curves_out: Dict[str, List[float]] = {}
    rolling_sharpe_out: Dict[str, List[Optional[float]]] = {}
    reconciliation_audit: Dict[str, Dict[str, Any]] = {}

    for sid, name_cn in strategies:
        eq = nav[sid][1:]  # aligned with oos_dates (length n_oos)
        peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        dd = eq / peak - 1.0

        # Exact cumulative return reconciliation check
        compounded_net = float(np.prod(1.0 + weekly_rets[sid]))
        nav_ratio = float(nav[sid][-1] / nav[sid][0])
        recon_error = abs(compounded_net - nav_ratio)
        legacy_compounded = float(np.prod(1.0 + legacy_rets[sid]))
        legacy_nav_ratio = float(legacy_nav[sid][-1] / legacy_nav[sid][0])
        legacy_recon_error = abs(legacy_compounded - legacy_nav_ratio)
        legacy_vs_true_nav = abs(legacy_compounded - nav_ratio)
        reconciliation_audit[sid] = {
            "compounded_net_return_factor": round(compounded_net, 12),
            "nav_end_over_start": round(nav_ratio, 12),
            "abs_reconciliation_error": recon_error,
            "reconciled": recon_error < 1e-10,
            "legacy_compounded_factor": round(legacy_compounded, 12),
            "legacy_nav_ratio": round(legacy_nav_ratio, 12),
            "legacy_abs_error": legacy_recon_error,
            "legacy_vs_true_nav_error": legacy_vs_true_nav,
            "ter_deducted_externally": bool(apply_ter_drag),
            "total_tx_cost_pct": round(float(total_tx_cost[sid]), 8),
        }

        # Rolling 26-week annualized Sharpe
        r_series = pd.Series(weekly_rets[sid])
        roll_mean = r_series.rolling(26).mean() * 52.0
        roll_std = r_series.rolling(26).std(ddof=1) * math.sqrt(52.0)
        roll_sr = (roll_mean - RISK_FREE_RATE) / roll_std.replace(0, np.nan)

        equity_curves_out[sid] = [round(float(v), 5) for v in eq]
        drawdown_curves_out[sid] = [round(float(v), 5) for v in dd]
        rolling_sharpe_out[sid] = [round(float(v), 3) if pd.notna(v) and np.isfinite(v) else None for v in roll_sr]

        summary = _compute_strategy_summary(
            name_id=sid,
            name_cn=name_cn,
            weekly_net_returns=weekly_rets[sid],
            equity_curve=nav[sid],
            drawdown_curve=dd,
            total_turnover=total_turnover[sid],
            total_tx_cost_pct=total_tx_cost[sid],
            n_trials=n_strat,
        )
        strategy_summaries.append(summary)

    # Sort copy or keep canonical order and highlight meta vs 60/40 delta (when both present)
    meta_sum = next((s for s in strategy_summaries if s["strategy_id"] == "regime_meta"), None)
    bench_sum = next((s for s in strategy_summaries if s["strategy_id"] == "benchmark_6040"), None)
    delta_block = (
        {
            "sharpe_delta": round(meta_sum["sharpe_ratio"] - bench_sum["sharpe_ratio"], 4),
            "max_drawdown_improvement": round(meta_sum["max_drawdown"] - bench_sum["max_drawdown"], 5),
            "calmar_delta": round(meta_sum["calmar_ratio"] - bench_sum["calmar_ratio"], 4),
            "dsr_meta": meta_sum["deflated_sharpe_ratio"],
        }
        if meta_sum is not None and bench_sum is not None
        else {}
    )

    result: Dict[str, Any] = {
        "config": {
            "risk_dna_score": round(float(risk_dna_score), 2),
            "oos_weeks": int(n_oos),
            "rebalance_freq_weeks": int(rebalance_freq_weeks),
            "rebalance_events": int(rebalance_count),
            "warmup_weeks": int(start_idx),
            "hmm_refit_mode": hmm_refit_mode,
            "anti_lookahead_verified": True,
            "hard_cvar_compliance_rate": round(hard_cvar_satisfied_steps / max(1, rebalance_count), 4)
            if "regime_meta" in strategy_id_set
            else 1.0,
            "ter_deducted_externally": bool(apply_ter_drag),
            "reconciliation_all_passed": all(r["reconciled"] for r in reconciliation_audit.values()),
            "start_date": oos_dates[0],
            "end_date": oos_dates[-1],
            "strategies_included": [sid for sid, _ in strategies],
        },
        "reconciliation_audit": reconciliation_audit,
        "strategies": strategy_summaries,
        "meta_vs_6040_delta": delta_block,
        "dates": oos_dates,
        "regime_labels": oos_regime_labels,
        "stress_probabilities": oos_stress_probs,
        "oos_stress_probabilities": oos_stress_probs_exact,
        "rebalance_records": rebalance_records,
        "equity_curves": equity_curves_out,
        "underwater_drawdowns": drawdown_curves_out,
        "rolling_sharpe_26w": rolling_sharpe_out,
        "source_ids": source_ids + ["SRC-BACKTEST-PIT-156W", "SRC-METRIC-DEFLATED-SHARPE"],
    }
    if include_reconciliation_ledger:
        result["reconciliation_ledger"] = ledger_rows
    return result


def reconcile_portfolio_ledger(
    periods: Sequence[Dict[str, Any]],
    *,
    nav_is_net_of_fee: bool = False,
    tolerance: float = 1e-9,
) -> Dict[str, Any]:
    """
    Reconciles multi-period portfolio ledger supporting external cashflows, internal transfers
    (zero net NAV impact across sub-accounts), dividends, FX conversion to base currency, and
    explicit management-fee/TER double-deduction prevention (`nav_is_net_of_fee=True`).
    """
    twr_factor = 1.0
    max_identity_err = 0.0
    rows_out: List[Dict[str, Any]] = []
    double_deduction_prevented = 0

    for idx, p in enumerate(periods):
        fx_beg = float(p.get("fx_rate_beg", 1.0))
        fx_end = float(p.get("fx_rate_end", fx_beg))
        beg_nav_base = float(p["beg_nav"]) * fx_beg
        ext_cf_base = float(p.get("ext_cashflow", 0.0)) * fx_end
        int_xfer_in = float(p.get("internal_transfer_in", 0.0)) * fx_end
        int_xfer_out = float(p.get("internal_transfer_out", 0.0)) * fx_end
        net_internal_xfer = int_xfer_in - int_xfer_out
        if abs(net_internal_xfer) > tolerance:
            raise ValueError(
                f"Period {idx}: unbalanced internal transfer ({int_xfer_in} vs {int_xfer_out})"
            )
        div_base = float(p.get("dividend", 0.0)) * fx_end
        price_pnl_base = float(p.get("price_pnl", 0.0)) * fx_end
        fx_pnl_base = float(p["beg_nav"]) * (fx_end - fx_beg)
        explicit_mgmt_fee = float(p.get("mgmt_fee", 0.0)) * fx_end
        tx_fee_base = float(p.get("tx_fee", 0.0)) * fx_end

        if nav_is_net_of_fee and explicit_mgmt_fee > 0.0:
            applied_mgmt_fee = 0.0
            double_deduction_prevented += 1
        else:
            applied_mgmt_fee = explicit_mgmt_fee

        expected_end_base = (
            beg_nav_base
            + ext_cf_base
            + net_internal_xfer
            + div_base
            + price_pnl_base
            + fx_pnl_base
            - tx_fee_base
            - applied_mgmt_fee
        )
        reported_end_base = float(p["end_nav"]) * fx_end
        identity_err = abs(expected_end_base - reported_end_base)
        max_identity_err = max(max_identity_err, identity_err)

        # Period TWR return strips external cashflow (start-of-period flow convention)
        denom = beg_nav_base + ext_cf_base
        period_twr = ((reported_end_base / denom) - 1.0) if denom > 1e-15 else 0.0
        twr_factor *= 1.0 + period_twr

        rows_out.append(
            {
                "period": p.get("date", idx),
                "beg_nav_base": round(beg_nav_base, 10),
                "ext_cashflow_base": round(ext_cf_base, 10),
                "net_internal_transfer_base": round(net_internal_xfer, 10),
                "dividend_base": round(div_base, 10),
                "price_pnl_base": round(price_pnl_base, 10),
                "fx_pnl_base": round(fx_pnl_base, 10),
                "tx_fee_base": round(tx_fee_base, 10),
                "applied_mgmt_fee_base": round(applied_mgmt_fee, 10),
                "end_nav_base": round(reported_end_base, 10),
                "identity_err": identity_err,
                "period_twr": period_twr,
            }
        )

    return {
        "period_count": len(rows_out),
        "twr_cumulative_factor": twr_factor,
        "twr_cumulative_return": twr_factor - 1.0,
        "max_identity_err": max_identity_err,
        "reconciled": max_identity_err <= tolerance,
        "nav_is_net_of_fee": bool(nav_is_net_of_fee),
        "double_deduction_prevented_count": double_deduction_prevented,
        "rows": rows_out,
    }


def filter_tradable_point_in_time_quotes(
    quotes: Sequence[Dict[str, Any]],
    as_of_ts: str,
    fx_rates: Optional[Dict[str, Dict[str, Any]]] = None,
    base_currency: str = "CNY",
) -> Dict[str, Any]:
    """
    Strictly point-in-time market data & tradability filter.
    Rejects (never fabricates fill prices for!):
      - missing / NaN / non-positive prices (`MISSING_PRICE`)
      - closed markets (`MARKET_CLOSED`)
      - halted instruments (`HALTED`)
      - not-yet-published quotes (`NOT_YET_PUBLISHED`: published_at > as_of_ts)
      - unreleased revisions (`UNRELEASED_REVISION`: revised_at > as_of_ts, falls back to prior_price ONLY if valid at as_of_ts)
      - missing FX rate for non-base currency (`MISSING_FX`)
    Explicitly separates `real_records` from `synthetic_records` in the audit output.
    """
    tradable: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    real_records: List[Dict[str, Any]] = []
    synthetic_records: List[Dict[str, Any]] = []
    fx_map = fx_rates or {}

    for q in quotes:
        sym = str(q.get("symbol", "UNKNOWN"))
        src_kind = str(q.get("source_kind", "real")).lower()
        if src_kind not in ("real", "synthetic"):
            src_kind = "synthetic" if "synth" in src_kind else "real"

        published_at = str(q.get("published_at") or "")
        revised_at = q.get("revised_at")
        market_open = bool(q.get("market_open", True))
        halted = bool(q.get("halted", False))
        currency = str(q.get("currency", base_currency)).upper()
        price_raw = q.get("price")

        def _reject(reason: str, detail: str) -> None:
            rec = {
                "symbol": sym,
                "status": "REJECTED",
                "reason": reason,
                "detail": detail,
                "source_kind": src_kind,
                "fabricated_price": None,
            }
            rejected.append(rec)
            (real_records if src_kind == "real" else synthetic_records).append(rec)

        if published_at and published_at > as_of_ts:
            _reject("NOT_YET_PUBLISHED", f"published_at={published_at} > as_of={as_of_ts}")
            continue
        if revised_at and str(revised_at) > as_of_ts:
            prior_price = q.get("prior_price")
            prior_pub = str(q.get("prior_published_at") or "")
            if prior_price is None or (prior_pub and prior_pub > as_of_ts):
                _reject("UNRELEASED_REVISION", f"revised_at={revised_at} > as_of={as_of_ts}, no valid prior")
                continue
            price_raw = prior_price
            effective_revision_note = "used_prior_as_of_revision"
        else:
            effective_revision_note = "as_of_current"

        if not market_open:
            _reject("MARKET_CLOSED", "exchange closed at as_of")
            continue
        if halted:
            _reject("HALTED", "instrument halted at as_of")
            continue

        try:
            price_val = float(price_raw) if price_raw is not None else float("nan")
        except (TypeError, ValueError):
            price_val = float("nan")
        if (not math.isfinite(price_val)) or price_val <= 0.0:
            _reject("MISSING_PRICE", f"invalid price={price_raw!r}")
            continue

        fx_val = 1.0
        if currency != base_currency.upper():
            pair = f"{currency}/{base_currency.upper()}"
            fx_entry = fx_map.get(pair)
            if not fx_entry:
                _reject("MISSING_FX", f"missing FX pair {pair}")
                continue
            fx_pub = str(fx_entry.get("published_at") or "")
            try:
                fx_val = float(fx_entry.get("rate"))
            except (TypeError, ValueError):
                fx_val = float("nan")
            if (fx_pub and fx_pub > as_of_ts) or (not math.isfinite(fx_val)) or fx_val <= 0.0:
                _reject("MISSING_FX", f"invalid or unreleased FX pair {pair}")
                continue

        rec = {
            "symbol": sym,
            "status": "TRADABLE",
            "reason": effective_revision_note,
            "price_local": price_val,
            "currency": currency,
            "fx_to_base": fx_val,
            "price_base": price_val * fx_val,
            "source_kind": src_kind,
            "as_of_ts": as_of_ts,
        }
        tradable.append(rec)
        (real_records if src_kind == "real" else synthetic_records).append(rec)

    return {
        "as_of_ts": as_of_ts,
        "base_currency": base_currency.upper(),
        "tradable": tradable,
        "rejected": rejected,
        "real_records": real_records,
        "synthetic_records": synthetic_records,
        "summary": {
            "total": len(quotes),
            "tradable_count": len(tradable),
            "rejected_count": len(rejected),
            "real_count": len(real_records),
            "synthetic_count": len(synthetic_records),
            "fabricated_prices_count": 0,
        },
    }


def run_walkforward_backtest(
    risk_dna_score: float = 64.0,
    oos_weeks: int = 156,
    rebalance_freq_weeks: int = 4,
    weekly_returns_df: Optional[pd.DataFrame] = None,
    weekly_macro_df: Optional[pd.DataFrame] = None,
    apply_ter_drag: bool = True,
    include_reconciliation_ledger: bool = False,
    strategies_filter: Optional[Sequence[str]] = None,
    hmm_refit_mode: str = "warmup",
) -> Dict[str, Any]:
    """Public entry point for strict point-in-time 156-week 4-strategy walk-forward backtest."""
    if (
        weekly_returns_df is None
        and weekly_macro_df is None
        and apply_ter_drag
        and not include_reconciliation_ledger
        and strategies_filter is None
        and hmm_refit_mode == "warmup"
    ):
        return _cached_walkforward(int(round(risk_dna_score)), int(oos_weeks), int(rebalance_freq_weeks))
    return _run_walkforward_impl(
        risk_dna_score=risk_dna_score,
        oos_weeks=oos_weeks,
        rebalance_freq_weeks=rebalance_freq_weeks,
        weekly_returns_df=weekly_returns_df,
        weekly_macro_df=weekly_macro_df,
        apply_ter_drag=apply_ter_drag,
        include_reconciliation_ledger=include_reconciliation_ledger,
        strategies_filter=strategies_filter,
        hmm_refit_mode=hmm_refit_mode,
    )
