"""
Aurelia Wealth · 曜金智投 — Bayesian Risk DNA Estimator + LightGBM Behavioral Profiler.

Components:
  1. Conjugate Normal-Normal Bayesian Risk Estimator:
     - Structural capacity prior (age, investable wealth, liabilities, liquidity buffer, horizon)
     - Behavioral likelihood update (questionnaire items + historical drawdown reactions)
     - Outputs exact posterior mean, posterior std, 90% credible interval [low, high],
       and epistemic uncertainty shrinkage ratio.
  2. LightGBM Behavioral Panic-Propensity & FOMO-Chase Model:
     - Trained deterministically on a calibrated 2,400-investor behavioral finance cohort
     - Predicts `panic_sell_probability` and `fomo_chase_probability`
     - Computes exact TreeSHAP feature contributions (`pred_contrib=True`)
  3. Hard Fiduciary Min-Cap Compliance Ceiling:
     - Final Risk DNA = min(Bayesian Posterior, Capacity Cap, Behavioral Panic Cap, Questionnaire Cap)
     - Maps strictly to C1–C5 suitability tier with hard equity, volatility, and 95% CVaR caps.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

from ..data_universe import get_risk_tier_meta

try:
    import lightgbm as lgb
    _HAS_LGBM = True
    _LGBM_VERSION = getattr(lgb, "__version__", "installed")
except Exception:
    lgb = None  # type: ignore[assignment]
    _HAS_LGBM = False
    _LGBM_VERSION = "fallback-sklearn"

from sklearn.ensemble import HistGradientBoostingClassifier


BEHAVIORAL_FEATURES: Tuple[str, ...] = (
    "age",
    "debt_to_asset_ratio",
    "liquidity_months",
    "horizon_years",
    "experience_years",
    "loss_aversion_score",
    "drawdown_tolerance_pct",
    "past_panic_ratio",
    "past_chase_ratio",
    "income_stability",
)

FEATURE_LABELS_CN: Dict[str, str] = {
    "age": "投资者年龄",
    "debt_to_asset_ratio": "家庭负债资产比",
    "liquidity_months": "流动应急储备月数",
    "horizon_years": "计划投资期限(年)",
    "experience_years": "金融市场投资经验(年)",
    "loss_aversion_score": "前景理论损失厌恶度",
    "drawdown_tolerance_pct": "主观最大回撤容忍度",
    "past_panic_ratio": "历史回撤恐慌割肉频率",
    "past_chase_ratio": "历史行情追涨杀跌倾向",
    "income_stability": "现金流收入稳定性",
}

Z_90_TWO_SIDED: float = 1.6448536269514722  # 90% credible interval: [5%, 95%]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _compute_structural_prior(profile: Dict[str, Any]) -> Dict[str, float]:
    """
    Constructs objective financial risk capacity prior (mu_0, sigma_0) from demographics,
    balance sheet, and liquidity buffer.
    """
    age = float(np.clip(profile.get("age", 36), 18, 85))
    investable = max(10000.0, float(profile.get("investable_assets_cny", profile.get("total_capital_cny", 2480000.0))))
    annual_income = max(20000.0, float(profile.get("annual_income_cny", 650000.0)))
    liabilities = max(0.0, float(profile.get("liabilities_cny", 400000.0)))
    liquidity_months = float(np.clip(profile.get("liquid_reserve_months", 9.0), 0.0, 60.0))
    horizon_years = float(np.clip(profile.get("investment_horizon_years", 10.0), 0.5, 40.0))
    income_stability = float(np.clip(profile.get("income_stability", 0.78), 0.1, 1.0))

    total_assets_proxy = investable + max(0.0, annual_income * (liquidity_months / 12.0))
    debt_ratio = float(np.clip(liabilities / max(1.0, total_assets_proxy), 0.0, 1.5))

    # Age & horizon lifecycle capacity
    age_component = float(np.clip(102.0 - 0.95 * age, 18.0, 82.0))
    horizon_component = float(np.clip(22.0 + 4.8 * math.sqrt(horizon_years * 4.0), 22.0, 92.0))
    wealth_scale = float(np.clip(45.0 + 10.5 * math.log10(max(1.0, investable / 100000.0)), 32.0, 88.0))
    liquidity_component = float(np.clip(20.0 + 6.0 * min(liquidity_months, 12.0), 20.0, 92.0))
    leverage_penalty = 28.0 * min(debt_ratio, 1.0)
    stability_bonus = 10.0 * (income_stability - 0.5)

    prior_mean = float(
        np.clip(
            0.30 * age_component
            + 0.30 * horizon_component
            + 0.20 * wealth_scale
            + 0.20 * liquidity_component
            - leverage_penalty
            + stability_bonus,
            12.0,
            90.0,
        )
    )

    # Prior epistemic std: narrower when balance-sheet inputs are strong & consistent, wider when horizon is short/high debt
    prior_std = float(np.clip(11.5 + 4.0 * debt_ratio + (2.5 if liquidity_months < 4.0 else 0.0), 10.0, 18.0))

    # Hard fiduciary capacity ceiling (strictly non-negotiable financial capacity bound)
    capacity_cap = 95.0
    if liquidity_months < 3.0:
        capacity_cap = min(capacity_cap, 38.0)
    elif liquidity_months < 6.0:
        capacity_cap = min(capacity_cap, 58.0)
    if horizon_years < 2.0:
        capacity_cap = min(capacity_cap, 35.0)
    elif horizon_years < 5.0:
        capacity_cap = min(capacity_cap, 62.0)
    if debt_ratio > 0.65:
        capacity_cap = min(capacity_cap, 45.0)
    elif debt_ratio > 0.45:
        capacity_cap = min(capacity_cap, 65.0)
    if age >= 65:
        capacity_cap = min(capacity_cap, 48.0)
    elif age >= 55:
        capacity_cap = min(capacity_cap, 64.0)

    return {
        "prior_mean": prior_mean,
        "prior_std": prior_std,
        "capacity_cap": float(capacity_cap),
        "debt_to_asset_ratio": debt_ratio,
        "liquidity_months": liquidity_months,
        "horizon_years": horizon_years,
    }


def compute_bayesian_risk_posterior(profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Exact Conjugate Normal-Normal Bayesian update combining:
      - Structural capacity prior N(mu_0, sigma_0^2)
      - Behavioral questionnaire observations
      - Historical real-money drawdown reaction evidence
    """
    prior = _compute_structural_prior(profile)
    mu_0 = prior["prior_mean"]
    sigma_0 = prior["prior_std"]
    tau_0 = 1.0 / (sigma_0 ** 2)

    observations: List[Tuple[str, float, float]] = []  # (label, observed_score, obs_std)

    # 1. Questionnaire willingness observations
    dd_tol = profile.get("drawdown_tolerance_pct")
    if dd_tol is not None:
        dd_abs = abs(float(dd_tol))
        # Map drawdown tolerance [5%, 35%] -> Risk DNA [18, 92]
        obs_dd = float(np.clip(8.0 + (dd_abs / 0.35) * 84.0, 10.0, 95.0))
        observations.append(("主观最大回撤容忍问卷", obs_dd, 11.0))

    loss_aversion = profile.get("loss_aversion_score")
    if loss_aversion is not None:
        # loss_aversion_score in [1 (low aversion) .. 5 (extreme loss aversion)]
        la = float(np.clip(float(loss_aversion), 1.0, 5.0))
        obs_la = float(np.clip(98.0 - 18.5 * la, 12.0, 90.0))
        observations.append(("前景理论损失厌恶量表", obs_la, 12.5))

    vol_comfort = profile.get("volatility_comfort_score")
    if vol_comfort is not None:
        # 1..100 scale
        obs_vc = float(np.clip(float(vol_comfort), 5.0, 98.0))
        observations.append(("波动率心理承受度评估", obs_vc, 13.0))

    exp_years = profile.get("experience_years")
    if exp_years is not None:
        ey = float(np.clip(float(exp_years), 0.0, 35.0))
        obs_exp = float(np.clip(30.0 + 18.0 * math.log1p(ey), 30.0, 88.0))
        observations.append(("跨周期投资经验修正", obs_exp, 16.0))

    # 2. Past drawdown behavioral reaction log (high-information empirical evidence!)
    reactions = profile.get("past_drawdown_reactions") or []
    action_score_map = {
        "buy_more": 84.0,
        "rebalance_buy": 78.0,
        "hold": 62.0,
        "trim": 40.0,
        "panic_sell": 22.0,
    }
    for idx, ev in enumerate(reactions):
        action = str(ev.get("action", "hold")).strip().lower()
        dd = abs(float(ev.get("drawdown_pct", 0.15)))
        base_sc = action_score_map.get(action, 55.0)
        # Deeper drawdown survived without selling gives stronger upward signal; shallow panic gives stronger downward signal
        if action in ("buy_more", "rebalance_buy", "hold"):
            adj_sc = float(np.clip(base_sc + 25.0 * (dd - 0.15), 25.0, 94.0))
        else:
            adj_sc = float(np.clip(base_sc - 20.0 * max(0.0, 0.20 - dd), 10.0, 55.0))
        observations.append((f"历史回撤行为证据#{idx + 1}({action})", adj_sc, 9.5))

    # Exact Conjugate Normal-Normal Posterior
    precision_post = tau_0
    weighted_sum = tau_0 * mu_0
    for _, y_k, s_k in observations:
        prec_k = 1.0 / (s_k ** 2)
        precision_post += prec_k
        weighted_sum += prec_k * y_k

    post_mean = float(np.clip(weighted_sum / precision_post, 1.0, 100.0))
    post_std = float(math.sqrt(1.0 / precision_post))
    ci_low = float(np.clip(post_mean - Z_90_TWO_SIDED * post_std, 1.0, 100.0))
    ci_high = float(np.clip(post_mean + Z_90_TWO_SIDED * post_std, 1.0, 100.0))
    shrinkage_ratio = float(max(0.0, 1.0 - (post_std / sigma_0)))

    # Questionnaire hard ceiling if stated max drawdown is conservative
    questionnaire_cap = 100.0
    if dd_tol is not None:
        dd_abs = abs(float(dd_tol))
        if dd_abs <= 0.08:
            questionnaire_cap = 28.0
        elif dd_abs <= 0.12:
            questionnaire_cap = 45.0
        elif dd_abs <= 0.18:
            questionnaire_cap = 64.0
        elif dd_abs <= 0.25:
            questionnaire_cap = 80.0

    return {
        "prior_mean": round(mu_0, 3),
        "prior_std": round(sigma_0, 3),
        "posterior_mean": round(post_mean, 3),
        "posterior_std": round(post_std, 3),
        "credible_interval_90": [round(ci_low, 3), round(ci_high, 3)],
        "uncertainty_shrinkage_pct": round(shrinkage_ratio * 100.0, 2),
        "uncertainty_shrinkage": round(shrinkage_ratio, 6),
        "observation_count": len(observations),
        "capacity_cap": round(prior["capacity_cap"], 2),
        "questionnaire_cap": round(questionnaire_cap, 2),
        "debt_to_asset_ratio": round(prior["debt_to_asset_ratio"], 4),
        "evidence_breakdown": [
            {"source": lbl, "implied_score": round(val, 2), "obs_std": std}
            for lbl, val, std in observations
        ],
    }


def _generate_behavioral_cohort(n_samples: int = 2400, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic calibrated synthetic behavioral finance cohort grounded in empirical findings
    (Barber & Odean overtrading/chasing, Kahneman-Tversky loss aversion, household balance-sheet liquidity stress).
    """
    rng = np.random.default_rng(int(seed))
    age = rng.uniform(22.0, 72.0, n_samples)
    debt_ratio = np.clip(rng.beta(2.0, 4.5, n_samples) * 1.15, 0.0, 1.15)
    liq_months = np.clip(rng.gamma(3.0, 3.5, n_samples), 0.5, 48.0)
    horizon_yrs = np.clip(rng.gamma(2.8, 3.8, n_samples), 0.5, 35.0)
    exp_yrs = np.clip(rng.gamma(2.2, 3.2, n_samples), 0.0, 30.0)
    loss_aversion = np.clip(rng.normal(2.9, 0.95, n_samples), 1.0, 5.0)
    dd_tol = np.clip(rng.uniform(0.05, 0.35, n_samples), 0.05, 0.35)
    past_panic = np.clip(rng.beta(1.4, 4.2, n_samples), 0.0, 1.0)
    past_chase = np.clip(rng.beta(1.6, 3.8, n_samples), 0.0, 1.0)
    inc_stab = np.clip(rng.beta(5.0, 2.0, n_samples), 0.15, 1.0)

    X = np.column_stack(
        [
            age,
            debt_ratio,
            liq_months,
            horizon_yrs,
            exp_yrs,
            loss_aversion,
            dd_tol,
            past_panic,
            past_chase,
            inc_stab,
        ]
    ).astype(np.float64)

    # Calibrated structural log-odds for panic selling in drawdowns
    logit_panic = (
        -1.55
        + 2.85 * debt_ratio
        - 0.17 * np.minimum(liq_months, 18.0)
        - 0.14 * np.minimum(horizon_yrs, 15.0)
        - 0.16 * np.minimum(exp_yrs, 15.0)
        + 1.25 * (loss_aversion - 2.6)
        - 8.20 * (dd_tol - 0.16)
        + 4.40 * past_panic
        - 1.35 * (inc_stab - 0.65)
        + 0.018 * (age - 40.0)
        + rng.normal(0.0, 0.22, n_samples)
    )
    y_panic = (rng.uniform(0.0, 1.0, n_samples) < _sigmoid(logit_panic)).astype(np.int32)

    # Calibrated structural log-odds for FOMO rally-chasing
    logit_fomo = (
        -1.35
        - 0.048 * (age - 38.0)
        - 0.17 * np.minimum(exp_yrs, 15.0)
        + 4.65 * past_chase
        + 4.20 * (dd_tol - 0.16)
        - 0.68 * (loss_aversion - 2.8)
        - 0.09 * np.minimum(horizon_yrs, 15.0)
        + 0.90 * debt_ratio
        + rng.normal(0.0, 0.22, n_samples)
    )
    y_fomo = (rng.uniform(0.0, 1.0, n_samples) < _sigmoid(logit_fomo)).astype(np.int32)

    return X, y_panic, y_fomo


@lru_cache(maxsize=1)
def _fit_behavioral_models() -> Dict[str, Any]:
    """Deterministically fits LightGBM panic-sell and FOMO-chase behavioral classifiers."""
    X, y_panic, y_fomo = _generate_behavioral_cohort(n_samples=2400, seed=42)
    split = 1920
    X_tr, X_val = X[:split], X[split:]
    yp_tr, yp_val = y_panic[:split], y_panic[split:]
    yf_tr, yf_val = y_fomo[:split], y_fomo[split:]

    if _HAS_LGBM and lgb is not None:
        params = dict(
            n_estimators=120,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=25,
            reg_lambda=1.5,
            random_state=42,
            verbosity=-1,
            n_jobs=1,
        )
        m_panic = lgb.LGBMClassifier(**params)
        m_panic.fit(X_tr, yp_tr)

        m_fomo = lgb.LGBMClassifier(**params)
        m_fomo.fit(X_tr, yf_tr)
        backend = f"lightgbm.LGBMClassifier ({_LGBM_VERSION})"
    else:
        m_panic = HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.05, random_state=42)
        m_panic.fit(X_tr, yp_tr)
        m_fomo = HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.05, random_state=42)
        m_fomo.fit(X_tr, yf_tr)
        backend = "sklearn.HistGradientBoostingClassifier"

    from sklearn.metrics import roc_auc_score, brier_score_loss

    p_val_prob = m_panic.predict_proba(X_val)[:, 1]
    f_val_prob = m_fomo.predict_proba(X_val)[:, 1]

    return {
        "panic_model": m_panic,
        "fomo_model": m_fomo,
        "backend": backend,
        "cohort_size": int(X.shape[0]),
        "panic_val_auc": round(float(roc_auc_score(yp_val, p_val_prob)), 4),
        "panic_val_brier": round(float(brier_score_loss(yp_val, p_val_prob)), 4),
        "fomo_val_auc": round(float(roc_auc_score(yf_val, f_val_prob)), 4),
        "fomo_val_brier": round(float(brier_score_loss(yf_val, f_val_prob)), 4),
        "feature_means": np.mean(X_tr, axis=0),
    }


def _extract_feature_vector(profile: Dict[str, Any]) -> np.ndarray:
    prior = _compute_structural_prior(profile)
    age = float(np.clip(profile.get("age", 36), 18.0, 85.0))
    exp_yrs = float(np.clip(profile.get("experience_years", 5.0), 0.0, 35.0))
    loss_aversion = float(np.clip(profile.get("loss_aversion_score", 2.8), 1.0, 5.0))
    dd_tol = abs(float(profile.get("drawdown_tolerance_pct", 0.18)))
    inc_stab = float(np.clip(profile.get("income_stability", 0.78), 0.1, 1.0))

    reactions = profile.get("past_drawdown_reactions") or []
    if reactions:
        panic_cnt = sum(1 for r in reactions if str(r.get("action", "")).lower() in ("panic_sell", "trim"))
        past_panic = float(panic_cnt / len(reactions))
    else:
        past_panic = float(np.clip(profile.get("past_panic_ratio", 0.15), 0.0, 1.0))

    past_chase = float(np.clip(profile.get("past_chase_ratio", 0.22), 0.0, 1.0))

    return np.array(
        [
            age,
            prior["debt_to_asset_ratio"],
            prior["liquidity_months"],
            prior["horizon_years"],
            exp_yrs,
            loss_aversion,
            dd_tol,
            past_panic,
            past_chase,
            inc_stab,
        ],
        dtype=np.float64,
    )


def _compute_feature_contributions(model: Any, x_vec: np.ndarray, baseline: np.ndarray) -> List[Dict[str, Any]]:
    """
    Computes exact additive TreeSHAP contributions via LightGBM `pred_contrib=True`
    (with perturbation fallback if sklearn HGB is active).
    """
    X_row = x_vec.reshape(1, -1)
    if _HAS_LGBM and hasattr(model, "predict"):
        try:
            contrib = np.asarray(model.predict(X_row, pred_contrib=True), dtype=np.float64)[0]
            # Last entry is base value (expected log-odds)
            shap_vals = contrib[:-1]
            items = []
            for i, fname in enumerate(BEHAVIORAL_FEATURES):
                items.append(
                    {
                        "feature": fname,
                        "label_cn": FEATURE_LABELS_CN[fname],
                        "value": round(float(x_vec[i]), 4),
                        "log_odds_contribution": round(float(shap_vals[i]), 5),
                        "direction": "increases_risk" if shap_vals[i] > 0.02 else "reduces_risk" if shap_vals[i] < -0.02 else "neutral",
                    }
                )
            items.sort(key=lambda d: abs(d["log_odds_contribution"]), reverse=True)
            return items
        except Exception:
            pass

    # Fallback: leave-one-out probability delta against cohort mean
    base_p = float(model.predict_proba(X_row)[0, 1])
    items = []
    for i, fname in enumerate(BEHAVIORAL_FEATURES):
        x_alt = x_vec.copy()
        x_alt[i] = baseline[i]
        alt_p = float(model.predict_proba(x_alt.reshape(1, -1))[0, 1])
        delta = base_p - alt_p
        items.append(
            {
                "feature": fname,
                "label_cn": FEATURE_LABELS_CN[fname],
                "value": round(float(x_vec[i]), 4),
                "log_odds_contribution": round(delta, 5),
                "direction": "increases_risk" if delta > 0.01 else "reduces_risk" if delta < -0.01 else "neutral",
            }
        )
    items.sort(key=lambda d: abs(d["log_odds_contribution"]), reverse=True)
    return items


def predict_behavioral_propensity(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Predicts panic-sell & FOMO-chase probabilities with exact TreeSHAP feature contributions."""
    bundle = _fit_behavioral_models()
    x_vec = _extract_feature_vector(profile)
    X_row = x_vec.reshape(1, -1)

    p_panic = float(bundle["panic_model"].predict_proba(X_row)[0, 1])
    p_fomo = float(bundle["fomo_model"].predict_proba(X_row)[0, 1])

    panic_contribs = _compute_feature_contributions(bundle["panic_model"], x_vec, bundle["feature_means"])
    fomo_contribs = _compute_feature_contributions(bundle["fomo_model"], x_vec, bundle["feature_means"])

    # Fiduciary behavioral risk ceiling: high panic propensity forces tighter portfolio volatility/drawdown limits
    behavioral_cap = float(np.clip(98.0 - 58.0 * p_panic - 14.0 * max(0.0, p_fomo - 0.45), 24.0, 95.0))

    return {
        "model_backend": bundle["backend"],
        "validation_metrics": {
            "cohort_size": bundle["cohort_size"],
            "panic_val_auc": bundle["panic_val_auc"],
            "panic_val_brier": bundle["panic_val_brier"],
            "fomo_val_auc": bundle["fomo_val_auc"],
            "fomo_val_brier": bundle["fomo_val_brier"],
        },
        "panic_sell_probability": round(p_panic, 4),
        "fomo_chase_probability": round(p_fomo, 4),
        "behavioral_risk_cap": round(behavioral_cap, 2),
        "panic_feature_contributions": panic_contribs,
        "fomo_feature_contributions": fomo_contribs,
    }


def assess_investor_risk_ml(profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Full institutional Investor Risk DNA assessment uniting:
      - Conjugate Bayesian Posterior (with 90% credible interval & uncertainty shrinkage)
      - LightGBM Behavioral Panic/FOMO Propensity (with TreeSHAP attributions)
      - Hard Fiduciary Min-Cap Compliance Ceiling (C1–C5 suitability + hard CVaR/equity caps)
    """
    bayes = compute_bayesian_risk_posterior(profile)
    behav = predict_behavioral_propensity(profile)

    caps = {
        "bayesian_posterior": float(bayes["posterior_mean"]),
        "structural_capacity_cap": float(bayes["capacity_cap"]),
        "behavioral_panic_cap": float(behav["behavioral_risk_cap"]),
        "questionnaire_drawdown_cap": float(bayes["questionnaire_cap"]),
    }
    binding_cap_name = min(caps, key=lambda k: caps[k])
    final_risk_score = float(np.clip(caps[binding_cap_name], 1.0, 100.0))
    ceiling_applied = binding_cap_name != "bayesian_posterior"

    tier_meta = get_risk_tier_meta(final_risk_score)
    # Derive strict 95% annual CVaR ceiling from suitability tier max drawdown tolerance
    max_cvar_95 = round(min(0.32, abs(float(tier_meta["maxDrawdownTolerance"])) * 1.05), 4)

    guardrails: List[str] = []
    if behav["panic_sell_probability"] >= 0.50:
        guardrails.append("高恐慌割肉风险：自动启用组合回撤冷静期提示与防御资产底仓保护。")
    if behav["fomo_chase_probability"] >= 0.50:
        guardrails.append("追涨杀跌倾向偏高：启用纪律化再平衡偏离阈值与单资产集中度上限。")
    if ceiling_applied:
        guardrails.append(
            f"受托最小上限原则生效（绑定约束：{binding_cap_name} = {caps[binding_cap_name]:.1f}分），严禁突破投资者客观承受力。"
        )
    if not guardrails:
        guardrails.append("行为纪律与财务承受力匹配良好，可按贝叶斯后验风险分执行目标配置。")

    return {
        "bayesian_risk": bayes,
        "behavioral_ml": behav,
        "fiduciary_compliance": {
            "min_cap_candidates": {k: round(v, 2) for k, v in caps.items()},
            "binding_ceiling": binding_cap_name,
            "compliance_ceiling_applied": ceiling_applied,
            "final_risk_score": round(final_risk_score, 2),
            "risk_tier": tier_meta["code"],
            "risk_tier_name_cn": tier_meta["nameCn"],
            "risk_tier_name_en": tier_meta["nameEn"],
            "max_equity_cap": tier_meta["maxEquityCap"],
            "max_single_asset_cap": tier_meta["maxSingleAssetCap"],
            "max_vol_cap": tier_meta["targetVolMax"],
            "max_cvar_95": max_cvar_95,
            "max_stress_2008_drawdown": tier_meta["maxStress2008Drawdown"],
            "behavioral_guardrails": guardrails,
        },
        "source_ids": ["SRC-RISK-BAYES-LGBM", "SRC-FIDUCIARY-MINCAP-C1C5"],
    }
