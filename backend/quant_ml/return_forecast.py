"""
Aurelia Wealth · 曜金智投 — Purged Walk-Forward Elastic Net + LightGBM Expected Return Predictor.

Institutional Anti-Leakage Architecture (López de Prado, AFML Ch. 7):
  1. Cross-sectional & Time-Series Feature Engineering across all 10 ETFs:
     - 1M / 3M / 6M / 12-1M momentum
     - Short-term mean-reversion z-score
     - Realized volatility ratio (short 4W / long 26W)
     - Cross-sectional 3M momentum rank
     - Yield curve slope × asset duration/equity sensitivity
     - Inflation regime × asset inflation beta
     - Sovereign term spread signal
  2. PurgedTimeSeriesCV:
     - Strict `purge_gap` (horizon overlap purge = 4 weeks) + `embargo_gap` (4 weeks)
     - Asserts `max(train_time) + purge_gap + embargo_gap <= min(test_time)` for every fold
     - StandardScaler fit STRICTLY inside each training fold!
  3. Dual-Model Ensemble:
     - Elastic Net (`sklearn.linear_model.ElasticNet`)
     - LightGBM (`lightgbm.LGBMRegressor` with sklearn `HistGradientBoostingRegressor` fallback)
     - Evaluates OOS cross-sectional Spearman RankIC, ICIR, hit rate, and feature importances
  4. Grinold-Kahn Empirical Bayes Shrinkage -> Black-Litterman Ready Views & Expected Returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional, Tuple
import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from ..data_universe import ASSET_IDS, ASSET_INDEX, ASSETS, EXPECTED_RETURNS, VOLATILITIES
from ._market_panel import get_canonical_market_panel

try:
    import lightgbm as lgb
    _HAS_LGBM = True
    _LGBM_VERSION = getattr(lgb, "__version__", "installed")
except Exception:
    lgb = None  # type: ignore[assignment]
    _HAS_LGBM = False
    _LGBM_VERSION = "fallback-sklearn"

from sklearn.ensemble import HistGradientBoostingRegressor


FEATURE_NAMES: Tuple[str, ...] = (
    "mom_1m",
    "mom_3m",
    "mom_6m",
    "mom_12m",
    "mean_rev_z",
    "vol_ratio",
    "xs_mom_rank",
    "yield_curve_slope",
    "inflation_regime",
    "term_spread",
)

FEATURE_LABELS_CN: Dict[str, str] = {
    "mom_1m": "1个月短期动量",
    "mom_3m": "3个月中期动量",
    "mom_6m": "6个月趋势动量",
    "mom_12m": "12-1月跨年动量",
    "mean_rev_z": "短期均值回归Z值",
    "vol_ratio": "实现波动率比(4W/26W)",
    "xs_mom_rank": "横截面3M动量排名",
    "yield_curve_slope": "美债期限斜率因子",
    "inflation_regime": "通胀体制敏感度因子",
    "term_spread": "中美利差与期限因子",
}

# Structural macro sensitivities matching asset economics (fixed constants, zero look-ahead)
_INFLATION_SENS = np.array([-0.55, -0.85, -0.35, -0.65, -0.45, -1.00, 0.20, 1.25, 0.45, 0.30], dtype=np.float64)
_CURVE_SENS = np.array([0.85, 1.00, 0.65, 0.85, 0.70, -0.55, -0.25, -0.20, 0.50, -0.10], dtype=np.float64)
_TERM_SENS = np.array([0.45, 0.55, 0.75, 0.70, 0.35, -0.45, 0.55, 0.25, 0.30, 0.15], dtype=np.float64)


@dataclass(frozen=True)
class PurgedFold:
    fold_index: int
    train_time_indices: np.ndarray
    test_time_indices: np.ndarray
    train_row_indices: np.ndarray
    test_row_indices: np.ndarray
    purge_gap: int
    embargo_gap: int


class PurgedTimeSeriesCV:
    """
    Expanding-window Purged Time-Series Cross-Validator with strict purge + embargo gap.
    Prevents overlapping forward-horizon label leakage between training and validation/test sets.
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge_gap: int = 4,
        embargo_gap: int = 4,
        min_train_periods: int = 64,
    ) -> None:
        self.n_splits = int(n_splits)
        self.purge_gap = int(purge_gap)
        self.embargo_gap = int(embargo_gap)
        self.min_train_periods = int(min_train_periods)

    def split(self, time_indices: np.ndarray) -> List[PurgedFold]:
        unique_times = np.sort(np.unique(time_indices))
        n_times = len(unique_times)
        total_gap = self.purge_gap + self.embargo_gap
        usable_oos = n_times - self.min_train_periods - total_gap
        if usable_oos < self.n_splits * 4:
            raise ValueError(
                f"Insufficient time periods ({n_times}) for {self.n_splits} purged folds with gap={total_gap}."
            )

        fold_size = usable_oos // self.n_splits
        folds: List[PurgedFold] = []

        for k in range(self.n_splits):
            test_start_pos = self.min_train_periods + total_gap + k * fold_size
            test_end_pos = n_times if k == self.n_splits - 1 else test_start_pos + fold_size
            train_end_pos = test_start_pos - total_gap  # strictly excludes [train_end_pos, test_start_pos)

            train_t = unique_times[:train_end_pos]
            test_t = unique_times[test_start_pos:test_end_pos]

            # Strict anti-leakage assertion
            assert int(np.max(train_t)) + total_gap <= int(np.min(test_t)), "Purge/Embargo leakage detected!"

            train_rows = np.where(np.isin(time_indices, train_t))[0]
            test_rows = np.where(np.isin(time_indices, test_t))[0]
            folds.append(
                PurgedFold(
                    fold_index=k,
                    train_time_indices=train_t,
                    test_time_indices=test_t,
                    train_row_indices=train_rows,
                    test_row_indices=test_rows,
                    purge_gap=self.purge_gap,
                    embargo_gap=self.embargo_gap,
                )
            )
        return folds


def build_cross_sectional_feature_panel(
    weekly_returns: pd.DataFrame,
    weekly_macro: pd.DataFrame,
    horizon_weeks: int = 4,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Constructs strictly causal cross-sectional panel features across all 10 ETFs.
    Returns:
      - `labeled_df`: rows with known forward `horizon_weeks` excess returns (for Purged CV)
      - `latest_df` : most recent timestamp rows (10 rows, 1 per ETF) for live forecasting
    """
    ret_mat = weekly_returns[list(ASSET_IDS)].to_numpy(dtype=np.float64)
    T, N = ret_mat.shape
    dates = weekly_returns.index

    cpi = weekly_macro["us_cpi"].to_numpy(dtype=np.float64)
    yc = weekly_macro["yield_curve_10y2y"].to_numpy(dtype=np.float64)
    ts = weekly_macro["term_spread"].to_numpy(dtype=np.float64)

    # Expanding / causal z-score baseline for macro indicators (using past window only)
    cpi_mean = pd.Series(cpi).expanding(min_periods=12).mean().bfill().to_numpy()
    cpi_std = pd.Series(cpi).expanding(min_periods=12).std().bfill().replace(0, 0.01).to_numpy()
    cpi_z = np.clip((cpi - cpi_mean) / np.maximum(cpi_std, 0.005), -3.0, 3.0)

    yc_z = np.clip((yc - 0.004) / 0.008, -3.0, 3.0)
    ts_z = np.clip((ts - 0.005) / 0.009, -3.0, 3.0)

    rows_labeled: List[Dict[str, Any]] = []
    rows_latest: List[Dict[str, Any]] = []

    start_t = 52  # Need full 52 weeks strictly before t for 12M momentum
    for t in range(start_t, T):
        # Strictly causal slices ending at t (inclusive of week t return, predicting t+1..t+horizon)
        r_1m = np.prod(1.0 + ret_mat[t - 3 : t + 1], axis=0) - 1.0
        r_3m = np.prod(1.0 + ret_mat[t - 12 : t + 1], axis=0) - 1.0
        r_6m = np.prod(1.0 + ret_mat[t - 25 : t + 1], axis=0) - 1.0
        # 12-1M momentum (skips most recent 4 weeks to avoid short-term reversal contamination)
        r_12m = np.prod(1.0 + ret_mat[t - 51 : t - 3], axis=0) - 1.0

        # Mean-reversion z-score: 4-week return relative to trailing 26-week rolling volatility
        vol_4w = np.std(ret_mat[t - 3 : t + 1], axis=0) * math.sqrt(52.0)
        vol_26w = np.std(ret_mat[t - 25 : t + 1], axis=0) * math.sqrt(52.0)
        vol_ratio = np.clip(vol_4w / np.maximum(vol_26w, 1e-4), 0.25, 3.5)

        avg_4w = np.mean(ret_mat[t - 25 : t + 1], axis=0) * 4.0
        std_4w = np.maximum(np.std(ret_mat[t - 25 : t + 1], axis=0) * 2.0, 1e-4)
        mean_rev_z = np.clip((r_1m - avg_4w) / std_4w, -3.5, 3.5)

        # Cross-sectional rank of 3M momentum across the 10 assets centered in [-0.5, 0.5]
        order = np.argsort(np.argsort(r_3m))
        xs_rank = order / max(1, N - 1) - 0.5

        # Forward target strictly from t+1 .. t+horizon (NEVER uses t!)
        has_target = (t + horizon_weeks) < T
        if has_target:
            fwd_block = ret_mat[t + 1 : t + 1 + horizon_weeks]
            fwd_ret = np.prod(1.0 + fwd_block, axis=0) - 1.0
            fwd_excess = fwd_ret - fwd_ret[ASSET_INDEX["CASH"]]
        else:
            fwd_excess = np.full(N, np.nan)

        for i, aid in enumerate(ASSET_IDS):
            rec = {
                "time_idx": int(t),
                "date": dates[t].strftime("%Y-%m-%d"),
                "asset_id": aid,
                "asset_idx": i,
                "mom_1m": float(r_1m[i]),
                "mom_3m": float(r_3m[i]),
                "mom_6m": float(r_6m[i]),
                "mom_12m": float(r_12m[i]),
                "mean_rev_z": float(mean_rev_z[i]),
                "vol_ratio": float(vol_ratio[i]),
                "xs_mom_rank": float(xs_rank[i]),
                "yield_curve_slope": float(yc_z[t] * _CURVE_SENS[i]),
                "inflation_regime": float(cpi_z[t] * _INFLATION_SENS[i]),
                "term_spread": float(ts_z[t] * _TERM_SENS[i]),
                "target_fwd_4w": float(fwd_excess[i]) if has_target else np.nan,
            }
            if has_target:
                rows_labeled.append(rec)
            if t == T - 1:
                rows_latest.append(rec)

    return pd.DataFrame(rows_labeled), pd.DataFrame(rows_latest)


def _compute_cross_sectional_rank_ic(df_eval: pd.DataFrame, pred_col: str, target_col: str = "target_fwd_4w") -> Dict[str, float]:
    """Computes out-of-sample cross-sectional Spearman RankIC, ICIR, and directional hit rate."""
    ics: List[float] = []
    for _, grp in df_eval.groupby("time_idx"):
        if len(grp) < 5:
            continue
        p = grp[pred_col].to_numpy(dtype=np.float64)
        y = grp[target_col].to_numpy(dtype=np.float64)
        if np.std(p) < 1e-10 or np.std(y) < 1e-10:
            continue
        corr, _ = spearmanr(p, y)
        if np.isfinite(corr):
            ics.append(float(corr))

    if not ics:
        return {"rank_ic": 0.0, "rank_ic_std": 0.0, "icir_raw": 0.0, "icir_annualized": 0.0, "hit_rate": 0.5, "n_periods": 0}

    arr = np.asarray(ics, dtype=np.float64)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.25
    icir_raw = mean_ic / max(std_ic, 1e-6)
    # 4-week non-overlapping periods per year = 13 -> conservative sqrt(12) annualization
    icir_ann = icir_raw * math.sqrt(12.0)

    preds_all = df_eval[pred_col].to_numpy(dtype=np.float64)
    y_all = df_eval[target_col].to_numpy(dtype=np.float64)
    hit_rate = float(np.mean((preds_all >= 0.0) == (y_all >= 0.0)))
    rmse = float(math.sqrt(np.mean((preds_all - y_all) ** 2)))

    return {
        "rank_ic": round(mean_ic, 4),
        "rank_ic_std": round(std_ic, 4),
        "icir_raw": round(icir_raw, 4),
        "icir_annualized": round(icir_ann, 4),
        "hit_rate": round(hit_rate, 4),
        "rmse": round(rmse, 5),
        "n_periods": int(len(arr)),
    }


def _make_gbdt_regressor(seed: int = 42) -> Any:
    if _HAS_LGBM and lgb is not None:
        return lgb.LGBMRegressor(
            n_estimators=75,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_samples=18,
            reg_alpha=0.25,
            reg_lambda=2.5,
            random_state=seed,
            verbosity=-1,
            n_jobs=1,
        )
    return HistGradientBoostingRegressor(
        max_iter=75,
        max_depth=3,
        learning_rate=0.04,
        l2_regularization=2.5,
        random_state=seed,
    )


@lru_cache(maxsize=2)
def _cached_default_return_forecast(purge_gap: int = 4, embargo_gap: int = 4) -> Dict[str, Any]:
    return forecast_asset_returns_ml(
        weekly_returns=None,
        weekly_macro=None,
        n_splits=5,
        purge_gap=purge_gap,
        embargo_gap=embargo_gap,
    )


def forecast_asset_returns_ml(
    weekly_returns: Optional[pd.DataFrame] = None,
    weekly_macro: Optional[pd.DataFrame] = None,
    n_splits: int = 5,
    purge_gap: int = 4,
    embargo_gap: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs strict Purged Time-Series CV for Elastic Net + LightGBM across all 10 ETFs,
    computes OOS RankIC / ICIR and feature importances, and outputs Grinold-shrunk
    annualized expected return forecasts + ready-to-use Black-Litterman views.
    """
    if weekly_returns is None or weekly_macro is None:
        panel = get_canonical_market_panel()
        weekly_returns = panel.weekly_returns
        weekly_macro = panel.weekly_macro
        source_ids = list(panel.source_ids)
    else:
        source_ids = ["SRC-MKT-10ETF-PANEL", "SRC-MACRO-RATES-CPI"]

    labeled_df, latest_df = build_cross_sectional_feature_panel(weekly_returns, weekly_macro, horizon_weeks=4)
    feat_cols = list(FEATURE_NAMES)
    X_all = labeled_df[feat_cols].to_numpy(dtype=np.float64)
    y_all = labeled_df["target_fwd_4w"].to_numpy(dtype=np.float64)
    t_all = labeled_df["time_idx"].to_numpy(dtype=np.int64)

    cv = PurgedTimeSeriesCV(
        n_splits=n_splits,
        purge_gap=purge_gap,
        embargo_gap=embargo_gap,
        min_train_periods=60,
    )
    folds = cv.split(t_all)

    oos_records: List[pd.DataFrame] = []
    fold_summaries: List[Dict[str, Any]] = []
    enet_coef_accum = np.zeros(len(feat_cols), dtype=np.float64)
    lgbm_imp_accum = np.zeros(len(feat_cols), dtype=np.float64)

    for fold in folds:
        tr_idx = fold.train_row_indices
        te_idx = fold.test_row_indices

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_all[tr_idx])
        X_te = scaler.transform(X_all[te_idx])
        y_tr = y_all[tr_idx]

        enet = ElasticNet(alpha=0.0025, l1_ratio=0.35, max_iter=2000, random_state=seed)
        enet.fit(X_tr, y_tr)
        pred_enet = enet.predict(X_te)
        enet_coef_accum += np.abs(enet.coef_)

        gbdt = _make_gbdt_regressor(seed=seed + fold.fold_index)
        gbdt.fit(X_tr, y_tr)
        pred_lgbm = gbdt.predict(X_te)
        if hasattr(gbdt, "feature_importances_"):
            imp = np.asarray(gbdt.feature_importances_, dtype=np.float64)
            imp_sum = float(np.sum(imp))
            if imp_sum > 1e-12:
                lgbm_imp_accum += imp / imp_sum

        pred_ens = 0.55 * pred_enet + 0.45 * pred_lgbm

        sub = labeled_df.iloc[te_idx][["time_idx", "date", "asset_id", "target_fwd_4w"]].copy()
        sub["pred_enet"] = pred_enet
        sub["pred_lgbm"] = pred_lgbm
        sub["pred_ensemble"] = pred_ens
        oos_records.append(sub)

        fold_ic = _compute_cross_sectional_rank_ic(sub, "pred_ensemble")
        train_dates = labeled_df.iloc[tr_idx]["date"]
        test_dates = labeled_df.iloc[te_idx]["date"]
        fold_summaries.append(
            {
                "fold": fold.fold_index + 1,
                "train_start": str(train_dates.iloc[0]),
                "train_end": str(train_dates.iloc[-1]),
                "test_start": str(test_dates.iloc[0]),
                "test_end": str(test_dates.iloc[-1]),
                "gap_weeks": int(np.min(fold.test_time_indices) - np.max(fold.train_time_indices)),
                "train_rows": int(len(tr_idx)),
                "test_rows": int(len(te_idx)),
                "oos_rank_ic": fold_ic["rank_ic"],
                "leakage_free": bool(int(np.max(fold.train_time_indices)) + purge_gap + embargo_gap <= int(np.min(fold.test_time_indices))),
            }
        )

    oos_df = pd.concat(oos_records, ignore_index=True)
    metrics_enet = _compute_cross_sectional_rank_ic(oos_df, "pred_enet")
    metrics_lgbm = _compute_cross_sectional_rank_ic(oos_df, "pred_lgbm")
    metrics_ens = _compute_cross_sectional_rank_ic(oos_df, "pred_ensemble")

    # Fit final production models on all labeled historical data to forecast next 4 weeks
    scaler_full = StandardScaler()
    X_full_s = scaler_full.fit_transform(X_all)
    X_latest_s = scaler_full.transform(latest_df[feat_cols].to_numpy(dtype=np.float64))

    enet_final = ElasticNet(alpha=0.0025, l1_ratio=0.35, max_iter=2000, random_state=seed)
    enet_final.fit(X_full_s, y_all)
    live_enet_4w = enet_final.predict(X_latest_s)

    lgbm_final = _make_gbdt_regressor(seed=seed)
    lgbm_final.fit(X_full_s, y_all)
    live_lgbm_4w = lgbm_final.predict(X_latest_s)

    live_ens_4w = 0.55 * live_enet_4w + 0.45 * live_lgbm_4w

    # Grinold-Kahn Empirical Bayes Shrinkage toward Equilibrium CMA expected returns:
    # alpha_i = effective_IC * sigma_i * z_score(pred_i), strictly bounded to [-4.2%, +4.2%]
    eff_ic = float(np.clip(max(0.04, metrics_ens["rank_ic"]), 0.04, 0.28))
    z_live = (live_ens_4w - float(np.mean(live_ens_4w))) / max(float(np.std(live_ens_4w)), 1e-6)
    z_live = np.clip(z_live, -2.0, 2.0)

    raw_alpha_ann = eff_ic * VOLATILITIES * z_live
    raw_alpha_ann[ASSET_INDEX["CASH"]] = 0.0  # Never apply speculative alpha to T-Bill cash
    shrunk_alpha_ann = np.clip(raw_alpha_ann, -0.042, 0.042)
    shrunk_expected = np.clip(EXPECTED_RETURNS + shrunk_alpha_ann, 0.012, 0.185)

    # Feature importance summary
    enet_norm = enet_coef_accum / max(float(np.sum(enet_coef_accum)), 1e-12)
    lgbm_norm = lgbm_imp_accum / max(float(np.sum(lgbm_imp_accum)), 1e-12)
    if float(np.sum(lgbm_norm)) < 1e-9:
        lgbm_norm = enet_norm.copy()
    blended_imp = 0.5 * enet_norm + 0.5 * lgbm_norm

    feature_importances = [
        {
            "feature": feat_cols[i],
            "label_cn": FEATURE_LABELS_CN[feat_cols[i]],
            "importance": round(float(blended_imp[i]), 4),
            "elastic_net_weight": round(float(enet_norm[i]), 4),
            "lightgbm_weight": round(float(lgbm_norm[i]), 4),
        }
        for i in range(len(feat_cols))
    ]
    feature_importances.sort(key=lambda x: x["importance"], reverse=True)

    # Per-asset forecasts & Black-Litterman views
    forecasts: List[Dict[str, Any]] = []
    bl_views: List[Dict[str, Any]] = []
    for i, asset in enumerate(ASSETS):
        alpha_i = float(shrunk_alpha_ann[i])
        conf_i = float(np.clip(0.35 + 1.4 * eff_ic + 0.10 * min(abs(float(z_live[i])), 1.5), 0.35, 0.78))
        forecasts.append(
            {
                "assetId": asset.id,
                "ticker": asset.ticker,
                "nameCn": asset.name_cn,
                "equilibriumReturn": round(float(EXPECTED_RETURNS[i]), 6),
                "elasticNetPred4w": round(float(live_enet_4w[i]), 6),
                "lightgbmPred4w": round(float(live_lgbm_4w[i]), 6),
                "ensemblePred4w": round(float(live_ens_4w[i]), 6),
                "mlAlphaAnnual": round(alpha_i, 6),
                "shrunkExpectedReturn": round(float(shrunk_expected[i]), 6),
                "confidence": round(conf_i, 3),
                "signalDirection": "overweight" if alpha_i > 0.004 else "underweight" if alpha_i < -0.004 else "neutral",
            }
        )
        # Generate Black-Litterman absolute views for top high-conviction non-cash signals
        if asset.id != "CASH" and abs(alpha_i) >= 0.006:
            bl_views.append(
                {
                    "id": f"ml-view-{asset.id.lower()}",
                    "nameCn": f"ML 量化预测信号 ({asset.short_name_cn} {asset.ticker})",
                    "enabled": True,
                    "type": "absolute",
                    "longAssets": [{"assetId": asset.id, "weight": 1.0}],
                    "shortAssets": [],
                    "expectedDelta": round(alpha_i, 5),
                    "confidence": round(conf_i, 3),
                }
            )

    # Keep top 5 strongest BL views so posterior stays well-conditioned
    bl_views.sort(key=lambda v: abs(v["expectedDelta"]), reverse=True)
    bl_views = bl_views[:5]

    return {
        "models": {
            "linear_backend": "sklearn.linear_model.ElasticNet",
            "tree_backend": f"lightgbm.LGBMRegressor ({_LGBM_VERSION})" if _HAS_LGBM else "sklearn.HistGradientBoostingRegressor",
            "ensemble_weights": {"elastic_net": 0.55, "lightgbm": 0.45},
        },
        "purged_cv": {
            "n_splits": int(n_splits),
            "purge_gap_weeks": int(purge_gap),
            "embargo_gap_weeks": int(embargo_gap),
            "zero_leakage_verified": all(f["leakage_free"] for f in fold_summaries),
            "folds": fold_summaries,
        },
        "oos_metrics": {
            "elastic_net": metrics_enet,
            "lightgbm": metrics_lgbm,
            "ensemble": metrics_ens,
        },
        "feature_importances": feature_importances,
        "forecasts": forecasts,
        "shrunk_expected_returns_map": {ASSET_IDS[i]: round(float(shrunk_expected[i]), 6) for i in range(len(ASSET_IDS))},
        "bl_views": bl_views,
        "source_ids": source_ids + ["SRC-MODEL-ENET-LGBM-PURGEDCV"],
    }
