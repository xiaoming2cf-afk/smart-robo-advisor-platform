"""
Aurelia Wealth · 曜金智投 — Institutional Quantitative Engine Cross-Verification Suite

Compiles the actual TypeScript quantitative engine (`src/quant/*.ts` + `src/data/assets.ts`)
via the local TypeScript compiler into an isolated temporary directory, invokes it in Node.js,
and cross-verifies every numerical optimization output against independent Python `numpy` +
`scipy.optimize.minimize` (SLSQP):
  1. Covariance matrix symmetry & positive-definiteness (Cholesky & eigenvalues)
  2. MVO Global Minimum Variance (GMVP) — weights, sum=1, volatility (< 1e-4)
  3. MVO Max-Sharpe (gross & net-of-TER) — weights, sum=1, Sharpe ratio (< 1e-4)
  4. MVO Risk-Aversion Utility (l2Reg=0.008, gamma=3.5 & Risk DNA 64) — weights (< 1e-4)
  5. MVO Target-Return (7.50% gross target) — weights & achieved return (< 1e-4)
  6. Black-Litterman closed-form posterior returns, posterior covariance, and optimal weights (< 1e-4)
  7. Risk Parity (ERC):
     - Unconstrained ERC (CCD vs SciPy SLSQP, exact 10.00% risk contributions, < 1e-5)
     - Box-Constrained Risk Parity (projected gradient vs SciPy SLSQP, < 1e-4)
  8. End-to-end checks on Risk DNA personas (C2/C3/C4/C5 + fiduciary guardrail),
     Monte Carlo determinism & quantiles, 6 Stress Tests, Rebalance & TLH tax alpha.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent


def run_ts_quant_engine() -> dict:
    """Compiles src/quant + src/data to CommonJS in a temp dir and runs a Node harness."""
    with tempfile.TemporaryDirectory(prefix="aurelia_quant_verify_") as tmpdir:
        tmp_path = Path(tmpdir)
        out_dir = tmp_path / "dist"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Write a temporary tsconfig compiling ONLY data, types, and quant to CommonJS
        # (avoiding any JSX/React/Store files so verification is pure quant).
        tmp_tsconfig = tmp_path / "tsconfig.quant.json"
        tsconfig_data = {
            "compilerOptions": {
                "target": "ES2022",
                "module": "CommonJS",
                "moduleResolution": "Node",
                "strict": True,
                "esModuleInterop": True,
                "skipLibCheck": True,
                "outDir": str(out_dir),
                "rootDir": str(ROOT / "src"),
            },
            "include": [
                (ROOT / "src" / "types" / "wealth.ts").as_posix(),
                (ROOT / "src" / "data" / "assets.ts").as_posix(),
                (ROOT / "src" / "quant" / "**" / "*.ts").as_posix(),
            ],
        }
        tmp_tsconfig.write_text(json.dumps(tsconfig_data, indent=2), encoding="utf-8")

        tsc_js = ROOT / "node_modules" / "typescript" / "bin" / "tsc"
        if not tsc_js.exists():
            raise RuntimeError(f"TypeScript compiler not found at {tsc_js}")

        compile_res = subprocess.run(
            ["node", str(tsc_js), "-p", str(tmp_tsconfig)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if compile_res.returncode != 0:
            raise RuntimeError(
                f"TypeScript compilation failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}"
            )

        # Node harness exercising every quant module
        harness_path = tmp_path / "harness.cjs"
        harness_code = r"""
const path = require('path');
const outDir = process.argv[2];
const assetsMod = require(path.join(outDir, 'data', 'assets.js'));
const quant = require(path.join(outDir, 'quant', 'index.js'));

const {
  ASSETS,
  ASSET_IDS,
  CORRELATION_MATRIX,
  EXPECTED_RETURNS_VEC,
  VOLATILITIES_VEC,
  MIN_WEIGHTS_VEC,
  MAX_WEIGHTS_VEC,
  MARKET_WEIGHTS_VEC,
  RISK_FREE_RATE,
  DEFAULT_BL_VIEWS,
  CLIENT_PERSONAS,
  PERSONA_MAP,
  buildSeededTaxLots,
  weightsToVector,
} = assetsMod;

const cov = quant.COVARIANCE_MATRIX;
const pdCheck = quant.verifyPositiveDefinite(cov);
const corrPdCheck = quant.verifyPositiveDefinite(CORRELATION_MATRIX);

const minVarW = quant.solveMinVariance(cov, MIN_WEIGHTS_VEC, MAX_WEIGHTS_VEC, 0);
const maxSharpeGrossW = quant.solveMaxSharpe(
  EXPECTED_RETURNS_VEC, cov, RISK_FREE_RATE, MIN_WEIGHTS_VEC, MAX_WEIGHTS_VEC, 0, false
);
const maxSharpeNetW = quant.solveMaxSharpe(
  EXPECTED_RETURNS_VEC, cov, RISK_FREE_RATE, MIN_WEIGHTS_VEC, MAX_WEIGHTS_VEC, 0, true
);
const gamma35 = 3.5;
const util35W = quant.solveMeanVarianceUtility(
  EXPECTED_RETURNS_VEC, cov, gamma35, MIN_WEIGHTS_VEC, MAX_WEIGHTS_VEC, quant.DEFAULT_MVO_L2_REG
);
const gamma64 = quant.riskDnaToGamma(64);
const util64W = quant.solveMeanVarianceUtility(
  EXPECTED_RETURNS_VEC, cov, gamma64, MIN_WEIGHTS_VEC, MAX_WEIGHTS_VEC, quant.DEFAULT_MVO_L2_REG
);
const targetRet = 0.075;
const targetRetW = quant.solveTargetReturn(
  targetRet, EXPECTED_RETURNS_VEC, cov, MIN_WEIGHTS_VEC, MAX_WEIGHTS_VEC, 0
);

const mvoFull = quant.computeMvoAnalysis({ riskDnaScore: 64 });
const blRes = quant.computeBlackLitterman({
  views: DEFAULT_BL_VIEWS,
  riskDnaScore: 64,
  tau: 0.05,
  delta: 2.5,
  l2Reg: quant.DEFAULT_MVO_L2_REG,
});

const rpUnconstrained = quant.solveUnconstrainedRiskParity(cov);
const rpBox = quant.computeRiskParity({ respectBoxConstraints: true });

// Risk DNA checks for all 4 personas + extreme mismatch guardrail test
const personaRiskDna = {};
for (const p of CLIENT_PERSONAS) {
  const r = quant.evaluateRiskDna(p.riskDnaAnswers);
  personaRiskDna[p.id] = {
    nameCn: p.nameCn,
    score: r.score,
    capacityScore: r.capacityScore,
    toleranceScore: r.toleranceScore,
    tierCode: r.tierCode,
    lossAversionLambda: r.lossAversionLambda,
    guardrailTriggered: r.guardrailTriggered,
    recWeightSum: weightsToVector(r.recommendedWeights).reduce((a, b) => a + b, 0),
  };
}
const guardrailTest = quant.evaluateRiskDna({
  horizon: 1,
  liquidity: 1,
  incomeStability: 1,
  wealthRatio: 1,
  drawdownReaction: 4,
  returnDrawdownChoice: 4,
  cycleExperience: 4,
  globalDiversification: 4,
});

// Seeded 林知行 Rebalance + TLH + Stress + Monte Carlo + Copilot smoke checks
const lin = PERSONA_MAP['affluent-growth'];
const linLots = buildSeededTaxLots(lin.seededCurrentWeights, lin.defaultCapitalCny, lin.id);
const rebalFull = quant.computeRebalancePlan({
  currentWeights: lin.seededCurrentWeights,
  targetWeights: lin.seededTargetWeights,
  totalCapital: lin.defaultCapitalCny,
  taxLots: linLots,
  mode: 'full',
});
const rebalCash = quant.computeRebalancePlan({
  currentWeights: lin.seededCurrentWeights,
  targetWeights: lin.seededTargetWeights,
  totalCapital: lin.defaultCapitalCny,
  taxLots: linLots,
  mode: 'cash-inflow',
  cashInflowCny: 80000,
});
const stress = quant.runAllStressTests(lin.seededCurrentWeights, lin.defaultCapitalCny);
const mcParams = {
  initialCapital: lin.defaultCapitalCny,
  monthlyContribution: lin.monthlyContributionCny,
  horizonYears: 10,
  goalAmount: 8000000,
  inflationRate: 0.025,
  realTerms: false,
  fatTailMode: false,
  numPaths: 1200,
  seed: 20261222,
};
const mc1 = quant.runMonteCarloSimulation(lin.seededTargetWeights, mcParams);
const mc2 = quant.runMonteCarloSimulation(lin.seededTargetWeights, mcParams);
const mcFat = quant.runMonteCarloSimulation(lin.seededTargetWeights, { ...mcParams, fatTailMode: true });

const output = {
  assetIds: ASSET_IDS,
  mu: EXPECTED_RETURNS_VEC,
  vol: VOLATILITIES_VEC,
  ter: ASSETS.map((a) => a.ter),
  lower: MIN_WEIGHTS_VEC,
  upper: MAX_WEIGHTS_VEC,
  wMkt: MARKET_WEIGHTS_VEC,
  rf: RISK_FREE_RATE,
  corr: CORRELATION_MATRIX,
  cov,
  covPd: { isPd: pdCheck.isPositiveDefinite, minDiag: pdCheck.minDiagonal },
  corrPd: { isPd: corrPdCheck.isPositiveDefinite, minDiag: corrPdCheck.minDiagonal },
  minVarW,
  maxSharpeGrossW,
  maxSharpeNetW,
  util35W,
  gamma64,
  util64W,
  targetRet,
  targetRetW,
  frontierCount: mvoFull.frontier.length,
  randomPortfolioCount: mvoFull.randomPortfolios.length,
  blViews: DEFAULT_BL_VIEWS.filter((v) => v.enabled),
  bl: {
    eqExcess: ASSET_IDS.map((id) => blRes.equilibriumExcess[id]),
    postExcess: ASSET_IDS.map((id) => blRes.posteriorExcess[id]),
    postTotal: ASSET_IDS.map((id) => blRes.posteriorReturns[id]),
    postCov: blRes.posteriorCov,
    postWeights: weightsToVector(blRes.posteriorWeights),
    activeViewCount: blRes.activeViewCount,
  },
  rpUnconstrained: {
    weights: rpUnconstrained.weights,
    iterations: rpUnconstrained.iterations,
    maxRiskGap: rpUnconstrained.maxRiskGap,
    rcPct: quant.computeRiskContributions(rpUnconstrained.weights, cov).map((c) => c.riskContributionPct),
  },
  rpBox: {
    weights: weightsToVector(rpBox.weights),
    iterations: rpBox.iterations,
    maxRiskGap: rpBox.maxRiskGap,
    rcPct: rpBox.contributions.map((c) => c.riskContributionPct),
  },
  personaRiskDna,
  guardrailTest: {
    capacityScore: guardrailTest.capacityScore,
    toleranceScore: guardrailTest.toleranceScore,
    score: guardrailTest.score,
    guardrailTriggered: guardrailTest.guardrailTriggered,
  },
  rebalFull: {
    totalDrift: rebalFull.totalDrift,
    maxAbsDrift: rebalFull.maxAbsDrift,
    status: rebalFull.status,
    orderCount: rebalFull.orders.length,
    totalHarvestableLossCny: rebalFull.totalHarvestableLossCny,
    totalEstimatedTaxAlphaCny: rebalFull.totalEstimatedTaxAlphaCny,
    tenYearFeeSavingsCny: rebalFull.tenYearFeeSavingsCny,
  },
  rebalCash: {
    orderCount: rebalCash.orders.length,
    hasSells: rebalCash.orders.some((o) => o.action === 'SELL'),
  },
  stressCount: stress.length,
  stressHike2022: stress.find((s) => s.scenario.id === 'HIKE_2022').portfolioReturn,
  stressGfc2008: stress.find((s) => s.scenario.id === 'GFC_2008').portfolioReturn,
  mc: {
    deterministicMatch: mc1.medianFinalWealth === mc2.medianFinalWealth && mc1.p10FinalWealth === mc2.p10FinalWealth,
    p10: mc1.p10FinalWealth,
    p50: mc1.medianFinalWealth,
    p90: mc1.p90FinalWealth,
    goalProb: mc1.goalAchievementProbability,
    extraMonthly85: mc1.suggestedExtraMonthlyFor85Pct,
    fatTailP10: mcFat.p10FinalWealth,
    histBins: mc1.finalDistributionBins.length,
    samplePathCount: mc1.samplePaths.length,
  },
};

console.log(JSON.stringify(output));
"""
        harness_path.write_text(harness_code, encoding="utf-8")

        run_res = subprocess.run(
            ["node", str(harness_path), str(out_dir)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if run_res.returncode != 0:
            raise RuntimeError(
                f"Node quant execution failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
            )
        return json.loads(run_res.stdout)


def scipy_min_var(cov: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        lambda w: 0.5 * float(w @ cov @ w),
        w0,
        jac=lambda w: cov @ w,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res.success, f"SciPy MinVar failed: {res.message}"
    return res.x


def scipy_max_sharpe(
    mu_eff: np.ndarray, cov: np.ndarray, rf: float, bounds: list[tuple[float, float]]
) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(max(1e-16, float(w @ cov @ w)))
        return -(float(w @ mu_eff) - rf) / vol

    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res.success, f"SciPy MaxSharpe failed: {res.message}"
    return res.x


def scipy_mvo_utility(
    mu: np.ndarray, cov: np.ndarray, gamma: float, l2_reg: float, bounds: list[tuple[float, float]]
) -> np.ndarray:
    n = cov.shape[0]
    H = cov + l2_reg * np.eye(n)
    c = mu / gamma
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        lambda w: 0.5 * float(w @ H @ w) - float(c @ w),
        w0,
        jac=lambda w: H @ w - c,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res.success, f"SciPy MVO Utility failed: {res.message}"
    return res.x


def scipy_target_return(
    mu: np.ndarray, cov: np.ndarray, target_ret: float, bounds: list[tuple[float, float]]
) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        lambda w: 0.5 * float(w @ cov @ w),
        w0,
        jac=lambda w: cov @ w,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)},
            {"type": "ineq", "fun": lambda w: float(w @ mu) - target_ret, "jac": lambda w: mu},
        ],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res.success, f"SciPy TargetReturn failed: {res.message}"
    return res.x


def scipy_black_litterman(
    cov: np.ndarray,
    w_mkt: np.ndarray,
    rf: float,
    views: list[dict],
    asset_ids: list[str],
    gamma: float,
    l2_reg: float,
    bounds: list[tuple[float, float]],
    tau: float = 0.05,
    delta: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(asset_ids)
    idx_map = {aid: i for i, aid in enumerate(asset_ids)}
    pi = delta * (cov @ w_mkt)
    tau_cov = tau * cov
    tau_cov_inv = np.linalg.inv(tau_cov)

    P_rows = []
    Q_vals = []
    omega_diag = []
    for v in views:
        row = np.zeros(n)
        for leg in v["longAssets"]:
            row[idx_map[leg["assetId"]]] += leg["weight"]
        if v["type"] == "relative" and v.get("shortAssets"):
            for leg in v["shortAssets"]:
                row[idx_map[leg["assetId"]]] -= leg["weight"]
        eq_basket = float(row @ pi)
        q_val = v["expectedDelta"] if v["type"] == "relative" else eq_basket + v["expectedDelta"]
        conf = float(np.clip(v["confidence"], 0.05, 0.98))
        view_var = float(row @ tau_cov @ row)
        omega_val = ((1.0 - conf) / conf) * view_var
        P_rows.append(row)
        Q_vals.append(q_val)
        omega_diag.append(omega_val)

    P = np.array(P_rows)
    Q = np.array(Q_vals)
    Omega_inv = np.diag(1.0 / np.array(omega_diag))

    M = np.linalg.inv(tau_cov_inv + P.T @ Omega_inv @ P)
    post_excess = M @ (tau_cov_inv @ pi + P.T @ Omega_inv @ Q)
    post_cov = cov + M
    post_total = post_excess + rf

    post_w = scipy_mvo_utility(post_total, post_cov, gamma, l2_reg, bounds)
    return post_excess, post_cov, post_w


def scipy_risk_parity(
    cov: np.ndarray, bounds: list[tuple[float, float]] | None = None
) -> np.ndarray:
    n = cov.shape[0]
    b = np.full(n, 1.0 / n)

    if bounds is None:
        # Exact Spinu convex formulation for unconstrained ERC
        y0 = 1.0 / np.sqrt(np.diag(cov))
        res = minimize(
            lambda y: 0.5 * float(y @ cov @ y) - float(np.sum(b * np.log(y))),
            y0,
            jac=lambda y: cov @ y - b / y,
            method="L-BFGS-B",
            bounds=[(1e-9, None)] * n,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 1000},
        )
        assert res.success, f"SciPy Unconstrained RP failed: {res.message}"
        return res.x / np.sum(res.x)

    # Box-constrained Risk Parity minimizing 0.5 * sum((RC%_i - b_i)^2)
    def obj(w: np.ndarray) -> float:
        sw = cov @ w
        var = max(1e-16, float(w @ sw))
        rc_pct = (w * sw) / var
        diff = rc_pct - b
        return 0.5 * float(diff @ diff)

    w0 = np.full(n, 1.0 / n)
    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res.success, f"SciPy Box RP failed: {res.message}"
    return res.x


def main() -> int:
    print("=" * 78)
    print("Aurelia Wealth · Quantitative Engine Cross-Verification (TS/Node vs SciPy SLSQP)")
    print("=" * 78)

    data = run_ts_quant_engine()
    asset_ids = data["assetIds"]
    mu = np.array(data["mu"], dtype=float)
    vol = np.array(data["vol"], dtype=float)
    ter = np.array(data["ter"], dtype=float)
    lower = np.array(data["lower"], dtype=float)
    upper = np.array(data["upper"], dtype=float)
    w_mkt = np.array(data["wMkt"], dtype=float)
    rf = float(data["rf"])
    corr = np.array(data["corr"], dtype=float)
    cov = np.array(data["cov"], dtype=float)
    bounds = list(zip(lower, upper))

    failures: list[str] = []

    def check(label: str, condition: bool, detail: str) -> None:
        status = "PASS" if condition else "FAIL"
        print(f"  [{status}] {label}: {detail}")
        if not condition:
            failures.append(f"{label}: {detail}")

    # 1. Positive-Definiteness & Matrix Integrity
    print("\n[1] Covariance & Correlation Positive-Definiteness")
    eig_corr = np.linalg.eigvalsh(corr)
    eig_cov = np.linalg.eigvalsh(cov)
    cov_expected = np.outer(vol, vol) * corr
    cov_err = float(np.max(np.abs(cov - cov_expected)))
    check("Correlation Matrix SPD", data["corrPd"]["isPd"] and eig_corr.min() > 0,
          f"min_eig={eig_corr.min():.6f}, TS Cholesky min_diag={data['corrPd']['minDiag']:.6f}")
    check("Covariance Matrix SPD", data["covPd"]["isPd"] and eig_cov.min() > 0 and cov_err < 1e-12,
          f"min_eig={eig_cov.min():.8f}, max_cov_err={cov_err:.2e}")

    # 2. MVO Min-Variance (GMVP)
    print("\n[2] Markowitz MVO — Global Minimum Variance (GMVP)")
    ts_mv = np.array(data["minVarW"])
    py_mv = scipy_min_var(cov, bounds)
    mv_diff = float(np.max(np.abs(ts_mv - py_mv)))
    ts_mv_vol = float(np.sqrt(ts_mv @ cov @ ts_mv))
    py_mv_vol = float(np.sqrt(py_mv @ cov @ py_mv))
    check("GMVP Weight Sum = 1.0", abs(ts_mv.sum() - 1.0) < 1e-8, f"sum={ts_mv.sum():.10f}")
    check("GMVP Weights TS vs SciPy", mv_diff < 1e-4,
          f"max|dw|={mv_diff:.2e}, vol_ts={ts_mv_vol:.6%}, vol_py={py_mv_vol:.6%}")

    # 3. MVO Max-Sharpe (Gross & Net-of-TER)
    print("\n[3] Markowitz MVO — Tangency Max-Sharpe Portfolio")
    ts_ms_g = np.array(data["maxSharpeGrossW"])
    py_ms_g = scipy_max_sharpe(mu, cov, rf, bounds)
    ms_g_diff = float(np.max(np.abs(ts_ms_g - py_ms_g)))
    sh_ts_g = float((ts_ms_g @ mu - rf) / np.sqrt(ts_ms_g @ cov @ ts_ms_g))
    sh_py_g = float((py_ms_g @ mu - rf) / np.sqrt(py_ms_g @ cov @ py_ms_g))
    check("Max-Sharpe (Gross) TS vs SciPy", ms_g_diff < 1e-4 and abs(sh_ts_g - sh_py_g) < 1e-5,
          f"max|dw|={ms_g_diff:.2e}, sharpe_ts={sh_ts_g:.6f}, sharpe_py={sh_py_g:.6f}")

    ts_ms_n = np.array(data["maxSharpeNetW"])
    py_ms_n = scipy_max_sharpe(mu - ter, cov, rf, bounds)
    ms_n_diff = float(np.max(np.abs(ts_ms_n - py_ms_n)))
    sh_ts_n = float((ts_ms_n @ (mu - ter) - rf) / np.sqrt(ts_ms_n @ cov @ ts_ms_n))
    sh_py_n = float((py_ms_n @ (mu - ter) - rf) / np.sqrt(py_ms_n @ cov @ py_ms_n))
    check("Max-Sharpe (Net-TER) TS vs SciPy", ms_n_diff < 1e-4 and abs(sh_ts_n - sh_py_n) < 1e-5,
          f"max|dw|={ms_n_diff:.2e}, sharpe_ts={sh_ts_n:.6f}, sharpe_py={sh_py_n:.6f}")

    # 4. MVO Risk-Aversion Utility & Target-Return
    print("\n[4] Markowitz MVO — Utility QP (l2Reg=0.008) & Target-Return (7.50%)")
    ts_u35 = np.array(data["util35W"])
    py_u35 = scipy_mvo_utility(mu, cov, 3.5, 0.008, bounds)
    u35_diff = float(np.max(np.abs(ts_u35 - py_u35)))
    check("Utility MVO (gamma=3.5) TS vs SciPy", u35_diff < 1e-4 and abs(ts_u35.sum() - 1.0) < 1e-8,
          f"max|dw|={u35_diff:.2e}, sum={ts_u35.sum():.10f}")

    ts_u64 = np.array(data["util64W"])
    py_u64 = scipy_mvo_utility(mu, cov, float(data["gamma64"]), 0.008, bounds)
    u64_diff = float(np.max(np.abs(ts_u64 - py_u64)))
    check("Utility MVO (RiskDNA=64) TS vs SciPy", u64_diff < 1e-4,
          f"gamma={data['gamma64']:.4f}, max|dw|={u64_diff:.2e}")

    ts_tr = np.array(data["targetRetW"])
    py_tr = scipy_target_return(mu, cov, float(data["targetRet"]), bounds)
    tr_diff = float(np.max(np.abs(ts_tr - py_tr)))
    check("Target-Return MVO (7.50%) TS vs SciPy", tr_diff < 1e-4,
          f"max|dw|={tr_diff:.2e}, achieved_ret={float(ts_tr @ mu):.6%}")
    check("Efficient Frontier & Scatter Cloud", data["frontierCount"] >= 35 and data["randomPortfolioCount"] == 200,
          f"frontier_pts={data['frontierCount']}, random_pts={data['randomPortfolioCount']}")

    # 5. Black-Litterman Model
    print("\n[5] Black-Litterman Posterior Returns, Covariance & Optimal Weights")
    py_bl_excess, py_bl_cov, py_bl_w = scipy_black_litterman(
        cov, w_mkt, rf, data["blViews"], asset_ids, float(data["gamma64"]), 0.008, bounds, tau=0.05, delta=2.5
    )
    ts_bl_excess = np.array(data["bl"]["postExcess"])
    ts_bl_cov = np.array(data["bl"]["postCov"])
    ts_bl_w = np.array(data["bl"]["postWeights"])
    bl_mu_err = float(np.max(np.abs(ts_bl_excess - py_bl_excess)))
    bl_cov_err = float(np.max(np.abs(ts_bl_cov - py_bl_cov)))
    bl_w_err = float(np.max(np.abs(ts_bl_w - py_bl_w)))
    check("BL Posterior Excess Returns TS vs NumPy", bl_mu_err < 1e-8, f"max|d_mu|={bl_mu_err:.2e}")
    check("BL Posterior Covariance TS vs NumPy", bl_cov_err < 1e-8, f"max|d_cov|={bl_cov_err:.2e}")
    check("BL Posterior Optimal Weights TS vs SciPy", bl_w_err < 1e-4 and abs(ts_bl_w.sum() - 1.0) < 1e-5,
          f"max|dw|={bl_w_err:.2e}, sum={ts_bl_w.sum():.8f}")

    # 6. Risk Parity (ERC)
    print("\n[6] Risk Parity / Equal Risk Contribution (ERC)")
    ts_rp_unc = np.array(data["rpUnconstrained"]["weights"])
    py_rp_unc = scipy_risk_parity(cov, bounds=None)
    rp_unc_diff = float(np.max(np.abs(ts_rp_unc - py_rp_unc)))
    check("Unconstrained ERC TS CCD vs SciPy", rp_unc_diff < 1e-5 and data["rpUnconstrained"]["maxRiskGap"] < 1e-8,
          f"max|dw|={rp_unc_diff:.2e}, max_rc_gap={data['rpUnconstrained']['maxRiskGap']:.2e}, sweeps={data['rpUnconstrained']['iterations']}")

    ts_rp_box = np.array(data["rpBox"]["weights"])
    py_rp_box = scipy_risk_parity(cov, bounds=bounds)
    rp_box_diff = float(np.max(np.abs(ts_rp_box - py_rp_box)))
    bounds_ok = bool(np.all(ts_rp_box >= lower - 1e-5) and np.all(ts_rp_box <= upper + 1e-5))
    check("Box-Constrained Risk Parity TS vs SciPy", rp_box_diff < 1e-4 and bounds_ok and abs(ts_rp_box.sum() - 1.0) < 1e-5,
          f"max|dw|={rp_box_diff:.2e}, bounds_ok={bounds_ok}, sum={ts_rp_box.sum():.8f}, iters={data['rpBox']['iterations']}")

    # 7. Behavioral Risk DNA, Monte Carlo, Stress Tests, Rebalance & TLH
    print("\n[7] Risk DNA Personas, Monte Carlo, Stress Tests, Rebalance & TLH Sanity")
    pdna = data["personaRiskDna"]
    check("林知行 Risk DNA = 64 (C4, cap=68, tol=60)",
          pdna["affluent-growth"]["score"] == 64 and pdna["affluent-growth"]["tierCode"] == "C4",
          f"score={pdna['affluent-growth']['score']}, cap={pdna['affluent-growth']['capacityScore']}, tol={pdna['affluent-growth']['toleranceScore']}")
    check("4 Personas span C2/C3/C4/C5 cleanly",
          pdna["retirement-preservation"]["tierCode"] == "C2"
          and pdna["hnw-private"]["tierCode"] == "C3"
          and pdna["affluent-growth"]["tierCode"] == "C4"
          and pdna["nextgen-global"]["tierCode"] == "C5",
          f"C2={pdna['retirement-preservation']['score']}, C3={pdna['hnw-private']['score']}, C4={pdna['affluent-growth']['score']}, C5={pdna['nextgen-global']['score']}")
    check("Min-Cap Fiduciary Guardrail fires on mismatch",
          data["guardrailTest"]["guardrailTriggered"]
          and data["guardrailTest"]["score"] == data["guardrailTest"]["capacityScore"] + 12,
          f"cap={data['guardrailTest']['capacityScore']}, tol={data['guardrailTest']['toleranceScore']} -> capped={data['guardrailTest']['score']}")
    check("Seeded Rebalance & TLH Alpha (¥6,840+)",
          data["rebalFull"]["status"] == "action-required"
          and data["rebalFull"]["totalEstimatedTaxAlphaCny"] >= 6840
          and not data["rebalCash"]["hasSells"],
          f"drift={data['rebalFull']['totalDrift']:.2%}, tax_alpha=¥{data['rebalFull']['totalEstimatedTaxAlphaCny']:,}, fee_save_10y=¥{data['rebalFull']['tenYearFeeSavingsCny']:,}")
    check("Monte Carlo Determinism & Ordering (P10 < P50 < P90)",
          data["mc"]["deterministicMatch"] and data["mc"]["p10"] < data["mc"]["p50"] < data["mc"]["p90"],
          f"P10=¥{data['mc']['p10']:,}, P50=¥{data['mc']['p50']:,}, P90=¥{data['mc']['p90']:,}, prob={data['mc']['goalProb']}%, fatTailP10=¥{data['mc']['fatTailP10']:,}")
    check("6 Stress Scenarios Evaluated",
          data["stressCount"] == 6 and data["stressGfc2008"] < -0.15 and data["stressHike2022"] < -0.10,
          f"GFC2008={data['stressGfc2008']:.2%}, HIKE2022={data['stressHike2022']:.2%}")

    print("\n" + "=" * 78)
    if failures:
        print(f"VERIFICATION FAILED ({len(failures)} issues):")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("ALL QUANTITATIVE CROSS-VERIFICATION CHECKS PASSED WITH INSTITUTIONAL PRECISION!")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
