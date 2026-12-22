/**
 * Aurelia Wealth · 曜金智投 — Institutional Black-Litterman Macro View Model
 *
 * Implements the full He & Litterman (1999) Bayesian posterior allocation framework:
 *   1. Reverse optimization equilibrium excess returns:  Pi = delta * Sigma * w_mkt
 *   2. Macro view pick matrix P, view return vector Q, and confidence-scaled Omega:
 *        Omega_kk = ((1 - c_k) / c_k) * (P_k * (tau * Sigma) * P_k^T)
 *   3. Exact closed-form posterior excess returns & covariance:
 *        M      = [ (tau * Sigma)^(-1) + P^T * Omega^(-1) * P ]^(-1)
 *        mu_BL  = M * [ (tau * Sigma)^(-1) * Pi + P^T * Omega^(-1) * Q ]
 *        Cov_BL = Sigma + M
 *   4. Box-constrained MVO optimization on (mu_BL + rf, Cov_BL).
 */

import {
  ASSET_IDS,
  ASSET_MAP,
  DEFAULT_BL_VIEWS,
  MARKET_WEIGHTS_VEC,
  MAX_WEIGHTS_VEC,
  MIN_WEIGHTS_VEC,
  RISK_FREE_RATE,
  vectorToWeights,
} from '../data/assets';
import type { AssetId, BlackLittermanResult, BlackLittermanView } from '../types/wealth';
import {
  COVARIANCE_MATRIX,
  invertMatrix,
  matAdd,
  matMul,
  matScale,
  matVec,
  transpose,
  vecAdd,
  vecDot,
} from './matrix';
import {
  DEFAULT_MVO_L2_REG,
  computePortfolioMetrics,
  riskDnaToGamma,
  solveMeanVarianceUtility,
} from './mvo';

export const BL_DEFAULT_TAU = 0.05;
export const BL_DEFAULT_DELTA = 2.5;

function vecToAssetRecord(vec: number[]): Record<AssetId, number> {
  const rec = {} as Record<AssetId, number>;
  for (let i = 0; i < ASSET_IDS.length; i++) {
    rec[ASSET_IDS[i]] = vec[i];
  }
  return rec;
}

/**
 * Computes equilibrium implied excess returns Pi = delta * Sigma * w_mkt
 */
export function computeEquilibriumExcessReturns(
  cov: number[][] = COVARIANCE_MATRIX,
  marketWeights: number[] = MARKET_WEIGHTS_VEC,
  delta: number = BL_DEFAULT_DELTA
): number[] {
  const sigmaW = matVec(cov, marketWeights);
  return sigmaW.map((v) => v * delta);
}

/**
 * Full Black-Litterman posterior computation & optimal weight allocation.
 */
export function computeBlackLitterman(options?: {
  views?: BlackLittermanView[];
  riskDnaScore?: number;
  tau?: number;
  delta?: number;
  cov?: number[][];
  marketWeights?: number[];
  riskFreeRate?: number;
  l2Reg?: number;
}): BlackLittermanResult {
  const views = options?.views ?? DEFAULT_BL_VIEWS;
  const riskDnaScore = options?.riskDnaScore ?? 64;
  const tau = options?.tau ?? BL_DEFAULT_TAU;
  const delta = options?.delta ?? BL_DEFAULT_DELTA;
  const cov = options?.cov ?? COVARIANCE_MATRIX;
  const marketWeights = options?.marketWeights ?? MARKET_WEIGHTS_VEC;
  const rf = options?.riskFreeRate ?? RISK_FREE_RATE;
  const l2Reg = options?.l2Reg ?? DEFAULT_MVO_L2_REG;

  const n = ASSET_IDS.length;
  const gamma = riskDnaToGamma(riskDnaScore);

  // 1. Implied equilibrium excess returns Pi
  const piExcess = computeEquilibriumExcessReturns(cov, marketWeights, delta);
  const piTotal = piExcess.map((r) => r + rf);

  const priorVec = solveMeanVarianceUtility(
    piTotal,
    cov,
    gamma,
    MIN_WEIGHTS_VEC,
    MAX_WEIGHTS_VEC,
    l2Reg
  );

  // 2. Construct pick matrix P, target excess return vector Q, and Omega
  const activeViews = views.filter((v) => v.enabled);
  const kCount = activeViews.length;

  let posteriorExcessVec: number[];
  let posteriorCov: number[][];

  if (kCount === 0) {
    posteriorExcessVec = piExcess.slice();
    posteriorCov = matAdd(cov, matScale(cov, tau));
  } else {
    const tauSigma = matScale(cov, tau);
    const tauSigmaInv = invertMatrix(tauSigma);

    const P: number[][] = [];
    const Q: number[] = [];
    const omegaDiag: number[] = [];

    for (const view of activeViews) {
      const row = new Array<number>(n).fill(0);
      for (const leg of view.longAssets) {
        row[ASSET_MAP[leg.assetId].index] += leg.weight;
      }
      if (view.type === 'relative' && view.shortAssets) {
        for (const leg of view.shortAssets) {
          row[ASSET_MAP[leg.assetId].index] -= leg.weight;
        }
      }

      const eqBasketExcess = vecDot(row, piExcess);
      // For relative views: Q is explicit outperformance spread;
      // For absolute views: Q shifts the equilibrium basket return by expectedDelta.
      const qVal =
        view.type === 'relative' ? view.expectedDelta : eqBasketExcess + view.expectedDelta;

      // He-Litterman confidence-scaled uncertainty Omega_kk = ((1 - c)/c) * P_k (tau Sigma) P_k^T
      const conf = Math.max(0.05, Math.min(0.98, view.confidence));
      const pTauSigma = matVec(tauSigma, row);
      const viewVar = Math.max(1e-10, vecDot(row, pTauSigma));
      const omegaVal = ((1 - conf) / conf) * viewVar;

      P.push(row);
      Q.push(qVal);
      omegaDiag.push(omegaVal);
    }

    const Pt = transpose(P);
    // Compute Omega^(-1) * P and Omega^(-1) * Q directly since Omega is diagonal
    const omegaInvP = P.map((row, k) => row.map((v) => v / omegaDiag[k]));
    const omegaInvQ = Q.map((q, k) => q / omegaDiag[k]);

    const PtOmegaInvP = matMul(Pt, omegaInvP);
    const MInv = matAdd(tauSigmaInv, PtOmegaInvP);
    const M = invertMatrix(MInv);

    const rhs1 = matVec(tauSigmaInv, piExcess);
    const rhs2 = matVec(Pt, omegaInvQ);
    const rhs = vecAdd(rhs1, rhs2);

    posteriorExcessVec = matVec(M, rhs);
    posteriorCov = matAdd(cov, M);
  }

  const posteriorTotalVec = posteriorExcessVec.map((r) => r + rf);

  const posteriorVec = solveMeanVarianceUtility(
    posteriorTotalVec,
    posteriorCov,
    gamma,
    MIN_WEIGHTS_VEC,
    MAX_WEIGHTS_VEC,
    l2Reg
  );

  const priorWeights = vectorToWeights(priorVec);
  const posteriorWeights = vectorToWeights(posteriorVec);

  const weightDeltas = {} as Record<AssetId, number>;
  for (let i = 0; i < n; i++) {
    const id = ASSET_IDS[i];
    weightDeltas[id] = Number((posteriorWeights[id] - priorWeights[id]).toFixed(6));
  }

  const metrics = computePortfolioMetrics(posteriorVec, posteriorTotalVec, posteriorCov, rf);

  return {
    equilibriumReturns: vecToAssetRecord(piTotal),
    posteriorReturns: vecToAssetRecord(posteriorTotalVec),
    equilibriumExcess: vecToAssetRecord(piExcess),
    posteriorExcess: vecToAssetRecord(posteriorExcessVec),
    posteriorCov,
    priorWeights,
    posteriorWeights,
    weightDeltas,
    metrics,
    activeViewCount: kCount,
  };
}
