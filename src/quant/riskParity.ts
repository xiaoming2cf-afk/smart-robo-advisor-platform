/**
 * Aurelia Wealth · 曜金智投 — Equal Risk Contribution (ERC) / Risk Parity Engine
 *
 * Implements:
 *   1. `computeRiskContributions(weights, cov)`: exact Marginal Risk Contribution (MRC),
 *      Risk Contribution (RC), and percentage Risk Contribution (RC%).
 *   2. `solveUnconstrainedRiskParity(cov, riskBudgets)`: exact Spinu (2013) Cyclical Coordinate
 *      Descent (Griveau-Billion / Richard / Roncalli) solver achieving < 1e-12 precision.
 *   3. `solveBoxConstrainedRiskParity(cov, riskBudgets, lower, upper)`: projected gradient
 *      solver minimizing sum_i (RC%_i - b_i)^2 subject to l_i <= w_i <= u_i, sum(w) = 1.
 */

import {
  ASSET_IDS,
  EXPECTED_RETURNS_VEC,
  MAX_WEIGHTS_VEC,
  MIN_WEIGHTS_VEC,
  vectorToWeights,
  weightsToVector,
} from '../data/assets';
import type { RiskContributionItem, RiskParityResult, WeightMap } from '../types/wealth';
import { COVARIANCE_MATRIX, matVec, quadraticForm } from './matrix';
import { computePortfolioMetrics, projectOntoBoxSimplex } from './mvo';

/**
 * Computes Marginal Risk Contribution (MRC), Risk Contribution (RC),
 * and percentage Risk Contribution (RC%) per asset.
 */
export function computeRiskContributions(
  weightsInput: WeightMap | number[],
  cov: number[][] = COVARIANCE_MATRIX
): RiskContributionItem[] {
  const w = Array.isArray(weightsInput) ? weightsInput : weightsToVector(weightsInput);
  const sigmaW = matVec(cov, w);
  const portVar = Math.max(1e-16, quadraticForm(w, cov));
  const portVol = Math.sqrt(portVar);

  return ASSET_IDS.map((assetId, i) => {
    const mrc = sigmaW[i] / portVol;
    const rc = w[i] * mrc;
    const rcPct = rc / portVol;
    return {
      assetId,
      weight: w[i],
      marginalRiskContribution: mrc,
      riskContribution: rc,
      riskContributionPct: rcPct,
    };
  });
}

/**
 * Exact Unconstrained Equal Risk Contribution (ERC) via Cyclical Coordinate Descent
 * on Spinu's convex objective: min_{y > 0} 0.5 y^T Sigma y - sum_i b_i ln(y_i).
 * Guaranteed global convergence to < 1e-12 for any SPD covariance matrix.
 */
export function solveUnconstrainedRiskParity(
  cov: number[][] = COVARIANCE_MATRIX,
  riskBudgets?: number[],
  maxSweeps = 300,
  tol = 1e-12
): { weights: number[]; iterations: number; maxRiskGap: number } {
  const n = cov.length;
  const b = riskBudgets ?? new Array<number>(n).fill(1 / n);

  // Initialize with inverse-volatility heuristic
  let y = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    y[i] = Math.sqrt(b[i]) / Math.sqrt(Math.max(1e-12, cov[i][i]));
  }

  let sigmaY = matVec(cov, y);
  let iterations = 0;

  for (let sweep = 1; sweep <= maxSweeps; sweep++) {
    iterations = sweep;
    let maxChange = 0;

    for (let i = 0; i < n; i++) {
      const a = cov[i][i];
      const c = sigmaY[i] - a * y[i];
      const disc = Math.max(0, c * c + 4 * a * b[i]);
      const yNew = (-c + Math.sqrt(disc)) / (2 * a);
      const delta = yNew - y[i];

      if (Math.abs(delta) > maxChange) {
        maxChange = Math.abs(delta);
      }

      y[i] = yNew;
      // Rank-1 update to Sigma * y in O(n)
      for (let j = 0; j < n; j++) {
        sigmaY[j] += cov[j][i] * delta;
      }
    }

    if (maxChange < tol) break;
  }

  const sumY = y.reduce((acc, v) => acc + v, 0);
  const w = y.map((v) => v / sumY);

  const contribs = computeRiskContributions(w, cov);
  const maxRiskGap = contribs.reduce(
    (mx, item, i) => Math.max(mx, Math.abs(item.riskContributionPct - b[i])),
    0
  );

  return { weights: w, iterations, maxRiskGap };
}

/**
 * Box-Constrained Risk Parity Solver:
 * Minimizes F(w) = 0.5 * sum_i (RC%_i(w) - b_i)^2  s.t.  sum(w) = 1, lower <= w <= upper
 * using Armijo-backtracked projected gradient with exact analytical Jacobian of RC%.
 */
export function solveBoxConstrainedRiskParity(
  cov: number[][] = COVARIANCE_MATRIX,
  riskBudgets?: number[],
  lower: number[] = MIN_WEIGHTS_VEC,
  upper: number[] = MAX_WEIGHTS_VEC,
  maxIter = 400
): { weights: number[]; iterations: number; maxRiskGap: number } {
  const n = cov.length;
  const b = riskBudgets ?? new Array<number>(n).fill(1 / n);

  // Start from unconstrained ERC projected onto the box-simplex
  const unc = solveUnconstrainedRiskParity(cov, b);
  let w = projectOntoBoxSimplex(unc.weights, lower, upper);

  // Check if unconstrained ERC already satisfies box constraints
  let withinBounds = true;
  for (let i = 0; i < n; i++) {
    if (unc.weights[i] < lower[i] - 1e-9 || unc.weights[i] > upper[i] + 1e-9) {
      withinBounds = false;
      break;
    }
  }
  if (withinBounds) return unc;

  const evalObj = (vec: number[]) => {
    const sw = matVec(cov, vec);
    const v = Math.max(1e-16, quadraticForm(vec, cov));
    let obj = 0;
    const rcPct = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      rcPct[i] = (vec[i] * sw[i]) / v;
      const diff = rcPct[i] - b[i];
      obj += 0.5 * diff * diff;
    }
    return { obj, sw, v, rcPct };
  };

  let cur = evalObj(w);
  let iterations = 0;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    const { sw, v, rcPct } = cur;

    // Exact analytical gradient of F(w) = 0.5 * sum_i (w_i (Sw)_i / v - b_i)^2
    // d(rcPct_i)/d(w_k) = (delta_ik * sw_i + w_i * Sigma_ik) / v - 2 * rcPct_i * sw_k / v
    const resid = rcPct.map((r, i) => r - b[i]);
    let residDotRc = 0;
    for (let i = 0; i < n; i++) residDotRc += resid[i] * rcPct[i];

    const grad = new Array<number>(n).fill(0);
    for (let k = 0; k < n; k++) {
      let term = (resid[k] * sw[k]) / v;
      for (let i = 0; i < n; i++) {
        term += (resid[i] * w[i] * cov[i][k]) / v;
      }
      term -= (2 * sw[k] * residDotRc) / v;
      grad[k] = term;
    }

    // Backtracking line search with box-simplex projection
    let step = 1.0;
    let improved = false;
    let maxStepDiff = 0;

    for (let ls = 0; ls < 24; ls++) {
      const cand = new Array<number>(n);
      for (let i = 0; i < n; i++) cand[i] = w[i] - step * grad[i];
      const wNext = projectOntoBoxSimplex(cand, lower, upper);
      const nextEval = evalObj(wNext);

      if (nextEval.obj < cur.obj - 1e-13) {
        for (let i = 0; i < n; i++) {
          maxStepDiff = Math.max(maxStepDiff, Math.abs(wNext[i] - w[i]));
        }
        w = wNext;
        cur = nextEval;
        improved = true;
        break;
      }
      step *= 0.5;
    }

    if (!improved || maxStepDiff < 1e-9) break;
  }

  const maxRiskGap = cur.rcPct.reduce(
    (mx, r, i) => Math.max(mx, Math.abs(r - b[i])),
    0
  );

  return { weights: w, iterations, maxRiskGap };
}

/**
 * High-level Risk Parity Entry Point for Portfolio Lab & Store.
 * Supports optional mild Risk DNA tilt (while keeping all-weather risk balance)
 * or pure equal risk budget (1/N).
 */
export function computeRiskParity(options?: {
  cov?: number[][];
  expectedReturns?: number[];
  riskBudgets?: number[];
  respectBoxConstraints?: boolean;
  lower?: number[];
  upper?: number[];
}): RiskParityResult {
  const cov = options?.cov ?? COVARIANCE_MATRIX;
  const expectedReturns = options?.expectedReturns ?? EXPECTED_RETURNS_VEC;
  const respectBox = options?.respectBoxConstraints ?? true;
  const lower = options?.lower ?? MIN_WEIGHTS_VEC;
  const upper = options?.upper ?? MAX_WEIGHTS_VEC;

  const solved = respectBox
    ? solveBoxConstrainedRiskParity(cov, options?.riskBudgets, lower, upper)
    : solveUnconstrainedRiskParity(cov, options?.riskBudgets);

  const weights = vectorToWeights(solved.weights);
  const metrics = computePortfolioMetrics(solved.weights, expectedReturns, cov);
  const contributions = computeRiskContributions(solved.weights, cov);

  return {
    weights,
    metrics,
    contributions,
    iterations: solved.iterations,
    maxRiskGap: solved.maxRiskGap,
  };
}
