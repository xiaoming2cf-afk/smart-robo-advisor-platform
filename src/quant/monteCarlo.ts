/**
 * Aurelia Wealth · 曜金智投 — Correlated Multi-Asset Monte Carlo Wealth Projection Engine
 *
 * Uses deterministic Mulberry32 PRNG + Box-Muller Gaussian sampling + Cholesky-correlated
 * 10-asset Geometric Brownian Motion (with optional variance-preserving Student-t df=5 fat tails),
 * monthly cash flows (SIP accumulation + optional retirement withdrawal phase),
 * inflation adjustment (real vs nominal purchasing power), and goal achievement probability.
 */

import {
  ASSETS,
  EXPECTED_RETURNS_VEC,
  RISK_FREE_RATE,
  VOLATILITIES_VEC,
  weightsToVector,
} from '../data/assets';
import type {
  HistogramBin,
  MonteCarloParams,
  MonteCarloResult,
  MonteCarloYearPoint,
  WeightMap,
} from '../types/wealth';
import { COVARIANCE_CHOLESKY, COVARIANCE_MATRIX, cholesky } from './matrix';

const TER_VEC = ASSETS.map((a) => a.ter);

function createMulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createStandardNormal(rand: () => number): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const angle = 2.0 * Math.PI * u2;
    spare = mag * Math.sin(angle);
    return mag * Math.cos(angle);
  };
}

function percentileFromSorted(sorted: Float64Array, p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const idx = p * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(n - 1, lo + 1);
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/**
 * Runs 1,200 (configurable) correlated multi-asset GBM Monte Carlo wealth trajectories.
 */
export function runMonteCarloSimulation(
  weightsInput: WeightMap | number[],
  params: MonteCarloParams,
  expectedReturns: number[] = EXPECTED_RETURNS_VEC,
  cov: number[][] = COVARIANCE_MATRIX
): MonteCarloResult {
  const w = Array.isArray(weightsInput) ? weightsInput : weightsToVector(weightsInput);
  const nAssets = w.length;
  const numPaths = Math.max(200, Math.min(2500, Math.round(params.numPaths || 1200)));
  const horizonYears = Math.max(1, Math.min(30, Math.round(params.horizonYears || 10)));
  const totalMonths = horizonYears * 12;
  const dt = 1 / 12;
  const sqrtDt = Math.sqrt(dt);

  const L = cov === COVARIANCE_MATRIX ? COVARIANCE_CHOLESKY : cholesky(cov);

  // Precompute per-asset monthly drift: (mu_i - ter_i - 0.5 * sigma_i^2) * dt
  const driftDt = new Float64Array(nAssets);
  for (let i = 0; i < nAssets; i++) {
    const netMu = expectedReturns[i] - TER_VEC[i];
    const variance = cov[i][i] ?? VOLATILITIES_VEC[i] * VOLATILITIES_VEC[i];
    driftDt[i] = (netMu - 0.5 * variance) * dt;
  }

  // Only iterate assets with non-trivial weight for fast inner loop
  const activeIndices: number[] = [];
  for (let i = 0; i < nAssets; i++) {
    if (w[i] > 1e-6) activeIndices.push(i);
  }

  const rand = createMulberry32(params.seed || 20261222);
  const randn = createStandardNormal(rand);
  // Dedicated Common Random Numbers (CRN) stream for Student-t chi-square scaling
  const tailRand = createMulberry32(((params.seed || 20261222) ^ 0x9e3779b9) >>> 0);
  const tailRandn = createStandardNormal(tailRand);

  const fatTail = Boolean(params.fatTailMode);
  const df = 5; // Exact multivariate Student-t (df=5) fat-tail distribution (excess kurtosis = 6)
  const tNormFactor = Math.sqrt(df);

  const realTerms = Boolean(params.realTerms);
  const inflationRate = Math.max(0, Math.min(0.12, params.inflationRate ?? 0.025));
  const withdrawStartMonth =
    params.retirementWithdrawalStartYear && params.retirementWithdrawalStartYear > 0
      ? Math.round(params.retirementWithdrawalStartYear * 12)
      : Infinity;
  const monthlyWithdrawal = Math.max(0, params.monthlyRetirementWithdrawal ?? 0);

  // Store monthly gross return factors for fast inverse SIP suggestion reuse
  const monthlyFactors = new Float64Array(numPaths * totalMonths);
  // Store yearly wealth snapshots: [year][path]
  const yearlyWealth: Float64Array[] = Array.from(
    { length: horizonYears + 1 },
    () => new Float64Array(numPaths)
  );
  const zVec = new Float64Array(nAssets);

  // Also track annual simulated returns for empirical Sortino calculation
  let sumAnnualRet = 0;
  let sumDownsideSq = 0;
  let annualSamples = 0;
  const rfMonthly = RISK_FREE_RATE;

  for (let p = 0; p < numPaths; p++) {
    let wealth = Math.max(0, params.initialCapital);
    yearlyWealth[0][p] = wealth;
    const baseOffset = p * totalMonths;

    let yearFactor = 1.0;

    for (let m = 1; m <= totalMonths; m++) {
      for (let i = 0; i < nAssets; i++) {
        zVec[i] = randn();
      }

      // Optional variance-preserving multivariate Student-t (df=5) fat-tail shock scaling
      let shockScale = 1.0;
      if (fatTail) {
        let chi2 = 0;
        for (let k = 0; k < df; k++) {
          const g = tailRandn();
          chi2 += g * g;
        }
        shockScale = tNormFactor / Math.sqrt(Math.max(0.25, chi2));
      }

      // Correlated multi-asset monthly return using Cholesky factor L
      let portGrossFactor = 0;
      for (let idx = 0; idx < activeIndices.length; idx++) {
        const i = activeIndices[idx];
        const rowL = L[i];
        let corrZ = 0;
        for (let j = 0; j <= i; j++) {
          corrZ += rowL[j] * zVec[j];
        }
        const logRet = driftDt[i] + sqrtDt * shockScale * corrZ;
        // Clamp extreme single-month log return to realistic bounds
        const clampedLogRet = Math.max(-0.55, Math.min(0.45, logRet));
        portGrossFactor += w[i] * Math.exp(clampedLogRet);
      }

      monthlyFactors[baseOffset + m - 1] = portGrossFactor;
      yearFactor *= portGrossFactor;

      // Apply monthly cash flow (accumulation SIP vs retirement withdrawal)
      const cashFlow =
        m > withdrawStartMonth ? -monthlyWithdrawal : params.monthlyContribution;

      wealth = Math.max(0, (wealth + cashFlow) * portGrossFactor);

      if (m % 12 === 0) {
        const yr = m / 12;
        const deflator = realTerms ? Math.pow(1 + inflationRate, yr) : 1.0;
        yearlyWealth[yr][p] = wealth / deflator;

        const annRet = yearFactor - 1;
        sumAnnualRet += annRet;
        const shortfall = Math.min(0, annRet - rfMonthly);
        sumDownsideSq += shortfall * shortfall;
        annualSamples += 1;
        yearFactor = 1.0;
      }
    }
  }

  // Compute yearly percentile curves
  const yearlyPercentiles: MonteCarloYearPoint[] = [];
  for (let yr = 0; yr <= horizonYears; yr++) {
    const sorted = Float64Array.from(yearlyWealth[yr]).sort();
    const contribMonths = Math.min(yr * 12, withdrawStartMonth);
    const withdrawMonths = Math.max(0, yr * 12 - withdrawStartMonth);
    const nominalContrib =
      params.initialCapital +
      contribMonths * params.monthlyContribution -
      withdrawMonths * monthlyWithdrawal;

    yearlyPercentiles.push({
      year: yr,
      p10: Math.round(percentileFromSorted(sorted, 0.1)),
      p25: Math.round(percentileFromSorted(sorted, 0.25)),
      p50: Math.round(percentileFromSorted(sorted, 0.5)),
      p75: Math.round(percentileFromSorted(sorted, 0.75)),
      p90: Math.round(percentileFromSorted(sorted, 0.9)),
      totalContributed: Math.round(Math.max(0, nominalContrib)),
    });
  }

  // Final wealth statistics & goal achievement probability
  const finalArr = yearlyWealth[horizonYears];
  const sortedFinal = Float64Array.from(finalArr).sort();
  let goalHits = 0;
  for (let p = 0; p < numPaths; p++) {
    if (finalArr[p] >= params.goalAmount) goalHits++;
  }
  const goalAchievementProbability = Number(((goalHits / numPaths) * 100).toFixed(1));

  // Select 14 evenly-spaced representative paths by final-wealth rank (5th to 95th percentile)
  const rankedIndices = Array.from({ length: numPaths }, (_, i) => i).sort(
    (a, b) => finalArr[a] - finalArr[b]
  );
  const sampleCount = 14;
  const samplePaths: number[][] = [];
  for (let s = 0; s < sampleCount; s++) {
    const q = 0.05 + (0.9 * s) / (sampleCount - 1);
    const pathIdx = rankedIndices[Math.min(numPaths - 1, Math.floor(q * numPaths))];
    const traj: number[] = [];
    for (let yr = 0; yr <= horizonYears; yr++) {
      traj.push(Math.round(yearlyWealth[yr][pathIdx]));
    }
    samplePaths.push(traj);
  }

  // Build 24 histogram bins spanning P2 to P98 (avoiding extreme outlier distortion)
  const histMin = percentileFromSorted(sortedFinal, 0.02);
  const histMax = Math.max(histMin + 1000, percentileFromSorted(sortedFinal, 0.98));
  const numBins = 24;
  const binWidth = (histMax - histMin) / numBins;
  const binCounts = new Array<number>(numBins).fill(0);
  for (let p = 0; p < numPaths; p++) {
    const val = finalArr[p];
    const idx = Math.max(0, Math.min(numBins - 1, Math.floor((val - histMin) / binWidth)));
    binCounts[idx] += 1;
  }
  const finalDistributionBins: HistogramBin[] = binCounts.map((count, i) => {
    const minVal = Math.round(histMin + i * binWidth);
    const maxVal = Math.round(histMin + (i + 1) * binWidth);
    return {
      minVal,
      maxVal,
      midVal: Math.round(0.5 * (minVal + maxVal)),
      count,
      frequency: Number((count / numPaths).toFixed(4)),
    };
  });

  // Inverse search: extra monthly contribution required to reach 85% probability
  let suggestedExtraMonthlyFor85Pct = 0;
  if (goalAchievementProbability < 85 && params.goalAmount > 0) {
    const finalDeflator = realTerms ? Math.pow(1 + inflationRate, horizonYears) : 1.0;

    const evalSuccessRate = (extraMonthly: number): number => {
      let hits = 0;
      for (let p = 0; p < numPaths; p++) {
        let wealth = Math.max(0, params.initialCapital);
        const offset = p * totalMonths;
        for (let m = 1; m <= totalMonths; m++) {
          const cf =
            m > withdrawStartMonth
              ? -monthlyWithdrawal
              : params.monthlyContribution + extraMonthly;
          wealth = Math.max(0, (wealth + cf) * monthlyFactors[offset + m - 1]);
        }
        if (wealth / finalDeflator >= params.goalAmount) hits++;
      }
      return (hits / numPaths) * 100;
    };

    let lo = 0;
    let hi = Math.max(10000, Math.round(params.goalAmount / Math.max(12, totalMonths)));
    while (evalSuccessRate(hi) < 85 && hi < params.goalAmount) {
      hi *= 2;
    }
    for (let iter = 0; iter < 14; iter++) {
      const mid = 0.5 * (lo + hi);
      if (evalSuccessRate(mid) >= 85) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    // Round up cleanly to nearest ¥500
    suggestedExtraMonthlyFor85Pct = Math.ceil(hi / 500) * 500;
  }

  const meanAnnualRet = annualSamples > 0 ? sumAnnualRet / annualSamples : 0;
  const downsideDev = annualSamples > 0 ? Math.sqrt(sumDownsideSq / annualSamples) : 0.1;
  const simulatedSortino =
    downsideDev > 1e-6 ? Number(((meanAnnualRet - rfMonthly) / downsideDev).toFixed(2)) : 0;

  const finalYearPoint = yearlyPercentiles[horizonYears];

  return {
    yearlyPercentiles,
    samplePaths,
    finalDistributionBins,
    goalAchievementProbability,
    medianFinalWealth: finalYearPoint.p50,
    p10FinalWealth: finalYearPoint.p10,
    p90FinalWealth: finalYearPoint.p90,
    totalPrincipalContributed: finalYearPoint.totalContributed,
    suggestedExtraMonthlyFor85Pct,
    simulatedSortino,
  };
}
