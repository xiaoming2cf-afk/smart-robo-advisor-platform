/**
 * Aurelia Wealth · 曜金智投 — Historical Crisis & Macro Forward Stress Testing Engine
 *
 * Evaluates portfolio allocations across 6 extreme market regimes:
 *   - 2008 Global Financial Crisis
 *   - 2015 China A-Share De-leveraging Crash
 *   - 2020 COVID-19 Liquidity Shock
 *   - 2022 Aggressive Rate-Hike Stock-Bond Dual Selloff
 *   - Forward: Persistent Stagflation (CPI > 5%)
 *   - Forward: AI Productivity Boom
 */

import { ASSET_IDS, STRESS_SCENARIOS } from '../data/assets';
import type {
  StressAssetContribution,
  StressScenario,
  StressScenarioId,
  StressScenarioResult,
  WeightMap,
} from '../types/wealth';

/**
 * Evaluates a portfolio against a single stress test scenario with exact asset-level attribution.
 */
export function evaluateStressScenario(
  weights: WeightMap,
  scenario: StressScenario,
  totalCapital: number
): StressScenarioResult {
  const contributions: StressAssetContribution[] = ASSET_IDS.map((assetId) => {
    const weight = weights[assetId] ?? 0;
    const assetShock = scenario.shocks[assetId] ?? 0;
    return {
      assetId,
      weight,
      assetShock,
      contribution: weight * assetShock,
    };
  });

  const portfolioReturn = contributions.reduce((acc, item) => acc + item.contribution, 0);
  const benchmark6040Return = scenario.benchmark6040Shock;
  const csi300Return = scenario.csi300Shock;
  const defensiveAlphaVs6040 = portfolioReturn - benchmark6040Return;
  const defensiveAlphaBps = Math.round(defensiveAlphaVs6040 * 10000);
  const estimatedPnlCny = Math.round(totalCapital * portfolioReturn);

  const sortedByContrib = [...contributions].sort((a, b) => a.contribution - b.contribution);
  const worstContributor = sortedByContrib[0];
  const bestContributor = sortedByContrib[sortedByContrib.length - 1];

  return {
    scenario,
    portfolioReturn,
    benchmark6040Return,
    csi300Return,
    defensiveAlphaVs6040,
    defensiveAlphaBps,
    estimatedPnlCny,
    contributions,
    worstContributor,
    bestContributor,
  };
}

/**
 * Evaluates a portfolio across all 6 crisis & forward macro stress scenarios.
 */
export function runAllStressTests(
  weights: WeightMap,
  totalCapital: number
): StressScenarioResult[] {
  return STRESS_SCENARIOS.map((scenario) =>
    evaluateStressScenario(weights, scenario, totalCapital)
  );
}

/**
 * Helper to look up a specific stress scenario result by ID.
 */
export function evaluateStressScenarioById(
  weights: WeightMap,
  scenarioId: StressScenarioId,
  totalCapital: number
): StressScenarioResult {
  const found = STRESS_SCENARIOS.find((s) => s.id === scenarioId) ?? STRESS_SCENARIOS[0];
  return evaluateStressScenario(weights, found, totalCapital);
}
