/**
 * Aurelia Wealth · 曜金智投 — Automated Drift Monitoring, Smart Rebalancing & Tax-Loss Harvesting (TLH) Engine
 *
 * Features:
 *   1. Exact per-asset drift, relative drift, total portfolio drift D = 0.5 * sum |dw_i|, and 3-tier health status.
 *   2. Dual-mode smart order generator:
 *      - Full Rebalance (zeroes drift while filtering < ¥1,000 micro-order noise)
 *      - Cash-Inflow-Only Rebalance (zero sells, zero tax friction, channels new cash into underweight gaps)
 *   3. Tax-Loss Harvesting (TLH) scanner pairing unrealized loss tax lots with high-correlation (r > 0.96)
 *      wash-sale-safe substitute ETFs and computing annual tax alpha.
 *   4. 10-year compounded fee savings calculator vs 1.50% traditional active mutual funds.
 */

import {
  ASSETS,
  ASSET_IDS,
  ASSET_MAP,
  TRADITIONAL_ACTIVE_TER,
  TRANSACTION_FEE_RATE,
} from '../data/assets';
import type {
  AssetDriftItem,
  DriftStatus,
  RebalanceMode,
  RebalanceOrder,
  RebalancePlan,
  TaxLot,
  TlhOpportunity,
  WeightMap,
} from '../types/wealth';
import { computePortfolioMetrics } from './mvo';

export const DEFAULT_DRIFT_THRESHOLD = 0.03; // ±3.0% alert threshold
export const DEFAULT_MARGINAL_TAX_RATE = 0.2; // 20% capital gains tax benchmark
const MIN_ORDER_CNY = 1000;
const MIN_TLH_LOSS_CNY = 500;

export function computeTenYearFeeSavings(
  totalCapital: number,
  expectedGrossReturn: number,
  portfolioTer: number,
  benchmarkTer: number = TRADITIONAL_ACTIVE_TER
): number {
  const netAurelia = Math.max(0.01, expectedGrossReturn - portfolioTer);
  const netActive = Math.max(0.005, expectedGrossReturn - benchmarkTer);
  const terminalAurelia = totalCapital * Math.pow(1 + netAurelia, 10);
  const terminalActive = totalCapital * Math.pow(1 + netActive, 10);
  // U8: Preserve signed fee difference honestly — never clamp negative fee savings to 0!
  return Math.round(terminalAurelia - terminalActive);
}

export function scanTlhOpportunities(
  taxLots: TaxLot[],
  marginalTaxRate: number = DEFAULT_MARGINAL_TAX_RATE
): TlhOpportunity[] {
  const rate = Math.max(0.05, Math.min(0.45, marginalTaxRate));
  const opportunities: TlhOpportunity[] = [];

  for (const lot of taxLots) {
    if (lot.unrealizedPnlCny >= -MIN_TLH_LOSS_CNY) continue;
    const asset = ASSET_MAP[lot.assetId];
    if (!asset) continue;

    const unrealizedLossCny = Math.abs(Math.round(lot.unrealizedPnlCny));
    const estimatedTaxSavingsCny = Math.round(unrealizedLossCny * rate);

    opportunities.push({
      lotId: lot.id,
      assetId: lot.assetId,
      ticker: lot.ticker,
      nameCn: asset.nameCn,
      costBasisCny: lot.costBasisCny,
      currentValueCny: lot.currentValueCny,
      unrealizedLossCny,
      unrealizedLossPct: lot.unrealizedPnlPct,
      estimatedTaxSavingsCny,
      substitute: asset.tlhSubstitute,
      washSaleWindowDays: 30,
      isLocked: Boolean(lot.harvested || lot.washSaleLockedUntil),
      lockedUntil: lot.washSaleLockedUntil,
    });
  }

  // Sort by highest tax savings first
  return opportunities.sort((a, b) => b.estimatedTaxSavingsCny - a.estimatedTaxSavingsCny);
}

/**
 * Generates the complete drift audit, executable order ticket, TLH opportunity scan,
 * post-rebalance Sharpe impact, and 10-year fee savings projection.
 */
export function computeRebalancePlan(options: {
  currentWeights: WeightMap;
  targetWeights: WeightMap;
  totalCapital: number;
  taxLots: TaxLot[];
  mode?: RebalanceMode;
  cashInflowCny?: number;
  driftThreshold?: number;
  marginalTaxRate?: number;
}): RebalancePlan {
  const {
    currentWeights,
    targetWeights,
    totalCapital,
    taxLots,
    mode = 'full',
    cashInflowCny = 50000,
    driftThreshold = DEFAULT_DRIFT_THRESHOLD,
    marginalTaxRate = DEFAULT_MARGINAL_TAX_RATE,
  } = options;

  // U8: Preserve small principals verbatim (e.g. ¥500) without inflating to ¥10,000
  const safeCapital = Math.max(0, totalCapital);
  const effectiveInflow = mode === 'cash-inflow' ? Math.max(0, cashInflowCny) : 0;

  let absDriftSum = 0;
  let maxAbsDrift = 0;
  let maxRelativeDrift = 0;
  let breachedCount = 0;

  const drifts: AssetDriftItem[] = ASSET_IDS.map((assetId) => {
    const currW = currentWeights[assetId] ?? 0;
    const tgtW = targetWeights[assetId] ?? 0;
    const absoluteDrift = currW - tgtW;
    const absDrift = Math.abs(absoluteDrift);
    const relativeDrift = absDrift / Math.max(tgtW, 0.01);
    const exceedsThreshold = absDrift >= driftThreshold;

    absDriftSum += absDrift;
    if (absDrift > maxAbsDrift) maxAbsDrift = absDrift;
    if (relativeDrift > maxRelativeDrift) maxRelativeDrift = relativeDrift;
    if (exceedsThreshold) breachedCount++;

    return {
      assetId,
      currentWeight: currW,
      targetWeight: tgtW,
      absoluteDrift,
      relativeDrift,
      currentValueCny: Math.round(safeCapital * currW),
      targetValueCny: Math.round(safeCapital * tgtW),
      exceedsThreshold,
    };
  });

  const totalDrift = 0.5 * absDriftSum;

  // 3-tier fiduciary drift health rule from docs/产品架构.md Section 3.6
  let status: DriftStatus = 'healthy';
  if (maxAbsDrift >= 0.035 || totalDrift >= 0.05 || maxRelativeDrift >= 0.28) {
    status = 'action-required';
  } else if (maxAbsDrift >= 0.02 || totalDrift >= 0.03) {
    status = 'mild';
  }

  const orders: RebalanceOrder[] = [];
  const postWeights = { ...currentWeights };
  const minTradeThreshold = Math.min(MIN_ORDER_CNY, safeCapital * 0.002);

  if (mode === 'full') {
    for (const asset of ASSETS) {
      const currW = currentWeights[asset.id] ?? 0;
      const tgtW = targetWeights[asset.id] ?? 0;
      const deltaW = tgtW - currW;
      const deltaCny = deltaW * safeCapital;

      if (Math.abs(deltaCny) < minTradeThreshold) {
        postWeights[asset.id] = tgtW;
        continue;
      }

      const amountCny = Math.round(Math.abs(deltaCny));
      const action: 'BUY' | 'SELL' = deltaCny > 0 ? 'BUY' : 'SELL';
      const estimatedShares = Number((amountCny / asset.unitPriceCny).toFixed(2));
      const estimatedFeeCny = Number((amountCny * TRANSACTION_FEE_RATE).toFixed(2));

      orders.push({
        assetId: asset.id,
        ticker: asset.ticker,
        nameCn: asset.nameCn,
        action,
        amountCny,
        estimatedShares,
        estimatedFeeCny,
        preWeight: currW,
        postWeight: tgtW,
        driftBefore: currW - tgtW,
      });

      postWeights[asset.id] = tgtW;
    }
  } else {
    // Cash-Inflow-Only Rebalance: Zero sells, channel new cash purely into underweight gaps
    const newTotalCapital = safeCapital + effectiveInflow;
    const gaps: Record<string, number> = {};
    let totalGap = 0;

    for (const asset of ASSETS) {
      const currVal = (currentWeights[asset.id] ?? 0) * safeCapital;
      const desiredVal = (targetWeights[asset.id] ?? 0) * newTotalCapital;
      const gap = Math.max(0, desiredVal - currVal);
      gaps[asset.id] = gap;
      totalGap += gap;
    }

    for (const asset of ASSETS) {
      const currVal = (currentWeights[asset.id] ?? 0) * safeCapital;
      let buyCny = 0;

      if (effectiveInflow > 0) {
        if (totalGap > 1e-6) {
          buyCny = effectiveInflow * (gaps[asset.id] / totalGap);
        } else {
          buyCny = effectiveInflow * (targetWeights[asset.id] ?? 0);
        }
      }

      const postVal = currVal + buyCny;
      const postW = newTotalCapital > 0 ? postVal / newTotalCapital : currentWeights[asset.id] ?? 0;
      postWeights[asset.id] = Number(postW.toFixed(6));

      if (buyCny >= minTradeThreshold * 0.5) {
        const roundedBuy = Math.round(buyCny);
        orders.push({
          assetId: asset.id,
          ticker: asset.ticker,
          nameCn: asset.nameCn,
          action: 'BUY',
          amountCny: roundedBuy,
          estimatedShares: Number((roundedBuy / asset.unitPriceCny).toFixed(2)),
          estimatedFeeCny: Number((roundedBuy * TRANSACTION_FEE_RATE).toFixed(2)),
          preWeight: currentWeights[asset.id] ?? 0,
          postWeight: postW,
          driftBefore: (currentWeights[asset.id] ?? 0) - (targetWeights[asset.id] ?? 0),
        });
      }
    }
  }

  // Sort orders: SELLs first (funding source), then BUYs by descending CNY amount
  orders.sort((a, b) => {
    if (a.action !== b.action) return a.action === 'SELL' ? -1 : 1;
    return b.amountCny - a.amountCny;
  });

  const totalTurnoverCny = orders.reduce((acc, o) => acc + o.amountCny, 0);
  const totalEstimatedFeeCny = Number(
    orders.reduce((acc, o) => acc + o.estimatedFeeCny, 0).toFixed(2)
  );

  const preMetrics = computePortfolioMetrics(currentWeights);
  const postMetrics = computePortfolioMetrics(postWeights);
  const sharpeImprovement = Number((postMetrics.sharpe - preMetrics.sharpe).toFixed(4));

  const tlhOpportunities = scanTlhOpportunities(taxLots, marginalTaxRate);
  const activeTlh = tlhOpportunities.filter((t) => !t.isLocked);
  const totalHarvestableLossCny = activeTlh.reduce((acc, t) => acc + t.unrealizedLossCny, 0);
  const totalEstimatedTaxAlphaCny = activeTlh.reduce(
    (acc, t) => acc + t.estimatedTaxSavingsCny,
    0
  );

  const tenYearFeeSavingsCny = computeTenYearFeeSavings(
    safeCapital,
    postMetrics.grossExpectedReturn,
    postMetrics.weightedTer
  );

  return {
    mode,
    cashInflowCny: effectiveInflow,
    drifts,
    totalDrift,
    maxAbsDrift,
    breachedCount,
    status,
    orders,
    totalTurnoverCny,
    totalEstimatedFeeCny,
    postRebalanceWeights: postWeights,
    preMetrics,
    postMetrics,
    sharpeImprovement,
    tlhOpportunities,
    totalHarvestableLossCny,
    totalEstimatedTaxAlphaCny,
    tenYearFeeSavingsCny,
  };
}
