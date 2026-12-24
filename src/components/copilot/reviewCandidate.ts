import { toast } from 'sonner';
import { useWealthStore } from '@/store/useWealthStore';
import type { CopilotActionCard, PageId } from '@/types/wealth';

/** The suggestion has no order authority or approved ledger proposal ID. */
export function openCandidateReview(action: CopilotActionCard): boolean {
  if (!action.candidateOnly && !action.requiresReviewAndChoice) return false;
  const store = useWealthStore.getState();
  const target: PageId = action.type === 'NAVIGATE_SIMULATION'
    ? 'simulation'
    : action.type === 'APPLY_REBALANCE' || action.type === 'HARVEST_TAX_LOSS'
      ? 'rebalance'
      : 'portfolio-lab';
  store.setCopilotOpen(false);
  store.setActivePage(target);
  if (target !== 'simulation') toast.info('已打开方案复核页面，持仓和目标权重未改动。');
  return true;
}
