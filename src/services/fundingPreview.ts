import type { CopilotToolReceipt } from '@/types/wealth';

export type PriorPlan = 'none' | 'proposed' | 'pending' | 'credited';

export interface FundingPlan {
  cashFen: number;
  reserveFen: number;
  reserveIncluded: boolean;
  paymentFen: number;
  paymentMonths?: number;
  depositFen: number;
  depositMonths?: number;
  fundFen?: number;
  feeBps?: number;
  previousPlan: PriorPlan;
  creditedFen?: number;
  creditIncluded?: boolean;
}

export interface FundingPreview {
  executionMode: 'rules';
  summaryCn: string;
  notesCn: string[];
  methodologyNoteCn: string;
  toolReceipts: CopilotToolReceipt[];
  fundingResult: {
    status: 'no_payment' | 'covered' | 'pending' | 'needs_info' | 'shortfall' | 'redeem';
    availableFen: number | null;
    depositCountedFen: number | null;
    gapFen: number;
    surplusFen: number | null;
    grossFen: number;
    feeFen: number;
    netFen: number;
    remainingGapFen: number;
    superseded: boolean;
    mutated: false;
  };
}

// The form supplies decimal text. Never multiply a binary float by 100.
export function hundredths(raw: string, label: string): number {
  if (!raw.trim()) throw new Error('请填写' + label);
  const parts = /^(\d+)(?:\.(\d{1,2}))?$/.exec(raw.trim());
  if (!parts) throw new Error(label + '请填非负数字，最多两位小数');
  const parsed = Number(parts[1] + (parts[2] ?? '').padEnd(2, '0'));
  if (!Number.isSafeInteger(parsed)) throw new Error(label + '超出可精确计算的范围');
  return parsed;
}

export async function previewFunding(fundingPlan: FundingPlan, signal: AbortSignal): Promise<FundingPreview> {
  // Never send prior conversation, portfolio defaults, model credentials or ledger sessions.
  const resp = await fetch('/api/agents/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ fundingPlan }),
    signal,
  });
  if (resp.status === 422) throw new Error('请核对付款月份、资金状态和金额范围。');
  if (!resp.ok) throw new Error('资金试算服务暂不可用，请稍后重试。');
  const value: FundingPreview = await resp.json();
  if (value.executionMode !== 'rules' || value.fundingResult?.mutated !== false ||
      !Array.isArray(value.notesCn) || !Array.isArray(value.toolReceipts) ||
      value.toolReceipts.some((item) => item.status !== 'ok')) {
    throw new Error('未收到有效的试算结果，请核对后端版本。');
  }
  return value;
}
