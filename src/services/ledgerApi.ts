/**
 * Aurelia Wealth · 曜金智投 — Versioned `/api/v2/*` Double-Entry Ledger API Client
 *
 * Strictly aligned with `backend/routers/ledger_v2.py` and `evaluation/neon.py api`.
 * Preserves unified envelope (`request_id`, `resource_id`, `as_of`, `version`, `origin`,
 * `execution_mode`, `warnings`) and unified error contract (`code`, `message_cn`,
 * `retryable`, `request_id`, `details`).
 */

const LEDGER_V2_BASE = '/api/v2';

export type PortalRole = 'client' | 'advisor' | 'researcher';

export type AccountScope = 'personal' | 'authorized_family';

export type DemoStartingPointId =
  | 'zero_start'
  | 'su_yan'
  | 'lin_zhixing'
  | 'chen_qiming'
  | 'zhou_wanqing'
  | 'blank_missing';

export type ComputeSourceMode =
  | 'backend_quant'
  | 'local_preview'
  | 'backend_offline';

export interface LedgerApiError {
  code: string;
  messageCn: string;
  retryable: boolean;
  requestId: string;
  httpStatus: number;
  details?: Record<string, unknown>;
}

export interface LedgerApiOk<T> {
  ok: true;
  requestId: string;
  resourceId: string;
  asOf: string;
  version: number;
  origin: string[];
  executionMode: string;
  warnings: string[];
  data: T;
}

export interface LedgerApiFail {
  ok: false;
  requestId: string;
  error: LedgerApiError;
}

export type LedgerApiResult<T> = LedgerApiOk<T> | LedgerApiFail;

export interface IssuedSessionData {
  token: string;
  principal: string;
  role: PortalRole | string;
  allowed_households: string[];
  allowed_branches: string[];
  as_of?: string;
}

export interface LedgerHouseholdSummary {
  household_id: string;
  account_id: string;
  name: string;
  template_id?: string;
  clock_at?: string;
  account_version?: number;
  accounts?: Array<{
    account_id: string;
    branch_id?: string;
    clock_at?: string;
    account_version?: number;
  }>;
}

export interface LedgerBillItem {
  bill_id: string;
  purpose: string;
  amount_fen: number;
  paid_fen?: number;
  remaining_fen?: number;
  gap_fen?: number | null;
  coverage_status?: 'covered' | 'shortfall' | 'pending' | 'no_bill';
  due_month?: number | null;
  due_at?: string | null;
  due_date_known?: boolean;
  priority: number;
  hard: boolean;
  status?: string;
  source?: string;
  version?: number;
  goal_id?: string | null;
}

export interface LedgerFactItem {
  fact_id: string;
  key: string;
  value: unknown;
  source: string;
  confirmed: boolean;
  fact_version?: number;
  effective_at?: string;
  supersedes?: string | null;
}

export interface LedgerAccountSnapshot {
  household_id: string;
  account_id: string;
  name?: string;
  as_of: string;
  clock_at?: string;
  account_version: number;
  constraint_version?: number;
  fact_version?: number;
  demand_cash_fen?: number;
  available_cash_fen?: number;
  frozen_cash_fen?: number;
  in_transit_fen?: number;
  liabilities_fen?: number;
  net_worth_fen?: number;
  bills?: LedgerBillItem[];
  facts?: LedgerFactItem[];
  goals?: Array<Record<string, unknown>>;
  positions?: Array<Record<string, unknown>>;
  term_deposits?: Array<Record<string, unknown>>;
  handoffs?: Array<Record<string, unknown>>;
  proposals?: Array<Record<string, unknown>>;
  orders?: Array<Record<string, unknown>>;
}

export interface CreateHouseholdPayload {
  template_id?: string;
  name?: string;
  demand_cash_fen?: number;
  reserve_included_fen?: number;
  reserve_separate_fen?: number;
  term_deposits?: Array<Record<string, unknown>>;
  positions?: Array<Record<string, unknown>>;
  clock_at?: string;
}

export interface RecordFactPayload {
  key: string;
  value: unknown;
  source?: string;
  confirmed?: boolean;
  supersedes?: string;
  effective_at?: string;
}

export interface AddGoalPayload {
  name: string;
  amount_fen: number;
  priority?: number;
  hard?: boolean;
  target_at?: string;
}

export interface AddBillPayload {
  purpose: string;
  amount_fen: number;
  due_month?: number;
  due_at?: string;
  due_date_known?: boolean;
  priority?: number;
  hard?: boolean;
  goal_id?: string;
}

export interface UpdateBillPayload {
  due_month?: number;
  due_at?: string;
  amount_fen?: number;
  due_date_known?: boolean;
}

export interface PreviewActionPayload {
  bill_id?: string;
  asset_id?: string;
  redeem_gross_fen?: number;
}

export interface CreateProposalPayload {
  bill_id?: string;
  payment_fact_confirmed?: boolean;
  custom_redeem_gross_fen?: number;
}

export interface ReviewOptionPayload {
  option_id: string;
  decision?: string;
}

export interface ClientChoicePayload {
  option_id: string;
  decision: string;
  review_id?: string;
  accepted_amount_fen?: number;
  reason?: string;
}

export interface PlaceOrderPayload {
  account_id: string;
  choice_id: string;
  line_no?: number;
  expected_version?: number;
  override_gross_fen?: number;
}

export interface AdvanceClockPayload {
  new_clock_at?: string;
  add_days?: number;
  add_months?: number;
  auto_settle_receivables?: boolean;
  auto_mature_deposits?: boolean;
  auto_pay_due_bills?: boolean;
}

export interface LedgerRequestOptions {
  token?: string | null;
  requestId?: string;
  idempotencyKey?: string;
  ifMatch?: string | number;
  timeoutMs?: number;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type AnyRecord = Record<string, any>;

export function makeRequestId(prefix = 'req'): string {
  const rand = Math.random().toString(36).slice(2, 8);
  return `${prefix}-${Date.now().toString(36)}-${rand}`;
}

export function formatFenToYuan(fen: number, compact = false): string {
  const yuan = fen / 100;
  if (compact && Math.abs(yuan) >= 10000) {
    return `¥${(yuan / 10000).toFixed(2)}万`;
  }
  return `¥${yuan.toLocaleString('en-US', {
    minimumFractionDigits: fen % 100 === 0 ? 0 : 2,
    maximumFractionDigits: 2,
  })}`;
}

async function requestLedgerV2<T>(
  path: string,
  method: 'GET' | 'POST' | 'PUT',
  body?: unknown,
  opts: LedgerRequestOptions = {}
): Promise<LedgerApiResult<T>> {
  const reqId = opts.requestId ?? makeRequestId('web');
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), opts.timeoutMs ?? 10000);

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    'X-Request-Id': reqId,
  };
  if (opts.token) {
    headers['X-Session-Token'] = opts.token;
  }
  if (opts.idempotencyKey) {
    headers['Idempotency-Key'] = opts.idempotencyKey;
  }
  if (opts.ifMatch !== undefined) {
    headers['If-Match'] = String(opts.ifMatch);
  }

  try {
    const res = await fetch(`${LEDGER_V2_BASE}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    const parsed = (await res.json().catch(() => null)) as AnyRecord | null;

    if (!res.ok || !parsed || parsed.error) {
      const errObj = (parsed?.error ?? parsed?.detail ?? {}) as AnyRecord;
      const errReqId =
        typeof errObj.request_id === 'string' && errObj.request_id.length > 0
          ? errObj.request_id
          : reqId;
      return {
        ok: false,
        requestId: errReqId,
        error: {
          code:
            typeof errObj.code === 'string' ? errObj.code : `HTTP_${res.status}`,
          messageCn:
            typeof errObj.message_cn === 'string'
              ? errObj.message_cn
              : typeof errObj.message === 'string'
                ? errObj.message
                : `请求失败 (HTTP ${res.status})`,
          retryable: Boolean(errObj.retryable ?? res.status >= 500),
          requestId: errReqId,
          httpStatus: res.status,
          details:
            errObj.details && typeof errObj.details === 'object'
              ? (errObj.details as Record<string, unknown>)
              : undefined,
        },
      };
    }

    return {
      ok: true,
      requestId: typeof parsed.request_id === 'string' ? parsed.request_id : reqId,
      resourceId: typeof parsed.resource_id === 'string' ? parsed.resource_id : '',
      asOf: typeof parsed.as_of === 'string' ? parsed.as_of : '',
      version: Number(parsed.version ?? 1),
      origin: Array.isArray(parsed.origin) ? (parsed.origin as string[]) : ['user_confirmed'],
      executionMode:
        typeof parsed.execution_mode === 'string' ? parsed.execution_mode : 'rules',
      warnings: Array.isArray(parsed.warnings) ? (parsed.warnings as string[]) : [],
      data: parsed.data as T,
    };
  } catch (err) {
    const isAbort = err instanceof DOMException && err.name === 'AbortError';
    return {
      ok: false,
      requestId: reqId,
      error: {
        code: isAbort ? 'REQUEST_TIMEOUT' : 'BACKEND_UNAVAILABLE',
        messageCn: isAbort
          ? '后端账本服务请求超时，未执行任何账户变更。'
          : '后端账本服务当前离线，无法写入或读取持久化账本。',
        retryable: true,
        requestId: reqId,
        httpStatus: 0,
      },
    };
  } finally {
    clearTimeout(timer);
  }
}

export function issueSessionApi(
  payload: {
    principal: string;
    role: PortalRole;
    allowed_households?: string[];
    allowed_branches?: string[];
    as_of?: string;
  },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<IssuedSessionData>> {
  return requestLedgerV2<IssuedSessionData>('/sessions/issue', 'POST', payload, opts);
}

export function getMeApi(opts?: LedgerRequestOptions): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>('/me', 'GET', undefined, opts);
}

export function listHouseholdsApi(
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<{ households: LedgerHouseholdSummary[] }>> {
  return requestLedgerV2<{ households: LedgerHouseholdSummary[] }>(
    '/households',
    'GET',
    undefined,
    opts
  );
}

export function createHouseholdApi(
  payload: CreateHouseholdPayload,
  opts?: LedgerRequestOptions
): Promise<
  LedgerApiResult<{
    household_id: string;
    account_id: string;
    snapshot: LedgerAccountSnapshot;
  }>
> {
  return requestLedgerV2('/households', 'POST', payload, opts);
}

export function getAccountSnapshotApi(
  accountId: string,
  opts?: LedgerRequestOptions & { branchId?: string }
): Promise<LedgerApiResult<LedgerAccountSnapshot>> {
  const qs = opts?.branchId ? `?branch_id=${encodeURIComponent(opts.branchId)}` : '';
  return requestLedgerV2<LedgerAccountSnapshot>(
    `/accounts/${encodeURIComponent(accountId)}/snapshot${qs}`,
    'GET',
    undefined,
    opts
  );
}

export function recordAccountFactApi(
  accountId: string,
  payload: RecordFactPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/facts`,
    'POST',
    payload,
    opts
  );
}

export function addAccountGoalApi(
  accountId: string,
  payload: AddGoalPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/goals`,
    'POST',
    payload,
    opts
  );
}

export function addAccountBillApi(
  accountId: string,
  payload: AddBillPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/bills`,
    'POST',
    payload,
    opts
  );
}

export function updateAccountBillApi(
  accountId: string,
  billId: string,
  payload: UpdateBillPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/bills/${encodeURIComponent(billId)}`,
    'PUT',
    payload,
    opts
  );
}

export function getAccountCalendarApi(
  accountId: string,
  horizonMonths = 6,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/calendar?horizon_months=${horizonMonths}`,
    'GET',
    undefined,
    opts
  );
}

export function previewAccountActionApi(
  accountId: string,
  payload: PreviewActionPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/preview`,
    'POST',
    payload,
    opts
  );
}

export function createProposalApi(
  accountId: string,
  payload: CreateProposalPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/proposals`,
    'POST',
    payload,
    opts
  );
}

export function reviewProposalOptionApi(
  proposalId: string,
  payload: ReviewOptionPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/proposals/${encodeURIComponent(proposalId)}/review`,
    'POST',
    payload,
    opts
  );
}

export function recordClientChoiceApi(
  proposalId: string,
  payload: ClientChoicePayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/proposals/${encodeURIComponent(proposalId)}/choices`,
    'POST',
    payload,
    opts
  );
}

export function placeOrderApi(
  payload: PlaceOrderPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2('/orders', 'POST', payload, opts);
}

export function cancelOrderApi(
  orderId: string,
  payload: { account_id: string; finalize?: boolean },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/orders/${encodeURIComponent(orderId)}/cancel`,
    'POST',
    payload,
    opts
  );
}

export function advanceAccountClockApi(
  accountId: string,
  payload: AdvanceClockPayload,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/clock`,
    'POST',
    payload,
    opts
  );
}

export function getAccountLedgerApi(
  accountId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/ledger`,
    'GET',
    undefined,
    opts
  );
}

export function getAccountEventsApi(
  accountId: string,
  onlyV1 = false,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<{ events: Array<Record<string, unknown>> }>> {
  return requestLedgerV2(
    `/accounts/${encodeURIComponent(accountId)}/events?only_v1=${onlyV1 ? 'true' : 'false'}`,
    'GET',
    undefined,
    opts
  );
}

export function resolveHandoffApi(
  handoffId: string,
  advisorNotes: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2(
    `/handoffs/${encodeURIComponent(handoffId)}/resolve`,
    'POST',
    { advisor_notes: advisorNotes },
    opts
  );
}

export function getCapabilitiesApi(
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2('/capabilities', 'GET', undefined, opts);
}

// =============================================================================
// Wave B — Platform v2 Complete Client (`backend/routers/platform_v2.py`)
// =============================================================================

export interface AutoPlanOccurrence {
  occurrence_id: string;
  plan_id?: string;
  account_id?: string;
  due_date: string;
  amount_fen: number;
  state: 'SCHEDULED' | 'IN_FLIGHT' | 'SUBMITTED' | 'SETTLED' | 'SKIPPED' | 'CANCELLED' | string;
  receipt_note?: string;
}

export interface AutoPlanItem {
  plan_id: string;
  account_id: string;
  plan_type: 'fixed' | 'paycheck_split' | 'surplus_sweep' | 'round_up' | string;
  amount_fen: number;
  reserve_fen: number;
  next_scheduled_date: string;
  autopay_authorized?: boolean;
  reminder_enabled?: boolean;
  pause_kind: string | null;
  allow_catchup: boolean;
  config?: Record<string, unknown>;
  occurrences: AutoPlanOccurrence[];
}

export interface PauseAutoPlanResponse {
  plan_id: string;
  account_id: string;
  pause_kind: string;
  allow_catchup: boolean;
  cancelled_occurrence_ids: string[];
  in_flight_occurrence_ids: string[];
  in_flight_recalled: boolean;
  next_bill_cash_preserved_fen: number;
  goal_progress_delta_fen: number;
}

export interface ScopeSummaryData {
  scope_id: string;
  scope_kind: 'household' | 'personal_account' | string;
  visible_account_ids: string[];
  visible_account_count: number;
  hidden_account_count: number;
  completeness: 'complete' | 'partial_authorized_only' | string;
  anti_inference_protected: boolean;
  visible_available_cash_fen: number;
  visible_net_worth_fen: number;
  household_total_disclosed: boolean;
}

export interface FeesQuoteData {
  fee_model_comparison: AnyRecord;
  fiduciary_product_ranking: AnyRecord[];
  switch_fee_diff_bps: number;
  switch_fee_diff_fen: number;
  negative_fee_diff_preserved: boolean;
}

export interface FollowupItem {
  horizon_days: number;
  status: 'READY' | 'PENDING' | string;
  observation_kind: 'SIMULATED' | 'IMMATURE' | 'OBSERVED' | string;
  account_id: string;
  note_cn: string;
}

export interface ModelRegistryData {
  active_status: AnyRecord;
  registered: AnyRecord;
  v4_corpus_trained: boolean;
}

export function listAutoPlans(
  accountId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<{ plans: AutoPlanItem[] }>> {
  return requestLedgerV2<{ plans: AutoPlanItem[] }>(
    `/accounts/${encodeURIComponent(accountId)}/plans`,
    'GET',
    undefined,
    opts
  );
}

export function createAutoPlan(
  accountId: string,
  payload: {
    plan_type?: 'fixed' | 'paycheck_split' | 'surplus_sweep' | 'round_up';
    amount_fen?: number;
    reserve_fen?: number;
    next_scheduled_date?: string;
    allow_catchup?: boolean;
    config?: Record<string, unknown>;
    seed_walkthrough_occurrences?: boolean;
  },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AutoPlanItem>> {
  return requestLedgerV2<AutoPlanItem>(
    `/accounts/${encodeURIComponent(accountId)}/plans`,
    'POST',
    payload,
    opts
  );
}

export function pauseAutoPlan(
  planId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<PauseAutoPlanResponse>> {
  return requestLedgerV2<PauseAutoPlanResponse>(
    `/plans/${encodeURIComponent(planId)}/pause`,
    'POST',
    undefined,
    opts
  );
}

export function resumeAutoPlan(
  planId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/plans/${encodeURIComponent(planId)}/resume`,
    'POST',
    undefined,
    opts
  );
}

export function skipAutoOccurrence(
  occurrenceId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/occurrences/${encodeURIComponent(occurrenceId)}/skip`,
    'POST',
    undefined,
    opts
  );
}

export function cancelAutoOccurrence(
  occurrenceId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/occurrences/${encodeURIComponent(occurrenceId)}/cancel`,
    'POST',
    undefined,
    opts
  );
}

export function previewAutoSavings(
  accountId: string,
  payload: Record<string, unknown>,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/accounts/${encodeURIComponent(accountId)}/auto-savings/preview`,
    'POST',
    payload,
    opts
  );
}

export function getScopeSummary(
  scopeId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<ScopeSummaryData>> {
  return requestLedgerV2<ScopeSummaryData>(
    `/scopes/${encodeURIComponent(scopeId)}/summary`,
    'GET',
    undefined,
    opts
  );
}

export function runScopeComparisons(
  scopeId: string,
  payload: { calculator: string; params: Record<string, unknown> },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/scopes/${encodeURIComponent(scopeId)}/comparisons`,
    'POST',
    payload,
    opts
  );
}

export function runScopeProjections(
  scopeId: string,
  payload: {
    goal_id?: string;
    goal_type?: string;
    target_fen: number;
    horizon_years: number;
    initial_principal_fen: number;
    current_monthly_fen: number;
    willingness_max_drawdown?: number;
    investable_assets_fen?: number;
    rigid_obligations_3m_fen?: number;
    income_stable?: boolean;
    emergency_months_funded?: number;
  },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/scopes/${encodeURIComponent(scopeId)}/projections`,
    'POST',
    payload,
    opts
  );
}

export function previewScopeAllocations(
  scopeId: string,
  payload: {
    holdings_fen?: Record<string, number>;
    target_weights?: Record<string, number>;
    inflow_fen?: number;
    direct_stocks_fen?: Record<string, number>;
    etf_holdings_fen?: Record<string, number>;
    etf_constituents?: Record<string, Record<string, number>>;
    employer_ticker?: string;
    restricted_tickers?: string[];
    self_directed_locked?: string[];
    jurisdiction?: string;
    account_type?: string;
    unrealized_loss_fen?: number;
    external_trades_known?: boolean;
    include_multi_strategy?: boolean;
    max_equity_cap?: number;
    min_defensive_weight?: number;
  },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/scopes/${encodeURIComponent(scopeId)}/allocations/preview`,
    'POST',
    payload,
    opts
  );
}

export function getProductsPit(
  params?: { as_of_date?: string; currency?: string; order_amount_fen?: number },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  const qs = new URLSearchParams();
  if (params?.as_of_date) qs.set('as_of_date', params.as_of_date);
  if (params?.currency) qs.set('currency', params.currency);
  if (params?.order_amount_fen !== undefined) qs.set('order_amount_fen', String(params.order_amount_fen));
  const q = qs.toString();
  return requestLedgerV2<AnyRecord>(`/products${q ? `?${q}` : ''}`, 'GET', undefined, opts);
}

export function getFeesQuote(
  params?: {
    balance_fen?: number;
    monthly_flat_fen?: number;
    annual_ad_valorem_pct?: string;
    candidate_fee_bps?: number;
    current_fee_bps?: number;
  },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<FeesQuoteData>> {
  const qs = new URLSearchParams();
  if (params?.balance_fen !== undefined) qs.set('balance_fen', String(params.balance_fen));
  if (params?.monthly_flat_fen !== undefined) qs.set('monthly_flat_fen', String(params.monthly_flat_fen));
  if (params?.annual_ad_valorem_pct) qs.set('annual_ad_valorem_pct', params.annual_ad_valorem_pct);
  if (params?.candidate_fee_bps !== undefined) qs.set('candidate_fee_bps', String(params.candidate_fee_bps));
  if (params?.current_fee_bps !== undefined) qs.set('current_fee_bps', String(params.current_fee_bps));
  const q = qs.toString();
  return requestLedgerV2<FeesQuoteData>(`/fees/quote${q ? `?${q}` : ''}`, 'GET', undefined, opts);
}

export function getLedgerStatement(
  accountId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/statements?account_id=${encodeURIComponent(accountId)}&format=json`,
    'GET',
    undefined,
    opts
  );
}

export async function getLedgerStatementCsv(
  accountId: string,
  opts?: LedgerRequestOptions
): Promise<{ ok: true; csv: string; filename: string } | { ok: false; messageCn: string; requestId: string }> {
  const reqId = opts?.requestId ?? makeRequestId('csv');
  const headers: Record<string, string> = { 'X-Request-Id': reqId };
  if (opts?.token) headers['X-Session-Token'] = opts.token;
  try {
    const res = await fetch(
      `${LEDGER_V2_BASE}/statements?account_id=${encodeURIComponent(accountId)}&format=csv`,
      { method: 'GET', headers }
    );
    if (!res.ok) {
      return {
        ok: false,
        requestId: reqId,
        messageCn: `导出对账单 CSV 失败 (HTTP ${res.status})`,
      };
    }
    const csvText = await res.text();
    return {
      ok: true,
      csv: csvText,
      filename: `statement_${accountId}.csv`,
    };
  } catch {
    return {
      ok: false,
      requestId: reqId,
      messageCn: '后端账本服务离线，无法从服务端导出对账单 CSV。',
    };
  }
}

export function getFollowups(
  accountId: string,
  elapsedDays = 95,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<{ account_id: string; elapsed_days: number; followups: FollowupItem[] }>> {
  return requestLedgerV2(
    `/followups?account_id=${encodeURIComponent(accountId)}&elapsed_days=${elapsedDays}`,
    'GET',
    undefined,
    opts
  );
}

export function submitExitPath(
  accountId: string,
  payload: { exit_path: string; pending_settlements_fen?: number; unvested_bonus_fen?: number },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/accounts/${encodeURIComponent(accountId)}/exit-paths`,
    'POST',
    payload,
    opts
  );
}

export function createExperiment(
  payload: { title: string; config?: Record<string, unknown> },
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>('/experiments', 'POST', payload, opts);
}

export function replayExperiment(
  experimentId: string,
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<AnyRecord>> {
  return requestLedgerV2<AnyRecord>(
    `/experiments/${encodeURIComponent(experimentId)}/replay`,
    'POST',
    undefined,
    opts
  );
}

export function getModelRegistry(
  opts?: LedgerRequestOptions
): Promise<LedgerApiResult<ModelRegistryData>> {
  return requestLedgerV2<ModelRegistryData>('/models/registry', 'GET', undefined, opts);
}
