import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Calculator, ChevronDown, X } from 'lucide-react';
import { GoldButton } from '@/components/ui';
import { useWealthStore } from '@/store/useWealthStore';
import { hundredths, previewFunding, type FundingPlan, type FundingPreview, type PriorPlan } from '@/services/fundingPreview';

const inputClass =
  'w-full min-w-0 rounded-xl border border-[var(--border-default)] bg-[var(--bg-inset)] px-3 py-2.5 text-[13px] text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]';
const labelClass = 'flex min-w-0 flex-col gap-1.5 text-xs text-[var(--text-secondary)]';
const rowClass = 'grid grid-cols-2 gap-3';
const toolNames: Record<string, string> = {
  calculate_cash_gap: '付款缺口',
  estimate_redemption: '目标赎回额',
  preview_trade_cost: '全额赎回费用',
};

function Amount({ name, label, unit = '元', hint = '必填', required = false, onValue }: {
  name: string;
  label: string;
  unit?: string;
  hint?: string;
  required?: boolean;
  onValue?: (raw: string) => void;
}) {
  return (
    <label className={labelClass}>
      <span>{label}</span>
      <span className="relative block">
        <input name={name} aria-label={label} inputMode={unit === '个月' ? 'numeric' : 'decimal'}
          placeholder={hint} autoComplete="off" maxLength={18} required={required}
          onChange={(event) => onValue?.(event.currentTarget.value)}
          className={inputClass + ' pr-11 num-tabular'} />
        <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-[var(--text-tertiary)]">{unit}</span>
      </span>
    </label>
  );
}

function readPlan(form: HTMLFormElement): FundingPlan {
  const data = new FormData(form);
  const get = (key: string) => String(data.get(key) ?? '').trim();
  const month = (key: string, label: string) => {
    const raw = get(key);
    if (!/^\d+$/.test(raw) || Number(raw) > 1200) throw new Error(label + '请填 0 到 1200 之间的整数，当月填 0');
    return Number(raw);
  };
  const plan: FundingPlan = {
    cashFen: hundredths(get('cash'), '活期余额'),
    reserveFen: hundredths(get('reserve'), '应急金'),
    reserveIncluded: data.has('included'),
    paymentFen: hundredths(get('payment'), '付款金额'),
    depositFen: hundredths(get('deposit') || '0', '定存余额'),
    previousPlan: get('prior') as PriorPlan,
  };
  if (plan.paymentFen) {
    plan.paymentMonths = month('due', '付款时间');
    if (plan.depositFen) plan.depositMonths = month('maturity', '定存到期时间');
  }
  if (plan.previousPlan === 'credited') {
    plan.creditedFen = hundredths(get('credited'), '到账净额');
    if (!plan.creditedFen) throw new Error('已到账时请填写大于零的净额');
    if (!get('creditIncluded')) throw new Error('请确认活期余额是否已包含到账款');
    plan.creditIncluded = get('creditIncluded') === 'yes';
  }
  if (get('fund')) plan.fundFen = hundredths(get('fund'), '可赎回市值');
  if (get('fee')) {
    if (!plan.fundFen) throw new Error('填写费率前，请先填写可赎回市值');
    plan.feeBps = hundredths(get('fee'), '赎回费率');
    if (plan.feeBps >= 10000) throw new Error('赎回费率应小于 100%');
  }
  return plan;
}

function Result({ preview }: { preview: FundingPreview }) {
  const { fundingResult: result } = preview;
  const showAmount = (fen: number) =>
    (fen / 100).toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + ' 元';
  return (
    <div role="status" className="rounded-2xl border border-[var(--border-gold)] bg-[var(--gold-wash)] p-4 text-[13px] leading-relaxed">
      <h3 className="mb-2 text-base font-semibold num-tabular text-[var(--text-primary)]">{preview.summaryCn}</h3>
      {result.grossFen > 0 && (
        <dl className="mb-3 space-y-1 border-b border-[var(--border-subtle)] pb-3">
          {([['试算赎回毛额', result.grossFen], ['预计费用', result.feeFen], ['预计到账净额', result.netFen],
            ['到账后仍差', result.remainingGapFen]] as const).map(([label, amount]) => (
            <div key={label} className="flex flex-wrap items-center justify-between gap-x-4">
              <dt>{label}</dt><dd className="num-tabular font-medium">{showAmount(amount)}</dd>
            </div>
          ))}
        </dl>
      )}
      {preview.notesCn.map((note) => <p key={note} className="mt-1.5 text-[var(--text-secondary)]">{note}</p>)}
      {preview.toolReceipts.length > 0 && (
        <details className="mt-3 text-xs leading-relaxed">
          <summary className="cursor-pointer text-[var(--gold-primary)]">查看 {preview.toolReceipts.length} 条计算回执</summary>
          {preview.toolReceipts.map((r) => <p key={r.callId} className="mt-2 break-words">
            <b>{toolNames[r.toolName] ?? r.toolName}</b> · {r.evidenceId}<br />{r.displaySummaryCn}
          </p>)}
        </details>
      )}
    </div>
  );
}

function FundingDialog({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const request = useRef<AbortController | null>(null);
  const [prior, setPrior] = useState<PriorPlan>('none');
  const [noPayment, setNoPayment] = useState(false);
  const [hasDeposit, setHasDeposit] = useState(false);
  const [preview, setPreview] = useState<FundingPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => { request.current?.abort(); el.close(); };
  }, []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setError('');
    setPreview(null);
    const controller = new AbortController();
    request.current = controller;
    const timer = window.setTimeout(() => controller.abort(), 12000);
    try {
      const plan = readPlan(event.currentTarget);
      setBusy(true);
      const response = await previewFunding(plan, controller.signal);
      if (request.current === controller && !controller.signal.aborted) {
        setPreview(response);
        scroll.current?.scrollTo({ top: 0 });
      }
    } catch (cause) {
      if (request.current === controller) setError(
        cause instanceof TypeError || controller.signal.aborted
          ? '无法连接资金试算服务。输入已保留，请稍后重试。'
          : cause instanceof Error ? cause.message : '请核对输入。'
      );
    } finally {
      window.clearTimeout(timer);
      if (request.current === controller) setBusy(false);
    }
  }

  return (
    <dialog ref={dialog} aria-label="付款与赎回试算" onCancel={onClose}
      onKeyDown={(e) => e.stopPropagation()}
      className="m-auto w-[min(540px,calc(100vw-24px))] max-w-none overflow-hidden rounded-2xl border border-[var(--border-default)] bg-[var(--bg-surface-1)] p-0 text-[var(--text-primary)] shadow-[var(--shadow-float)] backdrop:bg-black/60 backdrop:backdrop-blur-sm">
      <form noValidate onSubmit={submit} onChange={() => { setPreview(null); setError(''); }}
        className="flex max-h-[min(88dvh,820px)] flex-col">
        <header className="flex shrink-0 items-start justify-between gap-3 border-b border-[var(--border-subtle)] p-4 sm:px-6">
          <div>
            <h2 className="text-lg font-semibold">付款与赎回试算</h2>
            <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">金额统一用人民币元。月份从现在起算，当月填 0。</p>
          </div>
          <button type="button" onClick={onClose} aria-label="关闭试算" className="rounded-lg p-2 hover:bg-[var(--bg-surface-3)]"><X size={17} /></button>
        </header>
        <div ref={scroll} className="min-h-0 space-y-4 overflow-y-auto overscroll-contain p-4 sm:px-6">
          {preview && <Result preview={preview} />}
          <fieldset disabled={busy} className="min-w-0 space-y-3.5">
            <div className={rowClass}>
              <Amount name="cash" label="活期余额" required />
              <Amount name="reserve" label="应急金" hint="没有填 0" required />
            </div>
            <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
              <input type="checkbox" name="included" defaultChecked className="accent-[var(--gold-primary)]" />
              活期余额中已包含应急金
            </label>
            <div className={rowClass}>
              <Amount name="payment" label="付款金额" hint="无付款填 0" required onValue={(v) => setNoPayment(/^0+(\.0{1,2})?$/.test(v.trim()))} />
              {!noPayment && <Amount name="due" label="距付款" unit="个月" required />}
            </div>
            <fieldset disabled={noPayment} className={noPayment ? 'hidden' : rowClass}>
              <Amount name="deposit" label="定存余额" hint="选填" onValue={(v) => setHasDeposit(Number(v) > 0)} />
              {hasDeposit && <Amount name="maturity" label="距定存到期" unit="个月" required />}
            </fieldset>
            <label className={labelClass}>
              <span>此前的赎回安排</span>
              <select className={inputClass} name="prior" value={prior} onChange={(e) => setPrior(e.target.value as PriorPlan)}>
                <option value="none">无</option>
                <option value="proposed">仅有旧方案，未提交</option>
                <option value="pending">已提交，款项在途</option>
                <option value="credited">款项已到账</option>
              </select>
            </label>
            {prior === 'credited' && <div className={rowClass}>
              <Amount name="credited" label="到账净额" required />
              <label className={labelClass}>
                <span>活期是否含到账款</span>
                <select name="creditIncluded" className={inputClass} required defaultValue="">
                  <option value="" disabled>请选择</option>
                  <option value="yes">已包含</option>
                  <option value="no">尚未计入</option>
                </select>
              </label>
            </div>}
            {!noPayment && prior !== 'pending' && <div className={rowClass}>
              <Amount name="fund" label="剩余可赎回市值" hint="选填" />
              <Amount name="fee" label="赎回费率" hint="如 0.10" unit="%" />
            </div>}
          </fieldset>
        </div>
        <footer className="shrink-0 space-y-2 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-4 sm:px-6">
          {error && <p role="alert" className="text-xs text-[var(--risk-crimson)]">{error}</p>}
          <div className="flex items-center justify-between gap-3">
            <p className="text-xs leading-relaxed text-[var(--text-secondary)]">仅按所填条件测算，不提交委托或改动账本。</p>
            <GoldButton type="submit" className="shrink-0" loading={busy} leftIcon={<Calculator size={15} />}>
              {preview ? '重新试算' : '开始试算'}
            </GoldButton>
          </div>
        </footer>
      </form>
    </dialog>
  );
}

export function FundingPreviewButton() {
  const [open, setOpen] = useState(false);
  const scope = useWealthStore((s) => [s.activePersonaId, s.activeHouseholdId, s.activeAccountId, s.accountScope].join('/'));
  return (
    <>
      <GoldButton size="sm" variant="secondary" leftIcon={<Calculator size={14} />} onClick={() => setOpen(true)}>
        资金试算
      </GoldButton>
      {open && <FundingDialog key={scope} onClose={() => setOpen(false)} />}
    </>
  );
}
