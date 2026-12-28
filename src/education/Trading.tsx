import { useState, type FormEvent } from 'react'
import { ArrowRight, CheckCircle2, CircleAlert, Info, Sparkles } from 'lucide-react'
import { toast } from 'sonner'
import { api } from './api'
import { amount, assetColor, money, percent, rate, signed, tone, units } from './format'
import { Dialog, FormError, handleConflict, message, Spinner } from './Shared'
import { Allocation, Metrics, Score, Trades } from './Review'
import type { Catalog, TradeRequest } from './simulation'
import type { Experiment } from './Student'
import './trading.css'

type Order = Omit<TradeRequest, 'quantity'>

// Display the same per-order rounding as the simulator. Server validates every order.
function quote(priceInCents: number, quantity: number, catalog: Catalog) {
  const amount = priceInCents * quantity
  const fee = quantity ? Math.max(Math.round(catalog.minFee * 100), Math.round(amount * catalog.feeRate)) : 0
  return { amount, fee, cost: amount + fee }
}

function affordable(price: number, cash: number, catalog: Catalog) {
  let low = 0
  let high = Math.min(10000000, Math.floor(cash / price))
  while (low < high) {
    const guess = Math.ceil((low + high) / 2)
    if (quote(price, guess, catalog).cost <= cash) low = guess
    else high = guess - 1
  }
  return low
}

function Ticket({ sim, catalog, update, refresh, order, close, needed }: Experiment & { order: Order, close: () => void, needed: number }) {
  const [text, setText] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const asset = catalog.assets.find(a => a.id === order.assetId)!
  const position = sim.positions.find(p => p.assetId === order.assetId)!
  const buy = order.side === 'buy'
  const action = buy ? '买入' : '卖出'
  const cash = Math.round(sim.cash * 100)
  const price = Math.round(position.price * 100)
  const limit = buy ? affordable(price, cash, catalog) : position.quantity
  const minimumUnits = Math.ceil(Math.round(needed * 100) / price)
  const quantity = Number(text)
  const valid = /^\d+$/.test(text) && Number.isInteger(quantity) && quantity > 0 && quantity <= limit
  const { amount, fee, cost } = quote(price, valid ? quantity : 0, catalog)
  const change = buy ? -cost : amount - fee
  const stale = order.revision !== sim.revision

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (busy || !valid || stale) return
    setError('')
    setBusy(true)
    try {
      const result = await api.trade({ ...order, quantity })
      update(result)
      close()
      const delta = result.trades.at(-1)?.scoreDelta ?? Math.round((result.score - sim.score) * 10) / 10
      toast.success(action + ' ' + asset.name + ' ' + units(quantity) + ' 份', {
        description: '实时得分 ' + result.score.toFixed(1) + ' 分' + (delta ? '（' + (delta > 0 ? '+' : '') + delta + '）' : '（未变）'),
      })
    } catch (e) {
      setError(message(e))
      await handleConflict(e, refresh)
    } finally {
      setBusy(false)
    }
  }

  return <Dialog title={action + ' · ' + asset.name} close={close} busy={busy}>
    <p className="order-intro">{asset.category} · 风险 {asset.risk}/5{asset.risky ? ' · 计入风险资产' : ''}</p>
    <p className="student-tip">{asset.description}</p>
    <form onSubmit={submit}>
      <div className="order-price edu-between">
        <span>当前单价 <strong>{money(position.price)}</strong></span>
        <span>{buy ? '可用现金 ' + money(sim.cash) : '持有 ' + units(position.quantity) + ' 份'}</span>
      </div>
      <label className="edu-form-group">
        <span className="edu-between">{action}份额<small>最多 {units(limit)} 份</small></span>
        <input className="edu-field" name="quantity" autoComplete="off" inputMode="numeric" maxLength={8} autoFocus
          placeholder="输入正整数份额" required value={text} onChange={e => { setText(e.target.value); setError('') }} />
      </label>
      <div className="order-quick">
        {[.1, .25, .5, 1].map(ratio => <button type="button" key={ratio} disabled={!limit}
          onClick={() => { setText(String(Math.max(1, Math.floor(limit * ratio)))); setError('') }}>
          {ratio === 1 ? '全部' : percent(ratio)}
        </button>)}
      </div>
      {buy && minimumUnits > 0 && minimumUnits <= limit && <button type="button" className="edu-link order-minimum"
        onClick={() => { setText(String(minimumUnits)); setError('') }}>
        填入首期达标所需份额（{units(minimumUnits)} 份）
      </button>}
      <div className="student-summary-lines">
        <div>成交金额<strong>{money(amount / 100)}</strong></div>
        <div>手续费（{percent(catalog.feeRate, 1)}，最低 {catalog.minFee} 元）<strong>{money(fee / 100)}</strong></div>
        <div>{buy ? '预计支出' : '预计到账'}<strong>{money(Math.abs(change) / 100)}</strong></div>
        <div>成交后现金<strong>{money((cash + change) / 100)}</strong></div>
      </div>
      <FormError error={stale ? '账户数据已更新，请关闭并重新下单。' : error || (!limit ? '可用资金不足。' :
        text && !valid ? '请输入 1 至 ' + units(limit) + ' 之间的整数份额。' : '')} />
      <div className="edu-dialog-actions">
        <button className="edu-btn" disabled={busy} type="button" onClick={close}>取消</button>
        <button className="edu-btn primary" disabled={busy || !valid || stale} type="submit">{busy && <Spinner />}确认{action}</button>
      </div>
    </form>
  </Dialog>
}

function Settle({ sim, update, navigate, catalog, refresh, close, revision }: Experiment & { close: () => void, revision: number }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const last = sim.stageIndex + 1 === catalog.stageCount
  const stale = revision !== sim.revision
  async function settle() {
    if (busy || stale) return
    setBusy(true)
    try {
      const result = await api.advance(revision)
      update(result)
      navigate(result.completed ? 'reports' : 'report-' + result.reports.length)
      toast.success(result.completed ? '全部结算完成，已生成阶段报告与总报告' : '结算完成，已生成阶段报告')
    } catch (e) {
      setError(message(e))
      await handleConflict(e, refresh)
    } finally {
      setBusy(false)
    }
  }
  return <Dialog title={'结算第 ' + (sim.stageIndex + 1) + ' 期'} close={close} busy={busy}>
    <p>结算后将锁定本期持仓并揭晓行情，无法撤回。{last ? '这是最后一期，结算后将结束实验并生成总报告。' : '查看阶段报告后，可进入下一期调仓。'}</p>
    <div className="student-summary-lines">
      <div>持仓市值<strong>{money(sim.totalValue - sim.cash)}</strong></div>
      <div>风险资产占比<strong>{percent(sim.riskWeight, 1)}</strong></div>
      <div>现金占比<strong>{percent(sim.cashWeight, 1)}</strong></div>
    </div>
    <FormError error={stale ? '账户数据已更新，请关闭后重新核对。' : error} />
    <div className="edu-dialog-actions">
      <button className="edu-btn" onClick={close} disabled={busy}>继续调整</button>
      <button className="edu-btn primary" onClick={settle} disabled={busy || stale}>{busy && <Spinner />}确认结算</button>
    </div>
  </Dialog>
}

export default function Trading(props: Experiment) {
  const { catalog, role, sim, navigate } = props
  const [order, setOrder] = useState<Order>()
  const [settle, setSettle] = useState<number>()
  const count = sim.trades.filter(t => t.stageIndex === sim.stageIndex).length
  const atLimit = count >= catalog.maxTradesPerStage
  const minimum = role.initialCash * catalog.firstStageMinWeight
  const needed = sim.stageIndex === 0 ? Math.max(0, Math.round((minimum - sim.totalValue + sim.cash) * 100) / 100) : 0
  const latest = sim.reports.at(-1)
  const final = sim.stageIndex === catalog.stageCount - 1
  return <div className="edu-stack">
    <div className="edu-between trade-heading">
      <div>
        <h1 className="edu-title">模拟交易 <span>第 {sim.stageIndex + 1} / {catalog.stageCount} 期</span></h1>
        <p className="edu-lead">选择资产买入或卖出，核对实时得分后结算本期。结算时揭晓行情。</p>
      </div>
      <button className="edu-btn primary" disabled={needed > 0} onClick={() => setSettle(sim.revision)}>
        {final ? '结算并完成实验' : '结算本期'}<ArrowRight size={16} />
      </button>
    </div>
    <section className="trade-account">
      <div className="edu-between">
        <button onClick={() => navigate('role')}>{role.name} · {role.risk} <ArrowRight size={14} /></button>
        <span>风险资产 {percent(role.riskMin)} – {percent(role.riskMax)}　现金 ≥ {percent(role.cashMin)}</span>
      </div>
      <Metrics values={[
        { label: '可投资总资产（元）', text: amount(sim.totalValue) },
        { label: '可用现金（元）', text: amount(sim.cash) },
        { label: '持仓市值（元）', text: amount(sim.totalValue - sim.cash) },
        { label: '累计净收益（元）', text: signed(sim.profit) },
        { label: '实时得分', text: sim.score.toFixed(1) },
      ]} />
    </section>
    <div className="trade-notice" data-warn={needed > 0}>
      {needed ? <CircleAlert size={17} /> : <CheckCircle2 size={17} />}
      <p>{needed ? '首期持仓需达到初始资金的 ' + percent(catalog.firstStageMinWeight) + '（' + money(minimum) + '），还需买入 ' + money(needed) + '。' :
        atLimit ? '本期已达到交易上限，请结算本期。' :
        latest ? '上期行情为「' + latest.title + '」。可以调仓，也可以直接持有至结算。' : '已达到首期最低持仓要求。检查配置后即可结算本期。'}</p>
      {latest && <button className="edu-link" onClick={() => navigate('report-' + sim.reports.length)}>上期报告</button>}
    </div>
    <div className="trade-grid">
      <section className="edu-card student-section market-panel">
        <div className="edu-between"><h2>资产市场</h2><small>本期成交 {count} / {catalog.maxTradesPerStage} 笔</small></div>
        <p className="student-tip">价格在本期内固定。每笔收取 {percent(catalog.feeRate, 1)} 手续费，最低 {catalog.minFee} 元。</p>
        <div className="market-head market-row"><span>资产 / 风险</span><span>单价 / 上期涨跌</span><span>持有 / 市值</span><span>交易</span></div>
        {catalog.assets.map(asset => {
          const position = sim.positions.find(p => p.assetId === asset.id)!
          return <div key={asset.id} className="market-row">
            <div>
              <strong><i style={{ background: assetColor(asset.id) }} />{asset.name}</strong>
              <small>{asset.category} · 风险 {asset.risk}/5</small>
            </div>
            <div>{money(position.price)}<small className={tone(position.change)}>{sim.stageIndex ? rate(position.change) : '初始价'}</small></div>
            <div>{units(position.quantity)} 份<small>{money(position.value)}</small></div>
            <div className="market-actions">
              {(['buy', 'sell'] as const).map(side => <button key={side} type="button" className="edu-btn small"
                aria-label={(side === 'buy' ? '买入' : '卖出') + asset.name} disabled={atLimit || (side === 'sell' && !position.quantity)}
                onClick={() => setOrder({ revision: sim.revision, assetId: asset.id, side })}>
                {side === 'buy' ? '买入' : '卖出'}
              </button>)}
            </div>
          </div>
        })}
        <div className="student-hint"><Info size={15} />买入时请预留手续费。每笔成交立即计入实验记录。</div>
      </section>
      <Score data={sim} title="实时评分" live />
    </div>
    <div className="trade-grid">
      <Allocation data={sim} role={role} title="持仓配置" />
      <section className="edu-card student-section trade-task">
        <h2><Sparkles size={18} />角色目标</h2>
        <p>{role.goal}</p>
        <dl>
          <div><dt>初始资金</dt><dd>{money(role.initialCash)}</dd></div>
          <div><dt>固定资产 · {role.fixedAssetName}</dt><dd>{money(role.fixedAssets)}</dd></div>
          <div><dt>家庭总资产</dt><dd>{money(sim.netWorth)}</dd></div>
          <div><dt>累计收益率</dt><dd className={tone(sim.returnRate)}>{rate(sim.returnRate)}</dd></div>
          <div><dt>累计手续费</dt><dd>{money(sim.fees)}</dd></div>
        </dl>
        <button className="edu-btn primary edu-wide" disabled={needed > 0} onClick={() => setSettle(sim.revision)}>
          核对配置并结算<ArrowRight size={16} />
        </button>
      </section>
    </div>
    <section className="edu-card student-section">
      <h2>成交记录<small>共 {sim.trades.length} 笔</small></h2>
      <p className="student-tip">按成交时间倒序排列，金额单位为元。</p>
      {sim.trades.length ? <Trades trades={sim.trades} /> : <div className="edu-empty">买入第一笔资产后，在此查看成交明细。</div>}
    </section>
    {order && <Ticket {...props} needed={needed} order={order} close={() => setOrder(undefined)} />}
    {settle !== undefined && <Settle {...props} revision={settle} close={() => setSettle(undefined)} />}
  </div>
}
