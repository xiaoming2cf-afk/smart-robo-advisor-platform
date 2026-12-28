import { Award, ChevronDown, Lightbulb } from 'lucide-react'
import type { CSSProperties } from 'react'
import type { Assessment, Portfolio, Role, Trade } from './simulation'
import { amount, assetColor, money, percent, tone, units } from './format'
import './review.css'

export function Score({ data, live, title }: { data: Assessment, live?: boolean, title: string }) {
  return <section className="edu-card student-section assess-panel">
    <div className="edu-between">
      <h2>{title}</h2>
      <div className="assess-score" aria-live="polite"><b>{data.score.toFixed(1)}</b> / 100</div>
    </div>
    <p className="student-tip">{live ? '每笔成交后重新评分，展开各项查看依据。' : '各项相加为本报告得分，展开可查评分依据。'}</p>
    <div className="assess-breakdown">
      {data.breakdown.map(item => <details key={item.name}>
        <summary>
          <span>{item.name}</span>
          <span className="assess-bar"><i style={{ width: percent(item.score / item.max, 2) }} /></span>
          <span><strong>{item.score.toFixed(1)}</strong> / {item.max}</span>
          <ChevronDown size={13} />
        </summary>
        <p>{item.detail}</p>
      </details>)}
    </div>
    {!!data.badges.length && <div className="assess-badges">{data.badges.map(b => <span key={b}><Award size={14} />{b}</span>)}</div>}
    <div className="assess-tips">
      <h3><Lightbulb size={16} />{live ? '调整提示' : '复盘建议'}</h3>
      {data.suggestions.map(tip => <p key={tip}>{tip}</p>)}
    </div>
  </section>
}

export function Allocation({ data, role, title }: { data: Portfolio, role: Role, title: string }) {
  const rows = [
    ...data.positions.filter(p => p.value > 0),
    { assetId: 'cash', name: '现金', value: data.cash, weight: data.cashWeight },
  ]
  let angle = 0
  const segments = rows.map(p => {
    const start = angle
    angle += p.weight * 360
    return assetColor(p.assetId) + ' ' + start + 'deg ' + angle + 'deg'
  })
  const targets = [
    { label: '风险资产', value: data.riskWeight, target: percent(role.riskMin) + ' – ' + percent(role.riskMax),
      ok: data.riskWeight >= role.riskMin && data.riskWeight <= role.riskMax },
    { label: '现金储备', value: data.cashWeight, target: '≥ ' + percent(role.cashMin), ok: data.cashWeight >= role.cashMin },
  ]
  return <section className="edu-card student-section assess-allocation">
    <h2>{title}</h2>
    <p className="student-tip">按市值计算占比，股票、商品和不动产计入风险资产。</p>
    <div className="assess-allocation-body">
      <div className="assess-donut" aria-hidden="true" style={{ background: 'conic-gradient(' + segments.join(',') + ')' }}>
        <div><b>{percent(1 - data.cashWeight, 1)}</b><span>已投资比例</span></div>
      </div>
      <ul>{rows.map(p => <li key={p.assetId}>
        <span><i style={{ background: assetColor(p.assetId) }} />{p.name}</span>
        <span>{money(p.value)}</span><strong>{percent(p.weight, 1)}</strong>
      </li>)}</ul>
    </div>
    <div className="assess-targets">{targets.map(t => <div key={t.label} data-ok={t.ok}>
      <span>{t.label} <strong>{percent(t.value, 1)}</strong></span>
      <span>目标 {t.target}</span>
      <em>{t.ok ? '符合' : '偏离'}</em>
    </div>)}</div>
  </section>
}

export function Trades({ trades }: { trades: Trade[] }) {
  if (!trades.length) return <div className="edu-empty">本期没有成交记录</div>
  return <div className="edu-table-wrap">
    <table className="edu-data-table" aria-label="模拟成交记录">
      <thead><tr><th>期次</th><th>资产</th><th>操作</th><th>成交后得分（变化）</th><th>单价</th><th>份额</th><th>成交金额</th><th>费用</th><th>剩余现金</th></tr></thead>
      <tbody>{[...trades].reverse().map(order => <tr key={order.id}>
        <td>第 {order.stageIndex + 1} 期
          {order.createdAt && <time dateTime={order.createdAt}>{new Date(order.createdAt).toLocaleString('zh-CN', {
            month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
          })}</time>}
        </td><td>{order.name}</td>
        <td className={order.side === 'buy' ? 'is-up' : 'is-down'}>{order.side === 'buy' ? '买入' : '卖出'}</td>
        <td>{order.scoreAfter === undefined ? '—' : <><strong>{order.scoreAfter.toFixed(1)}</strong>
          {order.scoreDelta !== undefined && <span className={tone(order.scoreDelta)}>（{order.scoreDelta > 0 ? '+' : ''}{order.scoreDelta.toFixed(1)}）</span>}
        </>}</td>
        <td>{amount(order.price)}</td><td>{units(order.quantity)}</td><td>{amount(order.amount)}</td>
        <td>{amount(order.fee)}</td><td>{amount(order.cashAfter)}</td>
      </tr>)}</tbody>
    </table>
  </div>
}

export function Metrics({ values }: { values: { label: string, text: string, className?: string }[] }) {
  return <dl className="student-metrics" style={{ '--count': values.length } as CSSProperties}>
    {values.map(v => <div key={v.label}><dt>{v.label}</dt><dd className={v.className}>{v.text}</dd></div>)}
  </dl>
}
