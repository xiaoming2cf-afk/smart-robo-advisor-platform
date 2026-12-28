import { useState } from 'react'
import type { Assessment, Portfolio, Role, Simulation, Trade } from '../simulation'
import { PagedTable } from './ui'

const colors = ['#167363', '#70b29d', '#42687f', '#99b5c5', '#ba8951', '#d9b18d', '#b5bdb8']
const amount = new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
export const money = (n: number) => amount.format(n)
export const pct = (n: number) => (n * 100).toFixed(2) + '%'

export function AllocationBar({ slices }: { slices: { weight: number, name: string }[] }) {
  return <div className="tc-ribbon">
    {slices.map((s, i) => <span key={s.name} title={s.name + ' ' + pct(s.weight)}
      style={{ width: pct(s.weight), background: colors[i % colors.length] }} />)}
  </div>
}

export function Dot({ index }: { index: number }) {
  return <i className="tc-dot" style={{ background: colors[index % colors.length] }} />
}

function Holdings({ data, title }: { data: Portfolio, title: string }) {
  const slices = [...data.positions, { name: '现金', weight: data.cashWeight }]
  return <section className="tc-paper">
    <h3>{title}</h3>
    <div className="tc-readings">
      <div>可投资资产（元）<b>{money(data.totalValue)}</b></div>
      <div>家庭总资产（元）<b>{money(data.netWorth)}</b></div>
      <div>风险资产占比<b>{pct(data.riskWeight)}</b></div>
      <div>现金占比<b>{pct(data.cashWeight)}</b></div>
    </div>
    <AllocationBar slices={slices} />
    <div className="tc-scroll">
      <table className="tc-table tc-finance">
        <thead><tr><th>资产</th><th>持有份额</th><th>单价（元）</th><th>市值（元）</th><th>组合占比</th></tr></thead>
        <tbody>
          {data.positions.map((p, i) => p.quantity > 0 && <tr key={p.assetId}>
            <td><Dot index={i} />{p.name}</td><td>{p.quantity.toLocaleString()}</td><td>{money(p.price)}</td>
            <td>{money(p.value)}</td><td>{pct(p.weight)}</td>
          </tr>)}
          <tr><td><Dot index={data.positions.length} />现金</td><td>—</td><td>—</td><td>{money(data.cash)}</td><td>{pct(data.cashWeight)}</td></tr>
        </tbody>
      </table>
    </div>
  </section>
}

function Evaluation({ data, label }: { data: Assessment, label: string }) {
  return <section className="tc-paper">
    <div className="tc-scoreline">
      <div>{label}<strong>{data.score}<small> / 100</small></strong></div>
      <div><h3>实验评语</h3><p>{data.comment}</p></div>
    </div>
    <div className="tc-readings">
      <div>净收益（元）<b>{money(data.profit)}</b></div>
      <div>收益率<b>{pct(data.returnRate)}</b></div>
      <div>最大回撤<b>{pct(data.maxDrawdown)}</b></div>
      <div>手续费（元）<b>{money(data.fees)}</b></div>
    </div>
    <details open>
      <summary>评分明细</summary>
      {data.breakdown.map(item => <div className="tc-criterion" key={item.name}>
        <span>{item.name}</span><b>{item.score} / {item.max}</b><span>{item.detail}</span>
      </div>)}
    </details>
    {!!data.suggestions.length && <div className="tc-advice">
      <h3>改进建议</h3><ul>{data.suggestions.map(s => <li key={s}>{s}</li>)}</ul>
    </div>}
    {!!data.badges.length && <div className="tc-row">{data.badges.map(s => <span className="tc-chip gold" key={s}>{s}</span>)}</div>}
  </section>
}

function Trades({ data }: { data: Trade[] }) {
  return <PagedTable rows={data.slice().reverse()} empty="暂无成交记录。"
    headings={['成交时间', '阶段', '方向', '资产', '份额', '单价（元）', '成交额（元）', '手续费（元）', '剩余现金（元）', '成交后得分', '分数变化']}
    render={t => <tr key={t.id}>
      <td>{t.createdAt ? new Date(t.createdAt).toLocaleString('zh-CN', {hour12: false}) : '—'}</td><td>第 {t.stageIndex + 1} 期</td><td><span className={'tc-chip ' + (t.side === 'buy' ? '' : 'gold')}>{t.side === 'buy' ? '买入' : '卖出'}</span></td>
      <td>{t.name}</td><td>{t.quantity.toLocaleString()}</td><td>{money(t.price)}</td><td>{money(t.amount)}</td><td>{money(t.fee)}</td><td>{money(t.cashAfter)}</td>
      <td>{t.scoreAfter?.toFixed(1) ?? '—'}</td>
      <td>{t.scoreDelta == null ? '—' : (t.scoreDelta > 0 ? '+' : '') + t.scoreDelta.toFixed(1)}</td>
    </tr>} />
}

export function Reports({ sim, role }: { sim: Simulation, role?: Role }) {
  const [tab, setTab] = useState(0)
  const [stage, setStage] = useState(0)
  const selected = sim.reports[stage] ?? sim.reports[0]
  return <>
    <div className="tc-tabs">
      {[sim.completed ? '总资产配置报告' : '当前资产与评分', '阶段报告', '交易记录'].map((t, i) =>
        <button key={i} aria-pressed={tab === i} onClick={() => setTab(i)}>{t}</button>)}
    </div>
    <div className="tc-body edu-stack">
      {tab === 0 && <>
        {role && <div><h3>{role.name} · {role.goal}</h3>
          <p className="tc-note">{role.fixedAssetName}价值 {money(role.fixedAssets)} 元，初始可投资资金 {money(role.initialCash)} 元。风险资产目标为 {pct(role.riskMin)} 至 {pct(role.riskMax)}，现金需保留至少 {pct(role.cashMin)}。</p>
        </div>}
        <Evaluation data={sim} label={sim.completed ? '最终得分' : '实时得分'} />
        <Holdings data={sim} title={sim.completed ? '结课资产组合' : '当前资产组合'} />
      </>}
      {tab === 1 && (selected ? <>
        <div className="tc-row">
          {sim.reports.map((report, i) => <button key={report.stageIndex}
            className={'edu-btn small' + (report === selected ? ' primary' : '')}
            aria-pressed={report === selected} onClick={() => setStage(i)}>第 {report.stageIndex + 1} 期</button>)}
        </div>
        <div><h3>{selected.title}</h3><p className="tc-note">{selected.description}</p>
          <p className="tc-note">{selected.createdAt && '结算时间 ' + new Date(selected.createdAt).toLocaleString('zh-CN', {hour12: false})}</p><p>期初可投资资产 {money(selected.startValue)} 元，期末 {money(selected.closing.totalValue)} 元。</p>
        </div>
        <Evaluation key={stage} data={selected} label="阶段得分" />
        <Holdings data={selected.allocation} title="本期调仓后 · 行情变动前" />
        <Holdings data={selected.closing} title="本期结算后 · 行情变动后" />
        <section className="tc-paper"><h3>本期交易</h3><Trades key={stage} data={selected.trades} /></section>
      </> : <div className="edu-empty">学生完成首期结算后，可查看该期的调仓方案、结算结果与评分明细。</div>)}
      {tab === 2 && <section className="tc-paper"><h3>全部成交 · {sim.trades.length} 笔</h3>
        <p className="tc-note">按成交顺序倒序排列，成交额不含手续费。</p><Trades data={sim.trades} /></section>}
    </div>
  </>
}
