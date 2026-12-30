import { ArrowRight, Printer } from 'lucide-react'
import type { User } from './api'
import type { Catalog, Role, Simulation, StageReport } from './simulation'
import { amount, money, percent, rate, signed, tone, units } from './format'
import { Allocation, Metrics, Score, Trades } from './Review'
import './reports.css'

type Props = {
  user: User
  catalog: Catalog
  sim: Simulation
  role: Role
  route: string
  navigate: (page: string) => void
}

function Comparison({ stage }: { stage: StageReport }) {
  return <section className="edu-card student-section">
    <h2>结算前后对照</h2>
    <p className="student-tip">涨跌额按本期配置的份额计算，不含交易费用。观察持仓权重如何随价格变化。</p>
    <div className="edu-table-wrap">
      <table className="edu-data-table report-comparison" aria-label="结算前后持仓">
        <thead><tr><th>资产</th><th>持有份额</th><th>结算前市值（元）</th><th>结算前占比</th><th>期末占比</th><th>期末市值（元）</th><th>价格涨跌</th><th>涨跌额（元）</th></tr></thead>
        <tbody>
          {stage.closing.positions.map(p => {
            const before = stage.allocation.positions.find(item => item.assetId === p.assetId)!
            const gain = Math.round((p.value - before.value) * 100) / 100
            return <tr key={p.assetId}><td>{p.name}</td><td>{units(p.quantity)}</td><td>{amount(before.value)}</td><td>{percent(before.weight, 2)}</td>
              <td>{percent(p.weight, 2)}</td><td>{amount(p.value)}</td>
              <td className={tone(p.change)}>{rate(p.change)}</td><td className={tone(gain)}>{signed(gain)}</td></tr>
          })}
          <tr><td>现金</td><td>—</td><td>{amount(stage.allocation.cash)}</td><td>{percent(stage.allocation.cashWeight, 2)}</td>
            <td>{percent(stage.closing.cashWeight, 2)}</td><td>{amount(stage.closing.cash)}</td><td>—</td><td>—</td></tr>
        </tbody>
      </table>
    </div>
  </section>
}

function Path({ sim, role, navigate }: Pick<Props, 'sim' | 'role' | 'navigate'>) {
  const data = [role.initialCash, ...sim.reports.map(row => row.closing.totalValue)]
  const min = Math.min(...data)
  const max = Math.max(...data)
  const spread = Math.max(max - min, role.initialCash * .02)
  const point = (i: number) => [42 + i * (836 / (data.length - 1)), 80 - (data[i] - (max + min) / 2) / spread * 94]
  const points = data.map((_, i) => point(i).join(',')).join(' ')
  const first = point(0)[1]
  return <section className="edu-card student-section">
    <h2>各期资产变化</h2>
    <p className="student-tip">虚线代表初始资金。选择下方期次，可回到该期查看配置和得分。</p>
    <svg className="report-path" viewBox="0 0 920 180" role="img" aria-label="可投资资产从初始资金到各期末的变化">
      <defs>
        <linearGradient id="report-fill" x2="0" y2="1"><stop stopColor="#2480fa" stopOpacity=".23" /><stop offset="1" stopColor="#2480fa" stopOpacity="0" /></linearGradient>
      </defs>
      <polygon points={'42,160 ' + points + ' 878,160'} fill="url(#report-fill)" />
      <line x1="25" x2="895" y1={first} y2={first} stroke="#adc3e0" strokeDasharray="5 4" />
      <polyline points={points} fill="none" stroke="#1765f2" strokeWidth="2.5" strokeLinejoin="round" />
      {data.map((value, i) => {
        const [x, y] = point(i)
        return <g key={i}>
          <circle cx={x} cy={y} r="5" stroke="#fff" strokeWidth="2" fill="#1049c1" />
          <text x={x} y={y - 13} textAnchor="middle">{amount(value)}</text>
          <text x={x} y="174" textAnchor="middle" fill="#5b7092">{i ? '第 ' + i + ' 期' : '初始资金'}</text>
        </g>
      })}
    </svg>
    <div className="edu-table-wrap">
      <table className="edu-data-table" aria-label="各期结算明细">
        <thead><tr><th>期次</th><th>市场情景</th><th>期末资产（元）</th><th>净收益（元）</th><th>收益率</th><th>阶段得分</th></tr></thead>
        <tbody>{sim.reports.map(row => <tr key={row.stageIndex}>
          <td><button className="edu-link" onClick={() => navigate('report-' + (row.stageIndex + 1))}>第 {row.stageIndex + 1} 期<ArrowRight size={13}/></button></td>
          <td>{row.title}</td><td>{amount(row.closing.totalValue)}</td>
          <td className={tone(row.profit)}>{signed(row.profit)}</td><td className={tone(row.returnRate)}>{rate(row.returnRate)}</td>
          <td>{row.score.toFixed(1)}</td>
        </tr>)}</tbody>
      </table>
    </div>
  </section>
}

export default function Reports({ user, sim, role, catalog, route, navigate }: Props) {
  const total = sim.completed && !/^report-\d+$/.test(route)
  const stage = sim.reports[Number(route.replace('report-', '')) - 1] ?? sim.reports.at(-1)!
  const score = total ? sim : stage
  const portfolio = total ? sim : stage.closing
  const trades = total ? sim.trades : stage.trades
  const timestamp = total ? sim.reports.at(-1)?.createdAt : stage.createdAt
  const title = total ? '资产配置总报告' : '第 ' + (stage.stageIndex + 1) + ' 期资产配置报告'
  return <article className="edu-stack student-report">
    <div className="edu-between report-heading">
      <div>
        <h1 className="edu-title">{title}</h1>
        <p className="edu-lead">{user.name} · {user.studentNo}　{role.name}（{role.risk}）　{total ? '已完成 ' + catalog.stageCount + ' 期' : '阶段报告'}
            {timestamp && <time dateTime={timestamp}>　结算于 {new Date(timestamp).toLocaleString('zh-CN', { hour12: false })}</time>}
          </p>
      </div>
      <div className="report-actions">
        <button className="edu-btn" onClick={() => window.print()}><Printer size={16} />打印报告</button>
        {!sim.completed && <button className="edu-btn primary" onClick={() => navigate('trade')}>进入第 {sim.stageIndex + 1} 期<ArrowRight size={16} /></button>}
      </div>
    </div>
    <nav className="report-tabs" aria-label="选择报告">
      {sim.completed && <button aria-current={total ? 'page' : undefined} onClick={() => navigate('reports')}>总报告</button>}
      {sim.reports.map(r => <button key={r.stageIndex}
        aria-current={!total && r.stageIndex === stage.stageIndex ? 'page' : undefined}
        onClick={() => navigate('report-' + (r.stageIndex + 1))}>第 {r.stageIndex + 1} 期</button>)}
    </nav>
    <section className="edu-card student-section report-summary">
      <div className="edu-between">
        <div>
          <h2>{total ? '实验结算' : '本期行情 · ' + stage.title}</h2>
          <p>{total ? '总分按累计净收益和历次配置表现计算。下方可查看各期表现与评分依据。' : stage.description}</p>
        </div>
        <div className="report-score"><strong>{score.score.toFixed(1)}</strong> / 100</div>
      </div>
      <Metrics values={[
        { label: total ? '初始资金（元）' : '期初资产（元）', text: amount(total ? role.initialCash : stage.startValue) },
        { label: '期末资产（元）', text: amount(portfolio.totalValue) },
        { label: total ? '累计净收益（元）' : '本期净收益（元）', text: signed(score.profit) },
        { label: '收益率', text: rate(score.returnRate) },
        { label: '最大回撤', text: percent(score.maxDrawdown, 2) },
      ]} />
      <p>固定资产（{role.fixedAssetName}） {money(role.fixedAssets)}　家庭总资产 {money(portfolio.netWorth)}　交易费用 {money(score.fees)}</p>
    </section>
    <p className="report-comment"><strong>实验评语</strong>{score.comment}</p>
    {total ? <Path sim={sim} role={role} navigate={navigate} /> : <Comparison stage={stage} />}
    <div className="report-grid">
      <Allocation role={role} data={portfolio} title={total ? '最终资产配置' : '期末资产配置'} />
      <Score data={score} title={total ? '综合成绩' : '阶段成绩'} />
    </div>
    <section className="edu-card student-section report-trades">
      <h2>{total ? '全部成交' : '本期成交'}<small>{trades.length} 笔</small></h2>
      <p className="student-tip">按成交时间倒序排列，金额单位为元。净收益已扣除交易费用。</p>
      <Trades trades={trades} />
    </section>
    <footer>智能投顾虚拟仿真实验平台 · 本报告仅供教学使用，所有金额均为模拟数据。</footer>
  </article>
}
