import { useState } from 'react'
import { ArrowDownUp, CheckCheck, GraduationCap, UsersRound } from 'lucide-react'
import type { Student } from '../api'
import type { Catalog } from '../simulation'
import { AllocationBar, Dot, pct } from './Reports'

const avg = <T,>(data: T[], get: (s: T) => number) =>
  data.reduce((sum, sim) => sum + get(sim), 0) / (data.length || 1)

export function Overview({ students, catalog }: { students: Student[], catalog: Catalog }) {
  const [finalOnly, setFinalOnly] = useState(false)
  const sims = students.flatMap(s => s.simulation ? [s.simulation] : [])
  const completed = sims.filter(sim => sim.completed)
  const scored = finalOnly ? completed : sims
  const population = students.length
  const count = completed.length
  const rate = population ? Number((100 * count / population).toFixed(1)) : 0
  const bins = [
    [0, 60, '＜60'], [60, 70, '60–69.9'], [70, 80, '70–79.9'], [80, 90, '80–89.9'], [90, 101, '90–100']
  ] as const
  const counts = bins.map(([a,b]) => scored.filter(s => s.score >= a && s.score < b).length)
  const best = Math.max(...counts, 1)
  const holdings = catalog.assets.map(asset => ({
    assetId: asset.id,
    name: asset.name,
    weight: avg(sims, sim => sim.positions.find(p => p.assetId === asset.id)?.weight ?? 0),
  }))
  holdings.push({ assetId: 'cash', name: '现金', weight: avg(sims, s => s.cashWeight) })
  const stats = [
    { icon: UsersRound, label: '学生人数', value: population, unit: '人', note: '已开始 ' + sims.length + ' 人' },
    { icon: CheckCheck, label: '完成率', value: population ? rate : '—', unit: '%', note: '已结课 ' + count + ' 人' },
    { icon: GraduationCap, label: '结课平均分', value: count ? avg(completed, s => s.score).toFixed(1) : '—', unit: '分', note: count ? '最高分 ' + completed.reduce((a,s) => Math.max(a,s.score), 0) : '尚无结课成绩' },
    { icon: ArrowDownUp, label: '成交总量', value: sims.reduce((n,s) => n + s.trades.length, 0), unit: '笔', note: '人均 ' + avg(sims, s => s.trades.length).toFixed(1) + ' 笔（已开始）' },
  ]
  return <>
    <div className="tc-stats">
      {stats.map(({icon: Icon, ...item}) => <article key={item.label} className="edu-card tc-stat">
        <div className="tc-between">{item.label}<Icon size={19} /></div>
        <strong>{item.value}<small>{item.unit}</small></strong><span>{item.note}</span>
      </article>)}
    </div>
    {!sims.length ? <div className="edu-card edu-empty">{population
      ? '学生选定客户角色后，这里会展示实验进度、分数分布和资产配置。'
      : '当前范围内还没有学生。在班级管理中复制加入码，邀请学生提交入班申请。'}</div> :
    <div className="tc-panels">
      <section className="edu-card tc-panel">
        <div className="tc-between"><h2>成绩分布</h2>
          <select className="edu-field" aria-label="评分统计口径" value={finalOnly ? 'final' : 'active'} onChange={e => setFinalOnly(e.target.value === 'final')}>
            <option value="active">含进行中</option><option value="final">仅结课</option>
          </select>
        </div>
        <p className="tc-note">{scored.length} 人 · {finalOnly ? '仅统计最终成绩' : '进行中的实验按实时得分统计'}</p>
        {scored.length ? <div className="tc-columns">{bins.map(([, , title], i) =>
          <div key={title}>
            <b>{counts[i]}</b><i style={{height: (counts[i] / best * 68) + '%'}} /><span>{title}</span>
          </div>)}</div> : <div className="edu-empty">尚无结课成绩</div>}
      </section>
      <section className="edu-card tc-panel">
        <h2>实验进度</h2>
        <p className="tc-note">已完成对应阶段结算的人数</p>
        <div className="tc-progress">
          <div className="tc-donut" style={{background: 'conic-gradient(var(--accent) ' + rate + '%, var(--accent-soft) 0)'}}>
            <div><b>{rate}%</b>已结课</div>
          </div>
          <div className="tc-bars">
            {Array.from({ length: catalog.stageCount }, (_, i) => {
              const n = sims.filter(s => s.reports.length > i).length
              return <div key={i}>第 {i + 1} 期<progress aria-label={'第 ' + (i + 1) + ' 期已结算人数'} value={n} max={population} /><b>{n} 人</b></div>
            })}
          </div>
        </div>
      </section>
      <section className="edu-card tc-panel">
        <h2>平均资产配置</h2>
        <p className="tc-note">每位学生的可投资资产等权计算，不计固定资产。</p>
        <AllocationBar slices={holdings} />
        <div className="tc-legend">
          {holdings.map(h => <div key={h.assetId}><Dot assetId={h.assetId} /><span>{h.name}</span><b>{pct(h.weight)}</b></div>)}
        </div>
      </section>
      <section className="edu-card tc-panel">
        <h2>客户角色与表现</h2>
        <p className="tc-note">按学生所选角色比较当前平均分和平均收益率。</p>
        <div className="tc-scroll">
          <table className="tc-table tc-finance">
            <thead><tr><th>客户角色</th><th>人数</th><th>平均分</th><th>收益率</th></tr></thead>
            <tbody>{catalog.roles.map(role => {
              const rows = sims.filter(s => s.roleId === role.id)
              return <tr key={role.id}><td>{role.name}</td><td>{rows.length}</td>
                <td>{rows.length ? avg(rows, s => s.score).toFixed(1) : '—'}</td>
                <td>{rows.length ? pct(avg(rows, s => s.returnRate)) : '—'}</td></tr>
            })}</tbody>
          </table>
        </div>
      </section>
      <section className="edu-card tc-panel">
        <h2>分项得分</h2>
        <p className="tc-note">各项显示已开始实验学生的平均得分与满分。</p>
        <div className="tc-bars tc-rubric">
          {sims[0].breakdown.map(item => {
            const mean = avg(sims, s => s.breakdown.find(i => i.name === item.name)?.score ?? 0)
            return <div key={item.name}>{item.name}
              <progress aria-label={item.name} value={mean} max={item.max} />
              <b>{mean.toFixed(1)} / {item.max}</b>
            </div>
          })}
        </div>
      </section>
      <section className="edu-card tc-panel">
        <h2>阶段复盘</h2>
        <p className="tc-note">按期汇总已结算的报告，未结算的学生不计入当期均值。</p>
        <div className="tc-scroll">
          <table className="tc-table tc-finance">
            <thead><tr><th>阶段</th><th>人均成交</th><th>平均分</th><th>平均收益率</th></tr></thead>
            <tbody>{Array.from({ length: catalog.stageCount }, (_, i) => {
              const reports = sims.flatMap(s => s.reports[i] ?? [])
              return <tr key={i}><td>第 {i + 1} 期</td>
                <td>{reports.length ? avg(reports, r => r.trades.length).toFixed(1) + ' 笔' : '—'}</td>
                <td>{reports.length ? avg(reports, r => r.score).toFixed(1) : '—'}</td>
                <td>{reports.length ? pct(avg(reports, r => r.returnRate)) : '—'}</td>
              </tr>
            })}</tbody>
          </table>
        </div>
      </section>
    </div>}
  </>
}
