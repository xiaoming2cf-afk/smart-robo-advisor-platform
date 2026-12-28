import { useState } from 'react'
import { ArrowRight, BadgeCheck, BriefcaseBusiness, Check, FileChartColumn, Info, WalletCards } from 'lucide-react'
import { toast } from 'sonner'
import { api, type Session } from './api'
import { money, percent, units } from './format'
import { Dialog, FormError, handleConflict, message, Spinner } from './Shared'
import type { Catalog, Role, Simulation } from './simulation'
import Portrait from './Portrait'
import Trading from './Trading'
import Reports from './Reports'
import './student.css'

interface Props {
  session: Session
  update: (next: Simulation) => void
  navigate: (page: string) => void
  refresh: () => Promise<void>
  page: string
  route: string
}

export interface Experiment {
  catalog: Catalog
  sim: Simulation
  role: Role
  update: Props['update']
  navigate: Props['navigate']
  refresh: Props['refresh']
}

function Profile({ role, current, choose }: { role: Role, current: boolean, choose: () => void }) {
  const { name, risk, id } = role
  return <article className="edu-card student-profile" data-role={id}>
    <div className="student-profile-art">
      <span><i/><i/><i/>{risk}</span>
      <Portrait roleId={id} />
    </div>
    <div className="student-profile-body">
      <div>
        <h2>{name}</h2>
        <p>{role.description}</p>
      </div>
      <dl>
        <div><dt>可投资资金</dt><dd><b>{units(role.initialCash / 10000)}</b> 万元</dd></div>
        <div><dt>固定资产 · {role.fixedAssetName}</dt><dd>{units(role.fixedAssets / 10000)} 万元</dd></div>
        <div><dt>风险资产目标</dt><dd>{percent(role.riskMin)} – {percent(role.riskMax)}</dd></div>
        <div><dt>最低现金储备</dt><dd>{percent(role.cashMin)}</dd></div>
      </dl>
      <p className="student-profile-goal">{role.goal}</p>
      <button className="edu-btn primary edu-wide" aria-label={current ? '查看实验' : '选择' + name} onClick={choose}>
        {current ? '查看实验' : '选择此角色'}<ArrowRight size={16} />
      </button>
    </div>
  </article>
}

function Roles({ session: { catalog, simulation }, update, navigate, refresh }: Props) {
  const [selected, setSelected] = useState<Role>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const roles = catalog.roles.filter(r => !simulation || r.id === simulation.roleId)
  async function start() {
    if (!selected || busy) return
    setBusy(true)
    setError('')
    try {
      const result = await api.start(selected.id)
      update(result)
      navigate('trade')
      toast.success('已选择' + selected.name + '，可以开始交易了')
    } catch (e) {
      setError(message(e))
      await handleConflict(e, refresh)
    } finally {
      setBusy(false)
    }
  }

  return <div className="edu-stack">
    <div>
      <h1 className="edu-title">{simulation ? '我的投资角色' : '选择投资角色'}</h1>
      <p className="edu-lead">{simulation ? '以角色的用款需求为依据，检查组合的风险资产和现金占比。' : '比较三位客户的资金与用款需求，选择一位，为其完成 ' + catalog.stageCount + ' 期资产配置。'}</p>
    </div>
    <div className={'student-profiles' + (simulation ? ' chosen' : '')}>
      {roles.map(role => <Profile key={role.id} role={role} current={!!simulation} choose={() => {
        if (simulation) navigate(simulation.completed ? 'reports' : 'trade')
        else { setError(''); setSelected(role) }
      }} />)}
      {simulation && <section className="edu-card student-section">
        <h2>实验进度</h2>
        <p className="edu-lead">每次结算都会保留当期持仓、交易记录和评分。</p>
        <ol className="student-phases">{Array.from({ length: catalog.stageCount }, (_, index) => {
          const report = simulation.reports[index]
          const active = !simulation.completed && index === simulation.stageIndex
          return <li key={index}>
            <span data-active={active || !!report}>{report ? <Check size={16} /> : index + 1}</span>
            <strong>第 {index + 1} 期</strong>
            <span>{report?.title ?? (active ? '进行中' : '未开始')}</span>
            {(report || active) && <button className="edu-link" onClick={() => navigate(report ? 'report-' + (index + 1) : 'trade')}>
              {report ? '查看报告' : '继续交易'}
            </button>}
          </li>
        })}</ol>
        {simulation.completed && <button className="edu-btn primary" onClick={() => navigate('reports')}><FileChartColumn size={16} />查看总报告</button>}
      </section>}
    </div>
    <div className="student-hint"><Info size={16} /><p>固定资产计入家庭总资产，不能买卖。风险和现金占比按可投资资金计算。{!simulation && '确认后，本次实验的角色将锁定。'}</p></div>
    {selected && !simulation && <Dialog title="确认投资角色" close={() => setSelected(undefined)} busy={busy}>
      <p>你将为<strong> {selected.name} </strong>（{selected.risk}）管理 {money(selected.initialCash)} 的虚拟资金。确认后，本次实验将无法更换角色。</p>
      <div className="student-summary-lines">
        <div><BriefcaseBusiness size={17} />风险资产目标<strong>{percent(selected.riskMin)} – {percent(selected.riskMax)}</strong></div>
        <div><WalletCards size={17} />现金储备至少<strong>{percent(selected.cashMin)}</strong></div>
        <div><BadgeCheck size={17} />首期最低持仓<strong>{money(selected.initialCash * catalog.firstStageMinWeight)}</strong></div>
      </div>
      <FormError error={error} />
      <div className="edu-dialog-actions">
        <button className="edu-btn" onClick={() => setSelected(undefined)} disabled={busy}>重新选择</button>
        <button className="edu-btn primary" disabled={busy} onClick={start}>{busy && <Spinner />}确认并开始实验</button>
      </div>
    </Dialog>}
  </div>
}

function Empty({ title, detail, action, onClick }: { title: string, detail: string, action: string, onClick: () => void }) {
  return <section className="edu-card edu-empty">
    <FileChartColumn size={37} strokeWidth={1.5} />
    <h2>{title}</h2><p>{detail}</p>
    <button className="edu-btn primary" onClick={onClick}>{action}<ArrowRight size={16} /></button>
  </section>
}

export default function Student(props: Props) {
  const { session: { catalog, simulation: sim, user }, update, navigate, page, route, refresh } = props
  if (page === 'role') return <Roles {...props} />
  if (!sim) return <Empty title="先选择投资角色" detail="确定风险目标与可投资资金后，即可进行模拟交易。"
    action="选择投资角色" onClick={() => navigate('role')} />
  const role = catalog.roles.find(r => r.id === sim.roleId)!
  if (page === 'reports') {
    if (!sim.reports.length) return <Empty title="尚未生成阶段报告" detail="完成首期配置并结算后，即可对照持仓、行情和各项得分。"
      action="前往模拟交易" onClick={() => navigate('trade')} />
    return <Reports user={user} sim={sim} role={role} catalog={catalog} route={route} navigate={navigate} />
  }
  if (sim.completed) return <Empty title="全部交易已完成" detail="总报告已生成，可以回顾各期配置、收益与成绩。"
    action="查看资产配置总报告" onClick={() => navigate('reports')} />
  return <Trading key={sim.stageIndex} {...{ catalog, sim, role, update, navigate, refresh }} />
}
