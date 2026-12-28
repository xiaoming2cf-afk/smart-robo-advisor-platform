import { useCallback, useEffect, useRef, useState } from 'react'
import { ChevronRight, Download, RefreshCw } from 'lucide-react'
import { api, ApiError, type Dashboard, type Student, type User } from './api'
import { Overview } from './teacher/Overview'
import { Reports, pct } from './teacher/Reports'
import { Classes } from './teacher/Classes'
import { Accounts } from './teacher/Accounts'
import { Dialog } from './Shared'
import { Feedback, PagedTable, SearchBox, Title, errorText, matches } from './teacher/ui'
import './teacher.css'

interface Props {
  user: User
  page: string
  navigate: (page: string) => void
  refresh: () => Promise<void>
}

function useLiveData<T>(fetcher: (prior?: T) => Promise<T>, refresh: Props['refresh'], seconds = 6) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState('')
  const [last, setLast] = useState('')
  const version = useRef(0)
  const pending = useRef(false)
  const previous = useRef<T | undefined>(undefined)
  const refreshSession = useRef(refresh)
  refreshSession.current = refresh
  const reload = useCallback(async (background = false) => {
    if (background && (document.hidden || pending.current)) return
    const request = ++version.current
    pending.current = true
    try {
      const result = await fetcher(background ? previous.current : undefined)
      if (request !== version.current) return
      previous.current = result
      setData(result)
      setError('')
      setLast(new Date().toLocaleTimeString('zh-CN', { hour12: false }))
    } catch (e) {
      if (request !== version.current) return
      setError(errorText(e))
      if (e instanceof ApiError && (e.status === 401 || e.status === 403)) {
        previous.current = undefined
        setData(null)
        if (e.status === 403) void refreshSession.current().catch(() => {})
      }
    } finally {
      if (request === version.current) pending.current = false
    }
  }, [fetcher])
  useEffect(() => {
    void reload()
    const tick = () => { void reload(true) }
    const timer = window.setInterval(tick, seconds * 1000)
    document.addEventListener('visibilitychange', tick)
    return () => {
      ++version.current
      clearInterval(timer)
      document.removeEventListener('visibilitychange', tick)
    }
  }, [reload, seconds])
  const message = error ? <Feedback error={error} retry={() => reload()} /> :
    !data ? <div className="edu-empty" role="status">正在同步数据…</div> : null
  const sync = <button type="button" className="tc-sync" title={`每 ${seconds} 秒更新，点击立即刷新`} onClick={() => reload()}>
    <RefreshCw size={14} />{last} 更新
  </button>
  return { data, message, reload, sync }
}

function studentStatus({ simulation: s }: Student) {
  return !s ? '未开始' : s.completed ? '已完成' : '进行中'
}

function Roster({ data, dashboard, open, navigate, sync }: {
  data: Dashboard, dashboard: boolean, open: (id: number) => void, navigate: Props['navigate'], sync: React.ReactNode
}) {
  const [classId, setClassId] = useState(0)
  const [query, setQuery] = useState('')
  const [progress, setProgress] = useState('')
  const [roleId, setRoleId] = useState('')
  const [order, setOrder] = useState('时间')
  const group = data.classes.find(c => c.id === classId)
  const members = new Set(group?.members.filter(m => m.status === 'approved').map(m => m.studentId))
  const students = data.students.filter(s => !group || members.has(s.id))
  const memberships = new Map<number, string[]>()
  for (const c of data.classes) for (const m of c.members) {
    if (m.status === 'approved') memberships.set(m.studentId, [...(memberships.get(m.studentId) ?? []), c.name])
  }
  const rows = students.filter(s => dashboard || (
    (!progress || progress === studentStatus(s)) &&
    (!roleId || s.simulation?.roleId === roleId) &&
    matches(query, s.name, s.studentNo ?? '', s.username))
  ).sort((a, b) => {
    if (!dashboard && order === '高分') return (b.simulation?.score ?? -1) - (a.simulation?.score ?? -1)
    if (!dashboard && order === '低分') return (a.simulation?.score ?? Infinity) - (b.simulation?.score ?? Infinity)
    return (b.updatedAt ?? '').localeCompare(a.updatedAt ?? '')
  })
  return <>
    <Title title={dashboard ? '教学看板' : '学生档案'} lead={dashboard
      ? '跟踪全平台实验进度，选择班级可单独查看该班已入班学生的表现。'
      : '按姓名或学号查找学生，打开档案可逐期回看交易、持仓和得分依据。'}>
      {sync}
      <select className="edu-field" aria-label="按班级筛选" value={group?.id ?? 0} onChange={e => setClassId(Number(e.target.value))}>
        <option value="0">全平台学生</option>
        {data.classes.map(c => <option key={c.id} value={c.id}>{c.name} · {c.teacherName}</option>)}
      </select>
      <a className="edu-btn primary" href={api.exportUrl(group?.id)} download title="导出所选班级或全平台的全部学生成绩">
        <Download size={16} />导出{group ? '本班' : '全部'} Excel
      </a>
    </Title>
    {dashboard && <Overview students={students} catalog={data.catalog} />}
    <section className="edu-card tc-panel">
      <div className="tc-between">
        <h2>{dashboard ? '近期实验' : '学生名单'}<small>共 {rows.length} 人</small></h2>
        {dashboard ? <button className="tc-action" onClick={() => navigate('students')}>全部档案<ChevronRight size={15} /></button> :
          <SearchBox value={query} set={setQuery} placeholder="姓名、学号或账号" />}
      </div>
      {!dashboard && <>
        <div className="tc-row tc-filters">
          <select className="edu-field" aria-label="实验状态" value={progress} onChange={e => setProgress(e.target.value)}>
            <option value="">全部状态</option>{['未开始','进行中','已完成'].map(v => <option key={v}>{v}</option>)}
          </select>
          <select className="edu-field" aria-label="客户角色" value={roleId} onChange={e => setRoleId(e.target.value)}>
            <option value="">全部角色</option>{data.catalog.roles.map(r => <option key={r.id} value={r.id}>{r.name}</option>)}
          </select>
          <select className="edu-field" aria-label="排序" value={order} onChange={e => setOrder(e.target.value)}>
            <option value="时间">最近更新</option><option value="高分">成绩从高到低</option><option value="低分">成绩从低到高</option>
          </select>
        </div>
        <p className="tc-note">Excel 包含所选范围的全部学生，不受搜索、角色和状态筛选影响。未开始的分数留空，进行中显示实时分，已完成显示总分。</p>
      </>}
      <PagedTable key={[group?.id, query, progress, roleId, order].join('/')} rows={rows} size={dashboard ? 5 : 12}
        empty={students.length ? '没有匹配的学生，请调整筛选条件。' : '当前范围还没有学生。'}
        headings={['姓名 / 学号', '所属班级', '客户角色', '实验进度', '成交', '收益率', '分数', '档案']}
        render={s => {
          const sim = s.simulation
          return <tr key={s.id}>
            <td><strong>{s.name}</strong><small>{s.studentNo}</small></td>
            <td className="tc-wrap">{memberships.get(s.id)?.join('、') || '未入班'}</td>
            <td>{data.catalog.roles.find(r => r.id === sim?.roleId)?.name ?? '—'}</td>
            <td><span className={'tc-chip ' + (!sim ? 'neutral' : sim.completed ? '' : 'gold')}>
              {sim && !sim.completed ? '第 ' + (sim.stageIndex + 1) + ' 期' : studentStatus(s)}
            </span></td>
            <td>{sim?.trades.length ?? 0} 笔</td><td>{sim ? pct(sim.returnRate) : '—'}</td>
            <td><strong>{sim?.score ?? '—'}</strong></td>
            <td><button className="tc-action" aria-label={'查看' + s.name + '的档案'} onClick={() => open(s.id)}>查看<ChevronRight size={14} /></button></td>
          </tr>
        }} />
    </section>
  </>
}

function Teaching({ page, navigate, refresh, user }: Props) {
  const { data, message, reload, sync } = useLiveData<Dashboard>(api.dashboard, refresh, 2)
  const [studentId, open] = useState(0)
  const student = data?.students.find(s => s.id === studentId)
  const role = data?.catalog.roles.find(r => r.id === student?.simulation?.roleId)
  useEffect(() => { open(0) }, [page])
  return <div className="tc-root edu-stack">
    {message}
    {data && (page === 'classes' ?
      <Classes data={data} user={user} reload={reload} sync={sync} open={open} /> :
      <Roster data={data} dashboard={page === 'dashboard'} navigate={navigate} open={open} sync={sync} />)}
    {student && <Dialog className="tc-report" close={() => open(0)} title={student.name + ' · ' + student.studentNo}>
      <p className="tc-note tc-subtitle">{[studentStatus(student), role?.name, role?.risk, student.updatedAt && '最近操作 ' + new Date(student.updatedAt).toLocaleString('zh-CN')].filter(Boolean).join('　')}</p>
      {message}
      {student.simulation ? <Reports sim={student.simulation} role={role} /> : <div className="edu-empty">该学生尚未选择客户角色，开始实验后可查看记录。</div>}
    </Dialog>}
  </div>
}

export function Teacher(props: Props) {
  return <Teaching key={props.user.id + '-' + props.user.isAdmin} {...props} />
}

function Administration({ page, refresh }: Props) {
  const { data, message, reload, sync } = useLiveData<User[]>(api.accounts, refresh)
  return <div className="tc-root edu-stack">{message}
    {data && <Accounts key={page} page={page} users={data} reload={reload} sync={sync} />}
  </div>
}

export function Admin(props: Props) {
  if (!props.user.isAdmin || (!props.user.isOwner && props.page !== 'accounts')) {
    return <div className="edu-empty">当前账号无权访问此页面。</div>
  }
  return <Administration key={props.user.id} {...props} />
}
