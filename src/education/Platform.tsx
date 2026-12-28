import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowUpRight, BookOpenText, CandlestickChart, ChartNoAxesCombined, ChevronRight, CircleUserRound,
  ClipboardCheck, ContactRound, FileChartColumn, GraduationCap, LayoutDashboard, LibraryBig,
  LogOut, Menu, School, ShieldCheck, UserRoundCheck, UsersRound, type LucideIcon,
} from 'lucide-react'
import { toast, Toaster } from 'sonner'
import './base.css'
import './shell.css'
import { api, type Session, type User } from './api'
import type { Simulation } from './simulation'
import Auth from './Auth'
import { Account, Classroom } from './Account'
import { Brand, Dialog, Guide, message, Spinner, userRole } from './Shared'
import { Teacher, Admin } from './Teacher'
import Student from './Student'

type Item = [string, string, LucideIcon]
type Group = { label: string, items: Item[] }

function menu(user: User) {
  const groups: Group[] = []
  if (user.role === 'student') {
    groups.push({ label: '投资实验', items: [
      ['role', '投资角色', ContactRound],
      ['trade', '模拟交易', CandlestickChart],
      ['reports', '资产配置报告', FileChartColumn],
    ] })
  } else if (user.status === 'approved') {
    groups.push({ label: '教学管理', items: [
      ['dashboard', '教学看板', LayoutDashboard],
      ['students', '学生档案', GraduationCap],
      ['classes', '班级管理', School],
    ] })
    if (user.isAdmin) {
      const items: Item[] = [['accounts', '账号管理', UsersRound]]
      if (user.isOwner) items.push(['approvals', '教师审批', UserRoundCheck], ['permissions', '管理员权限', ShieldCheck])
      groups.push({ label: '平台管理', items })
    }
  }
  const items: Item[] = [['account', '个人账户', CircleUserRound]]
  if (user.role === 'student') items.unshift(['my-classes', '我的班级', LibraryBig])
  groups.push({ label: '个人中心', items })
  return groups
}

function pageHash() {
  return window.location.hash.slice(1)
}

function home({ user, simulation }: Session) {
  if (user.role !== 'student') return user.status === 'approved' ? 'dashboard' : 'account'
  return !simulation ? 'role' : simulation.completed ? 'reports' : 'trade'
}

function Workspace({ session, save, refresh, signOut }: {
  session: Session
  save: (next: Session) => void
  refresh: () => Promise<void>
  signOut: () => void
}) {
  const { user, simulation, memberships, catalog } = session
  const [route, setRoute] = useState(pageHash)
  const [mobile, setMobile] = useState(false)
  const [guide, setGuide] = useState(false)
  const [loggingOut, setLoggingOut] = useState(false)
  const groups = menu(user)
  const requested = /^report-\d+$/.test(route) ? 'reports' : route
  const all = groups.flatMap(group => group.items)
  const [page, title] = all.find(item => item[0] === requested) ?? all.find(item => item[0] === home(session))!
  const currentGroup = groups.find(group => group.items.some(([key]) => key === page))!
  const student = user.role === 'student'

  const navigate = (next: string) => {
    setMobile(false)
    window.location.hash = next
    setRoute(next)
  }

  useEffect(() => {
    const change = () => { setRoute(pageHash()); setMobile(false) }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])

  useEffect(() => {
    window.scrollTo(0, 0)
    document.title = title + ' · 智能投顾虚拟仿真实验平台'
  }, [title, route])

  useEffect(() => {
    const sync = () => { if (!document.hidden) void refresh().catch(() => {}) }
    const timer = window.setInterval(sync, page === 'my-classes' || user.status === 'pending' ? 10000 : 60000)
    document.addEventListener('visibilitychange', sync)
    return () => {
      clearInterval(timer)
      document.removeEventListener('visibilitychange', sync)
    }
  }, [refresh, page, user.status])

  async function logout() {
    if (loggingOut) return
    setLoggingOut(true)
    try {
      await api.logout()
      signOut()
    } catch (e) {
      toast.error(message(e))
      setLoggingOut(false)
    }
  }

  const navigation = <>
    <nav aria-label="主导航" className="edu-menu">
      {groups.map(({ label, items }) => <section key={label}>
        <h2>{label}</h2>
        {items.map(([key, name, Icon]) => <button key={key} type="button" aria-current={page === key ? 'page' : undefined}
          onClick={() => navigate(key)}>
          <Icon size={19} strokeWidth={1.75} />{name}
        </button>)}
      </section>)}
      {session.research && <section>
        <h2>拓展实验</h2>
        <a href="/?workspace=research"><ChartNoAxesCombined size={19} strokeWidth={1.75} />投研工具<ArrowUpRight size={15} /></a>
      </section>}
    </nav>
    {student && <div className="edu-side-progress">
      <div className="edu-between"><span>实验进度</span><strong>{simulation?.reports.length ?? 0} / {catalog.stageCount} 期</strong></div>
      <div className="edu-side-track">{Array.from({ length: catalog.stageCount }, (_, i) =>
        <span key={i} data-done={i < (simulation?.reports.length ?? 0)} />)}</div>
      <p>{simulation?.completed ? '已完成全部结算' : simulation ? '第 ' + (simulation.stageIndex + 1) + ' 期进行中' : '选择角色后开始实验'}</p>
    </div>}
    <div className="edu-side-end">
      <button onClick={logout} disabled={loggingOut}><LogOut size={17} />退出登录</button>
    </div>
  </>
  const props = { user, page, navigate, refresh }
  return (
    <div className="edu-workspace">
      <aside className="edu-side">
        <button className="edu-side-brand" onClick={() => navigate(home(session))} aria-label="返回首页"><Brand /></button>
        {navigation}
      </aside>
      {mobile && <Dialog title="平台导航" close={() => setMobile(false)} className="edu-drawer">{navigation}</Dialog>}
      {guide && <Guide user={user} close={() => setGuide(false)} />}
      <div className="edu-shell">
        <header className="edu-topbar">
          <div className="edu-between">
            <button type="button" className="edu-icon edu-menu-toggle" aria-label="打开导航" onClick={() => setMobile(true)}><Menu size={22} /></button>
            <div className="edu-crumb"><span>{currentGroup.label}</span><ChevronRight size={14} /><strong>{title}</strong></div>
            <div className="edu-top-actions">
              <button className="edu-link" aria-label="使用指南" onClick={() => setGuide(true)}><BookOpenText size={18} /><span>使用指南</span></button>
              <button className="edu-identity" onClick={() => navigate('account')} aria-label={user.name + '，个人账户'}>
                <span className="edu-avatar">{Array.from(user.name)[0]}</span>
                <span>{user.name}</span><small>{userRole(user)}</small>
              </button>
            </div>
          </div>
        </header>
        <main className="edu-main">
          {page === 'account'
            ? <Account session={session} save={save} refresh={refresh} navigate={navigate} />
            : page === 'my-classes'
              ? <Classroom memberships={memberships} save={save} refresh={refresh} />
              : student
                ? <Student session={session} update={(value: Simulation) => save({ ...session, simulation: value })}
                    page={page} route={route} navigate={navigate} refresh={refresh} />
                : ['accounts', 'approvals', 'permissions'].includes(page) ? <Admin {...props} /> : <Teacher {...props} />}
        </main>
        <footer className="edu-shell-footer"><ClipboardCheck size={14} />智能投顾虚拟仿真实验平台<span>仅供教学模拟使用</span></footer>
      </div>
    </div>
  )
}

export default function Platform() {
  const [session, setSession] = useState<Session | null>()
  const [notice, setNotice] = useState('')
  const version = useRef(0)
  const save = useCallback((next: Session | null) => {
    ++version.current
    setSession(next)
  }, [])
  const update = useCallback((next: Session) => {
    ++version.current
    setSession(current => {
      // A response from a previous login or another tab must not undo a newer revision.
      if (!current || current.user.id !== next.user.id) return current
      if ((current.simulation?.revision ?? -1) > (next.simulation?.revision ?? -1)) {
        return { ...next, simulation: current.simulation }
      }
      return next
    })
  }, [])
  const refresh = useCallback(async () => {
    const request = ++version.current
    const data = await api.me()
    if (request === version.current) setSession(data)
  }, [])
  useEffect(() => {
    let active = true
    void refresh().catch(e => {
      if (active) { setNotice(message(e)); setSession(null) }
    })
    return () => {
      active = false
      ++version.current
    }
  }, [refresh])
  useEffect(() => {
    if (!session) return
    const expire = () => {
      setNotice('登录已过期，请重新登录。')
      save(null)
    }
    window.addEventListener('lab:expired', expire)
    return () => window.removeEventListener('lab:expired', expire)
  }, [session, save])
  useEffect(() => {
    if (!session) document.title = '智能投顾虚拟仿真实验平台'
  }, [session])
  const enter = (next: Session | null) => {
    setNotice('')
    window.history.replaceState(null, '', window.location.pathname + window.location.search)
    window.scrollTo(0, 0)
    save(next)
  }
  return (
    <div className="edu-root">
      <Toaster position="top-center" richColors duration={3200} />
      {session === undefined ? <div className="edu-centered edu-loader" role="status"><Brand /><Spinner /></div>
        : !session ? <Auth notice={notice} onSession={enter} />
        : <Workspace key={session.user.id} session={session} save={update} refresh={refresh} signOut={() => enter(null)} />}
    </div>
  )
}
