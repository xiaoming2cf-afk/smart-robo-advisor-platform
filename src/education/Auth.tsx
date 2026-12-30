import { useState, type FormEvent } from 'react'
import {
  ArrowLeft, ArrowRight, BookOpenText, ChartCandlestick, ChartPie, GraduationCap,
  IdCard, Presentation, ShieldCheck, UserRound, UserRoundCheck,
} from 'lucide-react'
import { api, type Registration, type Session } from './api'
import { Brand, FormError, Guide, message, Password, Spinner } from './Shared'
import MarketSky from './MarketSky'
import './auth.css'

function Scene() {
  return (
    <section className="edu-scene">
      <h1><span>智能投顾</span><br />虚拟仿真实验平台</h1>
      <p>用虚拟资金配置资产，在每期行情中检验投资决策。</p>
      <div className="edu-scene-steps">
        <span><UserRoundCheck />选择角色</span><i/>
        <span><ChartCandlestick />模拟交易</span><i/>
        <span><ChartPie />配置复盘</span>
      </div>
    </section>
  )
}

export default function Auth({ onSession, notice = '' }: { onSession: (value: Session) => void, notice?: string }) {
  const [register, setRegister] = useState(false)
  const [role, setRole] = useState<Registration['role']>('student')
  const [error, setError] = useState(notice)
  const [busy, setBusy] = useState(false)
  const [guide, setGuide] = useState(false)

  function toggle() {
    setRegister(!register)
    setError('')
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const data = new FormData(event.currentTarget)
    const username = String(data.get('username')).trim()
    const password = String(data.get('password'))
    if (register && data.get('confirm') !== password) return setError('两次输入的密码不一致，请重新填写。')
    if (register && !/^[A-Za-z0-9._-]{3,40}$/.test(username)) return setError('账号为 3 至 40 位，仅可使用字母、数字、点、下划线和短横线。')
    const name = String(data.get('name')).trim()
    const studentNo = String(data.get('studentNo')).trim()
    if (register && (!name || (role === 'student' && !studentNo))) return setError('请完整填写个人信息。')
    setBusy(true)
    setError('')
    try {
      const result = register
        ? await api.register({ username, password, role, name, ...(role === 'student' && { studentNo }) })
        : await api.login(username, password)
      onSession(result)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className={'edu-auth' + (register ? ' is-register' : '')}>
      <MarketSky />
      <header className="edu-auth-top">
        <Brand />
        <button type="button" className="edu-link" onClick={() => setGuide(true)}><BookOpenText size={18} />使用指南</button>
      </header>
      <main className="edu-auth-main">
        <Scene />
        <form key={register ? 'register' : 'login'} onSubmit={submit} className="edu-auth-form">
          {register && <button className="edu-link edu-back" type="button" onClick={toggle} disabled={busy}><ArrowLeft size={15} />返回登录</button>}
          <h2>{register ? '注册账号' : '账号登录'}</h2>
          <p className="edu-auth-intro">{register
            ? (role === 'student' ? '注册后即可开始实验，也可以申请加入班级。' : '提交后可查看审核进度，主管理员通过后开通教学权限。')
            : '学生、教师和管理员使用同一入口登录。'}</p>
          <fieldset disabled={busy} className="edu-auth-fields">
            {register && <>
              <div className="edu-choice" role="group" aria-label="注册身份">
                <button type="button" aria-pressed={role === 'student'} onClick={() => { setRole('student'); setError('') }}>
                  <GraduationCap size={19} /> 学生
                </button>
                <button type="button" aria-pressed={role === 'teacher'} onClick={() => { setRole('teacher'); setError('') }}>
                  <Presentation size={18} /> 教师
                </button>
              </div>
              <div className="edu-auth-info">
                <label className="edu-form-group">姓名
                  <span className="edu-input-box"><UserRound size={17} /><input name="name" autoComplete="name" maxLength={48} placeholder="请输入姓名" required /></span>
                </label>
                {role === 'student' && <label className="edu-form-group">学号
                  <span className="edu-input-box"><IdCard size={17} /><input name="studentNo" maxLength={40} placeholder="请输入学号" required /></span>
                </label>}
              </div>
            </>}
            <label className="edu-form-group">账号
              <span className="edu-input-box"><UserRound size={17} />
                <input name="username" autoComplete="username" autoCapitalize="none" spellCheck={false}
                  placeholder={register ? '3 至 40 位字母、数字或 . _ -' : '请输入账号'} maxLength={40} required />
              </span>
            </label>
            <Password name="password" label="密码" current={!register} />
            {register && <Password name="confirm" label="确认密码" placeholder="请再次输入密码" />}
            <FormError error={error} />
            <button type="submit" className="edu-btn primary edu-auth-submit">
              {busy ? <Spinner /> : <>{register ? (role === 'teacher' ? '提交教师申请' : '注册并开始实验') : '登录'}<ArrowRight size={19} /></>}
            </button>
          </fieldset>
          {!register && <p className="edu-auth-toggle">还没有账号？<button type="button" className="edu-link" disabled={busy} onClick={toggle}>注册账号</button></p>}
        </form>
      </main>
      <small className="edu-auth-note"><ShieldCheck size={15} />仅供教学模拟使用，所有交易均为虚拟交易。</small>
      {guide && <Guide close={() => setGuide(false)} />}
    </div>
  )
}
