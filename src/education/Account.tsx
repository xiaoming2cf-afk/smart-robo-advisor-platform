import { useState, type FormEvent } from 'react'
import { ArrowRight, Clock3, DatabaseBackup, KeyRound, LibraryBig, RefreshCw, School, ShieldAlert, UserRound } from 'lucide-react'
import { toast } from 'sonner'
import { api, type Membership, type Session } from './api'
import { FormError, message, Password, Spinner, userRole } from './Shared'

type Props = { save: (value: Session) => void, refresh: () => Promise<void> }

function Backup() {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function download(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const form = event.currentTarget
    setBusy(true)
    setError('')
    try {
      const file = await api.backup(String(new FormData(form).get('password')))
      const anchor = document.createElement('a')
      anchor.href = URL.createObjectURL(file)
      anchor.download = 'advisor-lab-' + new Date().toISOString().replace(/[:.]/g, '-') + '.jsonl'
      anchor.click()
      window.setTimeout(() => URL.revokeObjectURL(anchor.href), 30000)
      form.reset()
      toast.success('已生成备份，请将文件保存在加密位置。')
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }
  return <section className="edu-card edu-account-panel">
    <h2><DatabaseBackup size={19} />教学数据备份</h2>
    <form className="edu-stack" onSubmit={download}>
      <p className="edu-lead">每次结课后建议备份。文件包含全部账号、密码哈希、班级、交易、报告和成绩，请加密保管，勿转发。</p>
      <Password label="验证主管理员密码" name="password" current />
      <FormError error={error} />
      <button type="submit" className="edu-btn" disabled={busy}>{busy && <Spinner />}下载完整备份</button>
    </form>
  </section>
}

function Refresh({ refresh }: Pick<Props, 'refresh'>) {
  const [loading, setLoading] = useState(false)
  async function update() {
    setLoading(true)
    try {
      await refresh()
      toast.success('已更新申请状态')
    } catch (e) {
      toast.error(message(e))
    } finally {
      setLoading(false)
    }
  }
  return <button type="button" className="edu-btn small" disabled={loading} onClick={update}>
    {loading ? <Spinner /> : <RefreshCw size={14} />}刷新状态
  </button>
}

export function Account({ session, save, refresh, navigate }: Props & {
  session: Session, navigate: (page: string) => void
}) {
  const { user, memberships, simulation } = session
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const student = user.role === 'student'
  const pending = user.status === 'pending'

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const form = event.currentTarget
    const data = new FormData(form)
    if (data.get('new') !== data.get('confirm')) return setError('两次输入的新密码不一致。')
    if (data.get('new') === data.get('old')) return setError('新密码请与当前密码区分。')
    setBusy(true)
    setError('')
    try {
      save(await api.changePassword(String(data.get('old')), String(data.get('new'))))
      form.reset()
      toast.success('密码已修改')
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  return <div className="edu-stack">
    <div><h1 className="edu-title">个人账户</h1><p className="edu-lead">核对账号信息，定期更新登录密码。请勿将密码透露给他人。</p></div>
    {!student && user.status !== 'approved' && <section className="edu-review edu-card">
      {pending ? <Clock3 size={24} /> : <ShieldAlert size={24} />}
      <div>
        <h2>{pending ? '教师申请已提交，等待主管理员审核' : '教师申请未通过'}</h2>
        <p>{pending ? '通过后即可进入教学看板、创建班级和管理学生。此页会自动更新申请状态。' : '如需核对申请信息，请联系主管理员。'}</p>
      </div>
      <Refresh refresh={refresh} />
    </section>}
    <div className="edu-account-grid">
      <div className="edu-stack">
        <section className="edu-card edu-account-panel">
          <h2><UserRound size={19} />账户资料</h2>
          <dl>
            <div><dt>姓名</dt><dd>{user.name}</dd></div>
            <div><dt>登录账号</dt><dd>{user.username}</dd></div>
            {student && <div><dt>学号</dt><dd>{user.studentNo}</dd></div>}
            <div><dt>身份</dt><dd>{userRole(user)}</dd></div>
            <div><dt>注册日期</dt><dd>{new Date(user.createdAt).toLocaleDateString('zh-CN')}</dd></div>
          </dl>
        </section>
        {user.isOwner && <Backup />}
        {student && <section className="edu-card edu-account-panel">
          <div className="edu-between">
            <h2><LibraryBig size={19} />我的班级</h2>
            <button className="edu-link" onClick={() => navigate('my-classes')}>查看与申请 <ArrowRight size={15} /></button>
          </div>
          <p className="edu-lead">{memberships.length
            ? '已加入 ' + memberships.filter(m => m.status === 'approved').length + ' 个班级，' + memberships.filter(m => m.status === 'pending').length + ' 个申请待审核。'
            : '可使用班级码申请加入班级。'}</p>
        </section>}
        {(student || user.status === 'approved') && <div>
          <button className="edu-link" onClick={() => navigate(student ? (simulation?.completed ? 'reports' : simulation ? 'trade' : 'role') : 'dashboard')}>
            {student ? (simulation?.completed ? '查看总报告' : simulation ? '继续实验' : '选择投资角色') : '进入教学看板'}<ArrowRight size={16} />
          </button>
        </div>}
      </div>
      <section className="edu-card edu-account-panel">
        <h2><KeyRound size={19} />修改密码</h2>
        <form className="edu-stack" onSubmit={submit}>
          <Password label="当前密码" name="old" current placeholder="请输入当前密码" />
          <Password label="新密码" name="new" />
          <Password label="确认新密码" name="confirm" placeholder="请再次输入新密码" />
          <FormError error={error} />
          <button className="edu-btn primary" type="submit" disabled={busy}>{busy && <Spinner />}保存新密码</button>
        </form>
      </section>
    </div>
  </div>
}

export function Classroom({ memberships, save, refresh }: Props & { memberships: Membership[] }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const form = event.currentTarget
    const code = String(new FormData(form).get('code')).trim()
    if (!code) return setError('请输入教师提供的班级码。')
    setBusy(true)
    setError('')
    try {
      save(await api.join(code))
      form.reset()
      toast.success('入班申请已提交，请等待教师审核')
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  return <div className="edu-stack">
    <div>
      <h1 className="edu-title">我的班级</h1>
      <p className="edu-lead">向任课教师获取班级码，提交申请后可在这里跟踪审核状态。等待期间可继续独立练习。</p>
    </div>
    <div className="edu-account-grid edu-class-grid">
      <section className="edu-card edu-account-panel">
        <h2><School size={20} />申请加入班级</h2>
        <form className="edu-stack" onSubmit={submit}>
          <label className="edu-form-group">班级码
            <input className="edu-field" required placeholder="输入 8 位班级码" name="code" autoComplete="off" maxLength={20} autoCapitalize="characters" />
          </label>
          <FormError error={error} />
          <button className="edu-btn primary" disabled={busy} type="submit">{busy && <Spinner />}提交申请</button>
        </form>
      </section>
      <section className="edu-card edu-account-panel">
        <div className="edu-between"><h2><LibraryBig size={19} />班级与申请</h2><Refresh refresh={refresh} /></div>
        {memberships.length ? <ul className="edu-class-list">{memberships.map(m => <li key={m.classId}>
          <div><strong>{m.name}</strong><p>任课教师　{m.teacherName}</p></div>
          <span data-status={m.status}>{{ pending: '待审核', approved: '已加入', rejected: '未通过' }[m.status]}</span>
        </li>)}</ul> : <div className="edu-empty"><LibraryBig size={30} />暂未申请加入班级</div>}
      </section>
    </div>
  </div>
}
