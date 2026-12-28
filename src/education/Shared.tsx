import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { Eye, EyeOff, LoaderCircle, LockKeyhole, X } from 'lucide-react'
import { toast } from 'sonner'
import { ApiError, type User } from './api'
import emblem from './emblem.svg'

export function Brand() {
  return (
    <span className="edu-brand">
      <img alt="" width="42" height="42" src={emblem} />
      <span>智能投顾<small>虚拟仿真实验平台</small></span>
    </span>
  )
}

export function Spinner() {
  return <LoaderCircle size={17} className="edu-spin" aria-hidden="true" />
}

export function userRole(user: User) {
  if (user.isOwner) return '主管理员'
  if (user.isAdmin) return '管理员'
  return user.role === 'student' ? '学生' : '教师'
}

export function message(error: unknown) {
  return error instanceof Error ? error.message : '操作未完成，请重试。'
}

export async function handleConflict(error: unknown, refresh: () => Promise<void>) {
  if (error instanceof ApiError && error.status === 409) {
    try {
      await refresh()
      toast.info('实验状态已同步，请核对当前持仓与进度。')
    } catch (e) {
      toast.error(message(e))
    }
  }
}

export function FormError({ error }: { error: string }) {
  return error ? <p role="alert" className="edu-error">{error}</p> : null
}

export function Password({ label, name, current = false, placeholder, required = true }: {
  label: string
  name: string
  current?: boolean
  placeholder?: string
  required?: boolean
}) {
  const id = useId()
  const [visible, setVisible] = useState(false)
  return (
    <div className="edu-form-group">
      <label htmlFor={id}>{label}</label>
      <div className="edu-input-box">
        <LockKeyhole size={17} />
        <input id={id} type={visible ? 'text' : 'password'} autoComplete={current ? 'current-password' : 'new-password'}
          required={required} name={name} minLength={current ? undefined : 8} maxLength={128}
          placeholder={placeholder ?? (current ? '请输入密码' : '8 至 128 位字符')} />
        <button type="button" aria-label={visible ? '隐藏' + label : '显示' + label}
          onClick={() => setVisible(!visible)}>{visible ? <EyeOff size={18} /> : <Eye size={18} />}</button>
      </div>
    </div>
  )
}

export function Dialog({ title, close, children, busy, className = '' }: {
  title: string
  close: () => void
  children: ReactNode
  busy?: boolean
  className?: string
}) {
  const id = useId()
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return (
    <dialog ref={ref} className={'edu-dialog ' + className} aria-labelledby={id}
      onCancel={e => { e.preventDefault(); if (!busy) close() }}
      onClick={e => { if (!busy && e.target === ref.current) close() }}>
      <div>
        <div className="edu-between edu-dialog-head">
          <h2 id={id}>{title}</h2>
          <button type="button" className="edu-icon" aria-label="关闭" onClick={close} disabled={busy}><X size={19} /></button>
        </div>
        {children}
      </div>
    </dialog>
  )
}

export function Guide({ user, close }: { user?: User, close: () => void }) {
  const student = !user || user.role === 'student'
  const steps = user && user.status !== 'approved' ? [
    ['核对申请', '在「个人账户」检查姓名和账号。教师身份需要主管理员审核后才能使用。'],
    ['跟踪进度', '申请状态会自动更新，也可以手动刷新。通过后可创建班级和查看学生表现。'],
  ] : student ? [
    ['确定投资角色', '比较固定资产、可投资资金和风险目标。确认后，角色将贯穿整次实验。'],
    ['进行模拟交易', '选择资产，输入份额并核对手续费。每笔交易后，查看得分和调整建议。'],
    ['结算与复盘', '结算后才会揭晓当期行情。查看阶段报告，再决定下一期如何调仓。全部结算后可打印总报告。'],
    ...(!user ? [['教师注册', '在注册页选择教师身份。主管理员通过申请后，即可建立班级、查看学生成绩。']] :
      [['加入班级', '可先独立练习。获取教师提供的班级码后，在「我的班级」提交申请。']]),
  ] : [
    ['组织班级', '在「班级管理」创建班级，将班级码发给学生，并在班级中审核加入申请。'],
    ['跟踪教学进度', '在「教学看板」查看整体表现，进入「学生档案」了解个人持仓、操作和成绩。'],
    ...(user.isAdmin ? [['管理账号', '在「账号管理」查看用户身份与状态。主管理员可审批教师并管理教师的管理员权限。']] : []),
  ]
  return (
    <Dialog title="平台使用指南" close={close}>
      <ol className="edu-guide">{steps.map(([title, detail], i) => <li key={title}>
        <span>0{i + 1}</span><div><strong>{title}</strong><p>{detail}</p></div>
      </li>)}</ol>
      <button className="edu-btn primary edu-wide" onClick={close}>知道了</button>
    </Dialog>
  )
}
