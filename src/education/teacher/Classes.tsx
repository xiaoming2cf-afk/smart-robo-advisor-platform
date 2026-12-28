import { useState, type ReactNode } from 'react'
import { Copy, Download, Pencil, Plus } from 'lucide-react'
import { toast } from 'sonner'
import { api, type Dashboard, type Student, type User } from '../api'
import { Confirm, type Action } from './Confirm'
import { PagedTable, SearchBox, Title, matches } from './ui'

export function Classes({ data, user, open, reload, sync }: {
  data: Dashboard, user: User, open: (id: number) => void, reload: () => Promise<void>, sync: ReactNode
}) {
  const [selected, setSelected] = useState(0)
  const [query, setQuery] = useState('')
  const [action, setAction] = useState<Action | null>(null)
  const groups = data.classes.filter(c => c.canManage)
  const group = groups.find(c => c.id === selected) ?? groups[0]
  const students = new Map(data.students.map(s => [s.id, s]))
  const getStudents = (status: string) => group?.members.flatMap(m => {
    const student = students.get(m.studentId)
    return student && m.status === status ? [student] : []
  }) ?? []
  const pending = getStudents('pending')
  const accepted = getStudents('approved')
  const rows = accepted.filter(s => matches(query, s.name, s.studentNo ?? '', s.username))
  function changeClass(edit: boolean) {
    setAction({
      title: edit ? '编辑班级' : '创建班级',
      message: edit ? '更名后班级码和成员名单保持不变。' : '建议在班名中标明课程和年级，方便学生核对。创建后将自动生成班级码。',
      initialName: edit ? group.name : '',
      button: edit ? '保存' : '创建',
      success: edit ? '班级名称已更新' : '已创建班级，可复制班级码邀请学生加入。',
      submit: async name => {
        const result = await (edit ? api.renameClass(group.id, name) : api.createClass(name))
        setSelected(result.id)
        setQuery('')
      }
    })
  }
  function decide(student: Student, type: 'approve' | 'reject' | 'remove') {
    const name = student.name + '（' + student.studentNo + '）'
    const { title, message, success, button } = {
      approve: { title: '通过入班申请', message: '将' + name + '加入「' + group.name + '」？该学生的实验成绩将纳入本班统计。', success: '已通过入班申请', button: '确认通过' },
      reject: { title: '拒绝入班申请', message: '确认拒绝' + name + '加入「' + group.name + '」的申请？', success: '已拒绝入班申请', button: '确认拒绝' },
      remove: { title: '移除班级成员', message: '将' + name + '从「' + group.name + '」移除？其账号、实验记录及其他班级关系将保留。', success: '已从本班移除', button: '确认移除' },
    }[type]
    setAction({ title, message, success, button, danger: type !== 'approve', submit: () => api.setMember(group.id, student.id, type) })
  }
  const copy = async () => {
    try { await navigator.clipboard.writeText(group.code); toast.success('已复制班级码') }
    catch { toast.error('浏览器未允许复制，请选中班级码手动复制。') }
  }
  return <>
    <Title title="班级管理" lead={user.isAdmin ? '可管理全平台班级。处理申请前，请核对班级、教师和学生学号。' : '在这里管理你创建的班级。把班级码发给学生，待学生提交申请后核对身份。'}>
      {sync}<button className="edu-btn primary" onClick={() => changeClass(false)}><Plus size={16} />创建班级</button>
    </Title>
    {!group ? <div className="edu-card edu-empty">还没有可管理的班级。先创建一个班级，获取专属班级码。</div> :
      <div className="tc-manager">
        <section className="edu-card tc-panel tc-classlist">
          <h2>{user.isAdmin ? '全部班级' : '我的班级'}<small>{groups.length} 个</small></h2>
          <div>{groups.map(c => {
            const count = c.members.filter(m => m.status === 'pending').length
            return <button key={c.id} aria-pressed={c.id === group.id} onClick={() => { setSelected(c.id); setQuery('') }}>
              <strong>{c.name}</strong>
              <span>{c.teacherName} · {c.members.filter(m => m.status === 'approved').length} 人{count ? ' · ' + count + ' 待审' : ''}</span>
            </button>
          })}</div>
        </section>
        <div className="edu-stack" key={group.id}>
          <section className="edu-card tc-panel">
            <div className="tc-between">
              <h2>{group.name}<small>{group.teacherName}</small></h2>
              <div className="tc-row">
                <button className="edu-btn small" onClick={() => changeClass(true)}><Pencil size={14} />编辑班级</button>
                <a className="edu-btn small" href={api.exportUrl(group.id)} download><Download size={14} />导出本班 Excel</a>
              </div>
            </div>
            <div className="tc-invite tc-between">
              <div className="tc-row">班级码 <strong>{group.code}</strong></div>
              <button className="tc-action" onClick={copy}><Copy size={14} />复制班级码</button>
            </div>
            <p className="tc-note">学生在「我的班级」中输入班级码，审核通过后才会计入本班成绩。</p>
          </section>
          <section className="edu-card tc-panel">
            <h2>入班申请<small>待审核 {pending.length} 人</small></h2>
            {pending.length ? <PagedTable rows={pending} headings={['姓名','学号','账号','审核']} empty=""
              render={s => <tr key={s.id}><td>{s.name}</td><td>{s.studentNo}</td><td>{s.username}</td>
                <td><div className="tc-row">
                  <button className="edu-btn primary small" onClick={() => decide(s, 'approve')}>通过</button>
                  <button className="tc-action danger" onClick={() => decide(s, 'reject')}>拒绝</button>
                </div></td></tr>} /> : <p className="tc-note">暂无待审核的申请。</p>}
          </section>
          <section className="edu-card tc-panel">
            <div className="tc-between"><h2>班级成员<small>{accepted.length} 人</small></h2><SearchBox value={query} set={setQuery} placeholder="搜索姓名、学号或账号" /></div>
            <PagedTable key={query} rows={rows} headings={['姓名','学号','分数','操作']} empty={query ? '没有匹配的学生。' : '入班申请通过后，学生将出现在这里。'}
              render={s => <tr key={s.id}><td>{s.name}</td><td>{s.studentNo}</td><td>{s.simulation?.score ?? '—'}</td>
                <td><div className="tc-row">
                  <button className="tc-action" onClick={() => open(s.id)}>查看档案</button>
                  <button className="tc-action danger" onClick={() => decide(s, 'remove')}>移除</button>
                </div></td></tr>} />
          </section>
        </div>
      </div>}
    {action && <Confirm action={action} close={() => setAction(null)} reload={reload} />}
  </>
}
