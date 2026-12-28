import { useState, type ReactNode } from 'react'
import { api, type User } from '../api'
import { userRole } from '../Shared'
import { Confirm, type Action } from './Confirm'
import { PagedTable, SearchBox, Title, matches } from './ui'

const labels = { approved: '已开通', rejected: '已拒绝', pending: '待审核' }

export function Accounts({ page, users, reload, sync }: {
  page: string, users: User[], reload: () => Promise<void>, sync: ReactNode
}) {
  const reviewing = page === 'approvals'
  const permissions = page === 'permissions'
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('')
  const [action, setAction] = useState<Action | null>(null)
  const teachers = users.filter(u => u.role === 'teacher')
  const candidates = reviewing ? teachers : permissions ? teachers.filter(u => u.status === 'approved') : users
  const rows = candidates.filter(u => matches(query, u.name, u.username, u.studentNo ?? '') &&
    (!filter || (reviewing ? labels[u.status] : userRole(u)) === filter)
  ).sort((a, b) => {
    if (reviewing) return Number(b.status === 'pending') - Number(a.status === 'pending')
    if (permissions) return Number(b.isAdmin) - Number(a.isAdmin)
    return b.createdAt.localeCompare(a.createdAt)
  })
  const options = reviewing ? ['待审核','已开通','已拒绝'] :
    permissions ? ['管理员','教师'] : ['主管理员','管理员','教师','学生']
  const title = reviewing ? '教师审批' : permissions ? '管理员权限' : '账号管理'
  const lead = reviewing ? '通过后，教师可以查看并导出全平台学生的实验数据。请先核实申请人的姓名和账号。' :
    permissions ? '获授权的教师可以查看全平台账号、管理全部班级。教师审批和管理员授权仍由主管理员负责。' :
    '可按身份查看全平台账号，输入姓名、账号或学号即可查找注册记录。'
  function review(u: User, approve: boolean) {
    const name = u.name + '（' + u.username + '）'
    setAction({
      title: approve ? '通过教师申请' : '拒绝教师申请',
      message: approve ? '确认已核实' + name + '的教师身份？开通后，该账号可访问全平台学生档案，创建并管理自己的班级。' :
        '确认拒绝' + name + '的申请？该账号将无法使用教学功能，之后仍可重新审核通过。',
      button: approve ? '确认通过' : '确认拒绝',
      success: approve ? '教师账号已开通' : '已拒绝教师申请',
      danger: !approve,
      submit: () => api.review(u.id, approve ? 'approve' : 'reject')
    })
  }
  function grant(u: User) {
    const name = u.name + '（' + u.username + '）'
    setAction({
      title: u.isAdmin ? '撤回管理员权限' : '授予管理员权限',
      message: u.isAdmin ? '确认撤回' + name + '的管理员权限？该账号仍可查看全平台学生的实验数据，管理自己的班级。' :
        '是否允许' + name + '查看所有账号，并管理其他教师的班级及成员？',
      button: u.isAdmin ? '确认撤回' : '确认授予',
      success: u.isAdmin ? '已撤回管理员权限' : '已授予管理员权限',
      danger: u.isAdmin, submit: () => api.grant(u.id, !u.isAdmin)
    })
  }
  return <>
    <Title title={title} lead={lead}>{sync}</Title>
    <section className="edu-card tc-panel">
      <div className="tc-between">
        <h2>{reviewing ? '教师申请' : permissions ? '已开通的教师' : '账号列表'}<small>共 {rows.length} 人</small></h2>
        <div className="tc-row">
          <SearchBox value={query} set={setQuery} placeholder={page === 'accounts' ? '姓名、账号或学号' : '姓名或账号'} />
          <select className="edu-field" aria-label={reviewing ? '按状态筛选' : '按身份筛选'} value={filter} onChange={e => setFilter(e.target.value)}>
            <option value="">{reviewing ? '全部状态' : '全部身份'}</option>
            {options.map(v => <option key={v}>{v}</option>)}
          </select>
        </div>
      </div>
      <PagedTable rows={rows} key={filter + '/' + query} size={12}
        headings={['姓名', '账号', ...(page === 'accounts' ? ['学号'] : []), '当前身份', '注册时间', '状态', ...(reviewing || permissions ? ['操作'] : [])]}
        empty={query || filter ? '没有匹配的账号，请调整筛选条件。' : reviewing ? '暂无教师注册申请。' : '暂无已开通的教师账号。'}
        render={u => <tr key={u.id}>
          <td><strong>{u.name}</strong></td><td>{u.username}</td>{page === 'accounts' && <td>{u.studentNo ?? '—'}</td>}
          <td>{userRole(u)}</td><td>{new Date(u.createdAt).toLocaleString('zh-CN', {hour12: false})}</td>
          <td><span className={'tc-chip ' + (u.status === 'pending' ? 'gold' : u.status === 'rejected' ? 'neutral' : '')}>{labels[u.status]}</span></td>
          {reviewing && <td>{u.status === 'approved' ? '—' : <div className="tc-row">
            <button className="edu-btn primary small" onClick={() => review(u, true)}>{u.status === 'rejected' ? '重新通过' : '通过'}</button>
            {u.status === 'pending' && <button className="tc-action danger" onClick={() => review(u, false)}>拒绝</button>}
          </div>}</td>}
          {permissions && <td><button className={'tc-action' + (u.isAdmin ? ' danger' : '')} onClick={() => grant(u)}>
            {u.isAdmin ? '撤回管理员权限' : '授予管理员权限'}</button></td>}
        </tr>} />
    </section>
    {action && <Confirm action={action} close={() => setAction(null)} reload={reload} />}
  </>
}
