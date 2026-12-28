import type { Catalog, Simulation, TradeRequest } from './simulation'

export interface User {
  id: number
  username: string
  name: string
  studentNo: string | null
  role: 'student' | 'teacher' | 'admin'
  isAdmin: boolean // true for the owner and delegated teachers
  isOwner: boolean
  status: 'pending' | 'approved' | 'rejected'
  createdAt: string
}
export interface Membership {
  classId: number
  name: string
  teacherName: string
  status: 'pending' | 'approved' | 'rejected'
}
export interface Session {
  user: User
  memberships: Membership[]
  catalog: Catalog
  simulation: Simulation | null
  research: boolean
}
export interface Member {
  studentId: number
  status: Membership['status']
}
export interface SchoolClass {
  id: number
  name: string
  teacherId: number
  teacherName: string
  code: string // blank for other teachers' classes
  members: Member[]
  canManage: boolean
}
export interface Student extends User {
  simulation: Simulation | null
  updatedAt: string | null
}
export interface Dashboard {
  cursor: string
  classes: SchoolClass[]
  students: Student[]
  catalog: Catalog
}
export interface Registration {
  username: string
  password: string
  name: string
  role: 'student' | 'teacher'
  studentNo?: string
}
const base = '/api/education'
export class ApiError extends Error {
  constructor(message: string, public status: number) { super(message) }
}
async function request<T>(path: string, body?: unknown): Promise<T> {
  let response: Response
  try {
    response = await fetch(base + path, {
      method: body === undefined ? 'GET' : 'POST',
      credentials: 'same-origin', cache: 'no-store',
      headers: { 'Content-Type': 'application/json', 'X-Lab-Request': '1' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError('网络连接中断，请检查网络后重试。', 0)
  }
  const value = await response.json().catch(() => null)
  if (!response.ok || value === null) {
    if (response.status === 401 && path !== '/login') window.dispatchEvent(new Event('lab:expired'))
    throw new ApiError(typeof value?.detail === 'string' ? value.detail : '服务暂时不可用，请稍后重试。', response.status)
  }
  return value as T
}

export const api = {
  backup: async (password: string) => {
    const response = await fetch(base + '/backup', {
      method: 'POST', credentials: 'same-origin', cache: 'no-store',
      headers: { 'Content-Type': 'application/json', 'X-Lab-Request': '1' },
      body: JSON.stringify({ password }),
    })
    if (response.status === 401) window.dispatchEvent(new Event('lab:expired'))
    if (!response.ok || !response.headers.get('Content-Type')?.includes('application/octet-stream')) {
      const error = await response.json().catch(() => null)
      throw new ApiError(error?.detail ?? '备份失败，请稍后再试。', response.status)
    }
    return response.blob()
  },
  me: () => request<Session>('/me').catch(e => { if (e.status === 401) return null; throw e }),
  login: (username: string, password: string) => request<Session>('/login', { username, password }),
  register: (data: Registration) => request<Session>('/register', data),
  logout: () => request<{ok: boolean}>('/logout', {}),
  changePassword: (oldPassword: string, newPassword: string) => request<Session>('/password', { oldPassword, newPassword }),
  join: (code: string) => request<Session>('/join', { code }),
  start: (roleId: string) => request<Simulation>('/start', { roleId }),
  trade: (order: TradeRequest) => request<Simulation>('/trade', order),
  advance: (revision: number) => request<Simulation>('/advance', { revision }),
  dashboard: async (previous?: Dashboard): Promise<Dashboard> => {
    if (!previous) return request<Dashboard>('/dashboard')
    const result = await request<Dashboard | { unchanged: true }>('/dashboard?after=' + encodeURIComponent(previous.cursor))
    return 'unchanged' in result ? previous : result
  },
  createClass: (name: string) => request<SchoolClass>('/classes', { name }),
  renameClass: (classId: number, name: string) => request<SchoolClass>(`/classes/${classId}/rename`, { name }),
  setMember: (classId: number, studentId: number, action: 'approve' | 'reject' | 'remove') =>
    request<SchoolClass>(`/classes/${classId}/members/${studentId}`, { action }),
  accounts: () => request<User[]>('/accounts'),
  review: (id: number, action: 'approve' | 'reject') => request<User>(`/accounts/${id}/review`, { action }),
  grant: (id: number, enabled: boolean) => request<User>(`/accounts/${id}/admin`, { enabled }),
  exportUrl: (classId?: number) => base + '/grades.xlsx' + (classId ? '?classId=' + classId : ''),
}
