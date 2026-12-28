import { useState, type ReactNode } from 'react'
import { AlertCircle, ChevronLeft, ChevronRight, RefreshCw, Search } from 'lucide-react'

export function Title({ title, lead, children }: { title: string, lead: string, children?: ReactNode }) {
  return <header className="tc-between tc-page-title">
    <div><h1 className="edu-title">{title}</h1><p className="edu-lead">{lead}</p></div>
    {children && <div className="tc-row">{children}</div>}
  </header>
}

export function SearchBox({ value, set, placeholder }: { value: string, set: (value: string) => void, placeholder: string }) {
  return <label className="tc-search"><Search size={16} />
    <input type="search" className="edu-field" aria-label={placeholder} placeholder={placeholder}
      value={value} onChange={event => set(event.target.value)} />
  </label>
}

export function Feedback({ error, retry }: { error: string, retry?: () => void }) {
  return <div className="tc-alert" role="alert"><AlertCircle size={17} />{error}
    {retry && <button className="edu-btn small" onClick={retry}><RefreshCw size={13} />重新加载</button>}
  </div>
}

export function PagedTable<T>({ rows, empty, headings, render, size = 10 }: {
  rows: T[], empty: ReactNode, headings: string[], render: (row: T) => ReactNode, size?: number
}) {
  const [page, setPage] = useState(1)
  const pages = Math.ceil(rows.length / size)
  const current = Math.min(page, pages)
  if (!rows.length) return <div className="edu-empty">{empty}</div>
  return <>
    <div className="tc-scroll">
      <table className="tc-table">
        <thead><tr>{headings.map(h => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{rows.slice((current - 1) * size, current * size).map(render)}</tbody>
      </table>
    </div>
    {pages > 1 && <div className="tc-between tc-pagebar">
      <span>共 {rows.length} 条</span>
      <div className="tc-row">
        <button className="tc-icon" aria-label="上一页" onClick={() => setPage(current - 1)} disabled={current <= 1}><ChevronLeft size={16} /></button>
        <span>{current} / {pages}</span>
        <button className="tc-icon" aria-label="下一页" onClick={() => setPage(current + 1)} disabled={current >= pages}><ChevronRight size={16} /></button>
      </div>
    </div>}
  </>
}

export function matches(query: string, ...values: string[]) {
  const term = query.trim().toLowerCase()
  return values.some(v => v.toLowerCase().includes(term))
}

export function errorText(error: unknown) {
  return error instanceof Error ? error.message : '操作未完成，请稍后重试。'
}
