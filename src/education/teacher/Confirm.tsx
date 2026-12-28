import { useState } from 'react'
import { toast } from 'sonner'
import { Dialog, FormError, Spinner } from '../Shared'
import { errorText } from './ui'

export type Action = {
  title: string
  message: string
  submit: (name: string) => Promise<unknown>
  button: string
  success: string
  danger?: boolean
  initialName?: string
}

export function Confirm({ action, close, reload }: { action: Action, close: () => void, reload: () => Promise<void> }) {
  const [name, setName] = useState(action.initialName ?? '')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit() {
    setBusy(true)
    try {
      await action.submit(name.trim())
      toast.success(action.success)
      close()
      await reload()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return <Dialog title={action.title} busy={busy} close={close}>
    <form className="edu-stack" onSubmit={e => { e.preventDefault(); if (!busy) void submit() }}>
      <p className="tc-note">{action.message}</p>
      {action.initialName !== undefined && <label className="edu-form-group">班级名称
        <input className="edu-field" required maxLength={48} value={name} disabled={busy} placeholder="例如：金融学 2026 级 1 班"
          onChange={e => setName(e.target.value)} />
      </label>}
      <FormError error={error} />
      <div className="tc-row tc-end">
        <button className="edu-btn" type="button" disabled={busy} onClick={close}>取消</button>
        <button className={'edu-btn ' + (action.danger ? 'danger' : 'primary')} type="submit"
          disabled={busy || (action.initialName !== undefined && !name.trim())}>{busy && <Spinner />}{action.button}</button>
      </div>
    </form>
  </Dialog>
}
