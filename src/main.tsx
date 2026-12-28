import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { api } from './education/api'

const rootEl = document.getElementById('root')
if (!rootEl) throw new Error('Root element #root not found')
const root = createRoot(rootEl)

async function boot() {
  const research = new URLSearchParams(location.search).get('workspace') === 'research'
  if (import.meta.env.VITE_EDUCATION_ONLY !== '1' && research) {
    const session = await api.me().catch(() => null)
    if (session?.research) {
      try {
        if (localStorage.getItem('aurelia-appearance') === 'dark') document.documentElement.dataset.theme = 'dark'
      } catch { /* Storage may be disabled. */ }
      document.title = '投研工具 · 智能投顾虚拟仿真实验平台'
      const [{ default: App }] = await Promise.all([import('./App'), import('./index.css')])
      root.render(<StrictMode><App /></StrictMode>)
      return
    }
  }
  if (research) history.replaceState(null, '', '/')
  const { default: Platform } = await import('./education/Platform')
  root.render(<StrictMode><Platform /></StrictMode>)
}

boot().catch(() => {
  root.render(<main lang="zh-CN">
    <p>页面资源加载失败，请检查网络或刷新页面。</p>
    <button onClick={() => location.reload()}>重新加载</button>
  </main>)
})
