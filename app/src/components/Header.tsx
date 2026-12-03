import type { Health } from '../api'
import { UploadIcon } from './icons'

export type Tab = 'workspace' | 'compare' | 'library' | 'reports'

const TABS: [Tab, string][] = [
  ['workspace', 'Workspace'],
  ['compare', 'Compare'],
  ['library', 'Library'],
  ['reports', 'Reports'],
]

type Props = {
  health: Health | null
  error: string
  uploading: boolean
  tab: Tab
  onTab: (tab: Tab) => void
  onUpload: () => void
}

export default function Header({ health, error, uploading, tab, onTab, onUpload }: Props) {
  const status = health
    ? `Ready: v${health.version}, ${health.subjects} saved, ${health.device.toUpperCase()}`
    : error || 'Connecting'

  return (
    <header className="header">
      <span className="brand">ARGUS MBI</span>
      <nav className="tabs" aria-label="Sections">
        {TABS.map(([key, label]) => (
          <button key={key} type="button" className={`tab-link ${tab === key ? 'on' : ''}`}
            aria-current={tab === key ? 'page' : undefined} onClick={() => onTab(key)}>
            {label}
          </button>
        ))}
      </nav>
      <div className="header-right">
        <span className="pill">
          <span className={`dot ${health ? 'ok' : 'off'}`} />
          {status}
        </span>
        <button className="btn-ghost" type="button" onClick={() => onTab('reports')}>Export</button>
        <button className="btn-primary" type="button" disabled={!health || uploading} onClick={onUpload}>
          <UploadIcon />
          {uploading ? 'Uploading' : 'Upload video'}
        </button>
      </div>
    </header>
  )
}