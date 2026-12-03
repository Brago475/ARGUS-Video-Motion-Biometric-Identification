import type { ReactNode } from 'react'
import type { Health } from '../api'
import { ChartIcon, DownloadIcon, EyeIcon, FolderIcon, SwapIcon, UploadIcon, VideoIcon } from './icons'

export type Tab = 'workspace' | 'compare' | 'library' | 'reports'

const TABS: [Tab, string, ReactNode][] = [
  ['workspace', 'Workspace', <VideoIcon size={16} />],
  ['compare', 'Compare', <SwapIcon size={16} />],
  ['library', 'Library', <FolderIcon size={16} />],
  ['reports', 'Reports', <ChartIcon size={16} />],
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
  const status = health ? `Ready, v${health.version}, ${health.subjects} saved, ${health.device.toUpperCase()}` : error || 'Connecting'

  return (
    <header className="header">
      <div className="brand-row">
        <span className="logo"><EyeIcon size={30} /></span>
        <span className="brand">ARGUS MBI</span>
        <span className="tagline">Motion Biometric Identification</span>
      </div>
      <nav className="tabs" aria-label="Sections">
        {TABS.map(([key, label, icon]) => (
          <button key={key} type="button" className={`tab-link ${tab === key ? 'on' : ''}`}
            aria-current={tab === key ? 'page' : undefined} onClick={() => onTab(key)}>
            {icon}{label}
          </button>
        ))}
      </nav>
      <div className="header-right">
        <span className="pill">
          <span className={`dot ${health ? 'ok' : 'off'}`} />
          {status}
        </span>
        <button className="btn-ghost" type="button" onClick={() => onTab('reports')}><DownloadIcon />Export</button>
        <button className="btn-primary" type="button" disabled={!health || uploading} onClick={onUpload}>
          <UploadIcon />
          {uploading ? 'Uploading' : 'Upload video'}
        </button>
      </div>
    </header>
  )
}