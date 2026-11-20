import type { Health } from '../api'
import { FolderIcon, UploadIcon } from './icons'

type Props = {
  health: Health | null
  error: string
  uploading: boolean
  onUpload: () => void
  onLibrary: () => void
}

export default function Header({ health, error, uploading, onUpload, onLibrary }: Props) {
  const status = health
    ? `Ready: v${health.version}, ${health.subjects} saved, ${health.device.toUpperCase()}`
    : error || 'Connecting'

  return (
    <header className="header">
      <span className="brand">ARGUS</span>
      <span className="divider" aria-hidden="true" />
      <span className="tagline">Motion-Aware Biometric Identification</span>
      <div className="header-right">
        <span className="pill">
          <span className={`dot ${health ? 'ok' : 'off'}`} />
          {status}
        </span>
        <button className="btn-primary" type="button" disabled={!health || uploading} onClick={onUpload}>
          <UploadIcon />
          {uploading ? 'Uploading' : 'Upload video'}
        </button>
        <button className="icon-btn" type="button" aria-label="Video library" onClick={onLibrary}>
          <FolderIcon />
        </button>
      </div>
    </header>
  )
}