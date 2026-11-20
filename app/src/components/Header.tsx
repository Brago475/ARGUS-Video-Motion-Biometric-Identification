import type { Health } from '../api'
import { MoreIcon, UploadIcon } from './icons'

type Props = { health: Health | null; error: string }

export default function Header({ health, error }: Props) {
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
        <button className="btn-primary" type="button" disabled={!health}>
          <UploadIcon />
          Upload video
        </button>
        <button className="icon-btn" type="button" aria-label="More">
          <MoreIcon />
        </button>
      </div>
    </header>
  )
}