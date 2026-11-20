import type { Health } from '../api'

type Props = { health: Health | null; error: string }

export default function Header({ health, error }: Props) {
  const status = health
    ? `Ready: v${health.version}, ${health.subjects} saved, ${health.device.toUpperCase()}`
    : error || 'Connecting'

  return (
    <header className="header">
      <svg width="26" height="26" viewBox="0 0 28 28" aria-hidden="true">
        <ellipse cx="14" cy="14" rx="12" ry="7.5" fill="none" stroke="#38BDF8" strokeWidth="2" />
        <circle cx="14" cy="14" r="4.5" fill="none" stroke="#F59E0B" strokeWidth="2" />
        <circle cx="14" cy="14" r="1.6" fill="#E6EAF0" />
      </svg>
      <span className="brand">ARGUS</span>
      <div className="header-right">
        <span className="status">
          <span className={`dot ${health ? 'ok' : 'off'}`} />
          {status}
        </span>
        <button className="btn-primary" type="button" disabled={!health}>
          <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true">
            <path d="M8 11V3M4.5 6.5 8 3l3.5 3.5M3 13h10" fill="none" stroke="currentColor" strokeWidth="1.8"
              strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          Upload video
        </button>
      </div>
    </header>
  )
}