import type { ReactNode } from 'react'
import type { Side } from '../utils/target'
import { SearchIcon } from './icons'

export type Mode = 'tracked' | 'other'

type Props = {
  mode: Mode
  onMode: (m: Mode) => void
  picker: ReactNode
  face?: string
  aId: string | null
  aFrom: string
  aMeta: string
  side: Side
  onSide: (s: Side) => void
  saved: number
  queue: string
  canSearch: boolean
  searching: string | null
  checking: string
  progress: number
  error: string
  onSearch: () => void
}

const SIDES: [Side, string][] = [['both', 'Both eyes'], ['right', 'Right'], ['left', 'Left']]

/** Who A is, and one compact row to search the database for them. */
export default function TargetPanel(props: Props) {
  const { mode, onMode, picker, face, aId, aFrom, aMeta, side, onSide, saved, queue, canSearch, searching, checking, progress, error, onSearch } = props

  return (
    <section className="panel tg-panel" aria-label="Target A">
      <div className="panel-head">
        <h2><SearchIcon size={18} />Target A</h2>
        <div className="seg-row" role="group" aria-label="Where A comes from">
          <button type="button" className={mode === 'tracked' ? 'on' : ''} aria-pressed={mode === 'tracked'} onClick={() => onMode('tracked')}>Tracked person</button>
          <button type="button" className={mode === 'other' ? 'on' : ''} aria-pressed={mode === 'other'} onClick={() => onMode('other')}>Saved or other video</button>
        </div>
      </div>

      {mode === 'other' && picker}

      <div className="tg-card">
        {face ? <img className="tg-face" src={face} alt="Face of A" /> : <span className="tg-face hint">A</span>}
        <div className="tg-info">
          <strong>{aId ?? 'No one picked'}</strong>
          <span className="hint">{aFrom}</span>
          <span className="hint">{aMeta}</span>
        </div>
      </div>

      <div className="sd-row">
        <span className="sd-db" title="Database searched">Demo gallery, {saved} saved</span>
        <div className="seg-row" role="group" aria-label="Score by">
          {SIDES.map(([key, label]) => (
            <button key={key} type="button" className={side === key ? 'on' : ''} aria-pressed={side === key} onClick={() => onSide(key)}>{label}</button>
          ))}
        </div>
        <button type="button" className="search-btn" disabled={!canSearch || !!searching} onClick={onSearch}>
          <SearchIcon size={16} />{searching ? `Searching ${searching}` : `Search${queue ? ` (${queue})` : ''}`}
        </button>
      </div>

      {searching && (
        <div className="sd-progress" aria-live="polite">
          <span className="hint">Checking {checking}</span>
          <div className="sd-bar"><div style={{ width: `${Math.round(progress * 100)}%` }} /></div>
          <span className="mono">{Math.round(progress * 100)}%</span>
        </div>
      )}
      {error && <p className="error">{error}</p>}
    </section>
  )
}