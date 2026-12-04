import type { ReactNode } from 'react'
import type { Scope } from '../utils/candidates'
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
  scope: Scope
  onScope: (s: Scope) => void
  side: Side
  onSide: (s: Side) => void
  saved: number
  uploads: number
  queue: string
  canSearch: boolean
  searching: string | null
  error: string
  onSearch: () => void
}

const SIDES: [Side, string][] = [['both', 'Both eyes'], ['right', 'Right'], ['left', 'Left']]

/** Who A is, and one compact row to search for them. */
export default function TargetPanel(props: Props) {
  const { mode, onMode, picker, face, aId, aFrom, aMeta, scope, onScope, side, onSide, saved, uploads, queue, canSearch, searching, error, onSearch } = props

  return (
    <section className="panel tg-panel" aria-label="Target A">
      <div className="panel-head">
        <h2><SearchIcon size={18} />Target A<span className="role-tag a">Current</span></h2>
        <div className="seg-row" role="group" aria-label="Where A comes from">
          <button type="button" className={mode === 'tracked' ? 'on' : ''} aria-pressed={mode === 'tracked'} onClick={() => onMode('tracked')}>Tracked person</button>
          <button type="button" className={mode === 'other' ? 'on' : ''} aria-pressed={mode === 'other'} onClick={() => onMode('other')}>Saved or other video</button>
        </div>
      </div>

      {mode === 'other' && picker}

      <div className="tg-card a">
        {face ? <img className="tg-face" src={face} alt="Face of A" /> : <span className="tg-face hint">A</span>}
        <div className="tg-info">
          <strong>{aId ?? 'No one picked'}</strong>
          <span className="hint">{aFrom}</span>
          <span className="hint">{aMeta}</span>
        </div>
      </div>

      <div className="sd-row">
        <div className="seg-row" role="group" aria-label="Search in">
          <button type="button" className={scope === 'saved' ? 'on' : ''} aria-pressed={scope === 'saved'} onClick={() => onScope('saved')}>Saved people ({saved})</button>
          <button type="button" className={scope === 'all' ? 'on' : ''} aria-pressed={scope === 'all'} onClick={() => onScope('all')}>All uploads ({uploads})</button>
        </div>
        <div className="seg-row" role="group" aria-label="Score by">
          {SIDES.map(([key, label]) => (
            <button key={key} type="button" className={side === key ? 'on' : ''} aria-pressed={side === key} onClick={() => onSide(key)}>{label}</button>
          ))}
        </div>
        <button type="button" className="search-btn" disabled={!canSearch || !!searching} onClick={onSearch}>
          <SearchIcon size={16} />{searching ? `Searching ${searching}` : `Search${queue ? ` (${queue})` : ''}`}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </section>
  )
}