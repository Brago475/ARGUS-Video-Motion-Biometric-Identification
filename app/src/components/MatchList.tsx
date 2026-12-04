import type { Side } from '../utils/target'
import { verdict } from '../utils/target'
import { candidateScore, type Candidate, type Found } from '../utils/candidates'
import ScanAnimation from './ScanAnimation'
import { SearchIcon, StarIcon } from './icons'

type Props = {
  found: Found | null
  side: Side
  pickedKey: string | null
  searchMs: number | null
  scan: Candidate[] | null
  scanChecked: number
  onScanDone: () => void
  onPick: (c: Candidate) => void
}

/** Ranked matches for A; the picked row is B. While a search lands, the scan plays instead. */
export default function MatchList({ found, side, pickedKey, searchMs, scan, scanChecked, onScanDone, onPick }: Props) {
  const rows = found
    ? [...found.items].sort((a, b) => (candidateScore(b, side) ?? -1) - (candidateScore(a, side) ?? -1))
    : []

  return (
    <section className="panel ml-panel" aria-label="Match results">
      <div className="panel-head">
        <h2><StarIcon size={18} />Match results</h2>
        {found && !scan && (
          <span className="hint">
            {found.checked} {found.scope === 'saved' ? 'saved people' : 'people in all uploads'} checked
            {searchMs !== null ? `, searched in ${(searchMs / 1000).toFixed(2)} s` : ''}
          </span>
        )}
      </div>

      {scan ? (
        <ScanAnimation items={scan} checked={scanChecked} onDone={onScanDone} />
      ) : !found ? (
        <div className="ml-empty">
          <SearchIcon size={28} />
          <strong>No search yet</strong>
          <ol>
            <li>Pick A from the people tracked, or a saved person or another video.</li>
            <li>Choose Saved people or All uploads, then press Search.</li>
            <li>Click a result to make it B, or pick B yourself on the right.</li>
          </ol>
        </div>
      ) : !rows.length ? (
        <p className="hint">Nothing to match against yet.</p>
      ) : (
        <ul className="ml-list">
          {rows.map((c, i) => {
            const score = candidateScore(c, side)
            const v = verdict(score, found.line, i === 0, c.decidable)
            return (
              <li key={c.key} style={{ animationDelay: `${Math.min(i, 12) * 40}ms` }}>
                <button type="button" className={`ml-row ${c.key === pickedKey ? 'on' : ''}`} aria-pressed={c.key === pickedKey}
                  disabled={!c.ref} onClick={() => onPick(c)}>
                  <span className="ml-rank mono">{i + 1}</span>
                  {c.eye ? <img className="ml-eye" src={c.eye} alt="" /> : <span className="ml-eye" />}
                  <span className="ml-who">
                    <span className="ml-name">
                      <strong className="mono">{c.id}</strong>
                      {c.name && <span className="ml-sub">{c.name}</span>}
                      <span className={`ml-badge tone-${v.tone}`}>{v.label}</span>
                    </span>
                    <span className="hint">{c.detail}</span>
                  </span>
                  <span className="ml-score">
                    <strong className={`tone-${v.tone}`}>{score !== null ? score.toFixed(2) : '-'}</strong>
                    <span className="ml-bar"><span className={`fill-${v.tone}`} style={{ width: `${Math.max(0, Math.min(1, score ?? 0)) * 100}%` }} /></span>
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}