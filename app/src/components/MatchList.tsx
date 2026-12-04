import type { MatchResult, Subject } from '../api'
import { scoreFor, verdict, type Side } from '../utils/target'
import { StarIcon } from './icons'

type Props = {
  result: MatchResult | null
  side: Side
  subjects: Subject[]
  picked: string | null
  searchMs: number | null
  onPick: (subject: string) => void
}

/** Everyone saved, ranked against A; the picked row is B. */
export default function MatchList({ result, side, subjects, picked, searchMs, onPick }: Props) {
  const rows = result
    ? [...result.top].sort((a, b) => (scoreFor(b, side) ?? -1) - (scoreFor(a, side) ?? -1))
    : []

  return (
    <section className="panel ml-panel" aria-label="Match results">
      <div className="panel-head">
        <h2><StarIcon size={18} />Match results</h2>
        {result && (
          <span className="hint">
            {result.saved} saved checked{searchMs !== null ? `, searched in ${(searchMs / 1000).toFixed(2)} s` : ''}
          </span>
        )}
      </div>
      {!result ? (
        <p className="hint">Search the database to see who A matches. Click a result to compare it as B.</p>
      ) : !rows.length ? (
        <p className="hint">No one is saved yet, so there is nothing to match against.</p>
      ) : (
        <ul className="ml-list">
          {rows.map((t, i) => {
            const score = scoreFor(t, side)
            const v = verdict(score, result.match_line, i === 0)
            const s = subjects.find((x) => x.subject === t.subject)
            const last = s?.seen[s.seen.length - 1]
            return (
              <li key={t.subject}>
                <button type="button" className={`ml-row ${t.subject === picked ? 'on' : ''}`} aria-pressed={t.subject === picked} onClick={() => onPick(t.subject)}>
                  <span className="ml-rank mono">{i + 1}</span>
                  {s?.eye ? <img className="ml-eye" src={s.eye} alt="" /> : <span className="ml-eye" />}
                  <span className="ml-who">
                    <span className="ml-name">
                      <strong className="mono">{t.subject}</strong>
                      {t.name && <span>{t.name}</span>}
                      <span className={`ml-badge tone-${v.tone}`}>{v.label}</span>
                    </span>
                    <span className="hint">
                      {s ? `Seen ${s.seen.length}x${last ? `, last ${new Date(last.created).toLocaleDateString()}${last.location ? `, ${last.location}` : ''}` : ''}` : ''}
                    </span>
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