import { useState } from 'react'
import { matchPerson, savePerson, type Person, type PersonRef } from '../api'
import type { JobView } from '../hooks/useJob'
import { personName, who } from '../utils/view'
import Panel from './Panel'
import { EyeIcon, LayersIcon } from './icons'

type Props = {
  jobId: string | null
  view: JobView
  person: Person | undefined
  matchLine?: number
  onPerson: (p: Person) => void
  onCompare: (a: PersonRef, subject?: string) => void
}

const clamp = (v: number) => Math.min(1, Math.max(0, v))

export default function MatchingPanel({ jobId, view, person, matchLine, onPerson, onCompare }: Props) {
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const line = matchLine ?? 0

  const run = (kind: string, task: () => Promise<Person>) => {
    setBusy(kind)
    setError('')
    task().then(onPerson).catch((err: Error) => setError(err.message)).finally(() => setBusy(''))
  }

  let body
  if (!view.info || !jobId) {
    body = (
      <div className="match-empty">
        <EyeIcon size={44} />
        <strong>No matches yet</strong>
        <p>Upload a video, then press Match on a person.</p>
      </div>
    )
  } else if (view.status !== 'done' || !view.result) {
    body = <div className="match-empty"><p>Match and Save unlock when the video is done.</p></div>
  } else if (!person || !person.captures.length) {
    body = <div className="match-empty"><p>No usable eye for this person, so they can't be matched.</p></div>
  } else {
    const m = person.match
    const best = m?.top[0]
    const saveLabel = person.subject
      ? `Saved as ${who(person)}`
      : m?.matched && best ? `Save as ${who(best)}` : 'Save as new person'
    body = (
      <>
        <div className="match-actions">
          <button className="btn-primary btn-small" type="button" disabled={busy !== ''}
            onClick={() => run('match', () => matchPerson(jobId, person.person))}>
            {busy === 'match' ? 'Matching' : `Match ${personName(person)}`}
          </button>
          <button className="btn-ghost btn-small" type="button" disabled={busy !== '' || person.subject !== ''}
            onClick={() => run('save', () => savePerson(jobId, person.person, m?.matched ? m.best : undefined))}>
            {busy === 'save' ? 'Saving' : saveLabel}
          </button>
        </div>
        {error && <p className="error">{error}</p>}
        {!m && <p className="hint">Press Match to compare this person with everyone saved.</p>}
        {m && (
          <>
            <p className={`verdict ${m.matched ? 'kept' : 'none'}`}>
              {m.matched ? `Matched ${m.best_name ? `${m.best_name} (${m.best})` : m.best}`
                : m.top.length ? 'No match above the line' : 'Nobody saved yet to compare with'}
            </p>
            {m.top.map((t, i) => (
              <div className={`match-row ${i === 0 && m.matched ? 'win' : ''}`} key={t.subject}>
                <span className="match-name">{who(t)}</span>
                <div className="match-bar">
                  <div className="match-fill" style={{ width: `${clamp(t.score) * 100}%` }} />
                  <span className="match-line" style={{ left: `${clamp(line) * 100}%` }} />
                </div>
                <span className="mono">{t.score.toFixed(2)}</span>
              </div>
            ))}
            {best && Object.keys(best.sides).length > 0 && (
              <div className="eye-scores">
                {['right', 'left'].filter((s) => s in best.sides).map((s) => (
                  <div className="eye-score" key={s}>
                    <span>{s === 'right' ? 'Right eye' : 'Left eye'}</span>
                    <span className="mono">{best.sides[s].toFixed(2)}</span>
                  </div>
                ))}
              </div>
            )}
            <p className="match-meta">
              Checked against {m.saved} saved {m.saved === 1 ? 'person' : 'people'} at {new Date(m.at).toLocaleTimeString()}
            </p>
            {best && (
              <button className="btn-ghost btn-small" type="button"
                onClick={() => onCompare({ job: jobId, person: person.person }, best.subject)}>
                Compare side by side
              </button>
            )}
          </>
        )}
      </>
    )
  }

  return (
    <Panel title="Matching" icon={<LayersIcon size={22} />}
      right={
        <span className="line-box">
          <span className="hint">Match line</span>
          <span className="mono value">{matchLine !== undefined ? matchLine.toFixed(2) : '-'}</span>
        </span>
      }>
      {body}
    </Panel>
  )
}