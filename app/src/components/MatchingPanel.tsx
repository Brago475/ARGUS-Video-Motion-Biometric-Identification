import { useEffect, useState } from 'react'
import { listSubjects, matchPerson, savePerson, type Person, type PersonRef, type Subject } from '../api'
import type { JobView } from '../hooks/useJob'
import { personName, who } from '../utils/view'
import Panel from './Panel'
import { CheckIcon, ChevronIcon, InfoIcon, LayersIcon } from './icons'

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
  const [subjects, setSubjects] = useState<Subject[]>([])
  const line = matchLine ?? 0
  const stamp = `${person?.match?.at ?? ''}:${person?.subject ?? ''}`

  useEffect(() => {
    listSubjects().then(setSubjects).catch(() => setSubjects([]))
  }, [stamp])

  const bySubject = new Map(subjects.map((s) => [s.subject, s]))
  const run = (kind: string, task: () => Promise<Person>) => {
    setBusy(kind)
    setError('')
    task().then(onPerson).catch((err: Error) => setError(err.message)).finally(() => setBusy(''))
  }

  const lineBox = (
    <span className="line-box">
      <span className="hint">Match line</span>
      <span className="mono value">{matchLine !== undefined ? matchLine.toFixed(2) : '-'}</span>
    </span>
  )

  if (!view.info || !jobId) {
    return (
      <Panel title="Match results" icon={<LayersIcon size={20} />} right={lineBox}>
        <p className="hint">Upload a video, then match a person against the {subjects.length} people saved.</p>
      </Panel>
    )
  }
  if (view.status !== 'done' || !view.result) {
    return (
      <Panel title="Match results" icon={<LayersIcon size={20} />} right={lineBox}>
        <p className="hint">Matching unlocks when the video is done.</p>
      </Panel>
    )
  }
  if (!person || !person.captures.length) {
    return (
      <Panel title="Match results" icon={<LayersIcon size={20} />} right={lineBox}>
        <p className="hint">No usable eye for this person, so they can't be matched.</p>
      </Panel>
    )
  }

  const m = person.match
  const best = m?.top[0]
  const second = m?.top[1]
  const ref: PersonRef = { job: jobId, person: person.person }
  const bestName = m?.matched ? (m.best_name ? `${m.best_name} (${m.best})` : m.best) : ''
  const saveLabel = person.subject ? `Saved as ${who(person)}` : m?.matched ? `Save as ${bestName}` : 'Save as new person'

  return (
    <Panel title="Match results" icon={<LayersIcon size={20} />} right={lineBox}>
      {!m && (
        <div className="match-banner idle"><InfoIcon size={18} /><span>Not matched yet. Press Match to check {personName(person)} against {subjects.length} saved {subjects.length === 1 ? 'person' : 'people'}.</span></div>
      )}
      {m?.matched && best && (
        <button type="button" className="match-banner ok" onClick={() => onCompare(ref, m.best)}>
          <span className="banner-icon"><CheckIcon size={16} /></span>
          <span className="banner-text">Matched: {bestName}</span>
          <span className="mono banner-score">{best.score.toFixed(2)}</span>
          <ChevronIcon size={18} />
        </button>
      )}
      {m && !m.matched && (
        <div className="match-banner none"><InfoIcon size={18} />
          <span>{best ? `No match above the line. Closest is ${who(best)} at ${best.score.toFixed(2)}.` : 'Nobody saved yet to compare with.'}</span>
        </div>
      )}

      <div className="match-actions">
        <button className="btn-primary btn-small" type="button" disabled={busy !== ''}
          onClick={() => run('match', () => matchPerson(jobId, person.person))}>
          {busy === 'match' ? 'Matching' : m ? 'Match again' : `Match ${personName(person)}`}
        </button>
        <button className="btn-ghost btn-small" type="button" disabled={busy !== '' || person.subject !== ''}
          onClick={() => run('save', () => savePerson(jobId, person.person, m?.matched ? m.best : undefined))}>
          {busy === 'save' ? 'Saving' : saveLabel}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      {m && m.top.length > 0 && (
        <>
          {best && (
            <p className="match-meta">
              {Math.abs(best.score - line).toFixed(2)} {best.score >= line ? 'above' : 'below'} the match line
              {second ? `, ${(best.score - second.score).toFixed(2)} ahead of the next closest` : ''}.
            </p>
          )}
          <span className="sub-head">Top matches</span>
          <ul className="match-list">
            {m.top.map((t, i) => {
              const s = bySubject.get(t.subject)
              return (
                <li key={t.subject}>
                  <button type="button" className={`match-item ${i === 0 && m.matched ? 'win' : ''}`} onClick={() => onCompare(ref, t.subject)}>
                    {s?.eye ? <img src={s.eye} alt="" /> : <span className="thumb-empty" />}
                    <span className="match-who">
                      <strong>{who(t)}</strong>
                      <span>Seen in {s?.seen.length ?? 0} {s?.seen.length === 1 ? 'upload' : 'uploads'}</span>
                    </span>
                    <span className="match-bar">
                      <span className="match-fill" style={{ width: `${clamp(t.score) * 100}%` }} />
                      <span className="match-line" style={{ left: `${clamp(line) * 100}%` }} />
                    </span>
                    <span className="mono match-score">{t.score.toFixed(2)}</span>
                  </button>
                </li>
              )
            })}
          </ul>
          {best && Object.keys(best.sides).length > 0 && (
            <div className="eye-scores">
              {['right', 'left'].filter((s) => s in best.sides).map((s) => (
                <div className="eye-score" key={s}>
                  <span className={`side-name ${s}`}>{s === 'right' ? 'Right eye' : 'Left eye'}</span>
                  <span className="mono">{best.sides[s].toFixed(2)}</span>
                </div>
              ))}
            </div>
          )}
          <p className="match-meta">Checked against {m.saved} saved at {new Date(m.at).toLocaleTimeString()}.</p>
        </>
      )}
    </Panel>
  )
}