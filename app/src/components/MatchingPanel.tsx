import { useEffect, useState } from 'react'
import {
  getComparison, listSubjects, matchPerson, nameSubject, savePerson, type Capture, type Comparison, type Person, type PersonRef,
} from '../api'
import type { JobView } from '../hooks/useJob'
import { personName, savedId, savedName, who } from '../utils/view'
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

const SIDES = [['right', 'Right eye'], ['left', 'Left eye']] as const
const clamp = (v: number) => Math.min(1, Math.max(0, v))
const firstOf = (caps: Capture[], side: string) => caps.find((c) => c.side === side)

export default function MatchingPanel({ jobId, view, person, matchLine, onPerson, onCompare }: Props) {
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [pair, setPair] = useState<{ key: string; data: Comparison } | null>(null)
  const line = matchLine ?? 0
  const m = person?.match
  const best = m?.top[0]
  const pid = person?.person
  const key = jobId && pid !== undefined && m && best ? `${jobId}:${pid}:${best.subject}:${m.at}` : ''
  const idOf = person ? savedId(person) : ''
  const nameOf = person ? savedName(person) : ''
  const [name, setName] = useState(nameOf)

  useEffect(() => {
    setName(nameOf)
  }, [idOf, nameOf])

  const saveName = async () => {
    if (!person || !idOf) return
    setBusy('name')
    setError('')
    try {
      await nameSubject(idOf, name)
      const clean = name.trim()
      onPerson(person.subject ? { ...person, name: clean } : { ...person, match: m ? { ...m, best_name: clean } : m })
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy('')
    }
  }

  // Loads the saved person's eye pictures for the side by side view.
  useEffect(() => {
    if (!key || !jobId || pid === undefined || !best) return
    let live = true
    listSubjects()
      .then((all) => {
        const src = all.find((s) => s.subject === best.subject)?.sources
          .find((x) => x.person !== null && !(x.job === jobId && x.person === pid))
        if (!src || src.person === null) return null
        return getComparison({ job: jobId, person: pid }, { job: src.job, person: src.person })
      })
      .then((data) => { if (live && data) setPair({ key, data }) })
      .catch(() => undefined)
    return () => { live = false }
  }, [key, jobId, pid, best])

  const shown = pair && pair.key === key ? pair.data : null

  const run = (kind: string, task: () => Promise<Person>) => {
    setBusy(kind)
    setError('')
    task().then(onPerson).catch((err: Error) => setError(err.message)).finally(() => setBusy(''))
  }

  let body
  if (!view.info || !jobId) {
    body = (
      <div className="match-empty">
        <EyeIcon size={36} />
        <strong>No matches yet</strong>
        <p>Upload a video, then press Match on a person.</p>
      </div>
    )
  } else if (view.status !== 'done' || !view.result) {
    body = <div className="match-empty"><p>Match and Save unlock when the video is done.</p></div>
  } else if (!person || !person.captures.length) {
    body = <div className="match-empty"><p>No usable eye for this person, so they can't be matched.</p></div>
  } else {
    const saveLabel = person.subject
      ? `Saved as ${who(person)}`
      : m?.matched && best ? `Save as ${who(best)}` : 'Save as new person'
    const other = best ? `${m?.matched ? 'Saved' : 'Closest'}: ${who(best)}` : 'Saved person'
    const waiting = !m ? 'Press Match' : !best ? 'Nobody saved' : shown ? 'None' : 'Loading'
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
        {m && (
          <p className={`verdict ${m.matched ? 'kept' : 'none'}`}>
            {m.matched ? `Matched ${m.best_name ? `${m.best_name} (${m.best})` : m.best}`
              : m.top.length ? 'No match above the line' : 'Nobody saved yet to compare with'}
          </p>
        )}
        {idOf && (
          <form className="id-row" onSubmit={(e) => { e.preventDefault(); saveName() }}>
            <span className="id-tag mono">{idOf}</span>
            <input aria-label={`Name of ${idOf}`} value={name} maxLength={80} placeholder="Add a name"
              onChange={(e) => setName(e.target.value)} />
            <button type="submit" className="btn-ghost btn-small" disabled={busy !== '' || name.trim() === nameOf}>
              {busy === 'name' ? 'Saving' : 'Save name'}
            </button>
          </form>
        )}
        <div className="pair">
          <div className="pair-head">
            <span>This video</span>
            <span />
            <span>{other}</span>
          </div>
          {SIDES.map(([side, label]) => {
            const a = firstOf(person.captures, side)
            const b = shown ? firstOf(shown.b.captures, side) : undefined
            const score = best ? (shown?.sides[side]?.score ?? best.sides[side]) : undefined
            return (
              <div className="pair-row" key={side}>
                <figure className="pair-eye">
                  {a ? <img src={a.image} alt={`${label}, this video`} /> : <span className="hint">None</span>}
                </figure>
                <div className={`pair-score ${side}`}>
                  <span>{label}</span>
                  <strong className={`mono ${score !== undefined && score >= line ? 'good' : ''}`}>
                    {score !== undefined ? score.toFixed(2) : '-'}
                  </strong>
                </div>
                <figure className="pair-eye">
                  {b ? <img src={b.image} alt={`${label}, ${other}`} /> : <span className="hint">{waiting}</span>}
                </figure>
              </div>
            )
          })}
        </div>
        {m && (
          <>
            {m.top.slice(0, 3).map((t, i) => (
              <div className={`match-row ${i === 0 && m.matched ? 'win' : ''}`} key={t.subject}>
                <span className="match-name">{who(t)}</span>
                <div className="match-bar">
                  <div className="match-fill" style={{ width: `${clamp(t.score) * 100}%` }} />
                  <span className="match-line" style={{ left: `${clamp(line) * 100}%` }} />
                </div>
                <span className="mono">{t.score.toFixed(2)}</span>
              </div>
            ))}
            <p className="match-meta">
              Checked against {m.saved} saved {m.saved === 1 ? 'person' : 'people'} at {new Date(m.at).toLocaleTimeString()}
            </p>
            {best && (
              <button className="btn-ghost btn-small" type="button"
                onClick={() => onCompare({ job: jobId, person: person.person }, best.subject)}>
                Open in Compare
              </button>
            )}
          </>
        )}
      </>
    )
  }

  return (
    <Panel title="Matching" icon={<LayersIcon size={18} />}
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