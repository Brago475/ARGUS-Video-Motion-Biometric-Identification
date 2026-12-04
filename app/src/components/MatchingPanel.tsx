import { useEffect, useState } from 'react'
import {
  getJob, listSubjects, matchPerson, savePerson, type Capture, type Person, type PersonRef,
} from '../api'
import type { JobView } from '../hooks/useJob'
import { pid } from '../utils/view'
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
const OTHERS = 3
const clamp = (v: number) => Math.min(1, Math.max(0, v))
const firstOf = (caps: Capture[], side: string) => caps.find((c) => c.side === side)

/** Who this person is, the saved ID they match best, their eyes next to that ID's eyes, and the next closest IDs. */
export default function MatchingPanel({ jobId, view, person, matchLine, onPerson, onCompare }: Props) {
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [pics, setPics] = useState<{ key: string; caps: Capture[] } | null>(null)
  const [failed, setFailed] = useState('')
  const line = matchLine ?? 0
  const m = person?.match
  const best = m?.top[0]
  const p = person?.person
  const key = jobId && p !== undefined && m && best ? `${jobId}:${p}:${best.subject}:${m.at}` : ''

  // Loads the best match's eye pictures from the first of its saved videos that has any. Scores come from the match itself.
  useEffect(() => {
    if (!key || !jobId || p === undefined || !best) return
    let live = true
    const load = async () => {
      const all = await listSubjects()
      const sources = (all.find((s) => s.subject === best.subject)?.sources ?? [])
        .filter((x) => x.person !== null && !(x.job === jobId && x.person === p))
      for (const src of sources) {
        const detail = await getJob(src.job).catch(() => null)
        const caps = detail?.result?.people.find((x) => x.person === src.person)?.captures ?? []
        if (caps.length) {
          if (live) setPics({ key, caps })
          return
        }
      }
      if (live) setFailed(key)
    }
    load().catch(() => { if (live) setFailed(key) })
    return () => { live = false }
  }, [key, jobId, p, best])

  const shown = pics && pics.key === key ? pics.caps : null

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
        <p>Upload a video. Everyone in it is matched when it is done.</p>
      </div>
    )
  } else if (view.status !== 'done' || !view.result) {
    body = <div className="match-empty"><p>Matching runs when the video is done.</p></div>
  } else if (!person || !person.captures.length) {
    body = <div className="match-empty"><p>No usable eye for this person, so they can't be matched.</p></div>
  } else {
    const twice = !!person.subject && !!m?.matched && m.best !== person.subject
    const waiting = shown ? 'No picture of this eye' : failed === key ? 'Saved before pictures were kept' : 'Loading'
    body = (
      <>
        <div className="mt-card">
          <span className="hint">This person</span>
          <div className="mt-line">
            <strong className="mono">{pid(person.person)}</strong>
            {person.subject ? (
              <>
                <span className="id-tag mono">{person.subject}</span>
                <span className="hint">saved from this video</span>
              </>
            ) : m?.matched ? (
              <>
                <span className="id-tag mono">{m.best}</span>
                <span className="hint">recognized</span>
              </>
            ) : (
              <span className="hint">{m ? 'not recognized, not saved' : 'not matched yet'}</span>
            )}
          </div>
        </div>

        {m && (
          <div className="mt-card">
            <span className="hint">Best match, click an ID to compare</span>
            {best ? (
              <>
                <div className="mt-line">
                  <button type="button" className={`id-tag id-link mono ${m.matched ? '' : 'dim'}`}
                    title={`Compare with ${best.subject}`} onClick={() => onCompare({ job: jobId, person: person.person }, best.subject)}>
                    {best.subject}
                  </button>
                  <strong className={`mono ${m.matched ? 'good' : ''}`}>{best.score.toFixed(2)}</strong>
                  <span className={`verdict-pill ${m.matched ? 'good' : ''}`}>
                    {m.matched ? 'Same person' : best.decidable === false ? 'Too small to decide' : 'Below the line'}
                  </span>
                </div>
                {best.decidable === false && (
                  <span className="hint">
                    Irises {m.iris_px ?? '-'} px here and {best.iris_px ?? '-'} px saved; {m.decide_px ?? 10} px needed to decide.
                  </span>
                )}
              </>
            ) : (
              <span className="hint">Nobody saved yet to compare with.</span>
            )}
            {twice && (
              <p className="check-note">
                This person is saved as {person.subject} and also matches {m.best}. They are likely the same person saved twice.
              </p>
            )}
          </div>
        )}

        {error && <p className="error">{error}</p>}

        {best && (
          <div className="pair">
            <div className="pair-head">
              <span>This video</span>
              <span />
              <span>{best.subject}</span>
            </div>
            {SIDES.map(([side, label]) => {
              const a = firstOf(person.captures, side)
              const b = shown ? firstOf(shown, side) : undefined
              const score = best.sides[side]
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
                    {b ? <img src={b.image} alt={`${label}, ${best.subject}`} /> : <span className="hint">{waiting}</span>}
                  </figure>
                </div>
              )
            })}
          </div>
        )}

        {m && m.top.length > 1 && (
          <>
            <span className="hint">Next closest</span>
            {m.top.slice(1, 1 + OTHERS).map((t) => (
              <div className="match-row" key={t.subject}>
                <button type="button" className="match-name id-link mono" title={`Compare with ${t.subject}`}
                  onClick={() => onCompare({ job: jobId, person: person.person }, t.subject)}>
                  {t.subject}
                </button>
                <div className="match-bar">
                  <div className="match-fill" style={{ width: `${clamp(t.score) * 100}%` }} />
                  <span className="match-line" style={{ left: `${clamp(line) * 100}%` }} />
                </div>
                <span className="mono">{t.score.toFixed(2)}</span>
              </div>
            ))}
          </>
        )}

        <div className="match-actions">
          <button className="btn-primary btn-small" type="button" disabled={busy !== ''}
            onClick={() => run('match', () => matchPerson(jobId, person.person))}>
            {busy === 'match' ? 'Matching' : m ? 'Match again' : 'Match'}
          </button>
          {person.subject ? (
            <button className="btn-ghost btn-small" type="button" disabled={!best}
              onClick={() => best && onCompare({ job: jobId, person: person.person }, best.subject)}>
              Open in Compare
            </button>
          ) : (
            <button className="btn-ghost btn-small" type="button" disabled={busy !== ''}
              onClick={() => run('save', () => savePerson(jobId, person.person, m?.matched ? m.best : undefined))}>
              {busy === 'save' ? 'Saving' : m?.matched ? `Add to ${m.best}` : 'Save as new person'}
            </button>
          )}
        </div>
        {m && <p className="match-meta">Checked against {m.saved} saved {m.saved === 1 ? 'person' : 'people'} at {new Date(m.at).toLocaleTimeString()}</p>}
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