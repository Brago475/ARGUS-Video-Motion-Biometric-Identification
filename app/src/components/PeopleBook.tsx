import { useEffect, useState } from 'react'
import { listSubjects, type PersonRef, type SavedEye, type Subject } from '../api'
import { firstSource } from '../utils/compare'
import { SwapIcon, UserIcon } from './icons'
import '../styles/videos.css'
import '../styles/people.css'

type Props = {
  onOpen: (job: string) => void
  onCompare: (a: PersonRef, subject?: string) => void
}

const SIDES = [['right', 'Best right eye'], ['left', 'Best left eye']] as const
const TONES: Record<string, string> = { high: 'good', medium: 'mid' }

function Eye({ eye, label }: { eye?: SavedEye; label: string }) {
  return (
    <div className="pb-eye">
      <div className="pb-eye-head">
        <strong>{label}</strong>
        {eye && <span className={`pb-grade ${TONES[eye.grade] ?? 'low'}`}>{eye.grade.toUpperCase()}</span>}
      </div>
      <div className="pb-eye-pic">
        {eye ? (
          <>
            <img src={eye.image} alt={label} />
            {eye.iris && <img className="pb-iris" src={eye.iris} alt={`${label}, iris map`} />}
          </>
        ) : <span className="hint">No picture of this eye</span>}
      </div>
      {eye && (
        <div className="pb-facts">
          <span>Iris <b className="mono">{eye.iris_px ?? '-'} px</b></span>
          <span>Sharpness <b className="mono">{eye.sharpness ?? '-'}</b></span>
        </div>
      )}
    </div>
  )
}

/** Every saved person: their face, their best right and left eye, and every video they were saved or matched in. */
export default function PeopleBook({ onOpen, onCompare }: Props) {
  const [list, setList] = useState<Subject[] | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<string | null>(null)

  useEffect(() => {
    listSubjects().then(setList).catch((err: Error) => setError(err.message))
  }, [])

  const current = list?.find((s) => s.subject === picked) ?? list?.[0] ?? null
  const origin = current?.seen.find((s) => s.saved)
  const source = current ? firstSource(current) : null
  const gone = !!current && !current.sources.length

  return (
    <div className="lib-people">
      <section className="panel people-list" aria-label="Saved people">
        <h2 className="lib-title">Saved people{list ? ` (${list.length})` : ''}</h2>
        {error && <p className="error">{error}</p>}
        {list === null && !error && <p className="hint">Loading</p>}
        {list?.length === 0 && <p className="hint">No one saved yet. Everyone new in an upload is saved automatically.</p>}
        <ul className="people-ul">
          {list?.map((s) => (
            <li key={s.subject}>
              <button type="button" className={`pb-row ${s.subject === current?.subject ? 'on' : ''}`} onClick={() => setPicked(s.subject)}>
                {s.face ? <img className="pb-thumb" src={s.face} alt="" /> : <span className="pb-thumb pb-none"><UserIcon size={22} /></span>}
                <span className="pb-who">
                  <strong className="mono">{s.subject}</strong>
                  <span className="hint">
                    {s.sources.length ? `${s.enrollments} saved ${s.enrollments === 1 ? 'video' : 'videos'}` : 'Saved video was deleted'}
                  </span>
                </span>
                <span className="hint mono">seen {s.seen.length}x</span>
              </button>
            </li>
          ))}
        </ul>
      </section>

      <section className="panel person-detail" aria-label="Person details">
        {!current ? (
          <p className="hint">Pick a person to see where they were found.</p>
        ) : (
          <div className="pb-detail">
            <div className="pb-head">
              <span className="pb-id mono">{current.subject}</span>
              <span className="hint">
                {gone
                  ? 'The video this person was saved from was deleted'
                  : origin ? `Saved ${new Date(origin.created).toLocaleDateString()} from ${origin.code}, ${origin.title}` : 'Saved person'}
              </span>
              <span className="pb-grow" />
              <button type="button" className="btn-ghost btn-small" disabled={!source} onClick={() => source && onCompare(source)}>
                <SwapIcon size={14} />Compare with a video
              </button>
            </div>

            <div className="pb-body">
              <figure className="pb-face">
                <div className="pb-face-pic">
                  {current.face
                    ? <img src={current.face} alt={`Face of ${current.subject}`} />
                    : <span className="pb-none"><UserIcon size={40} /></span>}
                </div>
                <figcaption className="hint">{current.face ? 'Saved face' : gone ? 'Saved video was deleted' : 'No face picture yet'}</figcaption>
              </figure>
              {SIDES.map(([side, label]) => <Eye key={side} eye={current.best?.[side]} label={label} />)}
            </div>

            <div className="sg-title">
              <strong>Seen in</strong>
              <span className="hint">Every video this person was saved or matched in, oldest first.</span>
            </div>
            {!current.seen.length ? (
              <p className="hint">Not seen in any video yet.</p>
            ) : (
              <ol className="trail">
                {current.seen.map((s) => (
                  <li key={`${s.job}-${s.person}`} className={s.saved ? 'saved' : 'matched'}>
                    <span className="hint mono">{new Date(s.created).toLocaleString()}</span>
                    <span className="trail-place">
                      <span className="trail-file">{s.location || 'No location'}</span>
                      <span className="hint">{s.code}, {s.title}</span>
                    </span>
                    <span className="mono trail-score">{s.score !== null ? s.score.toFixed(2) : '-'}</span>
                    <span className="pill trail-kind">{s.saved ? 'Saved here' : 'Matched'}</span>
                    <button type="button" className="btn-ghost btn-small" onClick={() => onOpen(s.job)}>Open</button>
                  </li>
                ))}
              </ol>
            )}
          </div>
        )}
      </section>
    </div>
  )
}