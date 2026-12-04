import { useEffect, useState } from 'react'
import { listSubjects, type PersonRef, type Subject } from '../api'
import { firstSource } from '../utils/compare'
import { who } from '../utils/view'
import { SwapIcon } from './icons'
import '../styles/videos.css'

type Props = {
  onOpen: (job: string) => void
  onCompare: (a: PersonRef, subject?: string) => void
}

/** Every saved person: their eye, their ID, and every video they were saved or matched in. */
export default function PeopleBook({ onOpen, onCompare }: Props) {
  const [list, setList] = useState<Subject[] | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<string | null>(null)

  const load = () => listSubjects().then(setList).catch((err: Error) => setError(err.message))

  useEffect(() => {
    load()
  }, [])

  const current = list?.find((s) => s.subject === picked) ?? list?.[0] ?? null

  const origin = current?.seen.find((s) => s.saved)
  const source = current ? firstSource(current) : null

  return (
    <div className="lib-people">
      <section className="panel people-list" aria-label="Saved people">
        <h2 className="lib-title">Saved people</h2>
        {error && <p className="error">{error}</p>}
        {list === null && !error && <p className="hint">Loading</p>}
        {list?.length === 0 && <p className="hint">No one saved yet. Everyone new in an upload is saved automatically.</p>}
        <ul className="people-ul">
          {list?.map((s) => (
            <li key={s.subject}>
              <button type="button" className={`person-row ${s.subject === current?.subject ? 'on' : ''}`} onClick={() => setPicked(s.subject)}>
                {s.eye ? <img src={s.eye} alt="" /> : <span className="saved-eye" />}
                <span className="saved-who">
                  <strong>{who(s)}</strong>
                  <span>{s.enrollments} saved {s.enrollments === 1 ? 'video' : 'videos'}</span>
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
          <>
            <div className="pd-head">
              <div className="pd-eye">{current.eye ? <img src={current.eye} alt={`${who(current)}, saved eye`} /> : <span className="hint">No picture</span>}</div>
              <div className="pd-info">
                <strong className="mono">{current.subject}</strong>
                <span className="hint">
                  {origin ? `Saved ${new Date(origin.created).toLocaleDateString()} from ${origin.code}, ${origin.title}` : 'Saved person'}
                </span>
              </div>
              <button type="button" className="btn-ghost btn-small" disabled={!source} onClick={() => source && onCompare(source)}>
                <SwapIcon size={14} />Compare with a video
              </button>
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
            <p className="hint">Removing a person or a video is done by hand on the server, not from the app.</p>
          </>
        )}
      </section>
    </div>
  )
}