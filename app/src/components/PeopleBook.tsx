import { useEffect, useState } from 'react'
import { listSubjects, nameSubject, type PersonRef, type Subject } from '../api'
import { firstSource } from '../utils/compare'
import { who } from '../utils/view'
import { SwapIcon } from './icons'
import '../styles/videos.css'

type Props = {
  onOpen: (job: string) => void
  onCompare: (a: PersonRef, subject?: string) => void
  onSaved: () => void
}

/** Every saved person: their eye, an editable name, and every video they were saved or matched in. */
export default function PeopleBook({ onOpen, onCompare, onSaved }: Props) {
  const [list, setList] = useState<Subject[] | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [note, setNote] = useState('')

  const load = () => listSubjects().then(setList).catch((err: Error) => setError(err.message))

  useEffect(() => {
    load()
  }, [])

  const current = list?.find((s) => s.subject === picked) ?? list?.[0] ?? null

  useEffect(() => {
    setName(current?.name ?? '')
    setNote('')
  }, [current?.subject, current?.name])

  const saveName = async () => {
    if (!current) return
    try {
      await nameSubject(current.subject, name)
      setNote('Name saved')
      await load()
      onSaved()
    } catch (err) {
      setNote((err as Error).message)
    }
  }

  const origin = current?.seen.find((s) => s.saved)
  const source = current ? firstSource(current) : null

  return (
    <div className="lib-people">
      <section className="panel people-list" aria-label="Saved people">
        <h2 className="lib-title">Saved people</h2>
        {error && <p className="error">{error}</p>}
        {list === null && !error && <p className="hint">Loading</p>}
        {list?.length === 0 && <p className="hint">No one saved yet. Use Save as new person in the Workspace, or Auto ID when uploading.</p>}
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
                <span className="hint">
                  {current.subject}{origin ? `, saved ${new Date(origin.created).toLocaleDateString()} from ${origin.code}, ${origin.title}` : ''}
                </span>
                <div className="pd-name">
                  <label htmlFor="pd-name" className="hint">Name</label>
                  <input id="pd-name" value={name} placeholder="Add a name" onChange={(e) => setName(e.target.value)}
                    onKeyDown={(e) => { if (e.key === 'Enter') saveName() }} />
                  <button type="button" className="btn-primary btn-small" disabled={name.trim() === (current.name ?? '')} onClick={saveName}>Save name</button>
                </div>
                {note && <span className="hint">{note}</span>}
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