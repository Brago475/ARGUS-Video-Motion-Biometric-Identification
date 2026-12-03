import { useEffect, useState } from 'react'
import { listSubjects, type PersonRef, type Subject } from '../api'
import { who } from '../utils/view'
import { FolderIcon, LayersIcon } from './icons'

type Props = {
  tick: number
  current: PersonRef | null
  onCompare: (a: PersonRef, subject?: string) => void
  onLibrary: () => void
}

/** Everyone saved in the database that Match searches; one click compares them with the current person. */
export default function SavedPanel({ tick, current, onCompare, onLibrary }: Props) {
  const [list, setList] = useState<Subject[] | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    listSubjects().then((s) => { setList(s); setError('') }).catch((err: Error) => setError(err.message))
  }, [tick])

  return (
    <section className="panel saved" aria-label="Saved people">
      <div className="panel-head">
        <h2><LayersIcon size={18} />Saved people</h2>
        <span className="badge-count">{list?.length ?? 0}</span>
      </div>
      <p className="panel-sub">Everyone Match searches. Click one to compare with this video.</p>

      {error && <p className="error">{error}</p>}
      {list === null && !error && <p className="hint">Loading</p>}
      {list?.length === 0 && <p className="hint">No one saved yet. Use Save as new person after a video.</p>}
      {list && list.length > 0 && (
        <ul className="saved-list">
          {list.map((s) => (
            <li key={s.subject}>
              <button type="button" className="saved-item" disabled={!current}
                onClick={() => current && onCompare(current, s.subject)}>
                {s.eye ? <img src={s.eye} alt="" /> : <span className="saved-eye" />}
                <span className="saved-who">
                  <strong>{who(s)}</strong>
                  <span>{s.enrollments} saved {s.enrollments === 1 ? 'video' : 'videos'}, seen {s.seen.length}x</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}

      <button type="button" className="btn-ghost btn-small" onClick={onLibrary}><FolderIcon />Open library</button>
    </section>
  )
}