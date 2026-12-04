import { useEffect, useState } from 'react'
import { deleteVideo, listJobs, updateVideo, type JobInfo, type JobStatus } from '../api'
import { CameraIcon, UsersIcon } from './icons'
import { clock } from '../utils/view'
import '../styles/videos.css'

type Props = { onOpen: (job: string) => void }
type Filter = 'all' | 'done' | 'working' | 'failed'

const FILTERS: [Filter, string][] = [['all', 'All'], ['done', 'Done'], ['working', 'Processing'], ['failed', 'Failed']]
const GROUP: Record<JobStatus, Filter> = { done: 'done', running: 'working', queued: 'working', failed: 'failed', cancelled: 'failed' }
const LABEL: Record<JobStatus, string> = { done: 'Done', running: 'Processing', queued: 'Waiting', failed: 'Failed', cancelled: 'Cancelled' }
const DOT: Record<JobStatus, string> = { done: 'ok', running: 'wait', queued: 'wait', failed: 'off', cancelled: 'idle' }
const MAX_IDS = 2
const WHEN: Intl.DateTimeFormatOptions = { month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit' }

const when = (iso: string) => new Date(iso).toLocaleString('en-US', WHEN)

type CardProps = { job: JobInfo; onOpen: (job: string) => void; onChange: (info: JobInfo) => void; onDeleted: (id: string) => void }

/** One video: first frame, ID in the corner, editable name and location, and the saved IDs found in it. */
function VideoCard({ job, onOpen, onChange, onDeleted }: CardProps) {
  const [length, setLength] = useState<number | null>(null)
  const [editing, setEditing] = useState(false)
  const [title, setTitle] = useState(job.title)
  const [location, setLocation] = useState(job.location)
  const [error, setError] = useState('')
  const [confirming, setConfirming] = useState(false)
  const people = job.people
  const finished = job.status !== 'running' && job.status !== 'queued'

  const remove = async () => {
    try {
      await deleteVideo(job.id)
      onDeleted(job.id)
    } catch (err) {
      setError((err as Error).message)
      setConfirming(false)
    }
  }

  const cancel = () => {
    setEditing(false)
    setTitle(job.title)
    setLocation(job.location)
    setError('')
  }

  const save = async () => {
    try {
      onChange(await updateVideo(job.id, { title, location }))
      setEditing(false)
      setError('')
    } catch (err) {
      setError((err as Error).message)
    }
  }

  return (
    <article className="vid-card">
      <button type="button" className="vid-thumb" aria-label={`Open ${job.code}, ${job.title}, in the Workspace`} onClick={() => onOpen(job.id)}>
        <video src={`/api/jobs/${job.id}/video#t=0.5`} muted playsInline preload="metadata" tabIndex={-1} aria-hidden="true"
          onLoadedMetadata={(e) => setLength(e.currentTarget.duration)} />
        <span className="vid-status"><span className={`dot ${DOT[job.status]}`} />{LABEL[job.status]}</span>
        <span className="vid-code mono">{job.code}</span>
        {length !== null && <span className="vid-len mono">{clock(length)}</span>}
      </button>

      {editing ? (
        <form className="vid-edit" onSubmit={(e) => { e.preventDefault(); save() }}>
          <label>Name<input value={title} maxLength={120} autoFocus onChange={(e) => setTitle(e.target.value)} /></label>
          <label>Location<input value={location} maxLength={80} placeholder="Building A door" onChange={(e) => setLocation(e.target.value)} /></label>
          {error && <span className="vid-error">{error}</span>}
          <div className="vid-edit-actions">
            <button type="submit" className="btn-primary btn-small">Save</button>
            <button type="button" className="btn-ghost btn-small" onClick={cancel}>Cancel</button>
          </div>
        </form>
      ) : (
        <div className="vid-body">
          <div className="vid-title-row">
            <strong className="vid-name" title={job.filename}>{job.title}</strong>
            <button type="button" className="vid-edit-btn" aria-label={`Edit name and location of ${job.code}`} onClick={() => setEditing(true)}>Edit</button>
            <button type="button" className="vid-edit-btn danger" aria-label={`Delete ${job.code}`} disabled={!finished}
              onClick={() => setConfirming(true)}>Delete</button>
          </div>
          {confirming && (
            <div className="vid-confirm" role="alert">
              <span>Delete {job.code}? Saved IDs stay.</span>
              <button type="button" className="btn-danger btn-small" onClick={remove}>Delete</button>
              <button type="button" className="btn-ghost btn-small" onClick={() => setConfirming(false)}>Keep</button>
            </div>
          )}
          <div className="vid-meta">
            <span className={`vid-loc ${job.location ? '' : 'none'}`}><CameraIcon size={13} />{job.location || 'No location'}</span>
            <span className="hint">{when(job.created)}</span>
          </div>
          {job.status === 'done' && people && (
            <div className="vid-people">
              <span className="vid-count" title={`${people.with_eyes} with usable eyes`}>
                <UsersIcon size={13} />{people.tracked} {people.tracked === 1 ? 'person' : 'people'}
              </span>
              {people.ids.slice(0, MAX_IDS).map((p) => (
                <span key={p.subject} className={`vid-id ${p.saved ? 'saved' : ''}`} title={p.saved ? 'Saved from this video' : 'Matched'}>
                  {p.subject}
                </span>
              ))}
              {people.ids.length > MAX_IDS && <span className="vid-id more">+{people.ids.length - MAX_IDS}</span>}
              {!people.ids.length && <span className="hint">No saved IDs</span>}
            </div>
          )}
          {job.status === 'done' && job.eye_data === false && <span className="vid-old">No eye data, can't be matched or compared</span>}
          {(error || job.error) && <span className="vid-error">{error || job.error}</span>}
        </div>
      )}
    </article>
  )
}

/** Every upload, newest first, with search by video, person ID, name, file or location and a status filter. */
export default function VideoGrid({ onOpen }: Props) {
  const [jobs, setJobs] = useState<JobInfo[] | null>(null)
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const [bulk, setBulk] = useState<'idle' | 'confirm' | 'working'>('idle')

  useEffect(() => {
    listJobs().then(setJobs).catch((err: Error) => setError(err.message))
  }, [])

  const q = query.trim().toLowerCase()
  const shown = (jobs ?? []).filter((j) =>
    (filter === 'all' || GROUP[j.status] === filter)
    && [j.code, j.title, j.filename, j.location, ...(j.people?.ids ?? []).flatMap((p) => [p.subject, p.name])]
      .some((v) => v.toLowerCase().includes(q)))

  const onChange = (info: JobInfo) => setJobs((list) => list?.map((j) => (j.id === info.id ? { ...j, ...info } : j)) ?? null)
  const onDeleted = (id: string) => setJobs((list) => list?.filter((j) => j.id !== id) ?? null)
  const old = (jobs ?? []).filter((j) => j.status === 'done' && j.eye_data === false)

  const removeOld = async () => {
    setBulk('working')
    for (const j of old) {
      try {
        await deleteVideo(j.id)
        onDeleted(j.id)
      } catch (err) {
        setError(`${j.code}: ${(err as Error).message}`)
      }
    }
    setBulk('idle')
  }

  return (
    <div className="lib-videos">
      <div className="lib-tools">
        <label className="sr-only" htmlFor="vid-search">Search videos</label>
        <input id="vid-search" className="lib-search" placeholder="Search by video, person ID, name, file or location" value={query}
          onChange={(e) => setQuery(e.target.value)} />
        <div className="person-tabs" role="group" aria-label="Status">
          {FILTERS.map(([key, label]) => (
            <button key={key} type="button" className={`tab ${filter === key ? 'on' : ''}`} aria-pressed={filter === key} onClick={() => setFilter(key)}>
              {label}
            </button>
          ))}
        </div>
        <span className="hint lib-count">{shown.length} of {jobs?.length ?? 0}, newest first</span>
      </div>

      {old.length > 0 && (
        <div className="vid-banner">
          <span>
            <strong>{old.length} {old.length === 1 ? 'video has' : 'videos have'} no eye data.</strong>{' '}
            They were processed before eye data was saved, so they can't be matched or compared.
          </span>
          {bulk === 'confirm' ? (
            <>
              <button type="button" className="btn-danger btn-small" onClick={removeOld}>Delete {old.length}</button>
              <button type="button" className="btn-ghost btn-small" onClick={() => setBulk('idle')}>Keep</button>
            </>
          ) : (
            <button type="button" className="btn-ghost btn-small" disabled={bulk === 'working'} onClick={() => setBulk('confirm')}>
              {bulk === 'working' ? 'Deleting' : 'Delete them'}
            </button>
          )}
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {jobs === null && !error && <p className="hint">Loading</p>}
      {jobs !== null && !shown.length && <p className="hint">No videos match.</p>}
      <div className="vid-grid">
        {shown.map((j) => <VideoCard key={j.id} job={j} onOpen={onOpen} onChange={onChange} onDeleted={onDeleted} />)}
      </div>
      <p className="hint">Click a video to open it in the Workspace. Deleted videos are moved to the deleted folder on the server, not erased.</p>
    </div>
  )
}