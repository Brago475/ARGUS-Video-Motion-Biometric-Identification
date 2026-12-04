import { useEffect, useState } from 'react'
import { listJobs, type JobInfo, type JobStatus } from '../api'
import { clock } from '../utils/view'

type Props = { onOpen: (job: string) => void }
type Filter = 'all' | 'done' | 'working' | 'failed'

const FILTERS: [Filter, string][] = [['all', 'All'], ['done', 'Done'], ['working', 'Processing'], ['failed', 'Failed']]
const GROUP: Record<JobStatus, Filter> = { done: 'done', running: 'working', queued: 'working', failed: 'failed', cancelled: 'failed' }
const LABEL: Record<JobStatus, string> = { done: 'Done', running: 'Processing', queued: 'Waiting', failed: 'Failed', cancelled: 'Cancelled' }
const DOT: Record<JobStatus, string> = { done: 'ok', running: 'wait', queued: 'wait', failed: 'off', cancelled: 'idle' }

/** One card per video with its first frame. */
function VideoCard({ job, onOpen }: { job: JobInfo; onOpen: (job: string) => void }) {
  const [length, setLength] = useState<number | null>(null)
  return (
    <button type="button" className="vid-card" onClick={() => onOpen(job.id)}>
      <span className="vid-thumb">
        <video src={`/api/jobs/${job.id}/video#t=0.5`} muted playsInline preload="metadata" tabIndex={-1} aria-hidden="true"
          onLoadedMetadata={(e) => setLength(e.currentTarget.duration)} />
        <span className="vid-status"><span className={`dot ${DOT[job.status]}`} />{LABEL[job.status]}</span>
        {length !== null && <span className="vid-len mono">{clock(length)}</span>}
      </span>
      <strong className="vid-name">{job.filename}</strong>
      <span className="hint mono">{new Date(job.created).toLocaleString()}</span>
      {job.error && <span className="vid-error">{job.error}</span>}
    </button>
  )
}

/** Every upload, newest first, with search by file name and a status filter. */
export default function VideoGrid({ onOpen }: Props) {
  const [jobs, setJobs] = useState<JobInfo[] | null>(null)
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')

  useEffect(() => {
    listJobs().then(setJobs).catch((err: Error) => setError(err.message))
  }, [])

  const shown = (jobs ?? []).filter((j) =>
    (filter === 'all' || GROUP[j.status] === filter) && j.filename.toLowerCase().includes(query.trim().toLowerCase()))

  return (
    <div className="lib-videos">
      <div className="lib-tools">
        <label className="sr-only" htmlFor="vid-search">Search videos</label>
        <input id="vid-search" className="lib-search" placeholder="Search by file name" value={query} onChange={(e) => setQuery(e.target.value)} />
        <div className="person-tabs" role="group" aria-label="Status">
          {FILTERS.map(([key, label]) => (
            <button key={key} type="button" className={`tab ${filter === key ? 'on' : ''}`} aria-pressed={filter === key} onClick={() => setFilter(key)}>
              {label}
            </button>
          ))}
        </div>
        <span className="hint lib-count">{shown.length} of {jobs?.length ?? 0}, newest first</span>
      </div>

      {error && <p className="error">{error}</p>}
      {jobs === null && !error && <p className="hint">Loading</p>}
      {jobs !== null && !shown.length && <p className="hint">No videos match.</p>}
      <div className="vid-grid">
        {shown.map((j) => <VideoCard key={j.id} job={j} onOpen={onOpen} />)}
      </div>
      <p className="hint">Click a video to open it in the Workspace. Nothing is deleted from here.</p>
    </div>
  )
}