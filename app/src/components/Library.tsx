import { useEffect, useState } from 'react'
import { listJobs, type JobInfo } from '../api'
import { CloseIcon } from './icons'

type Props = { onPick: (id: string) => void; onClose: () => void }

export default function Library({ onPick, onClose }: Props) {
  const [jobs, setJobs] = useState<JobInfo[] | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    listJobs().then(setJobs).catch((err: Error) => setError(err.message))
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="backdrop" onClick={onClose}>
      <div className="dialog" role="dialog" aria-modal="true" aria-label="Video library" onClick={(e) => e.stopPropagation()}>
        <div className="panel-head">
          <h2>Video library</h2>
          <button className="icon-btn" type="button" aria-label="Close" onClick={onClose}><CloseIcon /></button>
        </div>
        {error && <p className="error">{error}</p>}
        {jobs === null && !error && <p className="hint">Loading</p>}
        {jobs?.length === 0 && <p className="hint">No videos yet</p>}
        {jobs && jobs.length > 0 && (
          <ul className="job-list">
            {jobs.map((job) => (
              <li key={job.id}>
                <button type="button" className="job" onClick={() => onPick(job.id)}>
                  <span>{job.filename}</span>
                  <span className="hint">{new Date(job.created).toLocaleString()}, {job.status}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}