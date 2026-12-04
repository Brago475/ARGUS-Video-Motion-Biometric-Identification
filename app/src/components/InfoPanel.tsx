import { useEffect, useState } from 'react'
import { updateVideo, type JobInfo } from '../api'
import type { JobView } from '../hooks/useJob'
import { clock } from '../utils/view'
import Panel from './Panel'
import { FileIcon } from './icons'
import '../styles/videos.css'

type Props = { view: JobView; people: number[]; onInfo: (info: JobInfo) => void }

/** The video's ID, name, location and basic details; name and location can be edited, the ID never changes. */
export default function InfoPanel({ view, people, onInfo }: Props) {
  const info = view.info
  const [editing, setEditing] = useState(false)
  const [title, setTitle] = useState('')
  const [location, setLocation] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    setEditing(false)
    setTitle(info?.title ?? '')
    setLocation(info?.location ?? '')
    setError('')
  }, [info?.id, info?.title, info?.location])

  if (!info) {
    return (
      <Panel title="Video metadata" icon={<FileIcon size={20} />} subtitle="Details of the uploaded video.">
        <p className="hint">Appears after upload.</p>
      </Panel>
    )
  }

  const r = view.result
  const size = view.start?.size ?? r?.size ?? view.frames[0]?.size
  const fps = view.start?.fps ?? r?.fps
  const length = view.start?.video_s ?? r?.full_video_s ?? r?.video_s

  const save = async () => {
    try {
      onInfo(await updateVideo(info.id, { title, location }))
      setEditing(false)
      setError('')
    } catch (err) {
      setError((err as Error).message)
    }
  }

  return (
    <Panel title="Video metadata" icon={<FileIcon size={20} />} right={<span className="badge-count mono">{info.code}</span>}>
      <div className="meta">
        <div className="meta-thumb">
          <video src={`/api/jobs/${info.id}/video#t=0.5`} preload="metadata" muted playsInline aria-hidden="true" />
          {length !== undefined && <span className="meta-dur mono">{clock(length)}</span>}
        </div>
        <div className="meta-body">
          {editing ? (
            <form className="vid-edit" onSubmit={(e) => { e.preventDefault(); save() }}>
              <label>Name<input value={title} maxLength={120} autoFocus onChange={(e) => setTitle(e.target.value)} /></label>
              <label>Location<input value={location} maxLength={80} placeholder="Building A door" onChange={(e) => setLocation(e.target.value)} /></label>
              {error && <span className="vid-error">{error}</span>}
              <div className="vid-edit-actions">
                <button type="submit" className="btn-primary btn-small">Save</button>
                <button type="button" className="btn-ghost btn-small" onClick={() => setEditing(false)}>Cancel</button>
              </div>
            </form>
          ) : (
            <>
              <div className="vid-title-row">
                <strong className="file-name" title={info.filename}>{info.title}</strong>
                <button type="button" className="vid-edit-btn" aria-label={`Edit name and location of ${info.code}`} onClick={() => setEditing(true)}>Edit</button>
              </div>
              <dl className="info-list">
                <dt>Location</dt><dd>{info.location || '-'}</dd>
                <dt>Duration</dt><dd>{length !== undefined ? `${length.toFixed(1)} s` : '-'}</dd>
                <dt>Resolution</dt><dd>{size ? `${size[0]} x ${size[1]}` : '-'}</dd>
                <dt>Frame rate</dt><dd>{fps ? `${fps} fps` : '-'}</dd>
                <dt>People</dt><dd>{people.length}</dd>
              </dl>
            </>
          )}
        </div>
      </div>
      {info.auto && <p className="hint">Auto ID was on for this upload.</p>}
      {r?.stopped_early && <p className="check-note">Stopped early at {r.video_s.toFixed(1)} s.</p>}
    </Panel>
  )
}