import type { JobView } from '../hooks/useJob'
import { clock } from '../utils/view'
import Panel from './Panel'
import { FileIcon } from './icons'

type Props = { view: JobView; people: number[] }

export default function InfoPanel({ view, people }: Props) {
  if (!view.info) {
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

  return (
    <Panel title="Video metadata" icon={<FileIcon size={20} />}>
      <div className="meta">
        <div className="meta-thumb">
          <video src={`/api/jobs/${view.info.id}/video#t=0.5`} preload="metadata" muted playsInline aria-hidden="true" />
          {length !== undefined && <span className="meta-dur mono">{clock(length)}</span>}
        </div>
        <div className="meta-body">
          <strong className="file-name">{view.info.filename}</strong>
          <dl className="info-list">
            <dt>Duration</dt><dd>{length !== undefined ? `${length.toFixed(1)} s` : '-'}</dd>
            <dt>Resolution</dt><dd>{size ? `${size[0]} x ${size[1]}` : '-'}</dd>
            <dt>Frame rate</dt><dd>{fps ? `${fps} fps` : '-'}</dd>
            <dt>People</dt><dd>{people.length}</dd>
          </dl>
        </div>
      </div>
      {r?.stopped_early && <p className="check-note">Stopped early at {r.video_s.toFixed(1)} s.</p>}
    </Panel>
  )
}