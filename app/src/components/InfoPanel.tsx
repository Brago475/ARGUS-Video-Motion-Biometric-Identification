import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { VideoIcon } from './icons'

type Props = { view: JobView; people: number[] }

export default function InfoPanel({ view, people }: Props) {
  if (!view.info) {
    return (
      <Panel title="Video" icon={<VideoIcon size={22} />}>
        <p className="hint">Video details appear after upload.</p>
      </Panel>
    )
  }
  const r = view.result
  const size = view.start?.size ?? r?.size ?? view.frames[0]?.size
  const fps = view.start?.fps ?? r?.fps
  const length = view.start?.video_s ?? r?.full_video_s ?? r?.video_s
  const withEyes = r ? r.people.filter((p) => p.captures.length).length : null

  return (
    <Panel title="Video" icon={<VideoIcon size={22} />}>
      <span className="file-name">{view.info.filename}</span>
      <dl className="info-list">
        <dt>Length</dt><dd>{length !== undefined ? `${length.toFixed(1)} s` : '-'}</dd>
        <dt>Size</dt><dd>{size ? `${size[0]} x ${size[1]}` : '-'}</dd>
        <dt>Frame rate</dt><dd>{fps ? `${fps} fps` : '-'}</dd>
        <dt>Frames checked</dt><dd>{r ? r.frames : view.frames.length}</dd>
        <dt>People tracked</dt><dd>{people.length}</dd>
        <dt>With usable eyes</dt><dd>{withEyes ?? '-'}</dd>
      </dl>
      {r?.stopped_early && <p className="check-note">Stopped early at {r.video_s.toFixed(1)} s.</p>}
    </Panel>
  )
}