import Panel from './Panel'
import { PlayOutlineIcon } from './icons'

export default function MiniPlayer() {
  return (
    <Panel title="Mini player" icon={<PlayOutlineIcon size={22} />}
      right={<span className="pill"><span className="dot idle" />Idle</span>}>
      <div className="mini">
        <div className="mini-view">Waiting for a video</div>
        <dl className="mini-stats">
          <div><dt>Frame</dt><dd className="mono">-</dd></div>
          <div><dt>People</dt><dd className="mono">-</dd></div>
          <div><dt>Eyes</dt><dd className="mono">-</dd></div>
        </dl>
      </div>
    </Panel>
  )
}