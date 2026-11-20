import type { JobView, ViewStatus } from '../hooks/useJob'
import Panel from './Panel'
import { PlayOutlineIcon } from './icons'

const STATUS: Record<ViewStatus, string> = {
  idle: 'Idle', queued: 'Waiting', running: 'Processing', done: 'Done', failed: 'Failed',
}

export default function MiniPlayer({ view }: { view: JobView }) {
  const last = view.frames[view.frames.length - 1]
  const kept = view.eyes.filter((e) => e.accepted && e.image)
  const latest = kept[kept.length - 1]
  const total = view.start?.video_s ?? 0
  const progress = view.status === 'done' ? 1 : total && last ? Math.min(1, last.t / total) : 0
  const dot = view.status === 'failed' ? 'off' : view.status === 'idle' ? 'idle' : 'ok'
  const note = view.status === 'done' && view.result
    ? `Done in ${view.result.processing_s.toFixed(1)} s`
    : view.status === 'running' && last ? `${last.t.toFixed(1)} of ${total.toFixed(1)} s`
    : view.status === 'failed' ? view.error : ''

  return (
    <Panel title="Mini player" icon={<PlayOutlineIcon size={22} />}
      right={<span className="pill"><span className={`dot ${dot}`} />{STATUS[view.status]}</span>}>
      <div className="mini">
        <div className="mini-view">
          {latest ? (
            <>
              <img src={latest.image} alt={`Latest kept ${latest.side} eye, person ${latest.person}`} />
              <span className="side-tag">{latest.side} eye, person {latest.person}</span>
            </>
          ) : (
            <span>{view.status === 'idle' ? 'Waiting for a video' : 'Looking for eyes'}</span>
          )}
        </div>
        <dl className="mini-stats">
          <div><dt>Frame</dt><dd className="mono">{last ? last.index : '-'}</dd></div>
          <div><dt>People</dt><dd className="mono">{last ? last.people.length : '-'}</dd></div>
          <div><dt>Eyes</dt><dd className="mono">{view.status === 'idle' ? '-' : kept.length}</dd></div>
        </dl>
      </div>
      {view.status !== 'idle' && (
        <div className="mini-foot">
          <div className="mini-progress"><div style={{ width: `${progress * 100}%` }} /></div>
          <span className="hint">{note}</span>
        </div>
      )}
    </Panel>
  )
}