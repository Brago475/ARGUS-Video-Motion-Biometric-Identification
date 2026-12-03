import { useState } from 'react'
import { cancelJob } from '../api'
import type { JobView, ViewStatus } from '../hooks/useJob'

const STATUS: Record<ViewStatus, string> = {
  idle: 'Idle', queued: 'Waiting', running: 'Processing', done: 'Done', failed: 'Failed', cancelled: 'Cancelled',
}

type Props = { view: JobView }

/** Slim status bar for the open video: state, progress, and stop. */
export default function JobStatus({ view }: Props) {
  const [cancelling, setCancelling] = useState(false)
  if (view.status === 'idle') return null

  const id = view.info?.id
  const busy = view.status === 'queued' || view.status === 'running'
  const last = view.frames[view.frames.length - 1]
  const total = view.start?.video_s ?? 0
  const progress = view.status === 'done' ? 1 : total && last ? Math.min(1, last.t / total) : 0
  const dot = view.status === 'failed' || view.status === 'cancelled' ? 'off'
    : view.status === 'queued' ? 'wait' : 'ok'

  let note = ''
  if (view.status === 'queued') {
    const ahead = view.info?.ahead ?? 0
    note = ahead ? `${ahead} ${ahead === 1 ? 'video' : 'videos'} ahead` : 'Starting'
  } else if (view.status === 'running') {
    note = last ? `${last.t.toFixed(1)} of ${total.toFixed(1)} s` : 'Starting'
  } else if (view.status === 'done' && view.result) {
    note = view.result.stopped_early
      ? `Stopped at ${view.result.video_s.toFixed(1)} s`
      : `Done in ${view.result.processing_s.toFixed(1)} s`
  } else if (view.status === 'failed') {
    note = view.error
  } else if (view.status === 'cancelled') {
    note = 'Cancelled before it started'
  }

  const cancel = () => {
    if (!id) return
    setCancelling(true)
    cancelJob(id).catch(() => undefined).finally(() => setCancelling(false))
  }

  return (
    <section className="job-status" aria-label="Processing status">
      <span className="pill"><span className={`dot ${dot}`} />{STATUS[view.status]}</span>
      <div className="mini-progress"><div style={{ width: `${progress * 100}%` }} /></div>
      <span className="hint">{note}</span>
      {busy && (
        <button className="btn-ghost btn-small" type="button" disabled={cancelling} onClick={cancel}>
          {cancelling ? 'Stopping' : view.status === 'queued' ? 'Cancel' : 'Stop'}
        </button>
      )}
    </section>
  )
}