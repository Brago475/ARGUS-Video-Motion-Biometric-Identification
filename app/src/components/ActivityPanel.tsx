import { useState, type RefObject } from 'react'
import type { JobView } from '../hooks/useJob'
import { shortNote } from '../utils/view'
import OverTime from './OverTime'
import Timeline from './Timeline'
import '../styles/activity.css'

type Props = {
  view: JobView
  video: RefObject<HTMLVideoElement | null>
  person: number | null
  onPick: (id: number) => void
}

type Tab = 'timeline' | 'detections' | 'metrics'
const MAX_ROWS = 300

/** Timeline, the eye decisions for the chosen person, and eye pictures over time, as tabs. */
export default function ActivityPanel({ view, video, person, onPick }: Props) {
  const [tab, setTab] = useState<Tab>('timeline')
  const mine = view.eyes.filter((e) => e.person === person && e.box)
  const duration = view.start?.video_s || view.result?.video_s || 0

  const jump = (t: number) => {
    if (!video.current) return
    video.current.pause()
    video.current.currentTime = t
  }

  return (
    <section className="panel activity" aria-label="Timeline, detections and metrics">
      <div className="panel-head">
        <div className="seg-tabs" role="tablist" aria-label="View">
          {(['timeline', 'detections', 'metrics'] as Tab[]).map((t) => (
            <button key={t} type="button" role="tab" aria-selected={tab === t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>
              {t[0].toUpperCase() + t.slice(1)}{t === 'detections' && mine.length ? ` (${mine.length})` : ''}
            </button>
          ))}
        </div>
        {tab === 'timeline' && (
          <div className="legend">
            <span><i style={{ background: 'var(--person)', opacity: 0.5 }} />In view</span>
            <span><i style={{ background: 'var(--kept)', width: 3 }} />Eye kept</span>
            <span><i style={{ background: 'var(--rejected)', width: 3 }} />Eye rejected</span>
            <span><i style={{ background: '#fff', width: 8, transform: 'rotate(45deg)' }} />Best picture</span>
          </div>
        )}
      </div>

      {tab === 'timeline' && <Timeline view={view} video={video} person={person} onPick={onPick} />}

      {tab === 'detections' && (
        mine.length ? (
          <div className="det-list">
            <table>
              <thead><tr><th>Time</th><th>Eye</th><th>Result</th><th>Reason</th></tr></thead>
              <tbody>
                {mine.slice(-MAX_ROWS).map((e) => (
                  <tr key={e.n} onClick={() => jump(e.t)}>
                    <td className="mono">{e.t.toFixed(2)} s</td>
                    <td className={`det-side ${e.side}`}>{e.side}</td>
                    <td className={e.accepted ? 'good' : 'bad'}>{e.accepted ? 'kept' : 'rejected'}</td>
                    <td>{shortNote(e.note)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="hint">No eye decisions for this person yet.</p>
      )}

      {tab === 'metrics' && (
        view.eyes.length
          ? <OverTime eyes={view.eyes} duration={duration} title="Eye pictures over time, all people" />
          : <p className="hint">Metrics appear as the video plays.</p>
      )}
    </section>
  )
}