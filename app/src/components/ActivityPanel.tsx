import { useState, type RefObject } from 'react'
import type { JobView } from '../hooks/useJob'
import { shortNote } from '../utils/view'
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
const MAX_BARS = 40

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

  const n = Math.min(MAX_BARS, Math.max(1, Math.ceil(duration)))
  const bins = Array.from({ length: n }, () => ({ kept: 0, rejected: 0 }))
  for (const e of view.eyes) {
    if (!e.box) continue
    const i = Math.min(n - 1, Math.floor((e.t / (duration || 1)) * n))
    if (e.accepted) bins[i].kept += 1
    else bins[i].rejected += 1
  }
  const tallest = Math.max(1, ...bins.map((b) => b.kept + b.rejected))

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
        view.eyes.length ? (
          <div className="mini-chart">
            <span className="chart-title">Eye pictures over time, all people</span>
            <svg viewBox={`0 0 ${n * 10} 60`} preserveAspectRatio="none" role="img" aria-label="Kept and rejected eye pictures across the video">
              {bins.map((b, i) => {
                const hr = (b.rejected / tallest) * 56
                const hk = (b.kept / tallest) * 56
                return (
                  <g key={i}>
                    <rect x={i * 10 + 1} y={60 - hr - hk} width={8} height={hr} className="r" />
                    <rect x={i * 10 + 1} y={60 - hk} width={8} height={hk} className="k" />
                  </g>
                )
              })}
            </svg>
            <div className="chart-axis mono"><span>0 s</span><span>{duration.toFixed(1)} s</span></div>
          </div>
        ) : <p className="hint">Metrics appear while the video is processed.</p>
      )}
    </section>
  )
}