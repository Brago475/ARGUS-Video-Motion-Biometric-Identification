import type { EyeEvent } from '../api'
import '../styles/overtime.css'

type Props = { eyes: EyeEvent[]; duration: number; title?: string }

const W = 400
const H = 80
const MAX_BINS = 40

/** Kept and rejected eye pictures across the video as two lines. */
export default function OverTime({ eyes, duration, title = 'Eye pictures over time' }: Props) {
  const n = Math.min(MAX_BINS, Math.max(2, Math.ceil(duration * 2)))
  const bins = Array.from({ length: n }, () => ({ kept: 0, rejected: 0 }))
  for (const e of eyes) {
    if (!e.box) continue
    const i = Math.min(n - 1, Math.floor((e.t / (duration || 1)) * n))
    if (e.accepted) bins[i].kept += 1
    else bins[i].rejected += 1
  }
  const top = Math.max(1, ...bins.map((b) => Math.max(b.kept, b.rejected)))
  const line = (key: 'kept' | 'rejected') =>
    bins.map((b, i) => `${((i + 0.5) / n) * W},${H - 3 - (b[key] / top) * (H - 8)}`).join(' ')

  return (
    <div className="over-time">
      <span className="chart-title">{title}</span>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="Kept and rejected eye pictures across the video">
        <line className="ot-base" x1={0} x2={W} y1={H - 1} y2={H - 1} />
        <polyline className="ot-line rejected" points={line('rejected')} />
        <polyline className="ot-line kept" points={line('kept')} />
      </svg>
      <div className="chart-axis mono"><span>0 s</span><span>{duration.toFixed(1)} s</span></div>
      <div className="legend">
        <span><i className="ot-key kept" />Kept</span>
        <span><i className="ot-key rejected" />Rejected</span>
      </div>
    </div>
  )
}