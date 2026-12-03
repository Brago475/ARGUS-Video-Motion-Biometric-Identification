import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { ChartIcon, CheckIcon, ClockIcon } from './icons'

type Props = { view: JobView; people: number[] }

const STAGES: [string, string][] = [
  ['read', 'Read the video'],
  ['track', 'Track people'],
  ['eyes', 'Find eyes'],
  ['check', 'Check eyes and iris'],
  ['embed', 'Eye fingerprints'],
]
const MAX_BARS = 40

export default function ProcessingPanel({ view, people }: Props) {
  const r = view.result
  const done = view.status === 'done' && r
  const detections = view.eyes.filter((e) => e.box)
  const duration = view.start?.video_s || r?.video_s || 0

  const n = Math.min(MAX_BARS, Math.max(1, Math.ceil(duration)))
  const bins = Array.from({ length: n }, () => ({ kept: 0, rejected: 0 }))
  for (const e of detections) {
    const i = Math.min(n - 1, Math.floor((e.t / (duration || 1)) * n))
    if (e.accepted) bins[i].kept += 1
    else bins[i].rejected += 1
  }
  const tallest = Math.max(1, ...bins.map((b) => b.kept + b.rejected))

  const status = view.status === 'done' ? ['ok', 'Processed'] : view.status === 'running' ? ['wait', 'Processing']
    : view.status === 'queued' ? ['wait', 'Waiting'] : ['idle', 'Idle']

  return (
    <Panel title="Processing metrics" icon={<ChartIcon size={20} />} subtitle="How the video was processed, step by step."
      right={<span className="pill"><span className={`dot ${status[0]}`} />{status[1]}</span>}>
      <div className="metric-tiles">
        <div className="metric"><span>Processing time</span><strong>{done ? `${r.processing_s.toFixed(1)} s` : '-'}</strong></div>
        <div className="metric"><span>Frames analyzed</span><strong>{r ? r.frames : view.frames.length}</strong></div>
        <div className="metric"><span>Eye detections</span><strong>{detections.length}</strong></div>
        <div className="metric"><span>People</span><strong>{people.length}</strong></div>
      </div>

      {detections.length > 0 && (
        <div className="mini-chart">
          <span className="chart-title">Eye pictures over time</span>
          <svg viewBox={`0 0 ${n * 10} 60`} preserveAspectRatio="none" role="img"
            aria-label="Kept and rejected eye pictures across the video">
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
          <div className="legend"><span><i style={{ background: 'var(--kept)' }} />Kept</span><span><i style={{ background: 'var(--line-strong)' }} />Rejected</span></div>
        </div>
      )}

      <strong className="sub-head">Pipeline</strong>
      <ul className="check-rows">
        {STAGES.map(([key, label]) => {
          const s = r?.seconds[key]
          return (
            <li key={key}>
              <span className={`check-icon ${done ? 'pass' : 'wait'}`}>{done ? <CheckIcon size={13} /> : <ClockIcon size={13} />}</span>
              <span>{label}</span>
              <span className="val mono">{s !== undefined ? `${s.toFixed(2)} s` : '-'}</span>
            </li>
          )
        })}
      </ul>
      {done && r.processing_s > 0 && (
        <p className="match-meta">{(r.video_s / r.processing_s).toFixed(2)}x real time on {(r.device ?? 'cpu').toUpperCase()}</p>
      )}
    </Panel>
  )
}