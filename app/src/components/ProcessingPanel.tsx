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
const R = 44
const C = 2 * Math.PI * R

export default function ProcessingPanel({ view, people }: Props) {
  const r = view.result
  const done = view.status === 'done' && !!r
  const last = view.frames[view.frames.length - 1]
  const total = view.start?.video_s || r?.video_s || 0
  const progress = done ? 1 : total && last ? Math.min(1, last.t / total) : 0
  const label = done ? 'Processed' : view.status === 'queued' ? 'Waiting' : view.status === 'running' ? 'Processing' : 'Idle'

  return (
    <Panel title="Processing metrics" icon={<ChartIcon size={20} />}>
      <div className="proc">
        <svg viewBox="0 0 110 110" className="ring" role="img" aria-label={`${Math.round(progress * 100)} percent ${label}`}>
          <circle cx="55" cy="55" r={R} className="ring-bg" />
          <circle cx="55" cy="55" r={R} className="ring-fg" strokeDasharray={`${C * progress} ${C}`} transform="rotate(-90 55 55)" />
          <text x="55" y="56" textAnchor="middle" className="ring-num">{Math.round(progress * 100)}%</text>
          <text x="55" y="72" textAnchor="middle" className="ring-label">{label}</text>
        </svg>
        <dl className="info-list">
          <dt>Processing time</dt><dd>{done ? `${r.processing_s.toFixed(1)} s` : '-'}</dd>
          <dt>Frames analyzed</dt><dd>{r ? r.frames : view.frames.length}</dd>
          <dt>Eye detections</dt><dd>{view.eyes.filter((e) => e.box).length}</dd>
          <dt>People</dt><dd>{people.length}</dd>
        </dl>
      </div>
      <details className="steps">
        <summary>Time per step</summary>
        <ul className="check-rows">
          {STAGES.map(([key, name]) => {
            const s = r?.seconds[key]
            return (
              <li key={key}>
                <span className={`check-icon ${done ? 'pass' : 'wait'}`}>{done ? <CheckIcon size={13} /> : <ClockIcon size={13} />}</span>
                <span>{name}</span>
                <span className="val mono">{s !== undefined ? `${s.toFixed(2)} s` : '-'}</span>
              </li>
            )
          })}
        </ul>
        {done && r.processing_s > 0 && (
          <p className="match-meta">{(r.video_s / r.processing_s).toFixed(2)}x real time on {(r.device ?? 'cpu').toUpperCase()}</p>
        )}
      </details>
    </Panel>
  )
}