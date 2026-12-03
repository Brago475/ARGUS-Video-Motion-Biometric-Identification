import type { JobView } from '../hooks/useJob'
import OverTime from './OverTime'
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

export default function ProcessingPanel({ view, people }: Props) {
  const r = view.result
  const done = view.status === 'done' && r
  const detections = view.eyes.filter((e) => e.box)
  const duration = view.start?.video_s || r?.video_s || 0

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

      {detections.length > 0 && <OverTime eyes={view.eyes} duration={duration} />}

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