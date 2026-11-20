import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { LayersIcon } from './icons'

const PER_FRAME: [string, string][] = [
  ['track', 'Tracking people'],
  ['eyes', 'Finding eyes'],
  ['check', 'Checking eyes and iris'],
  ['read', 'Reading the video'],
]
const ONCE: [string, string][] = [
  ['embed', 'Eye fingerprints'],
  ['match', 'Matching'],
]

export default function SpeedPanel({ view }: { view: JobView }) {
  const r = view.result
  if (!r) {
    return (
      <Panel title="Time per step" icon={<LayersIcon size={22} />}>
        <p className="hint">{view.status === 'idle' ? 'Shown after a video is processed.' : 'Measuring while it runs.'}</p>
      </Panel>
    )
  }

  const frames = Math.max(r.frames, 1)
  const perFrame = PER_FRAME.map(([key, label]) => [label, (1000 * (r.seconds[key] ?? 0)) / frames] as const)
  const widest = Math.max(...perFrame.map(([, ms]) => ms), 1)
  const speed = r.processing_s ? r.video_s / r.processing_s : 0

  return (
    <Panel title="Time per step" icon={<LayersIcon size={22} />} right={<span className="hint">{r.frames} frames</span>}>
      <ul className="speed">
        {perFrame.map(([label, ms]) => (
          <li key={label}>
            <span>{label}</span>
            <div className="speed-bar"><div style={{ width: `${(ms / widest) * 100}%` }} /></div>
            <span className="mono">{ms.toFixed(1)} ms</span>
          </li>
        ))}
      </ul>
      <ul className="reasons">
        {ONCE.map(([key, label]) => (
          <li key={key}><span>{label}</span><span className="mono">{(1000 * (r.seconds[key] ?? 0)).toFixed(0)} ms</span></li>
        ))}
        <li><span>Total</span><span className="mono">{r.processing_s.toFixed(1)} s for {r.video_s.toFixed(1)} s of video</span></li>
        <li><span>Speed</span><span className="mono">{speed.toFixed(2)}x real time</span></li>
      </ul>
    </Panel>
  )
}