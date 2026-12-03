import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { ChartIcon } from './icons'

type Props = { view: JobView; person: number | null }
type Series = { label: string; cls: string; points: [number, number][]; value: string }

const W = 200
const H = 36
const BIN_S = 0.5

function median(values: number[]): number | null {
  if (!values.length) return null
  const s = [...values].sort((a, b) => a - b)
  return s[Math.floor(s.length / 2)]
}

function path(points: [number, number][], duration: number): string {
  if (points.length < 2 || !duration) return ''
  const ys = points.map((p) => p[1])
  const lo = Math.min(...ys)
  const hi = Math.max(...ys)
  const span = hi - lo || 1
  return points.map(([t, v], i) => {
    const x = (t / duration) * W
    const y = H - 3 - ((v - lo) / span) * (H - 6)
    return `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`
  }).join('')
}

export default function AnalysisPanel({ view, person }: Props) {
  const duration = view.start?.video_s || view.result?.video_s || 0
  const fps = view.start?.fps || view.result?.fps || 30
  const mine = person === null ? [] : view.eyes.filter((e) => e.person === person && e.box)

  const iris: [number, number][] = mine.filter((e) => e.iris).map((e) => [e.t, (e.iris as number[])[2]])

  const bins = new Map<number, { kept: number; all: number }>()
  for (const e of mine) {
    const k = Math.floor(e.t / BIN_S)
    const b = bins.get(k) ?? { kept: 0, all: 0 }
    b.all += 1
    if (e.accepted) b.kept += 1
    bins.set(k, b)
  }
  const kept: [number, number][] = [...bins.entries()].sort((a, b) => a[0] - b[0])
    .map(([k, b]) => [(k + 0.5) * BIN_S, b.kept / b.all])

  const motion: [number, number][] = []
  let prev: [number, number, number] | null = null
  for (const f of view.frames) {
    const p = f.people.find((x) => x.id === person)
    if (!p) continue
    const cx = (p.box[0] + p.box[2]) / 2
    const cy = (p.box[1] + p.box[3]) / 2
    if (prev && f.t > prev[0]) motion.push([f.t, Math.hypot(cx - prev[1], cy - prev[2]) / ((f.t - prev[0]) * fps)])
    prev = [f.t, cx, cy]
  }

  const keptRate = mine.length ? mine.filter((e) => e.accepted).length / mine.length : null
  const series: Series[] = [
    { label: 'Iris size', cls: 'a', points: iris, value: iris.length ? `${Math.round(median(iris.map((p) => p[1])) ?? 0)} px` : '-' },
    { label: 'Kept rate', cls: 'b', points: kept, value: keptRate !== null ? `${Math.round(keptRate * 100)}%` : '-' },
    { label: 'Motion', cls: 'c', points: motion, value: motion.length ? `${(median(motion.map((p) => p[1])) ?? 0).toFixed(1)} px/f` : '-' },
  ]

  return (
    <Panel title="Analysis" icon={<ChartIcon size={20} />} subtitle={person !== null ? `Trends for person ${person} across the video.` : undefined}>
      {person === null ? (
        <p className="hint">Trends appear once ARGUS tracks a person.</p>
      ) : (
        <ul className="spark-list">
          {series.map((s) => (
            <li key={s.label}>
              <span>{s.label}</span>
              <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`${s.label} over time`}>
                <path d={path(s.points, duration)} className={`spark ${s.cls}`} />
              </svg>
              <strong className={`mono spark-val ${s.cls}`}>{s.value}</strong>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  )
}