import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { ChartIcon } from './icons'

type Props = { view: JobView; person: number | null }

function median(values: number[]): number | null {
  if (!values.length) return null
  const s = [...values].sort((a, b) => a - b)
  return s[Math.floor(s.length / 2)]
}

export default function QualityPanel({ view, person }: Props) {
  if (person === null) {
    return (
      <Panel title="Quality summary" icon={<ChartIcon size={20} />}>
        <p className="hint">Appears once ARGUS tracks a person.</p>
      </Panel>
    )
  }
  const mine = view.eyes.filter((e) => e.person === person)
  const checked = new Set(mine.map((e) => e.t)).size
  const faceTimes = new Set(mine.filter((e) => e.face).map((e) => e.t))
  const sides = new Map<number, Set<string>>()
  for (const e of mine) {
    if (!e.box) continue
    const s = sides.get(e.t) ?? new Set<string>()
    s.add(e.side)
    sides.set(e.t, s)
  }
  const both = [...sides.values()].filter((s) => s.has('right') && s.has('left')).length
  const detections = mine.filter((e) => e.box)
  const kept = detections.filter((e) => e.accepted).length
  const caps = view.result?.people.find((p) => p.person === person)?.captures ?? []
  const sharp = median(caps.map((c) => c.sharpness).filter((v): v is number => v !== undefined))
  const iris = median(mine.filter((e) => e.accepted && e.iris).map((e) => (e.iris as number[])[2]))

  const bars: [string, number | null][] = [
    ['Face found', checked ? faceTimes.size / checked : null],
    ['Both eyes found', checked ? both / checked : null],
    ['Pictures kept', detections.length ? kept / detections.length : null],
  ]

  return (
    <Panel title="Quality summary" icon={<ChartIcon size={20} />} subtitle={`Person ${person}, over the frames ARGUS checked.`}>
      <ul className="bar-list">
        {bars.map(([label, v]) => (
          <li key={label}>
            <span>{label}</span>
            <span className="bar"><span style={{ width: `${(v ?? 0) * 100}%` }} /></span>
            <span className="mono">{v !== null ? `${Math.round(v * 100)}%` : '-'}</span>
          </li>
        ))}
      </ul>
      <dl className="info-list">
        <dt>Median sharpness (kept)</dt><dd>{sharp !== null ? sharp.toFixed(1) : '-'}</dd>
        <dt>Median iris in video</dt><dd>{iris !== null ? `${Math.round(iris)} px` : '-'}</dd>
      </dl>
    </Panel>
  )
}