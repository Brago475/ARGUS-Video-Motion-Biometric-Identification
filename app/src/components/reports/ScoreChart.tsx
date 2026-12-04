import { useWidth } from '../../hooks/useWidth'
import type { Report } from '../../reportApi'
import { StarIcon } from '../icons'

type Props = { report: Report }

const BINS = 20
const H = 200
const L = 34
const R = 10
const T = 12
const B = 26

/** How every best match score is spread, with the match line marked. Hover a bar for its count. */
export default function ScoreChart({ report }: Props) {
  const [ref, w] = useWidth<HTMLDivElement>()
  const counts = Array.from({ length: BINS }, () => 0)
  for (const s of report.scores) counts[Math.min(BINS - 1, Math.max(0, Math.floor(s.score * BINS)))] += 1
  const top = Math.max(1, ...counts)
  const bw = (w - L - R) / BINS
  const x = (v: number) => L + v * (w - L - R)
  const y = (n: number) => T + (1 - n / top) * (H - T - B)
  const line = report.match_line

  return (
    <section className="panel rp-chart" aria-label="Match scores">
      <div className="panel-head">
        <h2><StarIcon size={18} />Match scores</h2>
        <span className="hint">{report.scores.length} people checked</span>
      </div>
      <div ref={ref} className="rp-plot">
        {!report.scores.length ? (
          <p className="hint">Scores show after videos are matched.</p>
        ) : (
          <svg width={w} height={H} role="img" aria-label={`Best match scores for ${report.scores.length} people`}>
            {[0, 0.5, 1].map((f) => (
              <g key={f}>
                <line x1={L} x2={w - R} y1={y(top * f)} y2={y(top * f)} className="rp-gridline" />
                <text x={L - 6} y={y(top * f) + 4} className="rp-axis" textAnchor="end">{Math.round(top * f)}</text>
              </g>
            ))}
            {counts.map((n, i) => (
              <rect key={i} x={x(i / BINS) + 1} y={y(n)} width={Math.max(1, bw - 2)} height={H - B - y(n)} rx={2}
                className={i / BINS >= line ? 'rp-bar good' : 'rp-bar'}>
                <title>{`${(i / BINS).toFixed(2)} to ${((i + 1) / BINS).toFixed(2)}: ${n} ${n === 1 ? 'person' : 'people'}`}</title>
              </rect>
            ))}
            <line x1={x(line)} x2={x(line)} y1={T - 4} y2={H - B} className="rp-line" />
            <text x={x(line) + 4} y={T + 6} className="rp-axis">match line {line.toFixed(2)}</text>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <text key={v} x={x(v)} y={H - 8} className="rp-axis" textAnchor={v === 0 ? 'start' : v === 1 ? 'end' : 'middle'}>{v.toFixed(2)}</text>
            ))}
          </svg>
        )}
      </div>
      <p className="hint">Green bars are at or above the match line: ARGUS calls those the same person.</p>
    </section>
  )
}