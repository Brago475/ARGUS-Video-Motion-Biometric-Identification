import { useWidth } from '../../hooks/useWidth'
import type { Report } from '../../reportApi'
import { ClockIcon } from '../icons'

type Props = { report: Report }

const H = 200
const L = 34
const R = 12
const T = 12
const B = 26
const MAX_LABELS = 8

/** Processing speed of each upload in order, against real time. Hover a point for the video. */
export default function SpeedChart({ report }: Props) {
  const [ref, w] = useWidth<HTMLDivElement>()
  const rows = report.videos.filter((v) => v.speed !== null)
  const top = Math.max(1.2, ...rows.map((v) => v.speed as number)) * 1.1
  const x = (i: number) => L + (rows.length > 1 ? i / (rows.length - 1) : 0.5) * (w - L - R)
  const y = (s: number) => T + (1 - s / top) * (H - T - B)
  const path = rows.map((v, i) => `${i ? 'L' : 'M'}${x(i)} ${y(v.speed as number)}`).join('')
  const every = Math.max(1, Math.ceil(rows.length / MAX_LABELS))

  return (
    <section className="panel rp-chart" aria-label="Processing speed">
      <div className="panel-head">
        <h2><ClockIcon size={18} />Processing speed</h2>
        <span className="hint">{report.totals.speed !== null ? `${report.totals.speed.toFixed(2)}x overall` : ''}</span>
      </div>
      <div ref={ref} className="rp-plot">
        {!rows.length ? (
          <p className="hint">Speed shows after a video is processed.</p>
        ) : (
          <svg width={w} height={H} role="img" aria-label={`Processing speed for ${rows.length} videos`}>
            {[0, top / 2, top].map((v) => (
              <g key={v}>
                <line x1={L} x2={w - R} y1={y(v)} y2={y(v)} className="rp-gridline" />
                <text x={L - 6} y={y(v) + 4} className="rp-axis" textAnchor="end">{v.toFixed(1)}x</text>
              </g>
            ))}
            <line x1={L} x2={w - R} y1={y(1)} y2={y(1)} className="rp-line" />
            <text x={w - R} y={y(1) - 5} className="rp-axis" textAnchor="end">real time</text>
            <path d={path} className="rp-path" />
            {rows.map((v, i) => (
              <circle key={v.id} cx={x(i)} cy={y(v.speed as number)} r={4} className="rp-dot">
                <title>{`${v.code}, ${v.title}: ${v.video_s.toFixed(1)} s of video in ${v.processing_s.toFixed(1)} s, ${(v.speed as number).toFixed(2)}x`}</title>
              </circle>
            ))}
            {rows.map((v, i) => (i % every === 0 || i === rows.length - 1) && (
              <text key={v.id} x={x(i)} y={H - 8} className="rp-axis" textAnchor="middle">{v.code}</text>
            ))}
          </svg>
        )}
      </div>
      <p className="hint">Above 1.0x the server processes video faster than it plays. Running on the CPU.</p>
    </section>
  )
}