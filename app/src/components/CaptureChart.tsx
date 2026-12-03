import { useEffect, useRef, type KeyboardEvent, type RefObject } from 'react'
import type { Capture } from '../api'
import type { JobView } from '../hooks/useJob'
import type { Pick } from './EyeInspector'
import { StarIcon } from './icons'

type Props = {
  view: JobView
  person: number | null
  pick: Pick | null
  video: RefObject<HTMLVideoElement | null>
  onSelect: (p: Pick) => void
}

const W = 400
const H = 170
const L = 30
const R = 12
const T = 18
const B = 20
const GRADE: Record<string, number> = { high: 0.9, medium: 0.6, low: 0.3 }

const quality = (c: Capture) => Math.min(1, Math.max(0, c.score ?? GRADE[c.grade] ?? 0.3))

/** Every kept eye picture across the video by time and quality, with the best of each eye marked. */
export default function CaptureChart({ view, person, pick, video, onSelect }: Props) {
  const head = useRef<SVGLineElement>(null)
  const duration = view.start?.video_s || view.result?.video_s || 0
  const caps = view.result?.people.find((p) => p.person === person)?.captures ?? []
  const x = (t: number) => L + (duration ? Math.min(1, t / duration) : 0) * (W - L - R)
  const y = (q: number) => T + (1 - q) * (H - T - B)

  useEffect(() => {
    let handle = 0
    const loop = () => {
      handle = requestAnimationFrame(loop)
      const t = video.current?.currentTime ?? 0
      const px = String(L + (duration ? Math.min(1, t / duration) : 0) * (W - L - R))
      head.current?.setAttribute('x1', px)
      head.current?.setAttribute('x2', px)
    }
    handle = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(handle)
  }, [duration, video])

  const points = caps.map((c) => ({ c, rank: caps.filter((o) => o.side === c.side).indexOf(c), q: quality(c) }))
  const choose = (side: string, rank: number) => person !== null && onSelect({ person, side, rank })
  const onKey = (e: KeyboardEvent, side: string, rank: number) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      choose(side, rank)
    }
  }
  const summary = (side: string) => {
    const mine = points.filter((p) => p.c.side === side)
    const best = mine.find((p) => p.rank === 0)
    return best ? `${mine.length} kept, best at ${best.c.t.toFixed(2)} s` : 'none yet'
  }

  return (
    <section className="panel quality" aria-label="Capture quality">
      <div className="panel-head">
        <h2><StarIcon size={18} />Capture quality</h2>
        <div className="legend">
          <span><i style={{ background: 'var(--right)', borderRadius: '50%', width: 8 }} />Right</span>
          <span><i style={{ background: 'var(--left)', borderRadius: '50%', width: 8 }} />Left</span>
          <span><i style={{ background: '#fff', width: 8, transform: 'rotate(45deg)' }} />Best</span>
        </div>
      </div>

      {!points.length ? (
        <p className="hint">Each kept eye picture shows here with its time, as the video plays.</p>
      ) : (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Quality of each kept eye picture over time">
            <g className="q-grid">
              {[0, 0.5, 1].map((q) => <line key={q} x1={L} x2={W - R} y1={y(q)} y2={y(q)} />)}
            </g>
            <text className="q-axis" x={2} y={y(1) + 3}>1.0</text>
            <text className="q-axis" x={2} y={y(0.5) + 3}>0.5</text>
            <text className="q-axis" x={2} y={y(0) + 3}>0.0</text>
            <text className="q-axis" x={L} y={H - 4}>0 s</text>
            <text className="q-axis" x={W - R} y={H - 4} textAnchor="end">{duration.toFixed(1)} s</text>
            <line ref={head} className="q-head" x1={L} x2={L} y1={T - 6} y2={H - B} />
            {points.map(({ c, rank, q }) => {
              const cx = x(c.t)
              const cy = y(q)
              const on = pick?.person === person && pick.side === c.side && pick.rank === rank
              const label = `${c.side} eye, ${c.t.toFixed(2)} s, frame ${c.frame}, quality ${q.toFixed(2)}`
              return (
                <g key={`${c.side}-${rank}`} className={`q-pt ${on ? 'on' : ''}`} role="button" tabIndex={0} aria-label={label}
                  onClick={() => choose(c.side, rank)} onKeyDown={(e) => onKey(e, c.side, rank)}>
                  <title>{label}</title>
                  {rank === 0 ? (
                    <>
                      <rect x={cx - 6} y={cy - 6} width={12} height={12} className="q-best-mark" transform={`rotate(45 ${cx} ${cy})`} />
                      <text className={`q-best ${c.side}`} x={cx} y={cy - 10} textAnchor="middle">{c.t.toFixed(2)} s, F {c.frame}</text>
                    </>
                  ) : (
                    <>
                      <circle cx={cx} cy={cy} r={5} className={`q-dot ${c.side}`} />
                      <text className="q-label" x={cx} y={cy + 15} textAnchor="middle">{c.t.toFixed(1)} s</text>
                    </>
                  )}
                </g>
              )
            })}
          </svg>
          <div className="q-sum mono">
            <span>Right: {summary('right')}</span>
            <span>Left: {summary('left')}</span>
          </div>
        </>
      )}
    </section>
  )
}