import { useEffect, useRef, useState, type KeyboardEvent, type RefObject } from 'react'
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

type Tip = { x: number; y: number; side: string; best: boolean; time: string; frame: number; q: string }

const L = 34
const R = 14
const T = 14
const B = 22
const GRADE: Record<string, number> = { high: 0.9, medium: 0.6, low: 0.3 }

const quality = (c: Capture) => Math.min(1, Math.max(0, c.score ?? GRADE[c.grade] ?? 0.3))

/** Every kept eye picture across the video by time and quality, with the best of each eye marked. Details show on hover. */
export default function CaptureChart({ view, person, pick, video, onSelect }: Props) {
  const area = useRef<HTMLDivElement>(null)
  const head = useRef<SVGLineElement>(null)
  const [size, setSize] = useState({ w: 400, h: 180 })
  const [tip, setTip] = useState<Tip | null>(null)
  const duration = view.start?.video_s || view.result?.video_s || 0
  const caps = view.result?.people.find((p) => p.person === person)?.captures ?? []
  const { w, h } = size
  const x = (t: number) => L + (duration ? Math.min(1, t / duration) : 0) * (w - L - R)
  const y = (q: number) => T + (1 - q) * (h - T - B)

  useEffect(() => {
    const el = area.current
    if (!el) return
    const observer = new ResizeObserver(([entry]) => {
      const r = entry.contentRect
      setSize({ w: Math.max(200, Math.round(r.width)), h: Math.max(100, Math.round(r.height)) })
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    let handle = 0
    const loop = () => {
      handle = requestAnimationFrame(loop)
      const t = video.current?.currentTime ?? 0
      const px = String(L + (duration ? Math.min(1, t / duration) : 0) * (w - L - R))
      head.current?.setAttribute('x1', px)
      head.current?.setAttribute('x2', px)
    }
    handle = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(handle)
  }, [duration, video, w])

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

      <div className="q-area" ref={area}>
        {!points.length ? (
          <p className="hint">Each kept eye picture shows here as the video plays. Hover a dot for its time.</p>
        ) : (
          <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Quality of each kept eye picture over time">
            <g className="q-grid">
              {[0, 0.5, 1].map((q) => <line key={q} x1={L} x2={w - R} y1={y(q)} y2={y(q)} />)}
            </g>
            {[1, 0.5, 0].map((q) => <text key={q} className="q-axis" x={4} y={y(q) + 3}>{q.toFixed(1)}</text>)}
            <text className="q-axis" x={L} y={h - 6}>0 s</text>
            <text className="q-axis" x={w - R} y={h - 6} textAnchor="end">{duration.toFixed(1)} s</text>
            <line ref={head} className="q-head" x1={L} x2={L} y1={T - 6} y2={h - B} />
            {points.map(({ c, rank, q }) => {
              const cx = x(c.t)
              const cy = y(q)
              const on = pick?.person === person && pick.side === c.side && pick.rank === rank
              const show = () => setTip({
                x: cx, y: cy, side: c.side, best: rank === 0, time: c.t.toFixed(2), frame: c.frame, q: q.toFixed(2),
              })
              return (
                <g key={`${c.side}-${rank}`} className={`q-pt ${on ? 'on' : ''}`} role="button" tabIndex={0}
                  aria-label={`${c.side} eye${rank === 0 ? ', best' : ''}, ${c.t.toFixed(2)} s, frame ${c.frame}, quality ${q.toFixed(2)}`}
                  onClick={() => choose(c.side, rank)} onKeyDown={(e) => onKey(e, c.side, rank)}
                  onMouseEnter={show} onFocus={show} onMouseLeave={() => setTip(null)} onBlur={() => setTip(null)}>
                  {rank === 0
                    ? <rect x={cx - 6} y={cy - 6} width={12} height={12} className="q-best-mark" transform={`rotate(45 ${cx} ${cy})`} />
                    : <circle cx={cx} cy={cy} r={5} className={`q-dot ${c.side}`} />}
                </g>
              )
            })}
          </svg>
        )}
        {tip && (
          <div className="q-tip" style={{ left: tip.x, top: tip.y }}>
            <strong className={tip.side}>{tip.side === 'right' ? 'Right eye' : 'Left eye'}{tip.best ? ', Best' : ''}</strong>
            <span className="mono">{tip.time} s, frame {tip.frame}</span>
            <span className="mono">Quality {tip.q}</span>
          </div>
        )}
      </div>

      <div className="q-sum mono">
        <span>Right: {summary('right')}</span>
        <span>Left: {summary('left')}</span>
      </div>
    </section>
  )
}