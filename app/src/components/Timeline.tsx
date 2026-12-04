import { useEffect, useMemo, useRef, type MouseEvent, type RefObject } from 'react'
import type { JobView } from '../hooks/useJob'
import { overlayLabel } from '../utils/view'

type Props = {
  view: JobView
  video: RefObject<HTMLVideoElement | null>
  person: number | null
  onPick: (id: number) => void
}

const W = 1000
const LABEL = 110
const ROW = 32
const TOP = 22
const MAX_ROWS = 8
const GAP_S = 0.6
const TICKS = 5

type Mark = { x: number; ok: boolean }
type Row = { id: number; segs: [number, number][]; marks: Mark[]; best: number[] }

/** One row per person: time in view, kept and rejected eye pictures, and the best picture of each eye. */
export default function Timeline({ view, video, person, onPick }: Props) {
  const head = useRef<HTMLDivElement>(null)
  const duration = view.start?.video_s || view.result?.video_s || view.frames[view.frames.length - 1]?.t || 0

  const rows = useMemo<Row[]>(() => {
    const at = (t: number) => LABEL + (duration ? Math.min(1, t / duration) : 0) * (W - LABEL)
    const segs = new Map<number, [number, number][]>()
    for (const f of view.frames) {
      for (const p of f.people) {
        const list = segs.get(p.id) ?? []
        const last = list[list.length - 1]
        if (last && f.t - last[1] <= GAP_S) last[1] = f.t
        else list.push([f.t, f.t])
        segs.set(p.id, list)
      }
    }
    const kept = new Set(view.eyes.filter((e) => e.accepted).map((e) => e.person))
    const inView = (id: number) => (segs.get(id) ?? []).reduce((s, [a, b]) => s + b - a, 0)
    const ids = [...segs.keys()]
      .sort((a, b) => Number(kept.has(b)) - Number(kept.has(a)) || inView(b) - inView(a))
      .slice(0, MAX_ROWS)
      .sort((a, b) => a - b)

    return ids.map((id) => {
      const marks = new Map<string, Mark>()
      for (const e of view.eyes) {
        if (e.person !== id || !e.box) continue
        const x = Math.round(at(e.t))
        marks.set(`${e.accepted ? 1 : 0}:${x}`, { x, ok: e.accepted })
      }
      const caps = view.result?.people.find((p) => p.person === id)?.captures ?? []
      const best = ['right', 'left'].map((s) => caps.find((c) => c.side === s)?.t)
        .filter((t): t is number => t !== undefined).map(at)
      return { id, segs: (segs.get(id) ?? []).map(([a, b]) => [at(a), at(b)] as [number, number]), marks: [...marks.values()], best }
    })
  }, [view.frames, view.eyes, view.result, duration])

  useEffect(() => {
    let handle = 0
    const loop = () => {
      handle = requestAnimationFrame(loop)
      const t = video.current?.currentTime ?? 0
      const x = LABEL + (duration ? Math.min(1, t / duration) : 0) * (W - LABEL)
      if (head.current) head.current.style.left = `${(x / W) * 100}%`
    }
    handle = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(handle)
  }, [duration, video])

  if (!rows.length) {
    return <p className="hint">{view.info ? 'The timeline fills in as the video is processed.' : 'Upload a video to see who appears and when.'}</p>
  }

  const height = TOP + rows.length * ROW + 4

  const onClick = (e: MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    const vx = ((e.clientX - r.left) / r.width) * W
    const vy = ((e.clientY - r.top) / r.height) * height
    const row = rows[Math.floor((vy - TOP) / ROW)]
    if (row) onPick(row.id)
    if (vx >= LABEL && duration && video.current) {
      video.current.pause()
      video.current.currentTime = ((vx - LABEL) / (W - LABEL)) * duration
    }
  }

  return (
    <div className="timeline">
      <svg viewBox={`0 0 ${W} ${height}`} onClick={onClick} role="img"
        aria-label="Timeline of each person in view, with kept and rejected eye pictures">
        {Array.from({ length: TICKS }, (_, i) => {
          const t = (duration * i) / (TICKS - 1)
          const x = LABEL + ((W - LABEL) * i) / (TICKS - 1)
          return <text key={i} x={x} y={12} className="tick" textAnchor={i === 0 ? 'start' : i === TICKS - 1 ? 'end' : 'middle'}>{t.toFixed(1)} s</text>
        })}
        {rows.map((row, i) => {
          const y = TOP + i * ROW
          const label = overlayLabel(view, row.id)
          return (
            <g key={row.id}>
              {row.id === person && <rect x={0} y={y} width={W} height={ROW} className="row-on" />}
              <text x={6} y={label.under ? y + ROW / 2 - 2 : y + ROW / 2 + 4} className="row-label">{label.top}</text>
              {label.under && <text x={6} y={y + ROW / 2 + 11} className="tick">{label.under}</text>}
              <rect x={LABEL} y={y + ROW / 2 - 1} width={W - LABEL} height={2} className="track" />
              {row.segs.map(([a, b], k) => (
                <rect key={k} x={a} y={y + ROW / 2 - 6} width={Math.max(b - a, 2)} height={12} rx={6} className="seg" />
              ))}
              {row.marks.map((m) => (
                <rect key={`${m.ok}:${m.x}`} x={m.x - 1} y={y + 5} width={m.ok ? 3 : 2} height={ROW - 10} className={m.ok ? 'kept' : 'rejected'} />
              ))}
              {row.best.map((x, k) => (
                <rect key={k} x={x - 5} y={y + ROW / 2 - 5} width={10} height={10} className="best"
                  transform={`rotate(45 ${x} ${y + ROW / 2})`} />
              ))}
            </g>
          )
        })}
      </svg>
      <div className="playhead" ref={head} />
    </div>
  )
}