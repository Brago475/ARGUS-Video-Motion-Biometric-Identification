import { useEffect, useRef, type RefObject } from 'react'
import type { EyeEvent } from '../api'
import type { JobView, ViewStatus } from '../hooks/useJob'
import { lookAt, type Look } from '../utils/view'
import Panel from './Panel'
import { PlayOutlineIcon } from './icons'

const STATUS: Record<ViewStatus, string> = {
  idle: 'Idle', queued: 'Waiting', running: 'Processing', done: 'Done', failed: 'Failed',
}
const W = 640
const H = 360
const COLORS = { face: '#ffffff', right: '#f5a524', left: '#3ec5f0' }

type Props = { view: JobView; person: number | null; video: RefObject<HTMLVideoElement | null> }

function pickLook(looks: Map<number, Look>, person: number | null): Look | undefined {
  if (person !== null && looks.has(person)) return looks.get(person)
  return looks.values().next().value
}

function draw(ctx: CanvasRenderingContext2D, v: HTMLVideoElement, look: Look | undefined) {
  ctx.fillStyle = '#000'
  ctx.fillRect(0, 0, W, H)
  const vw = v.videoWidth
  const vh = v.videoHeight
  if (!vw || !vh) return

  let sx = 0
  let sy = 0
  let sw = vw
  let sh = vh
  if (look?.face) {
    const [x1, y1, x2, y2] = look.face
    sh = Math.min(vh, Math.max((y2 - y1) * 1.5, ((x2 - x1) * 1.5 * H) / W))
    sw = Math.min(vw, (sh * W) / H)
    sx = Math.min(Math.max(0, (x1 + x2) / 2 - sw / 2), vw - sw)
    sy = Math.min(Math.max(0, (y1 + y2) / 2 - sh / 2), vh - sh)
  }
  const scale = Math.min(W / sw, H / sh)
  const dw = sw * scale
  const dh = sh * scale
  const dx = (W - dw) / 2
  const dy = (H - dh) / 2
  ctx.drawImage(v, sx, sy, sw, sh, dx, dy, dw, dh)
  if (!look) return

  const rect = (box: [number, number, number, number], color: string, label?: string) => {
    const x = dx + (box[0] - sx) * scale
    const y = dy + (box[1] - sy) * scale
    ctx.strokeStyle = color
    ctx.lineWidth = 2
    ctx.strokeRect(x, y, (box[2] - box[0]) * scale, (box[3] - box[1]) * scale)
    if (label) {
      ctx.fillStyle = color
      ctx.font = 'bold 16px Inter, sans-serif'
      ctx.fillText(label, x, y - 6)
    }
  }
  if (look.face) rect(look.face, COLORS.face)
  const eyes: [EyeEvent | undefined, 'right' | 'left'][] = [[look.right, 'right'], [look.left, 'left']]
  for (const [eye, side] of eyes) {
    if (eye?.box) rect(eye.box, COLORS[side], side === 'right' ? 'R' : 'L')
  }
}

export default function MiniPlayer({ view, person, video }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const eyes = useRef(view.eyes)
  const picked = useRef(person)

  useEffect(() => {
    eyes.current = view.eyes
    picked.current = person
  }, [view.eyes, person])

  useEffect(() => {
    let handle = 0
    const loop = () => {
      handle = requestAnimationFrame(loop)
      const ctx = canvas.current?.getContext('2d')
      const v = video.current
      if (!ctx || !v || v.readyState < 2) return
      draw(ctx, v, pickLook(lookAt(eyes.current, v.currentTime, 0.6), picked.current))
    }
    handle = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(handle)
  }, [video])

  const last = view.frames[view.frames.length - 1]
  const kept = view.eyes.filter((e) => e.accepted && e.image).length
  const total = view.start?.video_s ?? 0
  const progress = view.status === 'done' ? 1 : total && last ? Math.min(1, last.t / total) : 0
  const dot = view.status === 'failed' ? 'off' : view.status === 'idle' ? 'idle' : 'ok'
  const note = view.status === 'done' && view.result
    ? `Done in ${view.result.processing_s.toFixed(1)} s`
    : view.status === 'running' && last ? `${last.t.toFixed(1)} of ${total.toFixed(1)} s`
    : view.status === 'failed' ? view.error : ''

  return (
    <Panel title="Mini player" icon={<PlayOutlineIcon size={22} />}
      right={<span className="pill"><span className={`dot ${dot}`} />{STATUS[view.status]}</span>}>
      <div className="mini">
        <div className="mini-view">
          {view.info ? (
            <canvas ref={canvas} width={W} height={H} aria-label="Close-up of the tracked person with the right and left eye boxes" />
          ) : (
            <span>Waiting for a video</span>
          )}
        </div>
        <dl className="mini-stats">
          <div><dt>Frame</dt><dd className="mono">{last ? last.index : '-'}</dd></div>
          <div><dt>People</dt><dd className="mono">{last ? last.people.length : '-'}</dd></div>
          <div><dt>Eyes</dt><dd className="mono">{view.status === 'idle' ? '-' : kept}</dd></div>
        </dl>
      </div>
      {view.status !== 'idle' && (
        <div className="mini-foot">
          <div className="mini-progress"><div style={{ width: `${progress * 100}%` }} /></div>
          <span className="hint">{note}</span>
        </div>
      )}
    </Panel>
  )
}