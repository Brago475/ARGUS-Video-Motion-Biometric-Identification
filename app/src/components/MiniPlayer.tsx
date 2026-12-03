import { useEffect, useRef, useState, type RefObject } from 'react'
import { cancelJob, type EyeEvent, type Iris, type Rect } from '../api'
import type { JobView, ViewStatus } from '../hooks/useJob'
import { lookAt, type Look } from '../utils/view'
import Panel from './Panel'
import { PlayOutlineIcon } from './icons'

const STATUS: Record<ViewStatus, string> = {
  idle: 'Idle', queued: 'Waiting', running: 'Processing', done: 'Done', failed: 'Failed', cancelled: 'Cancelled',
}
const W = 640
const H = 360
const COLORS = { right: '#f5a524', left: '#3ec5f0', pupil: '#48c774', white: '#ffffff' }

type Props = { view: JobView; person: number | null; video: RefObject<HTMLVideoElement | null> }
type Map2 = (x: number, y: number) => [number, number]

function pickLook(looks: Map<number, Look>, person: number | null): Look | undefined {
  if (person !== null && looks.has(person)) return looks.get(person)
  return looks.values().next().value
}

function brackets(ctx: CanvasRenderingContext2D, box: Rect, at: Map2, share: number, color: string, width: number) {
  const [x1, y1] = at(box[0], box[1])
  const [x2, y2] = at(box[2], box[3])
  const len = Math.min(x2 - x1, y2 - y1) * share
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.setLineDash([])
  ctx.beginPath()
  ctx.moveTo(x1, y1 + len); ctx.lineTo(x1, y1); ctx.lineTo(x1 + len, y1)
  ctx.moveTo(x2 - len, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + len)
  ctx.moveTo(x1, y2 - len); ctx.lineTo(x1, y2); ctx.lineTo(x1 + len, y2)
  ctx.moveTo(x2 - len, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - len)
  ctx.stroke()
}

function irisLock(ctx: CanvasRenderingContext2D, iris: Iris, at: Map2, scale: number) {
  const [cx, cy] = at(iris[0], iris[1])
  const r = Math.max((iris[2] / 2) * scale, 3)
  ctx.lineWidth = 1.5
  ctx.strokeStyle = COLORS.white
  ctx.setLineDash([4, 4])
  ctx.beginPath(); ctx.arc(cx, cy, r * 1.3, 0, Math.PI * 2); ctx.stroke()
  ctx.setLineDash([])
  ctx.lineWidth = 2
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke()
  ctx.strokeStyle = COLORS.pupil
  ctx.beginPath(); ctx.arc(cx, cy, r * 0.38, 0, Math.PI * 2); ctx.stroke()
  ctx.strokeStyle = COLORS.white
  const t1 = r * 1.35
  const t2 = r * 1.75
  ctx.beginPath()
  ctx.moveTo(cx, cy - t2); ctx.lineTo(cx, cy - t1)
  ctx.moveTo(cx, cy + t1); ctx.lineTo(cx, cy + t2)
  ctx.moveTo(cx - t2, cy); ctx.lineTo(cx - t1, cy)
  ctx.moveTo(cx + t1, cy); ctx.lineTo(cx + t2, cy)
  ctx.stroke()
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
  const dx = (W - sw * scale) / 2
  const dy = (H - sh * scale) / 2
  ctx.drawImage(v, sx, sy, sw, sh, dx, dy, sw * scale, sh * scale)
  if (!look) return

  const at: Map2 = (x, y) => [dx + (x - sx) * scale, dy + (y - sy) * scale]
  if (look.face) brackets(ctx, look.face, at, 0.18, COLORS.white, 3)
  const eyes: [EyeEvent | undefined, 'right' | 'left'][] = [[look.right, 'right'], [look.left, 'left']]
  for (const [eye, side] of eyes) {
    if (!eye?.box) continue
    brackets(ctx, eye.box, at, 0.28, COLORS[side], 2.5)
    const [lx, ly] = at(eye.box[0], eye.box[1])
    ctx.fillStyle = COLORS[side]
    ctx.font = 'bold 16px Inter, sans-serif'
    ctx.fillText(side === 'right' ? 'R' : 'L', lx, ly - 6)
    if (eye.iris) irisLock(ctx, eye.iris, at, scale)
  }
}

export default function MiniPlayer({ view, person, video }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const eyes = useRef(view.eyes)
  const picked = useRef(person)
  const [cancelling, setCancelling] = useState(false)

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

  const id = view.info?.id
  const busy = view.status === 'queued' || view.status === 'running'
  const last = view.frames[view.frames.length - 1]
  const kept = view.eyes.filter((e) => e.accepted && e.image).length
  const total = view.start?.video_s ?? 0
  const progress = view.status === 'done' ? 1 : total && last ? Math.min(1, last.t / total) : 0
  const dot = view.status === 'failed' || view.status === 'cancelled' ? 'off'
    : view.status === 'idle' ? 'idle' : view.status === 'queued' ? 'wait' : 'ok'

  let note = ''
  if (view.status === 'queued') {
    const ahead = view.info?.ahead ?? 0
    note = ahead ? `Waiting, ${ahead} ${ahead === 1 ? 'video' : 'videos'} ahead` : 'Starting'
  } else if (view.status === 'running') {
    note = last ? `${last.t.toFixed(1)} of ${total.toFixed(1)} s` : 'Starting'
  } else if (view.status === 'done' && view.result) {
    note = view.result.stopped_early
      ? `Stopped early at ${view.result.video_s.toFixed(1)} s`
      : `Done in ${view.result.processing_s.toFixed(1)} s`
  } else if (view.status === 'failed') {
    note = view.error
  } else if (view.status === 'cancelled') {
    note = 'Cancelled before it started'
  }

  const cancel = () => {
    if (!id) return
    setCancelling(true)
    cancelJob(id).catch(() => undefined).finally(() => setCancelling(false))
  }

  return (
    <Panel title="Mini player" icon={<PlayOutlineIcon size={22} />}
      right={<span className="pill"><span className={`dot ${dot}`} />{STATUS[view.status]}</span>}>
      <div className="mini">
        <div className="mini-view">
          {view.info ? (
            <canvas ref={canvas} width={W} height={H} aria-label="Close-up of the tracked person with the face, eyes, and irises tracked" />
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
          {busy && (
            <button className="btn-ghost btn-small" type="button" disabled={cancelling} onClick={cancel}>
              {cancelling ? 'Stopping' : view.status === 'queued' ? 'Cancel' : 'Stop'}
            </button>
          )}
        </div>
      )}
    </Panel>
  )
}