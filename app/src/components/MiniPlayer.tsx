import { useEffect, useRef, type RefObject } from 'react'
import type { EyeEvent, Iris, Rect } from '../api'
import type { JobView } from '../hooks/useJob'
import { lookAt, type Look } from '../utils/view'

const W = 320
const H = 180
const COLORS = { right: '#f5a524', left: '#e352d8', pupil: '#48c774', white: '#ffffff' }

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
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke()
  ctx.strokeStyle = COLORS.pupil
  ctx.beginPath(); ctx.arc(cx, cy, r * 0.38, 0, Math.PI * 2); ctx.stroke()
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
  if (look.face) brackets(ctx, look.face, at, 0.18, COLORS.white, 2)
  const eyes: [EyeEvent | undefined, 'right' | 'left'][] = [[look.right, 'right'], [look.left, 'left']]
  for (const [eye, side] of eyes) {
    if (!eye?.box) continue
    brackets(ctx, eye.box, at, 0.28, COLORS[side], 2)
    if (eye.iris) irisLock(ctx, eye.iris, at, scale)
  }
}

/** Live close-up of the selected person's face, eyes and irises, shown inside the player. */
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

  return <canvas ref={canvas} width={W} height={H} aria-label="Close-up of the selected person's face and eyes" />
}