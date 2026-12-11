import { useEffect, useRef, useState, type PointerEvent, type RefObject } from 'react'
import type { Rect } from '../api'

type Props = {
  video: RefObject<HTMLVideoElement | null>
  onBox: (box: Rect) => void
  onCancel: () => void
}

type Point = [number, number]

const MIN_PX = 8

/** Drag a box over the paused video; the box is sent in the video's own pixels. Esc cancels. */
export default function ZoomBox({ video, onBox, onCancel }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const [start, setStart] = useState<Point | null>(null)
  const [end, setEnd] = useState<Point | null>(null)

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [onCancel])

  const local = (e: PointerEvent): Point => {
    const r = ref.current!.getBoundingClientRect()
    return [e.clientX - r.left, e.clientY - r.top]
  }

  /** Screen point to video pixel, allowing for the black bars of object-fit: contain. */
  const toVideo = ([x, y]: Point): Point | null => {
    const v = video.current
    const el = ref.current
    if (!v || !el || !v.videoWidth || !v.videoHeight) return null
    const r = el.getBoundingClientRect()
    const scale = Math.min(r.width / v.videoWidth, r.height / v.videoHeight)
    const ox = (r.width - v.videoWidth * scale) / 2
    const oy = (r.height - v.videoHeight * scale) / 2
    return [
      Math.min(v.videoWidth, Math.max(0, (x - ox) / scale)),
      Math.min(v.videoHeight, Math.max(0, (y - oy) / scale)),
    ]
  }

  const finish = () => {
    const a = start && toVideo(start)
    const b = end && toVideo(end)
    setStart(null)
    setEnd(null)
    if (a && b && Math.abs(b[0] - a[0]) >= MIN_PX && Math.abs(b[1] - a[1]) >= MIN_PX) {
      onBox([Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])])
    }
  }

  const box = start && end ? {
    left: Math.min(start[0], end[0]), top: Math.min(start[1], end[1]),
    width: Math.abs(end[0] - start[0]), height: Math.abs(end[1] - start[1]),
  } : null

  return (
    <div ref={ref} className="zoom-layer" role="application" aria-label="Draw a box to zoom"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        setStart(local(e))
        setEnd(local(e))
      }}
      onPointerMove={(e) => start && setEnd(local(e))}
      onPointerUp={finish}>
      <span className="zoom-hint">Drag a box over the face. Esc to cancel</span>
      {box && <div className="zoom-rect" style={box} />}
    </div>
  )
}