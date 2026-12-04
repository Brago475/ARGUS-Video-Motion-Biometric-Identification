import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'

export type JetBox = { x: number; y: number; w: number; h: number }
type Saved = { open: boolean; big: boolean; box: JetBox | null }
type Drag = { mode: 'move' | 'size'; px: number; py: number; box: JetBox }

const KEY = 'argus.jet'
const MIN_W = 360
const MIN_H = 360
const START_W = 460
const START_H = 640
const EDGE = 16
const KEEP_VISIBLE = 120
const HEAD_H = 48

function read(): Saved {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) ?? 'null')
    if (s && typeof s === 'object') return { open: !!s.open, big: !!s.big, box: s.box ?? null }
  } catch {
    /* storage unavailable */
  }
  return { open: false, big: false, box: null }
}

function startBox(): JetBox {
  const w = Math.min(START_W, window.innerWidth - EDGE * 2)
  const h = Math.min(START_H, window.innerHeight - EDGE * 2)
  return { x: window.innerWidth - w - EDGE, y: Math.max(EDGE, window.innerHeight - h - EDGE), w, h }
}

/** Keeps the window on screen: at least its header stays visible and it never outgrows the screen. */
function fit(b: JetBox): JetBox {
  const w = Math.min(Math.max(MIN_W, b.w), window.innerWidth)
  const h = Math.min(Math.max(MIN_H, b.h), window.innerHeight)
  const x = Math.min(Math.max(KEEP_VISIBLE - w, b.x), window.innerWidth - KEEP_VISIBLE)
  const y = Math.min(Math.max(0, b.y), window.innerHeight - HEAD_H)
  return { x, y, w, h }
}

/** State of a floating window: open or docked, normal or big, and its place and size, remembered between visits. */
export function useJetWindow() {
  const [saved] = useState(read)
  const [open, setOpen] = useState(saved.open)
  const [big, setBig] = useState(saved.big)
  const [box, setBox] = useState<JetBox>(() => fit(saved.box ?? startBox()))
  const drag = useRef<Drag | null>(null)

  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify({ open, big, box }))
    } catch {
      /* storage unavailable */
    }
  }, [open, big, box])

  useEffect(() => {
    const onResize = () => setBox((b) => fit(b))
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  const begin = useCallback((mode: Drag['mode']) => (e: ReactPointerEvent<HTMLElement>) => {
    if (e.button !== 0 || (mode === 'move' && (e.target as HTMLElement).closest('button'))) return
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { mode, px: e.clientX, py: e.clientY, box }
  }, [box])

  const move = useCallback((e: ReactPointerEvent<HTMLElement>) => {
    const d = drag.current
    if (!d) return
    const dx = e.clientX - d.px
    const dy = e.clientY - d.py
    setBox(fit(d.mode === 'move'
      ? { ...d.box, x: d.box.x + dx, y: d.box.y + dy }
      : { ...d.box, w: d.box.w + dx, h: d.box.h + dy }))
  }, [])

  const end = useCallback(() => {
    drag.current = null
  }, [])

  const handlers = (mode: Drag['mode']) => ({ onPointerDown: begin(mode), onPointerMove: move, onPointerUp: end, onPointerCancel: end })

  return { open, setOpen, big, setBig, box, moveHandlers: handlers('move'), sizeHandlers: handlers('size') }
}