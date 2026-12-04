import { useCallback, useEffect, useRef, useSyncExternalStore, type PointerEvent as ReactPointerEvent } from 'react'

export type JetBox = { x: number; y: number; w: number; h: number }
type Jet = { open: boolean; big: boolean; box: JetBox }
type Drag = { mode: 'move' | 'size'; px: number; py: number; box: JetBox }
type Next = boolean | ((now: boolean) => boolean)

const KEY = 'argus.jet'
const MIN_W = 360
const MIN_H = 360
const START_W = 460
const START_H = 640
const EDGE = 16
const KEEP_VISIBLE = 120
const HEAD_H = 48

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

function read(): Jet {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) ?? 'null')
    if (s && typeof s === 'object') return { open: !!s.open, big: !!s.big, box: fit(s.box ?? startBox()) }
  } catch {
    /* storage unavailable */
  }
  return { open: false, big: false, box: fit(startBox()) }
}

// One jet window for the whole app, so every page and the panel see the same state.
let jet: Jet = read()
const listeners = new Set<() => void>()

function update(patch: Partial<Jet>) {
  jet = { ...jet, ...patch }
  try {
    localStorage.setItem(KEY, JSON.stringify(jet))
  } catch {
    /* storage unavailable */
  }
  listeners.forEach((l) => l())
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

const snapshot = () => jet
const flag = (now: boolean, next: Next) => (typeof next === 'function' ? next(now) : next)

/** State of the floating window: open or docked, normal or big, and its place and size, shared app-wide and remembered between visits. */
export function useJetWindow() {
  const { open, big, box } = useSyncExternalStore(subscribe, snapshot)
  const drag = useRef<Drag | null>(null)

  useEffect(() => {
    const onResize = () => update({ box: fit(jet.box) })
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  const setOpen = useCallback((next: Next) => update({ open: flag(jet.open, next) }), [])
  const setBig = useCallback((next: Next) => update({ big: flag(jet.big, next) }), [])

  const begin = useCallback((mode: Drag['mode']) => (e: ReactPointerEvent<HTMLElement>) => {
    if (e.button !== 0 || (mode === 'move' && (e.target as HTMLElement).closest('button'))) return
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { mode, px: e.clientX, py: e.clientY, box: jet.box }
  }, [])

  const move = useCallback((e: ReactPointerEvent<HTMLElement>) => {
    const d = drag.current
    if (!d) return
    const dx = e.clientX - d.px
    const dy = e.clientY - d.py
    update({ box: fit(d.mode === 'move'
      ? { ...d.box, x: d.box.x + dx, y: d.box.y + dy }
      : { ...d.box, w: d.box.w + dx, h: d.box.h + dy }) })
  }, [])

  const end = useCallback(() => {
    drag.current = null
  }, [])

  const handlers = (mode: Drag['mode']) => ({ onPointerDown: begin(mode), onPointerMove: move, onPointerUp: end, onPointerCancel: end })

  return { open, setOpen, big, setBig, box, moveHandlers: handlers('move'), sizeHandlers: handlers('size') }
}