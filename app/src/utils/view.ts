import type { EyeEvent, FrameEvent, Rect } from '../api'
import type { JobView } from '../hooks/useJob'

export type Look = { face?: Rect; right?: EyeEvent; left?: EyeEvent }

export function clock(seconds: number): string {
  if (!Number.isFinite(seconds)) return '0:00'
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

export function shortNote(note: string): string {
  return note.split('(')[0].trim().replace('not clear enough: ', '')
}

/** The last processed frame at or just before time t; none if the gap is too large. */
export function frameAt(frames: FrameEvent[], t: number): FrameEvent | null {
  let lo = 0
  let hi = frames.length - 1
  let found = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (frames[mid].t <= t + 0.05) {
      found = mid
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  if (found < 0) return null
  return t - frames[found].t < 0.5 ? frames[found] : null
}

/** Latest eye decision per person within the last second before time t. */
export function eyeNotesAt(eyes: EyeEvent[], t: number): Map<number, EyeEvent> {
  const notes = new Map<number, EyeEvent>()
  for (const e of eyes) {
    if (e.t > t + 0.05) break
    if (t - e.t < 1) notes.set(e.person, e)
  }
  return notes
}

/** Head box and right and left eye boxes per person, as last seen shortly before time t. */
export function lookAt(eyes: EyeEvent[], t: number, window = 0.4): Map<number, Look> {
  const looks = new Map<number, Look>()
  for (const e of eyes) {
    if (e.t > t + 0.05) break
    if (t - e.t > window || !e.box) continue
    const look = looks.get(e.person) ?? {}
    if (e.face) look.face = e.face
    if (e.side === 'right' || e.side === 'left') look[e.side] = e
    looks.set(e.person, look)
  }
  return looks
}

export function personLabel(view: JobView, id: number): string {
  const p = view.result?.people.find((x) => x.person === id)
  if (!p) return `Person ${id}`
  if (p.status === 'matched') return p.best_name || p.best_match
  if (p.subject) return p.name || p.subject
  return `Person ${id}`
}

export function personIds(view: JobView): number[] {
  if (view.result) return view.result.people.filter((p) => p.captures.length).map((p) => p.person)
  const ids = new Set(view.eyes.filter((e) => e.accepted && e.image).map((e) => e.person))
  return [...ids].sort((a, b) => a - b)
}