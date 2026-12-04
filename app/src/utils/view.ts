import type { EyeEvent, FrameEvent, Person, Rect } from '../api'
import type { JobView } from '../hooks/useJob'

export type Look = { face?: Rect; right?: EyeEvent; left?: EyeEvent }

export function clock(seconds: number): string {
  if (!Number.isFinite(seconds)) return '0:00'
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

/** Short ID of a tracked person in one video, like P07. */
export function pid(n: number): string {
  return `P${String(n).padStart(2, '0')}`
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

/** Head box and right and left eye boxes per person, as last seen shortly before time t. A "no face found" decision clears them. */
export function lookAt(eyes: EyeEvent[], t: number, window = 0.4): Map<number, Look> {
  const looks = new Map<number, Look>()
  for (const e of eyes) {
    if (e.t > t + 0.05) break
    if (t - e.t > window) continue
    if (!e.box) {
      if (e.side === '-') looks.delete(e.person)
      continue
    }
    const look = looks.get(e.person) ?? {}
    if (e.face) look.face = e.face
    if (e.side === 'right' || e.side === 'left') look[e.side] = e
    looks.set(e.person, look)
  }
  return looks
}

export function who(p: { subject: string; name: string }): string {
  return p.name ? `${p.name} (${p.subject})` : p.subject
}

/** Saved ID of a person: their own, or the saved person they matched. Empty if neither. */
export function savedId(p: Person): string {
  if (p.subject) return p.subject
  return p.match?.matched ? p.match.best : ''
}

/** Name of a person's saved ID, if one was given. */
export function savedName(p: Person): string {
  if (p.subject) return p.name
  return p.match?.matched ? p.match.best_name : ''
}

export function personName(p: Person): string {
  if (p.subject) return p.name || p.subject
  if (p.match?.matched) return p.match.best_name || p.match.best
  return pid(p.person)
}

export function personLabel(view: JobView, id: number): string {
  const p = view.result?.people.find((x) => x.person === id)
  return p ? personName(p) : pid(id)
}

/** Chip text over a person's head: name or P01 on top, saved ID underneath. */
export function overlayLabel(view: JobView, id: number): { top: string; under: string } {
  const p = view.result?.people.find((x) => x.person === id)
  if (!p) return { top: pid(id), under: '' }
  const under = savedId(p)
  return { top: savedName(p) || pid(id), under }
}

/** Every tracked person, not only those with a kept eye. */
export function personIds(view: JobView): number[] {
  if (view.result) return view.result.people.map((p) => p.person)
  const ids = new Set<number>()
  for (const f of view.frames) for (const p of f.people) ids.add(p.id)
  return [...ids].sort((a, b) => a - b)
}

/** The person to show first: the first one with a kept eye, else the first tracked. */
export function defaultPerson(view: JobView, ids: number[]): number | null {
  const withEyes = view.result
    ? view.result.people.find((p) => p.captures.length)?.person
    : view.eyes.find((e) => e.accepted)?.person
  return withEyes ?? ids[0] ?? null
}