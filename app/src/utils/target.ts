import type { Capture, Person, Rect, TopMatch } from '../api'
import type { JobView } from '../hooks/useJob'

export type Side = 'both' | 'right' | 'left'
export type Tone = 'good' | 'close' | 'none'

const COLORS = ['#4ade80', '#f5c542', '#38bdf8', '#f472b6', '#fb923c', '#a78bfa']
const CLOSE_GAP = 0.1

/** One color per person, in tracking order. */
export function colorsFor(people: Person[]): Record<number, string> {
  return Object.fromEntries(people.map((p, i) => [p.person, COLORS[i % COLORS.length]]))
}

/** Time and face box to cut a person's face from the video: at their best eye picture, else the top of their body box. */
export function faceShot(view: JobView, id: number): { t: number; box: Rect } | null {
  const best = view.result?.people.find((p) => p.person === id)?.captures[0]?.t
  const faces = view.eyes.filter((e) => e.person === id && e.face)
  if (faces.length) {
    const e = best === undefined
      ? faces[Math.floor(faces.length / 2)]
      : faces.reduce((a, x) => (Math.abs(x.t - best) < Math.abs(a.t - best) ? x : a))
    return { t: e.t, box: e.face as Rect }
  }
  const seen = view.frames.filter((f) => f.people.some((p) => p.id === id))
  const f = seen[Math.floor(seen.length / 2)]
  const b = f?.people.find((p) => p.id === id)?.box
  if (!f || !b) return null
  const w = b[2] - b[0]
  return { t: f.t, box: [b[0], b[1], b[2], b[1] + w * 1.1] }
}

export function bestOf(caps: Capture[], side: string): Capture | undefined {
  return caps.find((c) => c.side === side)
}

export function eyesText(caps: Capture[]): string {
  const r = caps.some((c) => c.side === 'right')
  const l = caps.some((c) => c.side === 'left')
  return r && l ? 'both eyes' : r ? 'right eye only' : l ? 'left eye only' : 'no eyes'
}

export function scoreFor(t: TopMatch, side: Side): number | null {
  return side === 'both' ? t.score : t.sides[side] ?? null
}

/** Match label for a score; eyes too small to judge get no same or different call. */
export function verdict(score: number | null, line: number, first: boolean, decidable = true): { label: string; tone: Tone } {
  if (score === null) return { label: 'No eye', tone: 'none' }
  if (!decidable) return { label: 'Too small to decide', tone: 'none' }
  if (score >= line) return { label: first ? 'Best match' : 'Match', tone: 'good' }
  if (score >= line - CLOSE_GAP) return { label: 'Close', tone: 'close' }
  return { label: 'No match', tone: 'none' }
}