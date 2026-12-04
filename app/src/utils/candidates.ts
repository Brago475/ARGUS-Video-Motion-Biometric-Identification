import type { MatchResult, PersonRef, Subject } from '../api'
import type { SearchAll } from '../searchApi'
import { firstSource } from './compare'
import { pid, who } from './view'

export type Scope = 'saved' | 'all'

/** One possible match for A, from the saved database or from any upload. */
export type Candidate = {
  key: string
  ref: PersonRef | null
  id: string
  name: string
  subject: string
  eye: string | null
  detail: string
  score: number
  sides: Record<string, number>
  decidable: boolean
  copies: number
}

export type Found = { scope: Scope; line: number; checked: number; merged: number; items: Candidate[] }

const day = (iso: string) => new Date(iso).toLocaleDateString()

/** One candidate per person: rows with the same saved ID, or the same footage uploaded twice (identical scores), are merged. */
function mergeCopies(items: Candidate[]): Candidate[] {
  const out = new Map<string, Candidate>()
  for (const c of items) {
    const key = c.subject ? `s:${c.subject}` : `x:${c.score}|${JSON.stringify(c.sides)}`
    const have = out.get(key)
    out.set(key, have ? { ...(c.score > have.score ? c : have), copies: have.copies + 1 } : c)
  }
  return [...out.values()]
}

export function fromSaved(m: MatchResult, subjects: Subject[]): Found {
  return {
    scope: 'saved',
    line: m.match_line,
    checked: m.saved,
    merged: 0,
    items: m.top.map((t) => {
      const s = subjects.find((x) => x.subject === t.subject)
      const last = s?.seen[s.seen.length - 1]
      return {
        key: `s:${t.subject}`,
        ref: s ? firstSource(s) : null,
        id: t.subject,
        name: '',
        subject: t.subject,
        eye: s?.eye ?? null,
        detail: s ? `Seen ${s.seen.length}x${last ? `, last ${day(last.created)}${last.location ? `, ${last.location}` : ''}` : ''}` : '',
        score: t.score,
        sides: t.sides,
        decidable: t.decidable ?? true,
        copies: 1,
      }
    }),
  }
}

export function fromAll(r: SearchAll): Found {
  const items: Candidate[] = r.hits.map((h) => ({
    key: `u:${h.job}:${h.person}`,
    ref: { job: h.job, person: h.person },
    id: `${h.code} ${pid(h.person)}`,
    name: h.subject ? `Saved as ${who(h)}` : h.title,
    subject: h.subject,
    eye: h.eye,
    detail: `${h.location || 'No location'}, ${day(h.created)}`,
    score: h.score,
    sides: h.sides,
    decidable: h.decidable ?? true,
    copies: 1,
  }))
  const merged = mergeCopies(items)
  return { scope: 'all', line: r.match_line, checked: r.checked, merged: items.length - merged.length, items: merged }
}

/** A saved person as a candidate, for when Compare opens with a saved person already picked as B. */
export function fromSubject(s: Subject): Candidate {
  return {
    key: `s:${s.subject}`, ref: firstSource(s), id: s.subject, name: '', subject: s.subject,
    eye: s.eye, detail: `Seen ${s.seen.length}x`, score: 0, sides: {}, decidable: true, copies: 1,
  }
}

export function candidateScore(c: Candidate, side: 'both' | 'right' | 'left'): number | null {
  return side === 'both' ? c.score : c.sides[side] ?? null
}