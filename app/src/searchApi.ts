import type { PersonRef } from './api'

export type SearchHit = PersonRef & {
  code: string
  title: string
  location: string
  created: string
  subject: string
  name: string
  eye: string | null
  first_s: number
  last_s: number
  score: number
  sides: Record<string, number>
  iris_px?: number
  decidable?: boolean
}

export type SearchAll = { match_line: number; decide_px?: number; iris_px?: number; checked: number; hits: SearchHit[] }

/** Ranks one person against every person in every upload with eye data. */
export async function searchAll(job: string, person: number, limit = 30): Promise<SearchAll> {
  const res = await fetch(`/api/jobs/${job}/people/${person}/search?limit=${limit}`)
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail ?? `Request failed (${res.status})`)
  }
  return res.json()
}