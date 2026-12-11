export type ReportVideo = {
  id: string
  code: string
  title: string
  location: string
  created: string
  video_s: number
  processing_s: number
  speed: number | null
  tracked: number
  with_eyes: number
  pictures: number
  saved: number
  recognized: number
  eye_data: boolean
}

export type ReportPerson = {
  subject: string
  enrollments: number
  seen: number
  first: string | null
  last: string | null
  videos: string[]
  locations: string[]
  best_score: number | null
}

export type ReportScore = { code: string; person: number; score: number; matched: boolean }

export type Report = {
  match_line: number
  totals: {
    videos: number
    tracked: number
    with_eyes: number
    pictures: number
    saved_ids: number
    recognized: number
    matched: number
    checked: number
    speed: number | null
    median_score: number | null
  }
  videos: ReportVideo[]
  people: ReportPerson[]
  scores: ReportScore[]
}

/** A comparison added from the Compare page, kept in this browser. */
export type SavedComparison = {
  at: string
  a: { video: string; person: string; location: string }
  b: { id?: string; video: string; location: string }
  score: number | null
  matched: boolean
  sides: Record<string, number>
}

/** One row of the success score: a scope (all or one dataset) with each metric and its 95% range. */
export type SuccessRow = { scope: string } & Record<string, number | string | null>

export type SuccessHistory = {
  scored_at: string
  version: string
  split: string
  draws: number | null
  rank1: number | null
  rank1_low: number | null
  rank1_high: number | null
  eer: number | null
  tar: number | null
  tar_low: number | null
  tar_high: number | null
  tar_far: number | null
}

export type SuccessScore = {
  scored_at: string
  version: string | null
  split: string
  match_line: number
  draws: number | null
  tar_far: number | null
  summary: SuccessRow[]
  chokepoint: { rank1: number | null; pairs: number | null; accepted: number | null; accepted_correct: number | null } | null
  funnel: {
    sequences: number
    people: number
    found: number
    tracks: number
    usable_tracks: number
    eyes_seen: number
    eyes_kept: number
    top_reason: string | null
  }
  history: SuccessHistory[]
}

/** Thrown when the success score has not been run yet. */
export class NoSuccessScore extends Error {}

export const REPORT_ITEMS_KEY = 'argus.reportItems'
export const EYES_ZIP_URL = '/api/export/eyes.zip'

async function read<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail ?? `Request failed (${res.status})`)
  }
  return res.json()
}

export const getReport = () => fetch('/api/report').then((r) => read<Report>(r))
export const getNotes = () => fetch('/api/notes').then((r) => read<{ text: string }>(r))
export const saveNotes = (text: string) =>
  fetch('/api/notes', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) })
    .then((r) => read<{ text: string; saved: string }>(r))

export async function getSuccess(): Promise<SuccessScore> {
  const res = await fetch('/api/report/success')
  if (res.status === 404) {
    const body = await res.json().catch(() => null)
    throw new NoSuccessScore(body?.detail ?? 'No success score yet')
  }
  return read<SuccessScore>(res)
}

export function readSavedComparisons(): SavedComparison[] {
  try {
    const items = JSON.parse(localStorage.getItem(REPORT_ITEMS_KEY) ?? '[]')
    return Array.isArray(items) ? items : []
  } catch {
    return []
  }
}

export function writeSavedComparisons(items: SavedComparison[]) {
  try {
    localStorage.setItem(REPORT_ITEMS_KEY, JSON.stringify(items))
  } catch {
    /* storage unavailable */
  }
}