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