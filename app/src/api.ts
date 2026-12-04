export type Health = {
  version: string
  device: string
  model: string
  match_line: number
  subjects: number
  queued: number
}

export type JobStatus = 'queued' | 'running' | 'done' | 'failed' | 'cancelled'

export type VideoPerson = { subject: string; name: string; saved: boolean }

export type PeopleSummary = { tracked: number; with_eyes: number; ids: VideoPerson[] }

export type JobInfo = {
  id: string
  code: string
  title: string
  filename: string
  location: string
  auto: boolean
  status: JobStatus
  created: string
  events: number
  error: string
  video: string
  ahead: number
  eye_data?: boolean
  people?: PeopleSummary
}

export type TopMatch = {
  subject: string
  name: string
  score: number
  sides: Record<string, number>
  decidable?: boolean
  iris_px?: number
}

export type Capture = {
  side: string
  rank?: number
  frame: number
  t: number
  grade: string
  score?: number
  sharpness?: number
  iris_px?: number
  crop?: [number, number]
  image: string
  iris: string
}

export type SavedEye = {
  image: string
  iris: string
  iris_px?: number
  sharpness?: number
  grade: string
  t: number
}

export type MatchResult = {
  at: string
  saved: number
  matched: boolean
  best: string
  best_name: string
  score: number | null
  match_line: number
  decidable?: boolean
  iris_px?: number
  decide_px?: number
  top: TopMatch[]
}

export type Person = {
  person: number
  subject: string
  name: string
  status: string
  face?: string | null
  first_s: number
  last_s: number
  ready_s: number | null
  captures: Capture[]
  match?: MatchResult | null
}

export type JobResult = {
  id: string
  filename: string
  created: string
  version: string
  model?: string
  device?: string
  match_line: number
  video_s: number
  full_video_s?: number
  size?: [number, number]
  fps?: number
  stopped_early?: boolean
  frames: number
  processing_s: number
  seconds: Record<string, number>
  people: Person[]
}

export type JobDetail = JobInfo & { result: JobResult | null }

export type PersonRef = { job: string; person: number }

export type VideoTag = { code: string; title: string; location: string }

export type Seen = VideoTag & {
  job: string
  person: number
  filename: string
  created: string
  saved: boolean
  score: number | null
}

export type Subject = {
  subject: string
  name: string
  enrollments: number
  sources: { job: string; person: number | null }[]
  eye: string | null
  face?: string | null
  best?: { right?: SavedEye; left?: SavedEye }
  seen: Seen[]
}

export type CompareCard = PersonRef & VideoTag & {
  filename: string
  created: string
  subject: string
  name: string
  first_s: number
  last_s: number
  captures: Capture[]
}

export type Comparison = {
  a: CompareCard
  b: CompareCard
  sides: Record<string, { score: number; grid: number[][] }>
  score: number | null
  match_line: number
  decidable?: boolean
  decide_px?: number
  iris_px?: { a: number; b: number }
  matched: boolean
}

export type Rect = [number, number, number, number]
export type Iris = [number, number, number]
export type Box = { id: number; box: Rect }
export type StartEvent = {
  type: 'start'
  n: number
  video_s: number
  fps?: number
  size?: [number, number]
  total_frames?: number
  match_line: number
  version: string
}
export type FrameEvent = { type: 'frame'; n: number; t: number; index: number; size: [number, number]; people: Box[] }
export type EyeEvent = {
  type: 'eye'
  n: number
  person: number
  t: number
  side: string
  accepted: boolean
  grade: string
  note: string
  box?: Rect
  face?: Rect
  iris?: Iris
  image?: string
}
export type DoneEvent = { type: 'done'; n: number; people: number; processing_s: number; stopped_early?: boolean }
export type FailedEvent = { type: 'failed'; n: number; error: string }
export type CancelledEvent = { type: 'cancelled'; n: number }
export type EndEvent = { type: 'end'; status: JobStatus }
export type JobEvent = StartEvent | FrameEvent | EyeEvent | DoneEvent | FailedEvent | CancelledEvent | EndEvent

async function read<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail ?? `Request failed (${res.status})`)
  }
  return res.json()
}

async function send<T>(url: string, body?: unknown, method = 'POST'): Promise<T> {
  const init: RequestInit = { method }
  if (body !== undefined) {
    init.headers = { 'Content-Type': 'application/json' }
    init.body = JSON.stringify(body)
  }
  return read<T>(await fetch(url, init))
}

export const getHealth = () => fetch('/api/health').then((r) => read<Health>(r))
export const listJobs = () => fetch('/api/jobs').then((r) => read<JobInfo[]>(r))
export const getJob = (id: string) => fetch(`/api/jobs/${id}`).then((r) => read<JobDetail>(r))
export const cancelJob = (id: string) => send<JobInfo>(`/api/jobs/${id}/cancel`)
export const deleteVideo = (id: string) => send<{ deleted: string; moved_to: string }>(`/api/jobs/${id}`, undefined, 'DELETE')
export const updateVideo = (id: string, changes: { title?: string; location?: string }) =>
  send<JobInfo>(`/api/jobs/${id}`, changes, 'PUT')
export const matchPerson = (job: string, person: number) => send<Person>(`/api/jobs/${job}/people/${person}/match`)
export const savePerson = (job: string, person: number, subject?: string) =>
  send<Person>(`/api/jobs/${job}/people/${person}/save`, { subject: subject ?? null })
export const listSubjects = () => fetch('/api/subjects').then((r) => read<Subject[]>(r))
export const getComparison = (a: PersonRef, b: PersonRef) =>
  fetch(`/api/compare?a=${a.job}:${a.person}&b=${b.job}:${b.person}`).then((r) => read<Comparison>(r))

export async function nameSubject(subject: string, name: string): Promise<void> {
  await send(`/api/subjects/${subject}`, { name }, 'PUT')
}

export async function uploadVideo(file: File, options: { title?: string; location?: string } = {}): Promise<JobInfo> {
  const body = new FormData()
  body.append('video', file)
  const query = new URLSearchParams({ title: options.title ?? '', location: options.location ?? '' })
  return read<JobInfo>(await fetch(`/api/jobs?${query}`, { method: 'POST', body }))
}

/** Streams a job's steps; reconnects after a dropped connection and continues from the last step received. */
export function watchEvents(id: string, onEvent: (event: JobEvent) => void): () => void {
  let next = 0
  let stopped = false
  let retry = 0
  let source: EventSource | null = null

  const open = () => {
    source = new EventSource(`/api/jobs/${id}/events?after=${next}`)
    source.onmessage = (message) => {
      const event = JSON.parse(message.data) as JobEvent
      if ('n' in event) next = event.n + 1
      onEvent(event)
      if (event.type === 'end') {
        stopped = true
        source?.close()
      }
    }
    source.onerror = () => {
      source?.close()
      if (!stopped) retry = window.setTimeout(open, 1000)
    }
  }

  open()
  return () => {
    stopped = true
    window.clearTimeout(retry)
    source?.close()
  }
}