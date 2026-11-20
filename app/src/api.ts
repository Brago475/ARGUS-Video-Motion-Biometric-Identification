export type Health = {
  version: string
  device: string
  model: string
  match_line: number
  subjects: number
  queued: number
}

export type JobStatus = 'queued' | 'running' | 'done' | 'failed'

export type JobInfo = {
  id: string
  filename: string
  status: JobStatus
  created: string
  save_new: boolean
  events: number
  error: string
  video: string
}

export type TopMatch = { subject: string; name: string; score: number; sides: Record<string, number> }

export type Capture = { side: string; frame: number; t: number; grade: string; image: string; iris: string }

export type Person = {
  person: number
  subject: string
  name: string
  status: string
  score: number | null
  best_match: string
  best_name: string
  top: TopMatch[]
  first_s: number
  last_s: number
  ready_s: number | null
  captures: Capture[]
}

export type JobResult = {
  id: string
  filename: string
  created: string
  version: string
  match_line: number
  video_s: number
  frames: number
  processing_s: number
  seconds: Record<string, number>
  people: Person[]
}

export type JobDetail = JobInfo & { result: JobResult | null }

export type Rect = [number, number, number, number]
export type Iris = [number, number, number]
export type Box = { id: number; box: Rect }
export type StartEvent = { type: 'start'; n: number; video_s: number; match_line: number; version: string }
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
export type MatchEvent = {
  type: 'match'
  n: number
  person: number
  subject: string
  name: string
  status: string
  score: number | null
  best_match: string
  best_name: string
  top: TopMatch[]
}
export type DoneEvent = { type: 'done'; n: number; people: number; processing_s: number }
export type FailedEvent = { type: 'failed'; n: number; error: string }
export type EndEvent = { type: 'end'; status: JobStatus }
export type JobEvent = StartEvent | FrameEvent | EyeEvent | MatchEvent | DoneEvent | FailedEvent | EndEvent

async function read<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail ?? `Request failed (${res.status})`)
  }
  return res.json()
}

export const getHealth = () => fetch('/api/health').then((r) => read<Health>(r))
export const listJobs = () => fetch('/api/jobs').then((r) => read<JobInfo[]>(r))
export const getJob = (id: string) => fetch(`/api/jobs/${id}`).then((r) => read<JobDetail>(r))

export async function uploadVideo(file: File, saveNew = true): Promise<JobInfo> {
  const body = new FormData()
  body.append('video', file)
  body.append('save_new', String(saveNew))
  return read<JobInfo>(await fetch('/api/jobs', { method: 'POST', body }))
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