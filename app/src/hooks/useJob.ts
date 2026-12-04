import { useCallback, useEffect, useReducer, useRef } from 'react'
import {
  getJob, watchEvents, type EyeEvent, type FrameEvent, type JobEvent, type JobInfo, type JobResult, type JobStatus,
  type Person, type StartEvent,
} from '../api'

export type ViewStatus = 'idle' | JobStatus

export type JobView = {
  info: JobInfo | null
  start: StartEvent | null
  frames: FrameEvent[]
  eyes: EyeEvent[]
  result: JobResult | null
  status: ViewStatus
  error: string
}

type Action =
  | { kind: 'info'; info: JobInfo }
  | { kind: 'events'; events: JobEvent[] }
  | { kind: 'result'; result: JobResult | null }
  | { kind: 'person'; person: Person }
  | { kind: 'error'; error: string }

const EMPTY: JobView = { info: null, start: null, frames: [], eyes: [], result: null, status: 'idle', error: '' }
const FLUSH_MS = 200
const POLL_MS = 2000
const FINISHED: ViewStatus[] = ['done', 'failed', 'cancelled']

/** Applies a batch of events with one copy of each list, so long videos stay fast. */
function applyEvents(state: JobView, events: JobEvent[]): JobView {
  const frames: FrameEvent[] = []
  const eyes: EyeEvent[] = []
  let { start, status, error } = state
  for (const e of events) {
    switch (e.type) {
      case 'start':
        start = e
        if (!FINISHED.includes(status)) status = 'running'
        break
      case 'frame':
        frames.push(e)
        break
      case 'eye':
        eyes.push(e)
        break
      case 'done':
        status = 'done'
        break
      case 'failed':
        status = 'failed'
        error = e.error
        break
      case 'cancelled':
        status = 'cancelled'
        break
      case 'end':
        status = e.status
        break
    }
  }
  return {
    ...state, start, status, error,
    frames: frames.length ? state.frames.concat(frames) : state.frames,
    eyes: eyes.length ? state.eyes.concat(eyes) : state.eyes,
  }
}

function reduce(state: JobView, action: Action): JobView {
  switch (action.kind) {
    case 'info':
      return {
        ...state, info: action.info,
        status: state.status === 'idle' || state.status === 'queued' ? action.info.status : state.status,
      }
    case 'events':
      return applyEvents(state, action.events)
    case 'result':
      return { ...state, result: action.result }
    case 'person':
      if (!state.result) return state
      return {
        ...state,
        result: { ...state.result, people: state.result.people.map((p) => (p.person === action.person.person ? action.person : p)) },
      }
    case 'error':
      return { ...state, status: 'failed', error: action.error }
  }
}

export function useJob(jobId: string | null) {
  const [view, dispatch] = useReducer(reduce, EMPTY)
  const buffer = useRef<JobEvent[]>([])
  const status = useRef<ViewStatus>('idle')

  useEffect(() => {
    status.current = view.status
  }, [view.status])

  useEffect(() => {
    if (!jobId) return
    let closed = false
    const load = () =>
      getJob(jobId)
        .then((detail) => {
          if (closed) return
          dispatch({ kind: 'info', info: detail })
          if (detail.result) dispatch({ kind: 'result', result: detail.result })
        })
        .catch((err: Error) => { if (!closed) dispatch({ kind: 'error', error: err.message }) })

    load()
    const flush = window.setInterval(() => {
      if (!buffer.current.length) return
      const batch = buffer.current
      buffer.current = []
      dispatch({ kind: 'events', events: batch })
      if (batch.some((e) => e.type === 'done')) load()
    }, FLUSH_MS)
    const poll = window.setInterval(() => {
      if (status.current === 'queued') load()
    }, POLL_MS)
    const stop = watchEvents(jobId, (event) => { buffer.current.push(event) })

    return () => {
      closed = true
      window.clearInterval(flush)
      window.clearInterval(poll)
      stop()
      buffer.current = []
    }
  }, [jobId])

  const setPerson = useCallback((person: Person) => dispatch({ kind: 'person', person }), [])
  const setInfo = useCallback((info: JobInfo) => dispatch({ kind: 'info', info }), [])
  return { view, setPerson, setInfo }
}