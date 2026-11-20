import { useEffect, useReducer } from 'react'
import {
  getJob, watchEvents, type EyeEvent, type FrameEvent, type JobEvent, type JobInfo, type JobResult,
  type MatchEvent, type StartEvent,
} from '../api'

export type ViewStatus = 'idle' | 'queued' | 'running' | 'done' | 'failed'

export type JobView = {
  info: JobInfo | null
  start: StartEvent | null
  frames: FrameEvent[]
  eyes: EyeEvent[]
  matches: MatchEvent[]
  result: JobResult | null
  status: ViewStatus
  error: string
}

type Action =
  | { kind: 'info'; info: JobInfo }
  | { kind: 'event'; event: JobEvent }
  | { kind: 'result'; result: JobResult | null }
  | { kind: 'error'; error: string }

const EMPTY: JobView = {
  info: null, start: null, frames: [], eyes: [], matches: [], result: null, status: 'idle', error: '',
}

function reduce(state: JobView, action: Action): JobView {
  if (action.kind === 'info') {
    return { ...state, info: action.info, status: state.status === 'idle' ? action.info.status : state.status }
  }
  if (action.kind === 'result') return { ...state, result: action.result }
  if (action.kind === 'error') return { ...state, status: 'failed', error: action.error }

  const e = action.event
  switch (e.type) {
    case 'start':
      return { ...state, start: e, status: state.status === 'done' ? 'done' : 'running' }
    case 'frame':
      return { ...state, frames: [...state.frames, e] }
    case 'eye':
      return { ...state, eyes: [...state.eyes, e] }
    case 'match':
      return { ...state, matches: [...state.matches, e] }
    case 'done':
      return { ...state, status: 'done' }
    case 'failed':
      return { ...state, status: 'failed', error: e.error }
    default:
      return state
  }
}

export function useJob(jobId: string | null): JobView {
  const [state, dispatch] = useReducer(reduce, EMPTY)

  useEffect(() => {
    if (!jobId) return
    let closed = false
    getJob(jobId)
      .then((detail) => {
        if (closed) return
        dispatch({ kind: 'info', info: detail })
        if (detail.result) dispatch({ kind: 'result', result: detail.result })
      })
      .catch((err: Error) => dispatch({ kind: 'error', error: err.message }))
    const stop = watchEvents(jobId, (event) => {
      dispatch({ kind: 'event', event })
      if (event.type === 'done') {
        getJob(jobId).then((detail) => { if (!closed) dispatch({ kind: 'result', result: detail.result }) })
      }
    })
    return () => {
      closed = true
      stop()
    }
  }, [jobId])

  return state
}