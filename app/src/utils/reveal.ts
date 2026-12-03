import type { JobView } from '../hooks/useJob'

const SLACK_S = 0.05

/** Items with a time up to t, for lists already in time order. */
function until<T extends { t: number }>(list: T[], t: number): T[] {
  let lo = 0
  let hi = list.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (list[mid].t <= t + SLACK_S) lo = mid + 1
    else hi = mid
  }
  return lo === list.length ? list : list.slice(0, lo)
}

/** The job as seen up to time t of the video: tracking, eye decisions, people and pictures released in step with playback. */
export function revealView(view: JobView, t: number): JobView {
  if (t === Infinity) return view
  const result = view.result && {
    ...view.result,
    people: view.result.people
      .filter((p) => p.first_s <= t + SLACK_S)
      .map((p) => ({ ...p, captures: p.captures.filter((c) => c.t <= t + SLACK_S) })),
  }
  return { ...view, frames: until(view.frames, t), eyes: until(view.eyes, t), result }
}