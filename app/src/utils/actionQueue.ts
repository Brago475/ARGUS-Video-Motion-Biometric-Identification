import type { AskAction } from '../aiApi'

let target: string | null = null
let queued: AskAction[] = []

/** Starts switching to another video; actions that arrive until it opens are held for it. */
export function startOpen(job: string) {
  target = job
  queued = []
}

/** True while a switch to another video is in progress. */
export function holding(): boolean {
  return target !== null
}

export function hold(action: AskAction) {
  queued.push(action)
}

/** Actions held for this video, handed over once. Opening any other video drops them, so nothing stays held. */
export function take(job: string): AskAction[] {
  const out = target === job ? queued : []
  target = null
  queued = []
  return out
}