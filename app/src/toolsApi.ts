import type { AskAction, AskCard, AskContext, EnhanceCardData } from './aiApi'
import type { Rect } from './api'

/** One tool run from the app's tool buttons: its facts, cards and Workspace actions. */
export type ToolRun = {
  tool: string
  args: Record<string, string>
  result: Record<string, unknown>
  error: string
  cards: AskCard[]
  actions: AskAction[]
  seconds: number
}

async function read<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail ?? `Request failed (${res.status})`)
  }
  return res.json()
}

export const runTool = (name: string, args: Record<string, string>, context: AskContext) =>
  fetch('/api/tools', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, args, context }),
  }).then((r) => read<ToolRun>(r))

export const zoomBox = (job: string, t: number, box: Rect) =>
  fetch(`/api/jobs/${job}/zoom`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ t, box }),
  }).then((r) => read<EnhanceCardData>(r))