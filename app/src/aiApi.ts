export type AIStatus = {
  configured: boolean
  online: boolean
  model: string
  installed: boolean
  loaded: boolean
  version: string
  error: string
}

export type CardEye = { image: string; iris: string; iris_px?: number | null; grade?: string }

export type PersonCardData = {
  type: 'person'
  job: string
  video: string
  person: number
  id: string
  face?: string | null
  eyes: { right?: CardEye; left?: CardEye }
}

export type CompareCardData = { type: 'compare'; a: PersonCardData; b: PersonCardData; score: number | null; verdict: string }

export type EyeCardData = {
  type: 'eye'
  video: string
  person: number
  side: string
  image: string
  iris: string
  iris_px?: number | null
}

export type FrameCardData = { type: 'frame'; video: string; t: number; image: string; people: string[] }

export type EnhanceCardData = {
  type: 'enhance'
  job: string
  video: string
  person: number
  side: string
  t: number
  images: { frame?: string; person?: string; zoom?: string; face?: string; eye?: string; iris?: string }
  iris_px: number
  needed_px: number
  sharpness: number | null
  grade: string
  iris_found: boolean
  iris_source?: string | null
  usable: boolean
  reason: string
  big_enough: boolean
  eye_found?: boolean
  box?: number[]
}

export type AskCard = PersonCardData | CompareCardData | EyeCardData | FrameCardData | EnhanceCardData

export type AskAction =
  | { type: 'seek'; t: number; person: number | null }
  | { type: 'follow'; person: number | null }
  | { type: 'open'; job: string }
  | { type: 'play'; on: boolean }
  | { type: 'speed'; rate: number }

export type AskStep = { tool: string; args: Record<string, string>; error: string }

export type AskReply = { answer: string; steps: AskStep[]; cards: AskCard[]; actions?: AskAction[]; seconds: number }

export type ChatTurn = { role: 'user' | 'assistant'; content: string }

export type AskContext = { job: string | null; person: number | null; time: number | null }

/** Thrown when the assistant PC can't be reached, so the panel can show it as offline. */
export class AssistantOffline extends Error {}

export async function getAIStatus(): Promise<AIStatus> {
  const res = await fetch('/api/ai/status')
  if (!res.ok) throw new Error(`Request failed (${res.status})`)
  return res.json()
}

export async function askArgus(messages: ChatTurn[], context: AskContext): Promise<AskReply> {
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, context }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    const message = body?.detail ?? `Request failed (${res.status})`
    throw res.status === 503 ? new AssistantOffline(message) : new Error(message)
  }
  return res.json()
}