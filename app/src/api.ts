export type Health = {
  version: string
  device: string
  model: string
  match_line: number
  subjects: number
  queued: number
}

export async function getHealth(): Promise<Health> {
  const res = await fetch('/api/health')
  if (!res.ok) throw new Error(`Backend not reachable (${res.status})`)
  return res.json()
}