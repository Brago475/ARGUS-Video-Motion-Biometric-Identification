import type { JobInfo, PersonRef, Subject } from '../api'

/** A video as listed for picking; eye_data is false for uploads made before eye data was saved. */
export type PickJob = JobInfo & { eye_data?: boolean }

export const clamp = (v: number) => Math.min(1, Math.max(0, v))

/** The first upload and person a saved subject was enrolled from. */
export function firstSource(s: Subject): PersonRef | null {
  const src = s.sources.find((x) => x.person !== null)
  return src ? { job: src.job, person: src.person as number } : null
}

export function sameRef(a: PersonRef | null, b: PersonRef | null): boolean {
  return !!a && !!b && a.job === b.job && a.person === b.person
}