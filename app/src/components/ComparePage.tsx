import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  getComparison, listJobs, listSubjects, matchPerson, savePerson, type Comparison, type MatchResult, type PersonRef, type Subject,
} from '../api'
import type { ComparePick } from '../App'
import { useFaceCrops, type Shot } from '../hooks/useFaceCrops'
import { useJob, type JobView } from '../hooks/useJob'
import { firstSource, type PickJob } from '../utils/compare'
import { colorsFor, eyesText, faceShot, type Side } from '../utils/target'
import { pid } from '../utils/view'
import CapturedStrip from './CapturedStrip'
import CompareFooter from './CompareFooter'
import ComparisonPanel from './ComparisonPanel'
import InputVideo from './InputVideo'
import MatchList from './MatchList'
import PeopleList from './PeopleList'
import PeopleTimeline from './PeopleTimeline'
import PersonPicker from './PersonPicker'
import TargetPanel, { type Mode } from './TargetPanel'
import '../styles/compare.css'

type Props = { pick: ComparePick; onOpen: (job: string) => void; onSaved: () => void }

const REPORT_KEY = 'argus.reportItems'
const MIN_SEARCH_MS = 700
const MAX_SEARCH_MS = 2000
const PER_PERSON_MS = 150

const refKey = (r: PersonRef) => `${r.job}:${r.person}`

/** Steps the progress bar for the search display; the real search time is measured separately. */
function animate(ms: number, onStep: (p: number) => void): Promise<void> {
  const start = performance.now()
  return new Promise((resolve) => {
    const tick = () => {
      const p = Math.min(1, (performance.now() - start) / ms)
      onStep(p)
      if (p < 1) requestAnimationFrame(tick)
      else resolve()
    }
    requestAnimationFrame(tick)
  })
}

/** One face shot for a person in another video, for the side by side view. */
function useOneFace(view: JobView, ref: PersonRef | null): string | undefined {
  const shots = useMemo<Shot[]>(() => {
    if (!ref || !view.result) return []
    const s = faceShot(view, ref.person)
    return s ? [{ key: 'face', ...s }] : []
  }, [view, ref?.job, ref?.person]) // eslint-disable-line react-hooks/exhaustive-deps
  return useFaceCrops(ref?.job ?? null, shots, view.result?.size?.[0] ?? view.frames[0]?.size[0]).face
}

/** Pick A from everyone tracked in a video, search the database, and compare A with any match as B. */
export default function ComparePage({ pick, onOpen, onSaved }: Props) {
  const [jobs, setJobs] = useState<PickJob[]>([])
  const [subjects, setSubjects] = useState<Subject[]>([])
  const [jobId, setJobId] = useState<string | null>(pick.a?.job ?? null)
  const { view, setPerson } = useJob(jobId)
  const [mode, setMode] = useState<Mode>('tracked')
  const [target, setTarget] = useState<number | null>(pick.a?.person ?? null)
  const [other, setOther] = useState<PersonRef | null>(null)
  const [checked, setChecked] = useState<Set<number>>(new Set(pick.a ? [pick.a.person] : []))
  const [showAll, setShowAll] = useState(false)
  const [side, setSide] = useState<Side>('both')
  const [results, setResults] = useState<Record<string, MatchResult>>({})
  const [times, setTimes] = useState<Record<string, number>>({})
  const [searching, setSearching] = useState<string | null>(null)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<string | null>(pick.subject ?? null)
  const [cmp, setCmp] = useState<Comparison | null>(null)
  const [cmpLoading, setCmpLoading] = useState(false)
  const [cmpError, setCmpError] = useState('')
  const [note, setNote] = useState('')

  const loadLists = useCallback(() => {
    listJobs().then((list) => setJobs(list.filter((j) => j.status === 'done'))).catch(() => setJobs([]))
    listSubjects().then(setSubjects).catch(() => setSubjects([]))
  }, [])

  useEffect(loadLists, [loadLists])

  useEffect(() => {
    if (pick.a) {
      setJobId(pick.a.job)
      setTarget(pick.a.person)
      setChecked(new Set([pick.a.person]))
      setMode('tracked')
    }
    setPicked(pick.subject ?? null)
  }, [pick])

  useEffect(() => {
    if (jobId) return
    const first = jobs.find((j) => j.eye_data !== false)
    if (first) setJobId(first.id)
  }, [jobs, jobId])

  const people = useMemo(() => view.result?.people ?? [], [view.result])
  const colors = useMemo(() => colorsFor(people), [people])

  useEffect(() => {
    if (!view.result) return
    if (target === null || !people.some((p) => p.person === target && p.captures.length)) {
      setTarget(people.find((p) => p.captures.length)?.person ?? null)
    }
  }, [view.result]) // eslint-disable-line react-hooks/exhaustive-deps

  const shots = useMemo<Shot[]>(() => people.flatMap((p) => {
    const s = faceShot(view, p.person)
    return s ? [{ key: String(p.person), ...s }] : []
  }), [people, view])
  const faces = useFaceCrops(jobId, shots, view.result?.size?.[0] ?? view.frames[0]?.size[0])

  const aRef: PersonRef | null = mode === 'tracked'
    ? (jobId && target !== null ? { job: jobId, person: target } : null)
    : other
  const aKey = aRef ? refKey(aRef) : ''
  const aPerson = mode === 'tracked' ? people.find((p) => p.person === target) : undefined
  const result = results[aKey] ?? aPerson?.match ?? null
  const aJob = aRef ? jobs.find((j) => j.id === aRef.job) : undefined
  const aLabel = aRef ? pid(aRef.person) : 'A'

  const pickedSubject = subjects.find((s) => s.subject === picked)
  const bRef = pickedSubject ? firstSource(pickedSubject) : null
  const { view: otherView } = useJob(mode === 'other' ? other?.job ?? null : null)
  const { view: bView } = useJob(bRef?.job ?? null)
  const otherFace = useOneFace(otherView, mode === 'other' ? other : null)
  const bFace = useOneFace(bView, bRef)
  const aFace = mode === 'tracked' ? (target !== null ? faces[target] : undefined) : otherFace

  useEffect(() => {
    if (result && !result.top.some((t) => t.subject === picked)) setPicked(result.top[0]?.subject ?? null)
  }, [result]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    setCmpError('')
    if (!aRef || !bRef) {
      setCmp(null)
      return
    }
    let live = true
    setCmpLoading(true)
    getComparison(aRef, bRef)
      .then((c) => { if (live) setCmp(c) })
      .catch((err: Error) => {
        if (!live) return
        setCmp(null)
        setCmpError(err.message)
      })
      .finally(() => { if (live) setCmpLoading(false) })
    return () => { live = false }
  }, [aKey, picked, subjects]) // eslint-disable-line react-hooks/exhaustive-deps

  const queueRefs = (): PersonRef[] => {
    if (mode === 'other') return aRef ? [aRef] : []
    const ids = [...checked].filter((id) => people.some((p) => p.person === id && p.captures.length)).sort((a, b) => a - b)
    if (!ids.length && aRef) return [aRef]
    return ids.map((id) => ({ job: jobId as string, person: id }))
  }

  const search = async () => {
    const refs = queueRefs()
    setError('')
    setNote('')
    const ms = Math.min(MAX_SEARCH_MS, Math.max(MIN_SEARCH_MS, subjects.length * PER_PERSON_MS))
    for (const ref of refs) {
      setSearching(pid(ref.person))
      setProgress(0)
      const started = performance.now()
      try {
        const request = matchPerson(ref.job, ref.person).then((p) => {
          setTimes((t) => ({ ...t, [refKey(ref)]: performance.now() - started }))
          return p
        })
        const [person] = await Promise.all([request, animate(ms, setProgress)])
        const match = person.match
        if (match) setResults((r) => ({ ...r, [refKey(ref)]: match }))
        if (ref.job === jobId) setPerson(person)
      } catch (err) {
        setError(`${pid(ref.person)}: ${(err as Error).message}`)
      }
    }
    setSearching(null)
    setProgress(0)
    loadLists()
  }

  const save = async (subject?: string) => {
    if (!aRef) return
    try {
      const person = await savePerson(aRef.job, aRef.person, subject)
      if (aRef.job === jobId) setPerson(person)
      setNote(subject ? `${aLabel} added to ${subject}` : `${aLabel} saved as ${person.subject}`)
      loadLists()
      onSaved()
    } catch (err) {
      setNote((err as Error).message)
    }
  }

  const addToReport = () => {
    if (!cmp) return
    try {
      const items = JSON.parse(localStorage.getItem(REPORT_KEY) ?? '[]')
      items.push({
        at: new Date().toISOString(),
        a: { video: cmp.a.code, person: aLabel, location: cmp.a.location },
        b: { subject: picked, video: cmp.b.code, location: cmp.b.location },
        score: cmp.score, matched: cmp.matched, sides: Object.fromEntries(Object.entries(cmp.sides).map(([k, v]) => [k, v.score])),
      })
      localStorage.setItem(REPORT_KEY, JSON.stringify(items))
      setNote('Added to report')
    } catch {
      setNote('Could not add to report in this browser')
    }
  }

  const checking = subjects.length ? subjects[Math.min(subjects.length - 1, Math.floor(progress * subjects.length))].subject : ''
  const queue = queueRefs().map((r) => pid(r.person)).join(', ')
  const aFrom = aJob ? `From ${aJob.code}, ${aJob.title}${aJob.location ? `, ${aJob.location}` : ''}` : 'Pick a person'
  const aMeta = aPerson ? `${aPerson.captures.length} pictures, ${eyesText(aPerson.captures)}` : aRef ? `Person ${aLabel}` : ''
  const bLabel = pickedSubject ? (pickedSubject.name ? `${pickedSubject.subject}, ${pickedSubject.name}` : pickedSubject.subject) : 'B'

  return (
    <div className="cmp-page">
      <div className="cmp-cols">
        <div className="cmp-col">
          <InputVideo view={view} jobId={jobId} jobs={jobs} onJob={(id) => {
            setJobId(id)
            setTarget(null)
            setChecked(new Set())
            setMode('tracked')
          }} />
          <PeopleList view={view} faces={faces} colors={colors} target={target} checked={checked} showAll={showAll}
            onShowAll={setShowAll}
            onTarget={(id) => {
              setMode('tracked')
              setTarget(id)
            }}
            onToggle={(id) => setChecked((c) => {
              const next = new Set(c)
              if (next.has(id)) next.delete(id)
              else next.add(id)
              return next
            })} />
          <CapturedStrip person={aPerson} face={target !== null ? faces[target] : undefined} />
        </div>

        <div className="cmp-col">
          <TargetPanel mode={mode} onMode={setMode}
            picker={<PersonPicker id="pick-a" value={other} jobs={jobs} subjects={subjects} onChange={setOther} />}
            face={aFace} aId={aRef ? `${aLabel}${aJob ? `, ${aJob.code}` : ''}` : null} aFrom={aFrom} aMeta={aMeta}
            side={side} onSide={setSide} saved={subjects.length} queue={queue}
            canSearch={!!aRef} searching={searching} checking={checking} progress={progress} error={error} onSearch={search} />
          <MatchList result={result} side={side} subjects={subjects} picked={picked}
            searchMs={times[aKey] ?? null} onPick={setPicked} />
        </div>

        <div className="cmp-col">
          <ComparisonPanel cmp={cmp} loading={cmpLoading} error={cmpError} aLabel={aLabel} bLabel={bLabel} aFace={aFace} bFace={bFace} />
          <PeopleTimeline people={people} duration={view.result?.video_s ?? 0} colors={colors} target={target}
            onTarget={(id) => {
              setMode('tracked')
              setTarget(id)
            }} />
          {aRef && <button type="button" className="btn-ghost btn-small cmp-open" onClick={() => onOpen(aRef.job)}>Open A&apos;s video in the Workspace</button>}
        </div>
      </div>

      <CompareFooter picked={!!aRef} searched={!!result} note={note}
        canSave={!!aRef && !aPerson?.subject} addLabel={picked} canReport={!!cmp}
        onSaveNew={() => save()} onAdd={() => picked && save(picked)} onReport={addToReport} />
    </div>
  )
}