import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  getComparison, listJobs, listSubjects, matchPerson, savePerson, type Comparison, type PersonRef, type Subject,
} from '../api'
import type { ComparePick } from '../App'
import { useFaceCrops, type Shot } from '../hooks/useFaceCrops'
import { useJob, type JobView } from '../hooks/useJob'
import { searchAll } from '../searchApi'
import { fromAll, fromSaved, fromSubject, type Candidate, type Found, type Scope } from '../utils/candidates'
import type { PickJob } from '../utils/compare'
import { colorsFor, eyesText, faceShot, type Side } from '../utils/target'
import { pid } from '../utils/view'
import CapturedStrip from './CapturedStrip'
import CompareFooter from './CompareFooter'
import ComparisonPanel from './ComparisonPanel'
import InputVideo from './InputVideo'
import MatchList from './MatchList'
import PeopleList from './PeopleList'
import PeopleTimeline from './PeopleTimeline'
import PersonCard from './PersonCard'
import PersonPicker from './PersonPicker'
import TargetBPanel from './TargetBPanel'
import TargetPanel, { type Mode } from './TargetPanel'
import '../styles/compare.css'

type Props = { pick: ComparePick; onOpen: (job: string) => void; onSaved: () => void }
type Scan = { found: Found; who: string; resolve: () => void }

const REPORT_KEY = 'argus.reportItems'
const SEARCH_LIMIT = 60

const refKey = (r: PersonRef) => `${r.job}:${r.person}`

/** Face of a person in another video: the saved face picture, else one cut from the video in the browser. */
function useOneFace(view: JobView, ref: PersonRef | null): string | undefined {
  const saved = ref ? view.result?.people.find((p) => p.person === ref.person)?.face ?? undefined : undefined
  const shots = useMemo<Shot[]>(() => {
    if (!ref || !view.result || saved) return []
    const s = faceShot(view, ref.person)
    return s ? [{ key: 'face', ...s }] : []
  }, [view, ref?.job, ref?.person, saved]) // eslint-disable-line react-hooks/exhaustive-deps
  const cut = useFaceCrops(saved ? null : ref?.job ?? null, shots, view.result?.size?.[0] ?? view.frames[0]?.size[0]).face
  return saved ?? cut
}

/** Pick A from everyone tracked in a video, search saved people or every upload, and compare A with any match or any video as B. */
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
  const [scope, setScope] = useState<Scope>('all')
  const [side, setSide] = useState<Side>('both')
  const [results, setResults] = useState<Record<string, Found>>({})
  const [times, setTimes] = useState<Record<string, number>>({})
  const [searching, setSearching] = useState<string | null>(null)
  const [scan, setScan] = useState<Scan | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<Candidate | null>(null)
  const [cmp, setCmp] = useState<Comparison | null>(null)
  const [cmpLoading, setCmpLoading] = useState(false)
  const [cmpError, setCmpError] = useState('')
  const [note, setNote] = useState('')
  const [card, setCard] = useState<number | null>(null)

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
    if (!pick.subject) return
    listSubjects()
      .then((list) => {
        const s = list.find((x) => x.subject === pick.subject)
        if (s) setPicked(fromSubject(s))
      })
      .catch(() => undefined)
  }, [pick])

  const people = useMemo(() => view.result?.people ?? [], [view.result])
  const colors = useMemo(() => colorsFor(people), [people])

  // A is only ever set by a click; a person who is not in this video is cleared.
  useEffect(() => {
    if (!view.result || target === null) return
    if (!people.some((p) => p.person === target && p.captures.length)) setTarget(null)
  }, [view.result]) // eslint-disable-line react-hooks/exhaustive-deps

  // Saved face pictures come first; only people without one are cut from the video in the browser.
  const savedFaces = useMemo<Record<string, string>>(
    () => Object.fromEntries(people.filter((p) => p.face).map((p) => [String(p.person), p.face as string])),
    [people],
  )
  const shots = useMemo<Shot[]>(() => people.filter((p) => !p.face).flatMap((p) => {
    const s = faceShot(view, p.person)
    return s ? [{ key: String(p.person), ...s }] : []
  }), [people, view])
  const cutFaces = useFaceCrops(jobId, shots, view.result?.size?.[0] ?? view.frames[0]?.size[0])
  const faces = useMemo(() => ({ ...cutFaces, ...savedFaces }), [cutFaces, savedFaces])

  const aRef: PersonRef | null = mode === 'tracked'
    ? (jobId && target !== null ? { job: jobId, person: target } : null)
    : other
  const aKey = aRef ? refKey(aRef) : ''
  const aPerson = mode === 'tracked' ? people.find((p) => p.person === target) : undefined
  const found = results[`${scope}|${aKey}`] ?? (scope === 'saved' && aPerson?.match ? fromSaved(aPerson.match, subjects) : null)
  const aJob = aRef ? jobs.find((j) => j.id === aRef.job) : undefined
  const aLabel = aRef ? pid(aRef.person) : 'A'

  const bRef = picked?.ref ?? null
  const { view: otherView } = useJob(mode === 'other' ? other?.job ?? null : null)
  const { view: bView } = useJob(bRef?.job ?? null)
  const otherFace = useOneFace(otherView, mode === 'other' ? other : null)
  const bFace = useOneFace(bView, bRef)
  const aFace = mode === 'tracked' ? (target !== null ? faces[target] : undefined) : otherFace
  const bJob = bRef ? jobs.find((j) => j.id === bRef.job) : undefined
  const bPersonData = bRef ? bView.result?.people.find((p) => p.person === bRef.person) : undefined
  const bInThisVideo = bRef && bRef.job === jobId ? bRef.person : null
  const aShort = aRef ? `${aLabel}${aJob ? `, ${aJob.code}` : ''}` : null
  const bShort = bRef ? `${pid(bRef.person)}${bJob ? `, ${bJob.code}` : ''}` : null

  useEffect(() => {
    if (found && !found.items.some((c) => c.key === picked?.key)) setPicked(found.items.find((c) => c.ref) ?? null)
  }, [found]) // eslint-disable-line react-hooks/exhaustive-deps

  // A new A starts with its own best match as B, or none until it is searched. A saved person sent
  // along with A arrives after this and becomes B.
  useEffect(() => {
    setPicked(found?.items.find((c) => c.ref) ?? null)
  }, [aKey]) // eslint-disable-line react-hooks/exhaustive-deps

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
  }, [aKey, picked?.key]) // eslint-disable-line react-hooks/exhaustive-deps

  /** B picked by hand: any saved person (as their first saved video) or any person in any video. */
  const pickB = (ref: PersonRef) => {
    const j = jobs.find((x) => x.id === ref.job)
    setPicked({
      key: `m:${refKey(ref)}`, ref, id: `${j?.code ?? 'V?'} ${pid(ref.person)}`, name: j?.title ?? '', subject: '',
      eye: null, detail: j?.location ?? '', score: 0, sides: {}, decidable: true, copies: 1,
    })
  }

  const queueRefs = (): PersonRef[] => {
    if (mode === 'other') return aRef ? [aRef] : []
    const ids = [...checked].filter((id) => people.some((p) => p.person === id && p.captures.length)).sort((a, b) => a - b)
    if (!ids.length && aRef) return [aRef]
    return ids.map((id) => ({ job: jobId as string, person: id }))
  }

  const runOne = async (ref: PersonRef): Promise<Found> => {
    const started = performance.now()
    let out: Found
    if (scope === 'all') {
      out = fromAll(await searchAll(ref.job, ref.person, SEARCH_LIMIT))
    } else {
      const person = await matchPerson(ref.job, ref.person)
      if (ref.job === jobId) setPerson(person)
      if (!person.match) throw new Error('No match result')
      out = fromSaved(person.match, subjects)
    }
    setTimes((t) => ({ ...t, [`${scope}|${refKey(ref)}`]: performance.now() - started }))
    return out
  }

  const search = async () => {
    const refs = queueRefs()
    setError('')
    setNote('')
    for (const ref of refs) {
      setSearching(pid(ref.person))
      if (mode === 'tracked') setTarget(ref.person)
      setPicked(null)
      try {
        const out = await runOne(ref)
        await new Promise<void>((resolve) => setScan({ found: out, who: pid(ref.person), resolve }))
        setResults((r) => ({ ...r, [`${scope}|${refKey(ref)}`]: out }))
        setPicked(out.items.find((c) => c.ref) ?? null)
      } catch (err) {
        setError(`${pid(ref.person)}: ${(err as Error).message}`)
      }
    }
    setSearching(null)
    loadLists()
  }

  const scanDone = useCallback(() => {
    setScan((s) => {
      s?.resolve()
      return null
    })
  }, [])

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
        b: { id: picked?.id, video: cmp.b.code, location: cmp.b.location },
        score: cmp.score, matched: cmp.matched, sides: Object.fromEntries(Object.entries(cmp.sides).map(([k, v]) => [k, v.score])),
      })
      localStorage.setItem(REPORT_KEY, JSON.stringify(items))
      setNote('Added to report')
    } catch {
      setNote('Could not add to report in this browser')
    }
  }

  const queued = queueRefs()
  const queue = queued.map((r) => pid(r.person)).join(', ')
  const aFrom = aJob ? `From ${aJob.code}, ${aJob.title}${aJob.location ? `, ${aJob.location}` : ''}` : jobId ? 'Click a person on the left to make them A' : 'Pick a video on the left, then click a person'
  const aMeta = aPerson ? `${aPerson.captures.length} pictures, ${eyesText(aPerson.captures)}` : aRef ? `Person ${aLabel}` : ''
  const uploads = jobs.filter((j) => j.eye_data !== false).length
  const bFrom = bJob ? `From ${bJob.code}, ${bJob.title}${bJob.location ? `, ${bJob.location}` : ''}` : 'Click a match, or pick a saved person or video above'
  const bMeta = bPersonData
    ? `${bPersonData.captures.length} pictures, ${eyesText(bPersonData.captures)}${bPersonData.subject ? `, saved as ${bPersonData.subject}` : ''}`
    : ''

  return (
    <div className="cmp-page">
      <div className="cmp-cols">
        <div className="cmp-col">
          <InputVideo view={view} jobId={jobId} jobs={jobs} onJob={(id) => {
            setJobId(id)
            setTarget(null)
            setChecked(new Set())
            setMode('tracked')
            setCard(null)
          }} />
          <PeopleList view={view} faces={faces} colors={colors} target={target} checked={checked} showAll={showAll}
            onShowAll={setShowAll}
            onCard={setCard}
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
            face={aFace} aId={aShort} aFrom={aFrom} aMeta={aMeta}
            scope={scope} onScope={setScope} side={side} onSide={setSide} saved={subjects.length} uploads={uploads}
            queue={queue} canSearch={queued.length > 0} searching={searching} error={error} onSearch={search} />
          <MatchList found={found} side={side} pickedKey={picked?.key ?? null} searchMs={times[`${scope}|${aKey}`] ?? null}
            scan={scan?.found ?? null} scanWho={scan?.who ?? ''} onScanDone={scanDone} onPick={setPicked} />
          <PeopleTimeline people={people} duration={view.result?.video_s ?? 0} faces={faces} target={target}
            bPerson={bInThisVideo}
            onTarget={(id) => {
              setMode('tracked')
              setTarget(id)
            }} />
        </div>

        <div className="cmp-col">
          <TargetBPanel face={bFace} bId={bShort} bFrom={bFrom} bMeta={bMeta}
            picker={<PersonPicker key={picked?.key ?? 'none'} id="pick-b" value={bRef} jobs={jobs} subjects={subjects} onChange={pickB} />} />
          <ComparisonPanel cmp={cmp} loading={cmpLoading} error={cmpError} aLabel={aShort ?? 'A'}
            bLabel={bShort ?? 'B'} aFace={aFace} bFace={bFace} />
          <div className="cmp-open">
            {aRef && <button type="button" className="btn-ghost btn-small" onClick={() => onOpen(aRef.job)}>Open A&apos;s video in the Workspace</button>}
            {bRef && <button type="button" className="btn-ghost btn-small" onClick={() => onOpen(bRef.job)}>Open B&apos;s video in the Workspace</button>}
          </div>
        </div>
      </div>

      <CompareFooter picked={!!aRef} searched={!!found} note={note}
        canSave={!!aRef && !aPerson?.subject} addLabel={picked?.subject || null} canReport={!!cmp}
        onSaveNew={() => save()} onAdd={() => picked?.subject && save(picked.subject)} onReport={addToReport} />
      {card !== null && (
        <PersonCard view={view} person={card} onPerson={setCard} onClose={() => setCard(null)} compareLabel="Make this A"
          onCompare={(a) => {
            setMode('tracked')
            setTarget(a.person)
            setCard(null)
          }} />
      )}
    </div>
  )
}