import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { AskAction } from '../aiApi'
import type { PersonRef, Rect } from '../api'
import { useJob } from '../hooks/useJob'
import { useReached } from '../hooks/useReached'
import { zoomBox } from '../toolsApi'
import { hold, holding, startOpen, take } from '../utils/actionQueue'
import { revealView } from '../utils/reveal'
import { emitToolRun, toolTurn } from '../utils/toolRuns'
import { defaultPerson, personIds } from '../utils/view'
import ActivityPanel from './ActivityPanel'
import AskPanel from './AskPanel'
import CaptureChart from './CaptureChart'
import ChecksPanel from './ChecksPanel'
import EyeGallery from './EyeGallery'
import EyeInspector, { type Pick } from './EyeInspector'
import InfoPanel from './InfoPanel'
import JobStatus from './JobStatus'
import MatchingPanel from './MatchingPanel'
import PersonCard from './PersonCard'
import Player from './Player'
import ProcessingPanel from './ProcessingPanel'
import SavedPanel from './SavedPanel'
import ToolStrip from './ToolStrip'
import '../styles/workspace.css'

type Props = {
  jobId: string | null
  matchLine?: number
  uploading: boolean
  uploadError: string
  onUpload: () => void
  onLibrary: () => void
  onDone: () => void
  onSaved: () => void
  onCompare: (a: PersonRef, subject?: string) => void
  onOpen: (job: string) => void
  onShow: () => void
}

export default function Workspace({
  jobId, matchLine, uploading, uploadError, onUpload, onLibrary, onDone, onSaved, onCompare, onOpen, onShow,
}: Props) {
  const { view: full, setPerson, setInfo } = useJob(jobId)
  const video = useRef<HTMLVideoElement>(null)
  const reached = useReached(video, jobId)
  const view = useMemo(() => revealView(full, reached), [full, reached])
  const people = personIds(view)
  const allPeople = personIds(full)
  const [picked, setPicked] = useState<number | null>(null)
  const [pick, setPick] = useState<Pick | null>(null)
  const [savedTick, setSavedTick] = useState(0)
  const [card, setCard] = useState<number | null>(null)
  const [follow, setFollow] = useState<number | null>(null)
  const [zooming, setZooming] = useState(false)
  const ranHeld = useRef(false)
  const person = picked !== null && allPeople.includes(picked)
    ? picked
    : defaultPerson(view, people) ?? defaultPerson(full, allPeople)
  const current = full.result?.people.find((p) => p.person === person)
  const ref = jobId && person !== null && current ? { job: jobId, person } : null

  useEffect(() => {
    if (full.status === 'done') onDone()
  }, [full.status, onDone])

  useEffect(() => {
    setCard(null)
    setFollow(null)
    setZooming(false)
  }, [jobId])

  const openCard = (id: number) => {
    video.current?.pause()
    setPicked(id)
    setCard(id)
  }

  const jump = (t: number) => {
    const v = video.current
    if (v) {
      v.pause()
      v.currentTime = t
    }
    setCard(null)
  }

  /** Carries out one thing Ask ARGUS or a tool button asked the Workspace to do. */
  const apply = (action: AskAction) => {
    const v = video.current
    if (action.type === 'follow') {
      setFollow(action.person)
    } else if (action.type === 'play') {
      if (action.on) v?.play().catch(() => undefined)
      else v?.pause()
    } else if (action.type === 'seek') {
      if (v) {
        v.pause()
        v.currentTime = Math.max(0, action.t)
      }
      if (action.person !== null) setPicked(action.person)
    } else if (action.type === 'speed') {
      if (v) v.playbackRate = action.rate
    }
  }

  /** Opening another video switches the Workspace; the actions after it wait for that video to load. Any action brings the Workspace into view. */
  const act = (action: AskAction) => {
    if (action.type === 'open') {
      if (action.job !== jobId) {
        startOpen(action.job)
        onOpen(action.job)
      } else {
        onShow()
      }
      return
    }
    onShow()
    if (holding()) hold(action)
    else apply(action)
  }

  const startZoom = () => {
    if (zooming) {
      setZooming(false)
      return
    }
    video.current?.pause()
    setZooming(true)
  }

  const cancelZoom = useCallback(() => setZooming(false), [])

  /** Zooms into the drawn box and selects the tracked person it covers, so the other tools check them. */
  const zoomed = async (box: Rect) => {
    setZooming(false)
    if (!jobId) return
    const t = video.current?.currentTime ?? 0
    const started = performance.now()
    try {
      const shot = await zoomBox(jobId, t, box)
      if (shot.person) setPicked(shot.person)
      emitToolRun(toolTurn('zoom_box', {}, shot as unknown as Record<string, unknown>, [shot], [],
        (performance.now() - started) / 1000))
    } catch (err) {
      emitToolRun(toolTurn('zoom_box', {}, { error: (err as Error).message }, [], [], 0))
    }
  }

  useEffect(() => {
    if (ranHeld.current || !jobId || !full.result) return
    ranHeld.current = true
    take(jobId).forEach(apply)
  }, [jobId, full.result]) // eslint-disable-line react-hooks/exhaustive-deps

  const timeNow = () => video.current?.currentTime ?? null

  return (
    <div className="layout">
      <aside className="rail" aria-label="Checks, video, processing and saved people">
        <ChecksPanel view={full} person={person} />
        <InfoPanel view={full} people={allPeople} onInfo={setInfo} />
        <ProcessingPanel view={full} people={allPeople} />
        <SavedPanel tick={savedTick} current={ref} onCompare={onCompare} onLibrary={onLibrary} />
      </aside>
      <main className="main">
        <Player view={view} video={video} uploading={uploading} uploadError={uploadError}
          onUpload={onUpload} onLibrary={onLibrary} onPerson={full.result ? openCard : undefined}
          follow={follow} onShowAll={() => setFollow(null)}
          zooming={zooming} onZoomBox={zoomed} onZoomCancel={cancelZoom}
          tools={jobId ? (
            <ToolStrip jobId={jobId} code={full.info?.code ?? null} person={person} ready={!!full.result}
              zooming={zooming} timeNow={timeNow} onZoom={startZoom} onAction={act} />
          ) : null} />
        <ActivityPanel view={view} video={video} person={person} onPick={setPicked} />
        <div className="bottom-row">
          <EyeGallery view={view} people={people} person={person} pick={pick} onPickPerson={setPicked} onSelect={setPick} />
          <CaptureChart view={view} person={person} pick={pick} video={video} onSelect={setPick} />
        </div>
      </main>
      <aside className="side" aria-label="Tools">
        <JobStatus view={full} />
        <MatchingPanel jobId={jobId} view={full} person={current} matchLine={full.start?.match_line ?? matchLine}
          onPerson={(p) => {
            setPerson(p)
            setSavedTick((n) => n + 1)
            onSaved()
          }}
          onCompare={onCompare} />
        <EyeInspector view={view} person={person} pick={pick} onPick={setPick} video={video} />
        <AskPanel jobId={jobId} view={full} person={person} onCompare={onCompare} onCard={(id) => {
          onShow()
          openCard(id)
        }} onAction={act} timeNow={timeNow} />
      </aside>
      {card !== null && (
        <PersonCard view={full} person={card} onPerson={openCard} onClose={() => setCard(null)} onJump={jump}          onCompare={(a) => {
            setCard(null)
            onCompare(a)
          }} />
      )}
    </div>
  )
}