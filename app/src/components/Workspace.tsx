import { useEffect, useRef, useState } from 'react'
import type { PersonRef } from '../api'
import { useJob } from '../hooks/useJob'
import { defaultPerson, personIds } from '../utils/view'
import ActivityPanel from './ActivityPanel'
import AnalysisPanel from './AnalysisPanel'
import AskPanel from './AskPanel'
import ChecksPanel from './ChecksPanel'
import EyeGallery from './EyeGallery'
import EyeInspector, { type Pick } from './EyeInspector'
import InfoPanel from './InfoPanel'
import MatchingPanel from './MatchingPanel'
import MiniPlayer from './MiniPlayer'
import Player from './Player'
import ProcessingPanel from './ProcessingPanel'
import QualityPanel from './QualityPanel'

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
}

export default function Workspace({
  jobId, matchLine, uploading, uploadError, onUpload, onLibrary, onDone, onSaved, onCompare,
}: Props) {
  const { view, setPerson } = useJob(jobId)
  const video = useRef<HTMLVideoElement>(null)
  const people = personIds(view)
  const [picked, setPicked] = useState<number | null>(null)
  const [pick, setPick] = useState<Pick | null>(null)
  const person = picked !== null && people.includes(picked) ? picked : defaultPerson(view, people)
  const current = view.result?.people.find((p) => p.person === person)

  useEffect(() => {
    if (view.status === 'done') onDone()
  }, [view.status, onDone])

  return (
    <div className="layout">
      <aside className="rail" aria-label="Checks, video and quality">
        <ChecksPanel view={view} person={person} />
        <InfoPanel view={view} people={people} />
        <ProcessingPanel view={view} people={people} />
        <QualityPanel view={view} person={person} />
      </aside>
      <main className="main">
        <Player view={view} video={video} person={person} uploading={uploading} uploadError={uploadError}
          onUpload={onUpload} onLibrary={onLibrary}
          pip={view.info ? <MiniPlayer view={view} person={person} video={video} /> : undefined} />
        <ActivityPanel view={view} video={video} person={person} onPick={setPicked} />
        <EyeGallery view={view} people={people} person={person} pick={pick} onPickPerson={setPicked} onSelect={setPick} />
      </main>
      <aside className="side" aria-label="Matching and analysis">
        <MatchingPanel jobId={jobId} view={view} person={current} matchLine={view.start?.match_line ?? matchLine}
          onPerson={(p) => {
            setPerson(p)
            onSaved()
          }}
          onCompare={onCompare} />
        <EyeInspector view={view} person={person} pick={pick} onPick={setPick} video={video} />
        <AnalysisPanel view={view} person={person} />
        <AskPanel />
      </aside>
    </div>
  )
}