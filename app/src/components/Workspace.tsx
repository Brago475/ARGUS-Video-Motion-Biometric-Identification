import { useEffect, useRef, useState } from 'react'
import type { PersonRef } from '../api'
import { useJob } from '../hooks/useJob'
import { defaultPerson, personIds } from '../utils/view'
import AskPanel from './AskPanel'
import ChecksPanel from './ChecksPanel'
import EyeStrip from './EyeStrip'
import MatchingPanel from './MatchingPanel'
import MiniPlayer from './MiniPlayer'
import Player from './Player'
import SpeedPanel from './SpeedPanel'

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
  const person = picked !== null && people.includes(picked) ? picked : defaultPerson(view, people)
  const current = view.result?.people.find((p) => p.person === person)

  useEffect(() => {
    if (view.status === 'done') onDone()
  }, [view.status, onDone])

  return (
    <div className="layout">
      <aside className="rail" aria-label="Checks and timing">
        <ChecksPanel view={view} person={person} />
        <SpeedPanel view={view} />
      </aside>
      <main className="main">
        <Player view={view} video={video} uploading={uploading} uploadError={uploadError}
          onUpload={onUpload} onLibrary={onLibrary} />
        <EyeStrip view={view} people={people} person={person} onPick={setPicked} />
      </main>
      <aside className="side" aria-label="Tools">
        <MiniPlayer view={view} person={person} video={video} />
        <MatchingPanel jobId={jobId} view={view} person={current} matchLine={view.start?.match_line ?? matchLine}
          onPerson={(p) => {
            setPerson(p)
            onSaved()
          }}
          onCompare={onCompare} />
        <AskPanel />
      </aside>
    </div>
  )
}