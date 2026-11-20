import { useEffect, useRef, useState } from 'react'
import { useJob } from '../hooks/useJob'
import { personIds } from '../utils/view'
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
}

export default function Workspace({ jobId, matchLine, uploading, uploadError, onUpload, onLibrary, onDone }: Props) {
  const view = useJob(jobId)
  const video = useRef<HTMLVideoElement>(null)
  const people = personIds(view)
  const [picked, setPicked] = useState<number | null>(null)
  const person = picked !== null && people.includes(picked) ? picked : people[0] ?? null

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
        <MatchingPanel view={view} person={person} matchLine={view.start?.match_line ?? matchLine} />
        <AskPanel />
      </aside>
    </div>
  )
}