import { useState } from 'react'
import type { PersonRef } from '../api'
import PeopleBook from './PeopleBook'
import VideoGrid from './VideoGrid'
import '../styles/library.css'

type Props = {
  onOpen: (job: string) => void
  onCompare: (a: PersonRef, subject?: string) => void
  onSaved: () => void
}

type View = 'videos' | 'people'

/** Every upload and every saved person, as two tabs. */
export default function LibraryPage({ onOpen, onCompare, onSaved }: Props) {
  const [view, setView] = useState<View>('videos')

  return (
    <div className="library-page">
      <div className="seg-tabs lib-switch" role="tablist" aria-label="Library">
        <button type="button" role="tab" aria-selected={view === 'videos'} className={view === 'videos' ? 'on' : ''} onClick={() => setView('videos')}>Videos</button>
        <button type="button" role="tab" aria-selected={view === 'people'} className={view === 'people' ? 'on' : ''} onClick={() => setView('people')}>People</button>
      </div>
      {view === 'videos' ? <VideoGrid onOpen={onOpen} /> : <PeopleBook onOpen={onOpen} onCompare={onCompare} onSaved={onSaved} />}
    </div>
  )
}