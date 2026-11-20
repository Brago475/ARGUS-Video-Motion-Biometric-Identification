import { useEffect, useState } from 'react'
import { getHealth, type Health } from './api'
import AskPanel from './components/AskPanel'
import EyeStrip from './components/EyeStrip'
import Header from './components/Header'
import MatchingPanel from './components/MatchingPanel'
import MiniPlayer from './components/MiniPlayer'
import Player from './components/Player'

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    getHealth().then(setHealth).catch((err: Error) => setError(err.message))
  }, [])

  return (
    <>
      <Header health={health} error={error} />
      <div className="layout">
        <main className="main">
          <Player />
          <EyeStrip />
        </main>
        <aside className="side">
          <MiniPlayer />
          <MatchingPanel matchLine={health?.match_line} />
          <AskPanel />
        </aside>
      </div>
    </>
  )
}