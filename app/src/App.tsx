import { useEffect, useState } from 'react'
import { getHealth, type Health } from './api'
import Header from './components/Header'
import Panel from './components/Panel'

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
          <div className="player">Upload a video to start</div>
          <Panel title="Eye pictures" hint="right and left, up to 5 each">
            <div className="empty">Eye pictures appear here as ARGUS keeps them</div>
          </Panel>
        </main>
        <aside className="side">
          <Panel title="Mini player">
            <div className="empty">Live processing</div>
          </Panel>
          <Panel title="Matching" hint={health ? `match line ${health.match_line.toFixed(2)}` : undefined}>
            <div className="empty">Matches appear here</div>
          </Panel>
          <Panel title="Ask ARGUS">
            <div className="empty">Zoom in, zoom out, where else was this person seen</div>
          </Panel>
        </aside>
      </div>
    </>
  )
}